"""Create reproducible, report-ready tables and figures from experiment outputs."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


# The last entry is the proposed method; its final round feeds the trust and SHAP tables.
EXPERIMENTS = [
    ("Clean FedAvg", "controlled_clean_fedavg"),
    ("Poisoned FedAvg", "controlled_poisoned_fedavg"),
    ("Trust-weighted FL", "controlled_trust_weighted"),
    ("Marginal-contribution trust FL", "controlled_marginal_trust"),
    ("Explanation-consistent trust FL", "explainable_trust_sharedref_final"),
]
# Reference row only: shown in tables and the bar chart, left out of round-wise plots and comparisons.
REFERENCE = ("Centralized (upper bound)", "centralized_reference")


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    outputs = project_root / "outputs"
    report_dir = outputs / "professional_report"
    report_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    trajectories: dict[str, list[dict]] = {}
    proposed = None

    has_reference = (outputs / REFERENCE[1] / "metrics.json").exists()
    for label, folder in EXPERIMENTS + ([REFERENCE] if has_reference else []):
        result = read_json(outputs / folder / "metrics.json")
        metrics = result["final_test_metrics"]
        histories = result["history"]

        summaries.append(
            {
                "experiment": label,
                "test_accuracy": round(metrics["accuracy"], 6),
                "test_macro_f1": round(metrics["macro_f1"], 6),
                # Newer runs store rounds inside training_config.
                "rounds": result.get("rounds") or result["training_config"].get("rounds", ""),
            }
        )
        # Extra seeds live in <folder>_seed1, <folder>_seed2, ... next to the seed-42 run.
        seed_f1 = [metrics["macro_f1"]] + [
            read_json(path / "metrics.json")["final_test_metrics"]["macro_f1"]
            for path in sorted(outputs.glob(f"{folder}_seed*"))
            if (path / "metrics.json").exists()
        ]
        summaries[-1]["seeds"] = len(seed_f1)
        summaries[-1]["macro_f1_mean"] = round(statistics.mean(seed_f1), 6)
        summaries[-1]["macro_f1_std"] = round(
            statistics.stdev(seed_f1) if len(seed_f1) > 1 else 0.0, 6
        )
        if folder == REFERENCE[1]:
            continue
        trajectories[label] = histories
        proposed = result

    reference = summaries.pop() if has_reference else None

    poisoned_f1 = next(
        row["test_macro_f1"]
        for row in summaries
        if row["experiment"] == "Poisoned FedAvg"
    )
    for row in summaries:
        row["macro_f1_recovery_vs_poisoned"] = round(
            row["test_macro_f1"] - poisoned_f1,
            6,
        )

    table_rows = ([reference] if reference else []) + summaries
    if reference:
        reference["macro_f1_recovery_vs_poisoned"] = round(
            reference["test_macro_f1"] - poisoned_f1, 6
        )
    write_csv(
        report_dir / "experiment_summary.csv",
        list(summaries[0]),
        table_rows,
    )

    trajectory_rows = []
    for label, history in trajectories.items():
        for item in history:
            trajectory_rows.append(
                {
                    "experiment": label,
                    "round": item["round"],
                    "validation_accuracy": item["validation"]["accuracy"],
                    "validation_macro_f1": item["validation"]["macro_f1"],
                }
            )

    write_csv(
        report_dir / "roundwise_validation_metrics.csv",
        list(trajectory_rows[0]),
        trajectory_rows,
    )

    write_csv(
        report_dir / "roundwise_client_trust.csv",
        ["round", "client_id", "malicious_simulation", "trust_score", "aggregation_weight"],
        [
            {
                "round": item["round"],
                "client_id": client["client_id"],
                "malicious_simulation": client["malicious_simulation"],
                "trust_score": client["trust_score"],
                "aggregation_weight": client["aggregation_weight"],
            }
            for item in proposed["history"]
            for client in item["client_evidence"]
        ],
    )

    final_evidence = proposed["history"][-1]["client_evidence"]
    trust_rows = []
    shap_rows = []

    for item in final_evidence:
        trust_rows.append(
            {
                "client_id": item["client_id"],
                "malicious_simulation": item["malicious_simulation"],
                "sample_count": item["sample_count"],
                "update_similarity": item["update_similarity"],
                "usefulness_score": item["usefulness_score"],
                "explanation_consistency": item["explanation_consistency"],
                "trust_score": item["trust_score"],
                "aggregation_weight": item["aggregation_weight"],
            }
        )

        for rank, feature in enumerate(item["top_shap_features"], start=1):
            shap_rows.append(
                {
                    "client_id": item["client_id"],
                    "malicious_simulation": item["malicious_simulation"],
                    "rank": rank,
                    "feature": feature["feature"],
                    "importance": feature["importance"],
                }
            )

    write_csv(
        report_dir / "final_round_client_trust.csv",
        list(trust_rows[0]),
        trust_rows,
    )
    write_csv(
        report_dir / "final_round_top_shap_features.csv",
        list(shap_rows[0]),
        shap_rows,
    )

    plt.style.use("seaborn-v0_8-whitegrid")

    labels = [row["experiment"] for row in table_rows]
    values = [row["test_macro_f1"] for row in table_rows]
    colors = (["#9d9d9d"] if reference else []) + [
        "#4c78a8", "#e45756", "#72b7b2", "#54a24b", "#f58518"
    ]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    bars = axis.bar(labels, values, color=colors)
    axis.set_title("Final Test Macro-F1 Comparison")
    axis.set_ylabel("Macro-F1")
    axis.set_ylim(0, 1.05)
    axis.tick_params(axis="x", rotation=18)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.4f}",
            ha="center",
            va="bottom",
        )
    figure.tight_layout()
    figure.savefig(report_dir / "performance_comparison.png", dpi=220)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5.5))
    for label, history in trajectories.items():
        rounds = [item["round"] for item in history]
        macro_f1 = [item["validation"]["macro_f1"] for item in history]
        axis.plot(rounds, macro_f1, marker="o", label=label)
    axis.set_title("Validation Macro-F1 Across Federated Rounds")
    axis.set_xlabel("Federated round")
    axis.set_ylabel("Macro-F1")
    axis.set_xticks(range(1, max(row["rounds"] for row in summaries) + 1))
    axis.legend()
    figure.tight_layout()
    figure.savefig(report_dir / "roundwise_validation_macro_f1.png", dpi=220)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(10, 5.5))
    client_labels = [f"Client {row['client_id']}" for row in trust_rows]
    trust_values = [row["trust_score"] for row in trust_rows]
    trust_colors = [
        "#e45756" if row["malicious_simulation"] else "#4c78a8"
        for row in trust_rows
    ]
    axis.bar(client_labels, trust_values, color=trust_colors)
    axis.set_title("Final-Round Client Trust Scores")
    axis.set_ylabel("Trust score")
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=20)
    figure.tight_layout()
    figure.savefig(report_dir / "final_round_trust_scores.png", dpi=220)
    plt.close(figure)

    clean_f1 = summaries[0]["test_macro_f1"]
    marginal_f1 = summaries[-2]["test_macro_f1"]
    proposed_f1 = summaries[-1]["test_macro_f1"]
    recovery = proposed_f1 - poisoned_f1
    final_malicious_weight = sum(
        row["aggregation_weight"] for row in trust_rows if row["malicious_simulation"]
    )
    malicious_sample_share = sum(
        row["sample_count"] for row in trust_rows if row["malicious_simulation"]
    ) / sum(row["sample_count"] for row in trust_rows)
    best_trust = max(summaries[2:], key=lambda row: row["macro_f1_mean"])
    proposed_row = summaries[-1]
    clean_row, poisoned_row = summaries[0], summaries[1]
    shap_attackers = max(
        row["explanation_consistency"] for row in trust_rows if row["malicious_simulation"]
    )
    shap_benign = min(
        row["explanation_consistency"] for row in trust_rows if not row["malicious_simulation"]
    )

    seed_table = "\n".join(
        f"| {row['experiment']} | {row['seeds']} | "
        f"{row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} |"
        for row in table_rows
    )
    reference_text = (
        f"Training the same model centrally on all client data (no privacy) reached "
        f"**{reference['test_macro_f1']:.4f}**; the proposed method is "
        f"{proposed_f1 - reference['test_macro_f1']:+.4f} relative to this upper bound.\n"
        if reference else ""
    )

    summary_text = f"""# Experimental Results Summary

## Dataset and setup

- Dataset: TON_IoT network traffic dataset.
- Clients: 10 simulated non-IID federated clients.
- Task: 10-class intrusion classification.
- Attack: multiclass label flipping by clients 1 and 6.
- Main metric: macro-F1, because attack classes are imbalanced.

## Main result

The clean FedAvg reference achieved a test macro-F1 of **{clean_f1:.4f}**.
Label-flipping poisoning reduced FedAvg to **{poisoned_f1:.4f}**.
Marginal-contribution trust achieved **{marginal_f1:.4f}**.
The proposed explanation-consistent trust method (update similarity, validation
usefulness and SHAP consistency) achieved **{proposed_f1:.4f}**,
recovering **{recovery:.4f}** macro-F1 over poisoned FedAvg
({proposed_f1 - clean_f1:+.4f} compared with clean FedAvg).
{reference_text}
## Honest interpretation

Averaged over {proposed_row["seeds"]} seed(s), the proposed method reaches
{proposed_row["macro_f1_mean"]:.4f} ± {proposed_row["macro_f1_std"]:.4f} macro-F1,
against {poisoned_row["macro_f1_mean"]:.4f} ± {poisoned_row["macro_f1_std"]:.4f}
for poisoned FedAvg and {clean_row["macro_f1_mean"]:.4f} ±
{clean_row["macro_f1_std"]:.4f} for clean FedAvg. Plain FedAvg varies strongly
between seeds on this non-IID split; the trust-aware methods are both higher on
average and far more stable.

The best trust-aware method by mean is **{best_trust["experiment"]}**
({best_trust["macro_f1_mean"]:.4f}); the proposed method is
{proposed_row["macro_f1_mean"] - best_trust["macro_f1_mean"]:+.4f} relative to it.
Differences between the trust-aware methods are within about one standard
deviation, so none is claimed to be better than the others.

In the final round, the proposed method gives the attackers a combined
aggregation weight of {final_malicious_weight:.3f}, against a raw sample share of
{malicious_sample_share:.3f}.

SHAP explanation consistency is high for every client, but the attackers score
lowest (at most {shap_attackers:.3f}, against at least {shap_benign:.3f} for
benign clients). The signal ranks the attackers correctly, but the gap is small, so
its main value is as an audit record of which features each local model relies on.

Test macro-F1 across seeds (mean ± standard deviation):

| Method | Seeds | Macro-F1 |
|---|---:|---:|
{seed_table}

All results use one label-flipping configuration.

## Generated artefacts

- `experiment_summary.csv`
- `roundwise_validation_metrics.csv`
- `final_round_client_trust.csv`
- `roundwise_client_trust.csv`
- `final_round_top_shap_features.csv`
- `performance_comparison.png`
- `roundwise_validation_macro_f1.png`
- `final_round_trust_scores.png`
"""
    (report_dir / "RESULTS_SUMMARY.md").write_text(summary_text, encoding="utf-8")

    print(f"Professional report artefacts written to: {report_dir}")


if __name__ == "__main__":
    main()
