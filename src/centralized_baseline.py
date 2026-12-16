"""Centralized upper bound: the FedAvg model trained on all client data pooled in one place."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from federated_baseline import IDSModel, evaluate, load_dataset, set_seed, train_client


def main() -> None:
    parser = argparse.ArgumentParser(description="Centralized reference model for TON_IoT IDS.")
    parser.add_argument("--encoded-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    # 100 epochs = the same passes over each record as 20 FL rounds x 5 local epochs.
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.output_dir}")

    set_seed(args.seed)
    device = torch.device("cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    client_files = sorted((args.encoded_dir / "clients").glob("client_*.npz"))
    if not client_files:
        raise SystemExit("No encoded client files found.")

    clients = [load_dataset(path) for path in client_files]
    train_x = np.concatenate([x for x, _ in clients])
    train_y = np.concatenate([y for _, y in clients])
    validation_x, validation_y = load_dataset(args.encoded_dir / "server_validation.npz")
    test_x, test_y = load_dataset(args.encoded_dir / "test.npz")

    model = IDSModel(train_x.shape[1], int(np.max(train_y)) + 1)
    history = []

    for epoch in range(1, args.epochs + 1):
        model = train_client(
            model, train_x, train_y, device, args.batch_size, 1, args.learning_rate
        )
        validation_metrics = evaluate(model, validation_x, validation_y, device, args.batch_size)
        history.append({"epoch": epoch, "validation": validation_metrics})
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"validation macro-F1: {validation_metrics['macro_f1']:.4f}"
        )

    test_metrics = evaluate(model, test_x, test_y, device, args.batch_size)

    results = {
        "method": "Centralized reference (all client data pooled)",
        "dataset": "TON_IoT network dataset",
        "encoded_dir": str(args.encoded_dir.resolve()),
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
        },
        "training_samples": int(len(train_y)),
        "history": history,
        "final_test_metrics": test_metrics,
    }

    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    torch.save(model.state_dict(), args.output_dir / "model.pt")

    print(
        f"Final test accuracy: {test_metrics['accuracy']:.4f} | "
        f"Final test macro-F1: {test_metrics['macro_f1']:.4f}"
    )
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
