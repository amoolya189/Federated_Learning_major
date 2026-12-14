# Trust-Aware Explainable Federated IDS

This project implements a privacy-preserving intrusion-detection prototype for
the TON_IoT network dataset. Ten simulated, non-IID clients collaboratively train
a multiclass IDS without sharing raw client data.

## Research contribution

The proposed method uses three client-trust signals during federated aggregation:

1. **Update similarity**: whether a client update aligns with peer updates.
2. **Validation usefulness**: whether the local model improves a clean server-side validation set.
   The latest variant (`federated_marginal_trust.py`) measures this as leave-one-out
   marginal contribution: how much the aggregate's validation macro-F1 drops when
   the client is removed.
3. **SHAP explanation consistency**: whether the local model relies on comparable original feature groups when evaluated on shared reference samples.

The aggregation weight is proportional to:

`client sample count × historical trust score`

## Reproducible workflow

Activate the virtual environment first:

```powershell
.\env\Scripts\Activate.ps1
```

Run the full workflow in this order:

```powershell
python src\data_audit.py --input data\raw\train_test_network.csv --output-dir outputs\data_audit
python src\prepare_data.py --input data\raw\train_test_network.csv --output-dir data\processed
python src\create_clients.py --input data\processed\federated_pool.csv --output-dir data\clients --clients 10 --alpha 0.3
python src\encode_data.py --pool data\processed\federated_pool.csv --validation data\processed\server_validation.csv --test data\processed\test.csv --clients-dir data\clients --output-dir data\encoded_final
```

Existing experiment scripts:

```powershell
python src\federated_baseline.py --encoded-dir data\encoded_final --output-dir outputs\fedavg_10rounds --rounds 10
python src\federated_poisoned.py --encoded-dir data\encoded_final --output-dir outputs\poisoned_fedavg --rounds 10 --malicious-client-ids 1,6
python src\federated_trust_weighted.py --encoded-dir data\encoded_final --output-dir outputs\trust_weighted_v1 --rounds 10 --malicious-client-ids 1,6
python src\federated_explainable_trust.py --encoded-dir data\encoded_final --output-dir outputs\explainable_trust_sharedref_final --rounds 10 --malicious-client-ids 1,6
python src\federated_marginal_trust.py --encoded-dir data\encoded_final --output-dir outputs\controlled_marginal_trust --rounds 10 --malicious-client-ids 1,6
```

`generate_report.py` reads `controlled_clean_fedavg`, `controlled_poisoned_fedavg`,
`controlled_trust_weighted`, `explainable_trust_sharedref_final` and
`controlled_marginal_trust`; use those output directory names for the baseline runs.

## Professional report and dashboard

Install the presentation dependencies once:

```powershell
pip install matplotlib streamlit
```

Generate tables and figures:

```powershell
python src\generate_report.py
```

Launch the dashboard:

```powershell
streamlit run app.py
```

## Results obtained in the current controlled experiment

| Method | Test macro-F1 |
|---|---:|
| Clean FedAvg | 0.6128 |
| Poisoned FedAvg | 0.5380 |
| Trust-weighted FL | 0.5758 |
| Explanation-consistent trust FL | 0.5761 |
| Marginal-contribution trust FL | 0.6445 |

Marginal-contribution trust recovers 0.1065 macro-F1 compared with poisoned FedAvg
and scores 0.0317 above clean FedAvg. It does **not** isolate the attackers,
though: clients 1 and 6 keep about 11% of the aggregation weight, close to their
sample share. The gain most likely comes from re-weighting benign non-IID clients,
which must be checked with a run without attackers and with several seeds.
SHAP explanation consistency was about 0.99 for every client, so it did not
separate attackers in this configuration; it is reported as an audit record.

## Limitations

- Clients are simulated from a public dataset rather than independent real organizations.
- The evaluation presently uses one controlled label-flipping configuration and one seed (42).
- The shared validation set is an experimental trust anchor; a production system
  would require a carefully governed reference dataset.
