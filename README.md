# Trust-Aware Explainable Federated IDS

This project implements a privacy-preserving intrusion-detection prototype for
the TON_IoT network dataset. Ten simulated, non-IID clients collaboratively train
a multiclass IDS without sharing raw client data.

## Research contribution

The proposed method uses three client-trust signals during federated aggregation:

1. **Update similarity**: whether a client update aligns with peer updates.
2. **Validation usefulness**: whether the local model improves a clean server-side validation set.
   A compared variant (`federated_marginal_trust.py`) measures this as leave-one-out
   marginal contribution: how much the aggregate's validation macro-F1 drops when
   the client is removed.
3. **SHAP explanation consistency**: whether the local model relies on comparable original feature groups when evaluated on shared reference samples.

The aggregation weight is proportional to:

`client sample count × historical trust score`

## Setup

1. Install Python, then create the virtual environment and the dependencies:

```powershell
python -m venv env
.\env\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Download the TON_IoT network dataset from
   [Kaggle](https://www.kaggle.com/datasets/arnobbhowmik/ton-iot-network-dataset),
   extract it, and place `train_test_network.csv` in `data\raw\`.

Expected layout:

```text
majorproject/
├── data/
├── env/
├── outputs/
├── src/
├── .gitignore
├── app.py
├── README.md
└── requirements.txt
```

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
python src\federated_baseline.py --encoded-dir data\encoded_final --output-dir outputs\controlled_clean_fedavg --rounds 20 --local-epochs 5
python src\federated_poisoned.py --encoded-dir data\encoded_final --output-dir outputs\controlled_poisoned_fedavg --rounds 20 --local-epochs 5 --malicious-client-ids 1,6
python src\federated_trust_weighted.py --encoded-dir data\encoded_final --output-dir outputs\controlled_trust_weighted --rounds 20 --local-epochs 5 --malicious-client-ids 1,6
python src\federated_explainable_trust.py --encoded-dir data\encoded_final --output-dir outputs\explainable_trust_sharedref_final --rounds 20 --local-epochs 5 --malicious-client-ids 1,6
python src\federated_marginal_trust.py --encoded-dir data\encoded_final --output-dir outputs\controlled_marginal_trust --rounds 20 --local-epochs 5 --malicious-client-ids 1,6
```

Centralized upper bound (the same model trained on all client data pooled, no
privacy; 100 epochs = the same passes over each record as 20 rounds × 5 local epochs):

```powershell
python src\centralized_baseline.py --encoded-dir data\encoded_final --output-dir outputs\centralized_reference
```

Extra seeds go in sibling folders named `<folder>_seed1`, `<folder>_seed2`, ... with
`--seed 1`, `--seed 2`; the report averages them automatically.

`generate_report.py` reads results from exactly these output directories.

The remaining scripts in `src/` (`update_similarity_analysis.py`,
`update_usefulness_analysis.py`, `shap_*.py`, `combine_trust_signals.py`,
`historical_trust_analysis.py`) are offline analysis steps used to design the
trust signals before they were built into the training scripts. For example:

```powershell
python src\shap_roundwise_trajectory.py --model-dir outputs\benign_fedavg_roundwise --encoded-dir data\encoded_final --output-dir outputs\benign_fedavg_roundwise
```

## Professional report and dashboard

Install the presentation dependencies once:

```powershell
pip install -r requirements.txt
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

All methods: 20 rounds, 5 local epochs, attackers = clients 1 and 6,
seeds 42, 1 and 2. Test macro-F1 is the mean ± standard deviation over the
three seeds; accuracy is the mean.

| Method | Test accuracy | Test macro-F1 |
|---|---:|---:|
| Centralized (upper bound, no privacy) | 0.9822 | 0.9542 ± 0.0015 |
| Clean FedAvg (no attack) | 0.9515 | 0.9163 ± 0.0296 |
| Poisoned FedAvg | 0.9175 | 0.8800 ± 0.0292 |
| Trust-weighted FL | 0.9587 | 0.9233 ± 0.0024 |
| Marginal-contribution trust FL | 0.9547 | 0.9183 ± 0.0040 |
| **Explanation-consistent trust FL (proposed)** | **0.9567** | **0.9210 ± 0.0028** |

- Under attack, the proposed method beats poisoned FedAvg by 0.041 macro-F1 on
  average and is about ten times more stable across seeds.
- Plain FedAvg varies strongly between seeds on this non-IID split (±0.03); all
  trust-aware methods stay within ±0.004 and average slightly above clean FedAvg.
- The three trust-aware methods are within about one standard deviation of each
  other, so none is claimed to be better.
- SHAP explanation consistency is high for every client but lowest for the two
  attackers (about 0.96 to 0.97, against 0.99 or more for benign clients). Its
  main value is auditability: it shows which features each client's model uses.
- Federated training stays within about 0.03 macro-F1 of centralized training
  without sharing any raw data.

An earlier budget of 10 rounds × 1 local epoch reached only 0.61 clean macro-F1.
A centrally trained copy of the same model reaches 0.95, so the federated
training budget, not the model or the data, was the limit. Those 10-round
results are kept under `outputs/*_r10`.

## Limitations

- Clients are simulated from a public dataset rather than independent real organizations.
- The evaluation presently uses one controlled label-flipping configuration and three seeds.
- The shared validation set is an experimental trust anchor; a production system
  would require a carefully governed reference dataset.
