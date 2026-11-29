# Mobile-Money Fraud Ring Detector — GraphSAGE on PaySim 🕸️💸

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/mobile-money-fraud-gnn/main/.github/health/badge.json)

Finds fraudulent transfers and groups of linked suspicious accounts in a mobile-money network (the kind of data
bKash / Nagad / M-Pesa operators see), using **all 6.36 M PaySim transactions**. The project reports more than one
score:

- **Graph, not rows.** Accounts are nodes and transactions directed edges; a directed GraphSAGE aggregates senders
  and receivers separately, with GraphSAGE-style neighbour sampling so the full 9 M-account graph trains on one T4.
- **No time leakage.** Train / validation / test split on hourly steps; account statistics use only transactions
  visible at prediction time; thresholds are chosen on the validation window and applied unchanged to the test window.
- **Honest baselines.** PaySim's own `isFlaggedFraud` rule, LightGBM on transaction features, and LightGBM +
  account statistics (graph features *without* message passing) — the fair test of whether the GNN adds anything.
- **Two difficulty levels.** `behavioural` (type, amount, time and graph only — the realistic setting) and `all`
  (adds PaySim's balance columns, which leak the label and make fraud almost separable).
- **Rings.** Flagged transactions → connected groups of ≥ 3 accounts → size, purity and fraud money covered,
  compared with the groups formed by the true fraud.

## Run on Kaggle (~40–60 min on one T4)
1. Import `notebooks/kaggle_run.ipynb`. Set GPU T4 and Internet On. PaySim (`ealaxi/paysim1`) downloads via
   `kagglehub`; you can also attach it as an input.
2. Optional:
   - **Cache + checkpoints:** add the GCS add-on (Cloud Storage) and keep `project_id`. The graph cache and every
     GNN epoch go to the bucket (created on first use), so a dead session resumes.
   - **Publishing:** add the `HF_TOKEN` secret and set `HF_USER`.
3. Run All. Then download `results_for_github.zip` and unzip it here as `results/`.

## Streamlit demo
```bash
pip install -r requirements.txt
MODEL_ID=HF_USER/paysim-fraud-graphsage streamlit run app/streamlit_app.py     # or MODEL_ID=model
```
Upload transactions in PaySim columns: risk score per transaction, top alerts, candidate rings as a network plot.

## Model files
- `fraud_graphsage_all.pth`, `fraud_graphsage_behavioural.pth`: weights, node / edge feature scalers, feature
  names, validation threshold, fan-outs.

## Results
See **[results/REPORT.md](results/REPORT.md)** (split table, test metrics for all models, PR curves, rings).

## Local / CI
```bash
python -m pytest -q             # synthetic PaySim: graph, time split, features, GraphSAGE train + resume, baselines, rings, notebook steps
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI: `move_to_.github/workflows/` → move to `.github/workflows/`.

## Data & licences
- PaySim: E. A. Lopez-Rojas, A. Elmir, S. Axelsson, *PaySim: A financial mobile money simulator for fraud
  detection*, EMSS 2016 (Kaggle `ealaxi/paysim1`; licence as stated on the Kaggle page). Synthetic: no real customers.
- The dataset notes that fraudulent transactions are cancelled, so the balance columns should not be used for fraud
  detection — that is why the `behavioural` feature set is the main, realistic result.

**Limitation:** PaySim is a simulator. Its fraud pattern is simple (TRANSFER then CASH_OUT, balances emptied) and it
does not reuse mule accounts across victims the way real fraud networks do, so rings are small. Retrain on real,
labelled transactions before any production use.
