# Results — Mobile-money fraud & ring detection (PaySim, GraphSAGE)

Data: PaySim, 6,362,620 synthetic mobile-money transactions between 9,073,900 accounts
(fraud 0.129 %). **Time-based split** on hourly steps (no shuffling): train → validation → test.

| split | steps | transactions | fraud | fraud_pct | fraud_amount_m | flagged |
|---|---|---|---|---|---|---|
| train | 1-323 | 4463587 | 3643 | 0.0816 | 4980.7503 | 3 |
| val | 324-378 | 980416 | 564 | 0.0575 | 752.6185 | 0 |
| test | 379-743 | 918617 | 4006 | 0.4361 | 6323.0466 | 13 |

Fraud by transaction type:

| type | transactions | fraud |
|---|---|---|
| CASH_IN | 1399284 | 0 |
| CASH_OUT | 2237500 | 4116 |
| DEBIT | 41432 | 0 |
| PAYMENT | 2151495 | 0 |
| TRANSFER | 532909 | 4097 |

## Transaction-level detection (test window)
Thresholds are chosen on the validation window (max F1) and then applied unchanged to the test window.
`all` = every PaySim column; `behavioural` = type, amount, time and graph only (no balance snapshots — in
PaySim the balance-error columns alone almost separate fraud).

| feature_set | model | auprc | roc_auc | threshold | precision | recall | f1 | alerts_per_10k | fraud_amount_recall |
|---|---|---|---|---|---|---|---|---|---|
| - | PaySim rule (isFlaggedFraud) | 0.0076 | 0.5016 | 0.5000 | 1.0000 | 0.0032 | 0.0065 | 0.1415 | 0.0112 |
| behavioural | LightGBM (transaction features) | 0.4020 | 0.9524 | 0.0991 | 0.5897 | 0.3717 | 0.4560 | 27.4870 | 0.6074 |
| behavioural | LightGBM (+ account statistics) | 0.3336 | 0.9619 | 0.3500 | 0.5578 | 0.4134 | 0.4748 | 32.3203 | 0.6696 |
| behavioural | GraphSAGE, directed (ours) | 0.4801 | 0.9627 | 0.9991 | 0.7256 | 0.3440 | 0.4667 | 20.6724 | 0.6436 |
| all | LightGBM (transaction features) | 0.9995 | 0.9998 | 0.9999 | 1.0000 | 0.9968 | 0.9984 | 43.4675 | 0.9888 |
| all | LightGBM (+ account statistics) | 1.0000 | 1.0000 | 0.8433 | 1.0000 | 0.9948 | 0.9974 | 43.3804 | 0.9865 |
| all | GraphSAGE, directed (ours) | 1.0000 | 1.0000 | 0.9978 | 0.9998 | 0.9988 | 0.9993 | 43.5655 | 0.9989 |

![pr](figures/pr_curves.png)
![history](figures/gnn_history.png)

## Fraud rings (test window)
Rings = connected groups of ≥ 3 accounts linked by flagged transactions; compared with the
groups formed by the true fraud transactions.

| feature_set | predicted_rings | mean_ring_accounts | max_ring_accounts | mean_ring_purity | fraud_amount_in_rings | true_fraud_components | true_components_ge3 | flagged_tx |
|---|---|---|---|---|---|---|---|---|
| behavioural | 1 | 3.0000 | 3 | 0.5000 | 0.0004 | 4000 | 6 | 1899 |
| all | 6 | 3.0000 | 3 | 1.0000 | 0.0023 | 4000 | 6 | 4002 |

Top predicted rings:

| ring | accounts | transactions | fraud_tx | purity | amount | fraud_amount | merchants |
|---|---|---|---|---|---|---|---|
| 415 | 3 | 2 | 1 | 0.5000 | 2630414.1700 | 2558618.2700 | 0 |

![rings](figures/rings.png)

---
Runtime 2.2 min on cuda. PaySim is a simulator: fraudsters empty an account with a
TRANSFER and a CASH_OUT; the simulator does not link mule accounts across victims, so large rings are rare.
