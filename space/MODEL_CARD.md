---
library_name: pytorch
tags: [graph-neural-network, graphsage, fraud-detection, mobile-money, paysim, anti-money-laundering]
datasets: [paysim]
license: mit
---
# Directed GraphSAGE for mobile-money fraud (PaySim)

Edge classifier on the account graph: two directed GraphSAGE layers (separate sender / receiver aggregation) +
an MLP on `[h_sender, h_receiver, transaction features]`. Trained on PaySim with a **time-based split**.

- `fraud_graphsage_all.pth`: all PaySim columns (incl. balances). `fraud_graphsage_behavioural.pth`: type, amount,
  time and graph only.
- Each file: `state_dict`, node/edge feature scalers, feature names, validation-tuned threshold.
- Synthetic training data: results do not transfer to a real network without retraining. See `results/REPORT.md`.
