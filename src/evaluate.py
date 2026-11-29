"""Metrics, LightGBM baselines and fraud-ring extraction."""
from __future__ import annotations

import numpy as np
import pandas as pd


def best_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    i = int(np.nanargmax(f1[:-1])) if len(th) else 0
    return float(th[i]) if len(th) else 0.5


def metrics(y, p, thr, amount=None) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y).astype(bool)
    hit = p >= thr
    tp, fp, fn = int((hit & y).sum()), int((hit & ~y).sum()), int((~hit & y).sum())
    r = dict(auprc=float(average_precision_score(y, p)) if y.any() else np.nan,
             roc_auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan,
             threshold=thr, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
             f1=2 * tp / max(2 * tp + fp + fn, 1), alerts_per_10k=1e4 * hit.mean())
    if amount is not None:
        r["fraud_amount_recall"] = float(amount[hit & y].sum() / max(amount[y].sum(), 1e-9))
    return r


def lgbm(X, y, Xv, yv, cfg, seed):
    import lightgbm as lgb
    rng = np.random.default_rng(seed)
    keep = (y == 1) | (rng.random(len(y)) < cfg.lgbm_neg_frac)
    w = np.where(y[keep] == 1, 1.0, 1.0 / cfg.lgbm_neg_frac)
    m = lgb.LGBMClassifier(n_estimators=cfg.lgbm_rounds, learning_rate=0.05, num_leaves=63, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=seed,
                           verbose=-1)
    m.fit(X[keep], y[keep], sample_weight=w, eval_set=[(Xv, yv)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def rings(g, idx, score, thr, min_accounts=3, top=None):
    """Connected components of the high-score transaction subgraph -> candidate fraud rings."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    sel = idx[score >= thr]
    if not len(sel):
        return pd.DataFrame(), sel, np.zeros(0, np.int64)
    s, d = g["src"][sel], g["dst"][sel]
    nodes, inv = np.unique(np.concatenate([s, d]), return_inverse=True)
    k = len(sel)
    A = coo_matrix((np.ones(k), (inv[:k], inv[k:])), shape=(len(nodes), len(nodes)))
    nc, lab = connected_components(A, directed=False)
    comp_e = lab[inv[:k]]
    size = np.bincount(lab, minlength=nc)
    rows = []
    y, a = g["y"][sel].astype(bool), g["amount"][sel]
    for c in np.flatnonzero(size >= min_accounts):
        m = comp_e == c
        rows.append(dict(ring=int(c), accounts=int(size[c]), transactions=int(m.sum()), fraud_tx=int(y[m].sum()),
                         purity=float(y[m].mean()), amount=float(a[m].sum()), fraud_amount=float(a[m & y].sum()),
                         merchants=int(g["merchant"][nodes[lab == c]].sum())))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["fraud_amount", "accounts"], ascending=False).reset_index(drop=True)
        if top:
            df = df.head(top)
    return df, sel, comp_e


def ring_summary(g, idx, score, thr, min_accounts):
    """Predicted rings vs the components formed by the true fraud transactions in the same window."""
    pred, _, _ = rings(g, idx, score, thr, min_accounts)
    true, _, _ = rings(g, idx, g["y"][idx].astype(float), 0.5, 2)
    y = g["y"][idx].astype(bool)
    hit = score >= thr
    return dict(predicted_rings=len(pred), mean_ring_accounts=float(pred.accounts.mean()) if len(pred) else 0.0,
                max_ring_accounts=int(pred.accounts.max()) if len(pred) else 0,
                mean_ring_purity=float(pred.purity.mean()) if len(pred) else np.nan,
                fraud_amount_in_rings=float(pred.fraud_amount.sum() / max(g["amount"][idx][y].sum(), 1e-9)) if len(pred) else 0.0,
                true_fraud_components=len(true),
                true_components_ge3=int((true.accounts >= 3).sum()) if len(true) else 0,
                flagged_tx=int(hit.sum())), pred
