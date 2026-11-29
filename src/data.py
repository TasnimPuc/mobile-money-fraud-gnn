"""PaySim -> compact transaction graph (accounts = nodes, transactions = directed edges), cached as .npz.

PaySim columns: step (hour 1..743), type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest,
oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud. Account IDs starting with "M" are merchants."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
        "newbalanceDest", "isFraud", "isFlaggedFraud"]


def find_csv(cfg) -> Path:
    for d in cfg.local_dirs:
        d = Path(d)
        if d.exists():
            for p in d.rglob("*.csv"):
                try:
                    head = pd.read_csv(p, nrows=2)
                except Exception:
                    continue
                if set(COLS) <= set(head.columns):
                    return p
    import kagglehub
    root = Path(kagglehub.dataset_download(cfg.kaggle_dataset))
    return next(p for p in root.rglob("*.csv"))


def load(cfg, work: Path, store=None) -> dict:
    """-> dict of numpy arrays (one entry per transaction) + node info. Cached locally and in the bucket."""
    cache = work / "data" / f"paysim_graph_{cfg.max_rows or 'all'}.npz"
    key = f"data/{cache.name}"
    if not cache.exists() and store is not None and store.get(key, cache):
        log.info("graph cache restored from bucket")
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return {k: z[k] for k in z.files}
    f = find_csv(cfg)
    log.info("reading %s", f)
    df = pd.read_csv(f, nrows=cfg.max_rows or None, usecols=COLS,
                     dtype={"step": np.int16, "type": "category", "amount": np.float64, "isFraud": np.int8,
                            "isFlaggedFraud": np.int8})
    g = from_frame(df)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **g)
    if store is not None:
        store.put(cache, key)
    log.info("graph: %d transactions, %d accounts, %d fraud (%.3f %%)", len(df), len(g["names"]), g["y"].sum(),
             100 * g["y"].mean())
    return g


def from_frame(df: pd.DataFrame) -> dict:
    """PaySim-format DataFrame -> graph dict (chronological). isFraud / isFlaggedFraud may be missing (-> 0)."""
    codes, names = pd.factorize(pd.concat([df.nameOrig.astype(str), df.nameDest.astype(str)], ignore_index=True),
                                sort=False)
    n = len(df)
    col = lambda c: df[c].values if c in df else np.zeros(n)
    g = dict(
        src=codes[:n].astype(np.int64), dst=codes[n:].astype(np.int64), step=df.step.values.astype(np.int16),
        type=pd.Categorical(df.type, categories=TYPES).codes.astype(np.int8), amount=df.amount.values.astype(np.float64),
        old_org=df.oldbalanceOrg.values.astype(np.float64), new_org=df.newbalanceOrig.values.astype(np.float64),
        old_dst=df.oldbalanceDest.values.astype(np.float64), new_dst=df.newbalanceDest.values.astype(np.float64),
        y=col("isFraud").astype(np.int8), flagged=col("isFlaggedFraud").astype(np.int8),
        merchant=np.asarray(pd.Index(names).str.startswith("M"), dtype=np.int8),
        names=np.asarray(names, dtype="S12"))
    order = np.argsort(g["step"], kind="stable")
    for k in list(g):
        if k not in ("merchant", "names"):
            g[k] = g[k][order]
    return g


def split(g, cfg):
    """Time-based split on whole steps: train / val / test masks over transactions."""
    q = np.cumsum(np.bincount(g["step"])) / len(g["step"])
    s_tr = int(np.searchsorted(q, cfg.train_frac))
    s_va = int(np.searchsorted(q, cfg.train_frac + cfg.val_frac))
    st = g["step"]
    return dict(train=st <= s_tr, val=(st > s_tr) & (st <= s_va), test=st > s_va, steps=(s_tr, s_va))


def summary(g, sp) -> pd.DataFrame:
    rows = []
    for k in ("train", "val", "test"):
        m = sp[k]
        rows.append(dict(split=k, steps=f"{int(g['step'][m].min())}-{int(g['step'][m].max())}", transactions=int(m.sum()),
                         fraud=int(g["y"][m].sum()), fraud_pct=100 * float(g["y"][m].mean()),
                         fraud_amount_m=float(g["amount"][m][g["y"][m] == 1].sum() / 1e6),
                         flagged=int(g["flagged"][m].sum())))
    return pd.DataFrame(rows)


def by_type(g) -> pd.DataFrame:
    t = pd.DataFrame({"type": np.array(TYPES)[g["type"]], "y": g["y"]})
    return t.groupby("type").agg(transactions=("y", "size"), fraud=("y", "sum")).reset_index()
