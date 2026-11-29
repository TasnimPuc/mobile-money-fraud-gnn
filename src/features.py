"""Edge (transaction) and node (account) features.

Two feature sets:
- "all": everything PaySim provides, including the account balances before/after (the balance-error features are
  known to make PaySim almost trivially separable);
- "behavioural": type, amount and time only (what a payment network sees without balance snapshots).
Node features are aggregated only from the transactions visible at prediction time (no labels are used)."""
from __future__ import annotations

import numpy as np

from .data import TYPES


def _slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def edge_features(g, idx, fset: str):
    t = g["type"][idx]
    a = g["amount"][idx]
    hour = (g["step"][idx] % 24).astype(np.float32)
    cols = [np.eye(len(TYPES), dtype=np.float32)[t], np.log1p(a)[:, None],
            np.sin(2 * np.pi * hour / 24)[:, None], np.cos(2 * np.pi * hour / 24)[:, None]]
    names = [f"type_{x}" for x in TYPES] + ["log_amount", "hour_sin", "hour_cos"]
    if fset == "all":
        oo, no, od, nd = (g[k][idx] for k in ("old_org", "new_org", "old_dst", "new_dst"))
        cols += [np.log1p(oo)[:, None], np.log1p(no)[:, None], np.log1p(od)[:, None], np.log1p(nd)[:, None],
                 _slog(no + a - oo)[:, None], _slog(od + a - nd)[:, None], (oo == 0)[:, None], (od == 0)[:, None],
                 (nd == 0)[:, None], (a > oo)[:, None]]
        names += ["log_old_org", "log_new_org", "log_old_dst", "log_new_dst", "err_org", "err_dst", "org_zero",
                  "dst_zero_before", "dst_zero_after", "amount_gt_balance"]
    return np.concatenate([c.astype(np.float32) for c in cols], 1), names


def node_features(g, edge_mask, n_nodes, fset: str):
    """Per account, from the visible transactions: degrees, amounts and type mix, separately as sender/receiver."""
    s, d = g["src"][edge_mask], g["dst"][edge_mask]
    t, la = g["type"][edge_mask], np.log1p(g["amount"][edge_mask])
    feats, names = [], []
    for side, ix in (("out", s), ("in", d)):
        cnt = np.bincount(ix, minlength=n_nodes).astype(np.float32)
        feats += [np.log1p(cnt), np.bincount(ix, la, minlength=n_nodes) / np.maximum(cnt, 1)]
        names += [f"{side}_log_count", f"{side}_mean_log_amount"]
        for k, ty in enumerate(TYPES):
            feats.append(np.bincount(ix, (t == k).astype(np.float32), minlength=n_nodes) / np.maximum(cnt, 1))
            names.append(f"{side}_frac_{ty}")
        st = g["step"][edge_mask].astype(np.float32)
        first = np.full(n_nodes, np.inf, np.float32); last = np.full(n_nodes, -np.inf, np.float32)
        np.minimum.at(first, ix, st); np.maximum.at(last, ix, st)
        feats.append(np.where(cnt > 0, np.log1p(np.maximum(last - first, 0)), 0))
        names.append(f"{side}_log_active_hours")
    if fset == "all":
        a = g["amount"][edge_mask]
        eo = _slog(g["new_org"][edge_mask] + a - g["old_org"][edge_mask])
        ed = _slog(g["old_dst"][edge_mask] + a - g["new_dst"][edge_mask])
        co = np.bincount(s, minlength=n_nodes); ci = np.bincount(d, minlength=n_nodes)
        feats += [np.bincount(s, eo, minlength=n_nodes) / np.maximum(co, 1), np.bincount(d, ed, minlength=n_nodes) / np.maximum(ci, 1)]
        names += ["mean_err_org", "mean_err_dst"]
    feats.append(g["merchant"].astype(np.float32))
    names.append("is_merchant")
    return np.stack([np.asarray(f, np.float32) for f in feats], 1), names


class Scaler:
    def fit(self, x):
        self.mean = x.mean(0).astype(np.float32)
        self.std = (x.std(0) + 1e-6).astype(np.float32)
        return self

    def __call__(self, x):
        return ((x - self.mean) / self.std).astype(np.float32)

    def state(self):
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, s):
        o = cls()
        o.mean, o.std = np.asarray(s["mean"]), np.asarray(s["std"])
        return o
