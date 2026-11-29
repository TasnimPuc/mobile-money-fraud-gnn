from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def _t(df):
    f = lambda v: "–" if isinstance(v, float) and np.isnan(v) else (f"{v:.4f}" if isinstance(v, float) else str(v))
    return "\n".join(["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def pr_curves(curves: dict, y, path):
    """curves: {(feature_set, model): scores on the test edges}."""
    from sklearn.metrics import precision_recall_curve
    plt = _plt()
    fsets = sorted({k[0] for k in curves})
    fig, axs = plt.subplots(1, len(fsets), figsize=(5.5 * len(fsets), 4), squeeze=False)
    for ax, fs in zip(axs[0], fsets):
        for (f, m), p in curves.items():
            if f == fs:
                pr, rc, _ = precision_recall_curve(y, p)
                ax.plot(rc, pr, label=m, lw=1.3)
        ax.set_title(f"test, feature set: {fs}"); ax.set_xlabel("recall"); ax.set_ylabel("precision")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def draw_rings(g, sel, comp_e, rings_df, path, k=3):
    import networkx as nx
    plt = _plt()
    k = min(k, len(rings_df))
    if not k:
        return
    fig, axs = plt.subplots(1, k, figsize=(5 * k, 4.6), squeeze=False)
    for ax, r in zip(axs[0], rings_df.head(k).itertuples()):
        m = comp_e == r.ring
        G = nx.DiGraph()
        for s, d, y, a in zip(g["src"][sel][m], g["dst"][sel][m], g["y"][sel][m], g["amount"][sel][m]):
            G.add_edge(int(s), int(d), fraud=bool(y), amount=a)
        pos = nx.spring_layout(G, seed=0, k=1.2 / max(len(G) ** 0.5, 1))
        col = ["#c0392b" if G.edges[e]["fraud"] else "#95a5a6" for e in G.edges]
        ncol = ["#f39c12" if g["merchant"][n] else "#2c3e50" for n in G.nodes]
        nx.draw_networkx(G, pos, ax=ax, with_labels=False, node_size=60, node_color=ncol, edge_color=col,
                         arrowsize=8, width=1.2)
        ax.set_title(f"ring {r.ring}: {r.accounts} accounts, purity {r.purity:.0%}\n"
                     f"fraud amount {r.fraud_amount / 1e6:.2f} M", fontsize=8)
        ax.axis("off")
    fig.suptitle("Top predicted rings (red edge = true fraud, orange node = merchant)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def history_plot(hists: dict, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for fs, h in hists.items():
        if "epoch" in h:
            ax.plot(h.epoch, h.val_auprc, "o-", ms=3, label=f"GraphSAGE ({fs})")
    ax.set_xlabel("epoch"); ax.set_ylabel("validation AUPRC"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def build(out: Path, s, summ, types, res, ring_tab, top_rings) -> str:
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    cfg = s["config"]
    t = res[res.split == "test"].drop(columns=["split"])
    md = f"""# Results — Mobile-money fraud & ring detection (PaySim, GraphSAGE)

Data: PaySim, {s['transactions']:,} synthetic mobile-money transactions between {s['accounts']:,} accounts
(fraud {s['fraud_pct']:.3f} %). **Time-based split** on hourly steps (no shuffling): train → validation → test.

{_t(summ)}

Fraud by transaction type:

{_t(types)}

## Transaction-level detection (test window)
Thresholds are chosen on the validation window (max F1) and then applied unchanged to the test window.
`all` = every PaySim column; `behavioural` = type, amount, time and graph only (no balance snapshots — in
PaySim the balance-error columns alone almost separate fraud).

{_t(t)}

![pr](figures/pr_curves.png)
![history](figures/gnn_history.png)

## Fraud rings (test window)
Rings = connected groups of ≥ {cfg['ring_min_accounts']} accounts linked by flagged transactions; compared with the
groups formed by the true fraud transactions.

{_t(ring_tab)}

Top predicted rings:

{_t(top_rings) if len(top_rings) else '–'}

![rings](figures/rings.png)

---
Runtime {s['runtime_min']} min on {s['device']}. PaySim is a simulator: fraudsters empty an account with a
TRANSFER and a CASH_OUT; the simulator does not link mule accounts across victims, so large rings are rare.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
    return md
