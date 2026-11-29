"""PaySim -> account graph -> time split -> LightGBM baselines + directed GraphSAGE (resumable) per feature set
-> test metrics with validation thresholds -> fraud rings -> .pth + report."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import data, evaluate, report
from .config import Config
from .features import Scaler, edge_features, node_features
from .gnn import Graph, history, predict, train

log = logging.getLogger("fraud")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def _phase(g, mask_graph, idx, fset, n, sx, se, device):
    x, _ = node_features(g, mask_graph, n, fset)
    e, _ = edge_features(g, idx, fset)
    T = lambda a, dt=None: torch.as_tensor(a, device=device, dtype=dt)
    return dict(x=T(sx(x)), G=Graph(g["src"][mask_graph], g["dst"][mask_graph], n, device),
                s=T(g["src"][idx]), d=T(g["dst"][idx]), e=T(se(e)), y=T(g["y"][idx].astype(np.int64)))


def run(cfg: Config) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d in ("figures", "model", "report", "tables"):
        (out / d).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # %% PaySim graph | Accounts become nodes and transactions directed edges (full 6.36 M rows), cached in the bucket. Time-based split by hourly step.
    # show: summ
    # show: types
    g = data.load(cfg, out, store)
    n = len(g["merchant"])
    sp = data.split(g, cfg)
    summ, types = data.summary(g, sp), data.by_type(g)
    idx = {k: np.flatnonzero(sp[k]) for k in ("train", "val", "test")}
    m_tr, m_va = sp["train"], sp["train"] | sp["val"]
    m_te = np.ones(len(g["y"]), bool)

    # %% Baselines + directed GraphSAGE per feature set (resumable) | LightGBM on transaction features, LightGBM + account statistics (graph features without message passing), and GraphSAGE with neighbour sampling; every GNN epoch is checkpointed to the bucket (★ = best validation AUPRC).
    # show: res[res.split == "val"][["feature_set", "model", "auprc", "roc_auc", "precision", "recall", "f1"]]
    rows, curves, gnns, hists, scores_te = [], {}, {}, {}, {}
    y_va, y_te = g["y"][idx["val"]], g["y"][idx["test"]]
    a_va, a_te = g["amount"][idx["val"]], g["amount"][idx["test"]]
    rows.append(dict(feature_set="-", model="PaySim rule (isFlaggedFraud)", split="test",
                     **evaluate.metrics(y_te, g["flagged"][idx["test"]].astype(float), 0.5, a_te)))
    for fset in cfg.feature_sets:
        xt, _ = node_features(g, m_tr, n, fset)
        et, enames = edge_features(g, idx["train"], fset)
        sx, se = Scaler().fit(xt), Scaler().fit(et)
        # LightGBM baselines (CPU)
        ev, _ = edge_features(g, idx["val"], fset)
        ee, _ = edge_features(g, idx["test"], fset)
        xv, _ = node_features(g, m_va, n, fset)
        xe, _ = node_features(g, m_te, n, fset)
        y_tr = g["y"][idx["train"]]
        for name, mk in (("LightGBM (transaction features)", lambda e, x, i: e),
                         ("LightGBM (+ account statistics)", lambda e, x, i: np.hstack([e, x[g["src"][i]], x[g["dst"][i]]]))):
            m = evaluate.lgbm(mk(et, xt, idx["train"]), y_tr, mk(ev, xv, idx["val"]), y_va, cfg, cfg.seed)
            pv = m.predict_proba(mk(ev, xv, idx["val"]))[:, 1]
            pt = m.predict_proba(mk(ee, xe, idx["test"]))[:, 1]
            thr = evaluate.best_threshold(y_va, pv)
            rows.append(dict(feature_set=fset, model=name, split="val", **evaluate.metrics(y_va, pv, thr, a_va)))
            rows.append(dict(feature_set=fset, model=name, split="test", **evaluate.metrics(y_te, pt, thr, a_te)))
            curves[(fset, name)] = pt
        del ev, ee, xv, xe
        # GraphSAGE
        tr = _phase(g, m_tr, idx["train"], fset, n, sx, se, device)
        va = _phase(g, m_va, idx["val"], fset, n, sx, se, device)
        model, best_ep = train(cfg, fset, tr, va, out / f"ckpt_{fset}", store, device)
        pv = predict(model, va["x"], va["G"], va["s"], va["d"], va["e"])
        del tr, va
        te = _phase(g, m_te, idx["test"], fset, n, sx, se, device)
        pt = predict(model, te["x"], te["G"], te["s"], te["d"], te["e"])
        del te
        if device.type == "cuda":
            torch.cuda.empty_cache()
        thr = evaluate.best_threshold(y_va, pv)
        name = "GraphSAGE, directed (ours)"
        rows.append(dict(feature_set=fset, model=name, split="val", **evaluate.metrics(y_va, pv, thr, a_va)))
        rows.append(dict(feature_set=fset, model=name, split="test", **evaluate.metrics(y_te, pt, thr, a_te)))
        curves[(fset, name)] = pt
        scores_te[fset] = (pt, thr)
        hists[fset] = history(out / f"ckpt_{fset}")
        gnns[fset] = dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()}, node_scaler=sx.state(),
                          edge_scaler=se.state(), edge_features=enames, threshold=thr, best_epoch=best_ep,
                          hidden=cfg.hidden, layers=cfg.layers, fanouts=list(cfg.fanouts), d_node=int(xt.shape[1]), d_edge=int(et.shape[1]),
                          feature_set=fset)
        del xt, et
    res = pd.DataFrame(rows)
    res.to_csv(out / "tables" / "metrics.csv", index=False)
    report.pr_curves(curves, y_te, out / "figures" / "pr_curves.png")
    report.history_plot(hists, out / "figures" / "gnn_history.png")

    # %% Test results | Thresholds from the validation window, applied unchanged to the last 15 % of the timeline.
    # show: res[res.split == "test"][["feature_set", "model", "auprc", "roc_auc", "precision", "recall", "f1", "fraud_amount_recall", "alerts_per_10k"]]

    # %% Fraud rings | Accounts linked by flagged test transactions → connected groups (≥ 3 accounts), compared with the groups formed by the true fraud.
    # show: ring_tab
    ring_rows, top = [], pd.DataFrame()
    for fset, (pt, thr) in scores_te.items():
        r, pred = evaluate.ring_summary(g, idx["test"], pt, thr, cfg.ring_min_accounts)
        ring_rows.append(dict(feature_set=fset, **r))
        if fset == cfg.feature_sets[0]:
            top, sel, comp_e = evaluate.rings(g, idx["test"], pt, thr, cfg.ring_min_accounts)
            report.draw_rings(g, sel, comp_e, top, out / "figures" / "rings.png")
    ring_tab = pd.DataFrame(ring_rows)
    ring_tab.to_csv(out / "tables" / "rings.csv", index=False)
    top_rings = top.head(10)
    if len(top_rings):
        top_rings.to_csv(out / "tables" / "top_rings.csv", index=False)

    # %% Export + report | `.pth` per feature set (weights + scalers + threshold), tables, report; optional Hub upload; copy to the bucket.
    md = out / "model"
    for fset, ck in gnns.items():
        torch.save(ck, md / f"fraud_graphsage_{fset}.pth")
    summary = dict(transactions=int(len(g["y"])), accounts=int(n), fraud_pct=100 * float(g["y"].mean()),
                   device=str(device), results=res.to_dict("records"), rings=ring_tab.to_dict("records"),
                   runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=float))
    report.build(out, summary, summ, types, res, ring_tab, top_rings)
    import shutil
    for f in ("metrics", "rings"):
        shutil.copy(out / "tables" / f"{f}.csv", out / "report" / f"{f}.csv")
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        summary["hub"] = push_all(cfg, out, tok_hf)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        for f in md.glob("*.pth"):
            store.put(f, f"runs/{cfg.run_name}/model/{f.name}")
    t = res[(res.split == "test") & res.model.str.startswith("GraphSAGE")]
    log.info("DONE in %.1f min | test AUPRC %s", summary["runtime_min"],
             dict(zip(t.feature_set, t.auprc.round(4))))
    return summary
