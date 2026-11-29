"""Synthetic PaySim-like transactions: normal traffic + fraudsters who empty victims via TRANSFER to a few shared
mule accounts (a ring) and CASH_OUT. Checks graph building, time split, features, GNN training + resume,
baselines, rings, notebook steps and the saved model."""
import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.data import COLS


def paysim(n=24000, seed=0):
    r = np.random.default_rng(seed)
    rows = []
    mules = [f"C9{m:08d}" for m in range(6)]
    for i in range(n):
        step = 1 + int(i / n * 200)
        fraud = r.random() < 0.012
        if fraud:
            amt = float(r.uniform(1e4, 2e5))
            victim = f"C1{r.integers(1e8):08d}"
            ty = "TRANSFER" if r.random() < .5 else "CASH_OUT"
            dest = mules[r.integers(len(mules))] if ty == "TRANSFER" else f"C8{r.integers(30):08d}"
            rows.append([step, ty, amt, victim, amt, 0.0, dest, 0.0, 0.0, 1, 0])
            continue
        ty = r.choice(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"], p=[.22, .35, .01, .34, .08])
        amt = float(r.lognormal(9, 1.2))
        ob = float(r.uniform(0, 3e5))
        orig = f"C2{r.integers(3000):08d}"
        dest = f"M5{r.integers(500):08d}" if ty == "PAYMENT" else f"C3{r.integers(2000):08d}"
        od = float(r.uniform(0, 1e6))
        nb = max(ob - amt, 0.0) if ty != "CASH_IN" else ob + amt
        nd = od + amt if ty in ("TRANSFER", "CASH_OUT") else od
        rows.append([step, ty, amt, orig, ob, nb, dest, od, nd if not ty == "PAYMENT" else 0.0, 0, 0])
    return pd.DataFrame(rows, columns=COLS)


def _cfg(tmp, **kw):
    base = dict(work_dir=str(tmp / "o"), local_dirs=[str(tmp / "in")], epochs=3, steps_per_epoch=5,
                batch_pos=200, batch_neg=2000, hidden=16, lgbm_rounds=40, local_store=str(tmp / "bucket"))
    base.update(kw)
    return Config(**base)


@pytest.fixture
def data_dir(tmp_path):
    (tmp_path / "in").mkdir()
    paysim().to_csv(tmp_path / "in" / "PS_log.csv", index=False)
    return tmp_path


def test_graph_split_features(data_dir):
    from src import data
    from src.features import edge_features, node_features
    cfg = _cfg(data_dir)
    g = data.load(cfg, data_dir / "o")
    assert len(g["y"]) == 24000 and (np.diff(g["step"]) >= 0).all()
    sp = data.split(g, cfg)
    assert sp["train"].sum() + sp["val"].sum() + sp["test"].sum() == 24000
    assert g["step"][sp["train"]].max() < g["step"][sp["test"]].min()          # strictly earlier
    e_all, n_all = edge_features(g, np.arange(100), "all")
    e_beh, n_beh = edge_features(g, np.arange(100), "behavioural")
    assert e_all.shape[1] > e_beh.shape[1] and not any("err" in c for c in n_beh)
    x, _ = node_features(g, sp["train"], len(g["merchant"]), "behavioural")
    assert np.isfinite(x).all() and x.shape[0] == len(g["merchant"])


def test_rings():
    from src.data import from_frame
    from src.evaluate import rings
    df = paysim(3000, 1)
    g = from_frame(df)
    idx = np.arange(len(g["y"]))
    r, sel, comp = rings(g, idx, g["y"].astype(float), 0.5, 3)
    assert len(r) and r.purity.eq(1).all() and r.accounts.max() > 3               # victims share mule accounts


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_pipeline(data_dir, mode):
    from src.pipeline import run
    cfg = _cfg(data_dir)
    s = run(cfg) if mode == "run" else _steps(cfg)
    res = pd.DataFrame(s["results"])
    t = res[(res.split == "test") & res.model.str.startswith("GraphSAGE")]
    assert set(t.feature_set) == {"all", "behavioural"} and (t.auprc > 0.3).all()
    o = data_dir / "o"
    assert (o / "model" / "fraud_graphsage_behavioural.pth").exists() and (o / "report" / "REPORT.md").exists()
    assert list((data_dir / "bucket").rglob("last.pt"))


def test_resume(data_dir):
    from src.gnn import history
    from src.pipeline import run
    run(_cfg(data_dir, epochs=2, feature_sets=("behavioural",)))
    run(_cfg(data_dir, epochs=3, feature_sets=("behavioural",), work_dir=str(data_dir / "o2")))
    h = history(data_dir / "o2" / "ckpt_behavioural")
    assert list(h.epoch) == [1, 2, 3] and list(h.source) == ["checkpoint", "checkpoint", "this session"]


def test_saved_model_scores_new_data(data_dir):
    import torch
    from src.data import from_frame
    from src.features import Scaler, edge_features, node_features
    from src.gnn import DirSAGE, Graph, predict
    from src.pipeline import run
    run(_cfg(data_dir, feature_sets=("behavioural",)))
    ck = torch.load(data_dir / "o" / "model" / "fraud_graphsage_behavioural.pth", weights_only=False)
    m = DirSAGE(ck["d_node"], ck["d_edge"], ck["hidden"], ck["layers"], fanouts=ck["fanouts"]); m.load_state_dict(ck["state_dict"])
    g = from_frame(paysim(2000, 7))
    n, idx = len(g["names"]), np.arange(2000)
    x, _ = node_features(g, np.ones(2000, bool), n, "behavioural")
    e, _ = edge_features(g, idx, "behavioural")
    p = predict(m, torch.as_tensor(Scaler.from_state(ck["node_scaler"])(x)), Graph(g["src"], g["dst"], n, "cpu"),
                torch.as_tensor(g["src"]), torch.as_tensor(g["dst"]), torch.as_tensor(Scaler.from_state(ck["edge_scaler"])(e)))
    assert p.shape == (2000,) and p[g["y"] == 1].mean() > p[g["y"] == 0].mean()


def _steps(cfg, **kw):
    import sys
    from pathlib import Path as _P
    root = _P(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    return exec_steps(root / "src" / "pipeline.py", cfg, **kw)["result"]
