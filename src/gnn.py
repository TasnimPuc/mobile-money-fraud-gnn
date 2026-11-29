"""Directed GraphSAGE for transaction (edge) classification with neighbour sampling (GraphSAGE-style mini-batches).

For a batch of transactions u->v: sample `fanouts` senders and receivers per account, layer by layer, then
h_v' = LN(h_v + GELU(W_self h_v + W_in mean(sampled senders of v) + W_out mean(sampled receivers of v)))
p(fraud | u->v) = MLP([h_u, h_v, transaction features]).
Sampling keeps memory flat, so the full 9 M-account PaySim graph trains on one T4."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

log = logging.getLogger(__name__)


class Graph:
    """CSR adjacency in both directions (on a device) + uniform neighbour sampling with replacement."""

    def __init__(self, src, dst, n, device):
        src = torch.as_tensor(src, device=device)
        dst = torch.as_tensor(dst, device=device)
        self.n, self.device = int(n), torch.device(device)
        self.csr = {}
        for name, key, val in (("in", dst, src), ("out", src, dst)):
            o = torch.argsort(key)
            ptr = torch.zeros(self.n + 1, dtype=torch.long, device=self.device)
            ptr[1:] = torch.cumsum(torch.bincount(key, minlength=self.n), 0)
            self.csr[name] = (ptr, val[o].contiguous())

    def sample(self, nodes, k, direction, gen=None):
        ptr, nbr = self.csr[direction]
        start, deg = ptr[nodes], ptr[nodes + 1] - ptr[nodes]
        r = torch.rand(len(nodes), k, device=self.device, generator=gen)
        idx = start[:, None] + (r * deg[:, None]).long()
        has = deg > 0
        idx = torch.where(has[:, None], idx, torch.zeros_like(idx)).clamp(max=max(len(nbr) - 1, 0))
        out = nbr[idx] if len(nbr) else torch.zeros_like(idx)
        return torch.where(has[:, None], out, nodes[:, None]), has


def _agg(h, pos, has):
    """Mean of h over sampled neighbours pos [n,k] (rows without neighbours -> 0)."""
    n, k = pos.shape
    out = torch.zeros(n, h.shape[1], device=h.device, dtype=h.dtype)
    out.index_add_(0, torch.arange(n, device=h.device).repeat_interleave(k), h[pos.reshape(-1)])
    return out * (has[:, None].to(h.dtype) / k)


class SAGELayer(nn.Module):
    def __init__(self, h, p):
        super().__init__()
        self.ls, self.li, self.lo = nn.Linear(h, h), nn.Linear(h, h, bias=False), nn.Linear(h, h, bias=False)
        self.norm = nn.LayerNorm(h)
        self.drop = nn.Dropout(p)

    def forward(self, h_self, m_in, m_out):
        z = self.ls(h_self) + self.li(m_in) + self.lo(m_out)
        return self.norm(h_self + self.drop(nn.functional.gelu(z)))


class DirSAGE(nn.Module):
    def __init__(self, d_node, d_edge, hidden=64, layers=2, dropout=0.2, fanouts=(10, 5)):
        super().__init__()
        fo = tuple(fanouts)
        self.fanouts = (fo + (fo[-1],) * layers)[:layers]
        self.inp = nn.Sequential(nn.Linear(d_node, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.layers = nn.ModuleList([SAGELayer(hidden, dropout) for _ in range(layers)])
        self.edge = nn.Sequential(nn.Linear(2 * hidden + d_edge, 2 * hidden), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x, G: Graph, s, d, e, gen=None):
        """Logits for transactions s->d with features e. x: node features of all accounts (on G's device)."""
        targets, inv = torch.unique(torch.cat([s, d]), return_inverse=True)
        plan, cur = [], targets                           # sampled computation graph, top layer first
        for k in self.fanouts:
            ni, hi = G.sample(cur, k, "in", gen)
            no, ho = G.sample(cur, k, "out", gen)
            nxt, iv = torch.unique(torch.cat([cur, ni.reshape(-1), no.reshape(-1)]), return_inverse=True)
            n = len(cur)
            plan.append((iv[:n], iv[n:n + n * k].view(n, k), hi, iv[n + n * k:].view(n, k), ho))
            cur = nxt
        h = self.inp(x[cur])
        for layer, (pself, pin, hin, pout, hout) in zip(self.layers, reversed(plan)):
            if h.is_cuda:
                h = h.half()
            h = layer(h[pself], _agg(h, pin, hin), _agg(h, pout, hout))
        n = len(s)
        hs, hd = h[inv[:n]], h[inv[n:]]
        return self.edge(torch.cat([hs, hd, e.to(hs.dtype)], 1)).squeeze(-1)


@torch.no_grad()
def predict(model, x, G, s, d, e, batch=50_000, seed=0):
    model.eval()
    dev = G.device
    gen = torch.Generator(device=dev).manual_seed(seed)
    out = []
    for b in range(0, len(s), batch):
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out.append(torch.sigmoid(model(x, G, s[b:b + batch], d[b:b + batch], e[b:b + batch], gen).float()).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def _save(path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train(cfg, fset, tr, va, out_dir: Path, store=None, device=None):
    """tr / va: dicts with x (node feats), G (Graph), s, d (edge endpoints), e (edge feats), y (labels) as tensors."""
    from sklearn.metrics import average_precision_score
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device=device).manual_seed(cfg.seed)
    model = DirSAGE(tr["x"].shape[1], tr["e"].shape[1], cfg.hidden, cfg.layers, cfg.dropout, cfg.fanouts).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    fp = hashlib.sha1(json.dumps(dict(f=fset, h=cfg.hidden, l=cfg.layers, d=cfg.dropout, lr=cfg.lr, s=cfg.seed,
                                      n=int(len(tr["y"])), b=[cfg.batch_pos, cfg.batch_neg], sp=cfg.steps_per_epoch,
                                      fo=list(cfg.fanouts)), sort_keys=True).encode()).hexdigest()[:8]
    key = f"ckpt/{cfg.run_name}-{fset}-{fp}/last.pt"
    local = out_dir / "last.pt"
    ep0, hist, best = 0, [], {"ap": -1.0, "epoch": 0, "state_dict": None}
    if not local.exists() and store is not None and store.get(key, local):
        log.info("RESUME: GNN checkpoint downloaded from %s", store.uri(key))
    if local.exists():
        ck = torch.load(local, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"]); opt.load_state_dict(ck["optim"]); scaler.load_state_dict(ck["scaler"])
        ep0, hist, best = ck["epoch"], ck["history"], ck["best"]
        gen.set_state(ck["gen"].cpu())
        log.info("loaded checkpoint: %d of %d epochs already done", ep0, cfg.epochs)
    for h in hist:
        h["source"] = "checkpoint"
    y = tr["y"]
    pos = torch.nonzero(y == 1).squeeze(1)
    neg = torch.nonzero(y == 0).squeeze(1)
    nb_pos, nb_neg = min(cfg.batch_pos, len(pos)), min(cfg.batch_neg, len(neg))
    w_pos = float((len(neg) / max(len(pos), 1)) / (nb_neg / max(nb_pos, 1))) ** 0.5   # partial re-balancing
    yv = va["y"].cpu().numpy()
    for ep in range(ep0 + 1, cfg.epochs + 1):
        t0 = time.time()
        for g in opt.param_groups:
            g["lr"] = cfg.lr * 0.5 * (1 + np.cos(np.pi * (ep - 1) / cfg.epochs))
        model.train()
        tl = 0.0
        for _ in range(cfg.steps_per_epoch):
            j = torch.cat([pos[torch.randint(len(pos), (nb_pos,), device=device, generator=gen)],
                           neg[torch.randint(len(neg), (nb_neg,), device=device, generator=gen)]])
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logit = model(tr["x"], tr["G"], tr["s"][j], tr["d"][j], tr["e"][j], gen).float()
            t = y[j].float()
            loss = nn.functional.binary_cross_entropy_with_logits(logit, t, weight=torch.where(t > 0, w_pos, 1.0))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tl += loss.item()
        pv = predict(model, va["x"], va["G"], va["s"], va["d"], va["e"])
        ap = float(average_precision_score(yv, pv)) if yv.any() else float("nan")
        row = dict(epoch=ep, train_loss=tl / cfg.steps_per_epoch, val_auprc=ap, sec=round(time.time() - t0, 1),
                   source="this session")
        hist.append(row)
        if ap > best["ap"]:
            best = {"ap": ap, "epoch": ep, "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        log.info("[%s] epoch %d/%d loss %.4f val AUPRC %.4f (best %.4f @ %d) %.1fs", fset, ep, cfg.epochs,
                 row["train_loss"], ap, best["ap"], best["epoch"], row["sec"])
        _save(local, dict(epoch=ep, state_dict=model.state_dict(), optim=opt.state_dict(), scaler=scaler.state_dict(),
                          history=hist, best=best, gen=gen.get_state()))
        if store is not None:
            store.put(local, key)
    h = pd.DataFrame(hist)
    if len(h):
        h["best"] = np.where(h.epoch == best["epoch"], "★", "")
    h.to_csv(out_dir / "history.csv", index=False)
    if best["state_dict"] is not None:
        model.load_state_dict(best["state_dict"])
    return model.eval(), best["epoch"]


def history(out_dir) -> pd.DataFrame:
    f = Path(out_dir) / "history.csv"
    return pd.read_csv(f) if f.exists() else pd.DataFrame({"info": ["no training history yet"]})
