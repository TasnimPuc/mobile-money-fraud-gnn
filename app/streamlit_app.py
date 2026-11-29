"""Streamlit: score a batch of mobile-money transactions with the GraphSAGE model and show candidate fraud rings.

    MODEL_ID=your-hf-user/paysim-fraud-graphsage streamlit run app/streamlit_app.py    # or MODEL_ID=model
"""
import os
import sys
from pathlib import Path

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.data import COLS, from_frame
from src.evaluate import metrics, rings
from src.features import Scaler, edge_features, node_features
from src.gnn import DirSAGE, Graph, predict

MODEL_ID = os.environ.get("MODEL_ID", "model")
st.set_page_config(page_title="ফ্রড রিং ডিটেক্টর", page_icon="🕸️", layout="wide")


@st.cache_resource
def load(fset):
    name = f"fraud_graphsage_{fset}.pth"
    path = Path(MODEL_ID) / name
    if not path.exists():
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(MODEL_ID, name)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = DirSAGE(ck["d_node"], ck["d_edge"], ck["hidden"], ck["layers"], fanouts=ck.get("fanouts", (10, 5)))
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


st.title("🕸️ মোবাইল-মানি ফ্রড রিং ডিটেক্টর (GraphSAGE)")
st.markdown("PaySim ফরম্যাটের লেনদেনের CSV দাও (`" + "`, `".join(COLS[:9]) + "`; `isFraud` থাকলে মেট্রিকও দেখাবে)। "
            "প্রতিটি লেনদেনের ঝুঁকি স্কোর আর সন্দেহজনক অ্যাকাউন্টের দল দেখাবে।")
fset = st.radio("মডেল", ["behavioural", "all"], horizontal=True,
                format_func=lambda f: "শুধু আচরণ (ব্যালান্স ছাড়া)" if f == "behavioural" else "সব ফিচার (ব্যালান্সসহ)")
up = st.file_uploader("CSV", type=["csv"])
if up is not None:
    df = pd.read_csv(up)
    miss = [c for c in COLS[:9] if c not in df]
    if miss:
        st.error(f"কলাম নেই: {miss}")
        st.stop()
    model, ck = load(fset)
    g = from_frame(df)
    n, idx = len(g["names"]), np.arange(len(g["y"]))
    x, _ = node_features(g, np.ones(len(idx), bool), n, fset)
    e, _ = edge_features(g, idx, fset)
    sx, se = Scaler.from_state(ck["node_scaler"]), Scaler.from_state(ck["edge_scaler"])
    T = torch.as_tensor
    with st.spinner("স্কোর হচ্ছে..."):
        p = predict(model, T(sx(x)), Graph(g["src"], g["dst"], n, "cpu"), T(g["src"]), T(g["dst"]), T(se(e)))
    thr = st.slider("থ্রেশহোল্ড (ডিফল্ট = ভ্যালিডেশনে সেরা)", 0.0, 1.0, float(ck["threshold"]), 0.01)
    c1, c2, c3 = st.columns(3)
    c1.metric("লেনদেন", f"{len(p):,}")
    c2.metric("সন্দেহজনক", f"{int((p >= thr).sum()):,}")
    if "isFraud" in df:
        r = metrics(g["y"], p, thr, g["amount"])
        c3.metric("AUPRC / recall", f"{r['auprc']:.3f} / {r['recall']:.2f}")
    names = np.char.decode(g["names"].astype("S12"))
    top = pd.DataFrame({"step": g["step"], "type": df.type.values[np.argsort(df.step.values, kind="stable")],
                        "amount": g["amount"], "from": names[g["src"]], "to": names[g["dst"]], "score": p})
    st.subheader("সবচেয়ে ঝুঁকিপূর্ণ লেনদেন")
    st.dataframe(top.sort_values("score", ascending=False).head(50), use_container_width=True, hide_index=True)
    rg, sel, comp = rings(g, idx, p, thr, 3)
    st.subheader(f"সন্দেহজনক অ্যাকাউন্ট-দল (≥৩ অ্যাকাউন্ট): {len(rg)}")
    if len(rg):
        st.dataframe(rg.head(20), use_container_width=True, hide_index=True)
        from src.report import draw_rings
        draw_rings(g, sel, comp, rg, "/tmp/rings.png", k=min(3, len(rg)))
        st.image("/tmp/rings.png")
st.caption("PaySim কৃত্রিম ডেটায় প্রশিক্ষিত — বাস্তব নেটওয়ার্কে ব্যবহারের আগে নিজের ডেটায় আবার প্রশিক্ষণ দিতে হবে।")
