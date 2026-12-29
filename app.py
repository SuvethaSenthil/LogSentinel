"""V2: LogSentinel dashboard. Run with: streamlit run app.py"""
import csv

import streamlit as st
import torch
from drain3 import TemplateMiner
from causes import find_clues
from drain3.file_persistence import FilePersistence

from dataset import MAX_LEN, UNKNOWN_ID
from model import BiLSTMAttention
from monitor import Monitor
from step3_learn_v3 import clean


@st.cache_resource
def load_tools():
    miner = TemplateMiner(FilePersistence("data/processed/drain3_state.bin"))

    def to_event(message):
        found = miner.match(clean(message), full_search_strategy="fallback")
        return found.cluster_id if found else UNKNOWN_ID

    def scorer(path):
        saved = torch.load(path, weights_only=True)
        model = BiLSTMAttention()
        model.load_state_dict(saved["model"])
        model.eval()

        def score(events):
            ids = events[:MAX_LEN]
            x = torch.tensor([ids + [0] * (MAX_LEN - len(ids))])
            with torch.no_grad():
                logits, _ = model(x, torch.tensor([len(ids)]))
            value = torch.sigmoid(logits)[0].item()
            return value, value >= saved["threshold"]

        return score

    return to_event, scorer("live_model.pth"), scorer("best_model.pth")


@st.cache_data
def load_demo():
    with open("data/demo/blocks.csv", newline="", encoding="utf-8") as f:
        labels = {r["BlockId"]: r["Label"] for r in csv.DictReader(f)}
    with open("data/demo/demo.log", encoding="utf-8") as f:
        return f.readlines(), labels


def new_monitor(labels):
    return Monitor(set(labels), *load_tools())


st.set_page_config(page_title="LogSentinel", layout="wide")
st.title("LogSentinel: live log monitor")
lines, labels = load_demo()

if "monitor" not in st.session_state:
    st.session_state.monitor = new_monitor(labels)
running = st.toggle("Run replay")
st.slider("Lines per second", 50, 1000, 200, step=50, key="speed")
if st.button("Restart"):
    st.session_state.monitor = new_monitor(labels)


@st.fragment(run_every="1s")
def dashboard():
    m = st.session_state.monitor
    if running and not m.done:
        for line in lines[m.lines:m.lines + st.session_state.speed]:
            m.add(line)
        m.check_quiet()
        if m.lines >= len(lines):
            m.finish()

    st.progress(m.lines / len(lines), text=f"Log time: {m.now or '-'}")
    a, b, c = st.columns(3)
    a.metric("Lines read", f"{m.lines:,}")
    b.metric("Blocks seen", f"{len(m.events):,}")
    c.metric("Early alerts", len(m.alerts))

    st.subheader("Early alerts (newest first)")
    st.dataframe(m.alerts[::-1])

    if m.done:
        real = {block for block, label in labels.items() if label == "Anomaly"}
        st.subheader("Final check")
        for name, found in (("Early alerts", m.alerts), ("Final check", m.finals)):
            flagged = {row["block"] for row in found}
            st.write(f"**{name}:** caught {len(flagged & real)} of {len(real)} "
                     f"anomalies, {len(flagged - real)} false alarms")
        for row in m.finals:
            row["possible problems"] = ", ".join(find_clues(m.events[row["block"]]))
        st.dataframe(m.finals)


dashboard()
