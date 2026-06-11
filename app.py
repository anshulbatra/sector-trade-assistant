"""
Sector & Trading Assistant — Streamlit chat UI.

Ask in plain English ("scan BankNifty multi-timeframe", "find an option-selling setup
on Nifty", "is RELIANCE promising?"). The agent picks tools, computes exact numbers
over DuckDB (synthetic in DATA_PROVIDER=simulation), and renders charts/tables.

Run:  uv run streamlit run app.py
"""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent.orchestrator import TradingAgent          # noqa: E402
from charts import plotting                           # noqa: E402

st.set_page_config(page_title="Sector & Trading Assistant", page_icon="📈", layout="wide")

if not os.getenv("ANTHROPIC_API_KEY"):
    st.error("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
    st.stop()

PROVIDER = os.getenv("DATA_PROVIDER", "simulation")

if "agent" not in st.session_state:
    st.session_state.agent = TradingAgent()
if "history" not in st.session_state:
    st.session_state.history = []   # {role, text, artifacts}


def _render_artifacts(artifacts: list[dict]) -> None:
    for art in artifacts or []:
        kind = art.get("type")
        if kind == "chart":
            st.plotly_chart(plotting.candlestick(art["bars"], art["levels"],
                                                 art["symbol"], art["tf"]),
                            use_container_width=True)
        elif kind == "options" and art.get("strategies"):
            best = max(art["strategies"], key=lambda s: s.get("pop_pct") or 0)
            st.plotly_chart(plotting.payoff(best, art["spot"]), use_container_width=True)
        elif kind == "scan":
            import pandas as pd
            rows = [{"tf": tf, **{k: s.get(k) for k in ("trend", "last", "rsi", "adx", "bias")}}
                    for tf, s in art["per_tf"].items() if s.get("ok")]
            if rows:
                with st.expander("📊 Per-timeframe detail", expanded=False):
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _submit(message: str) -> None:
    st.session_state.history.append({"role": "user", "text": message, "artifacts": []})
    with st.spinner("Analysing…"):
        result = st.session_state.agent.chat(message)
    st.session_state.history.append({"role": "assistant", "text": result["text"],
                                     "artifacts": result.get("artifacts", [])})


with st.sidebar:
    st.header("📈 Trading Assistant")
    badge = "🟡 Simulation (synthetic)" if PROVIDER == "simulation" else f"🟢 Live: {PROVIDER}"
    st.caption(f"Data provider: {badge}")
    st.divider()

    st.subheader("Quick actions")
    sym = st.text_input("Symbol", value="BANKNIFTY")
    intent = st.selectbox("Intent", ["delivery", "intraday", "options", "futures", "positional"])
    if st.button("Scan multi-timeframe ▶", use_container_width=True):
        _submit(f"Scan {sym} multi-timeframe for {intent} and suggest a setup.")
        st.rerun()
    if st.button("Find option-selling setup 🎯", use_container_width=True):
        _submit(f"Find the best option-selling setup on {sym}.")
        st.rerun()
    if st.button("Build trade idea 🧭", use_container_width=True):
        _submit(f"Build a {intent} trade idea for {sym}.")
        st.rerun()
    if st.button("Show chart 📉", use_container_width=True):
        _submit(f"Show me the daily chart for {sym}.")
        st.rerun()

    st.divider()
    if st.button("Reset conversation", use_container_width=True):
        st.session_state.agent.reset()
        st.session_state.history = []
        st.rerun()

st.title("📈 Sector & Trading Assistant")
st.caption("Multi-timeframe technicals · selling-biased options · fundamentals · sector research — "
           "hybrid RAG + deterministic analytics over DuckDB.")

if not st.session_state.history:
    st.info("Try: *“Find an option-selling setup on Nifty”*, *“Scan RELIANCE for a positional buy”*, "
            "or *“Is TATAMOTORS promising?”*")

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"] or "_(no text)_")
        if turn["role"] == "assistant":
            _render_artifacts(turn.get("artifacts", []))

if prompt := st.chat_input("Ask about a sector, symbol, or setup…"):
    _submit(prompt)
    st.rerun()
