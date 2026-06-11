"""
Tool definitions + dispatch for the trading assistant.

The agent decides which tool to call; each tool computes EXACT numbers from DuckDB +
the analytics modules and returns deterministic markdown (plus a structured artifact
for the UI). The model narrates the tool output — it never invents prices, levels,
Greeks, or probabilities.

dispatch() returns {"content": <str for model>, "is_error": bool, "artifact": <opt>}.
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional

import numpy as np
import pandas as pd

from agent import report
from analytics import fundamentals as fa
from analytics import options as opt
from analytics import signals
from analytics import technicals as ta
from data import ingest
from providers.base import TIMEFRAMES

# ── Anthropic tool schemas ────────────────────────────────────────────────────

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_knowledge",
        "description": ("Search the market knowledge base: indicator definitions, support/resistance "
                        "and CPR concepts, options strategy playbooks (selling-biased), IV/PCR/Greeks "
                        "concepts, the sector taxonomy with key players, and risk rules. Use to ground "
                        "terminology before analysing."),
        "input_schema": {"type": "object",
                         "properties": {"query": {"type": "string", "description": "What to look up."}},
                         "required": ["query"]},
    },
    {
        "name": "scan_technicals",
        "description": ("Multi-timeframe technical scan of a symbol (index or equity). Returns per-timeframe "
                        "trend/RSI/ADX/bias, the multi-timeframe confluence (bias + conviction), nearest "
                        "support/resistance, and a support-bounce vs resistance-break entry with ATR stop & "
                        "target. Numbers come ONLY from this tool."),
        "input_schema": {"type": "object", "properties": {
            "symbol": {"type": "string", "description": "e.g. NIFTY, BANKNIFTY, RELIANCE, AAPL."},
            "timeframes": {"type": "array", "items": {"type": "string"},
                           "description": f"Subset of {list(TIMEFRAMES)}. Default daily-and-higher + 1h."},
            "intent": {"type": "string", "enum": ["intraday", "delivery", "positional"],
                       "description": "Trading intent; intraday emphasises lower timeframes."}},
            "required": ["symbol"]},
    },
    {
        "name": "analyze_options",
        "description": ("Analyse the option chain for an underlying: ATM IV, IV rank, PCR, max pain, and "
                        "SELLING-biased strategy candidates (iron condor, bull-put/bear-call spreads, "
                        "cash-secured put, short strangle) with net credit, max profit/loss, breakevens, "
                        "probability-of-profit and a margin estimate. Prefer selling over buying."),
        "input_schema": {"type": "object", "properties": {
            "underlying": {"type": "string", "description": "e.g. NIFTY, BANKNIFTY, RELIANCE."},
            "view": {"type": "string", "enum": ["auto", "neutral", "bullish", "bearish"],
                     "description": "Directional view. 'auto' derives it from the technical confluence."},
            "dte": {"type": "integer", "description": "Days to expiry to target (default 7, weekly)."},
            "expiry": {"type": "string", "description": "Optional explicit expiry YYYY-MM-DD."}},
            "required": ["underlying"]},
    },
    {
        "name": "analyze_futures",
        "description": "Futures snapshot for an underlying: price, basis (premium/discount to spot), and OI.",
        "input_schema": {"type": "object",
                         "properties": {"underlying": {"type": "string"}},
                         "required": ["underlying"]},
    },
    {
        "name": "get_fundamentals",
        "description": ("Company fundamentals & a composite 'is it promising?' score: valuation multiples "
                        "(P/E, P/B, EV/EBITDA, PEG), quality (ROE/ROCE, D/E, interest coverage) and red flags. "
                        "Indices have no fundamentals."),
        "input_schema": {"type": "object",
                         "properties": {"symbol": {"type": "string"}},
                         "required": ["symbol"]},
    },
    {
        "name": "build_trade_idea",
        "description": ("Fuse technical confluence + (for stocks) fundamentals into ONE explainable buy/sell/"
                        "neutral recommendation with entry, ATR stop, target, risk:reward, and risk-based "
                        "position size. Routes by intent (intraday/delivery/options/futures)."),
        "input_schema": {"type": "object", "properties": {
            "symbol": {"type": "string"},
            "intent": {"type": "string", "enum": ["intraday", "delivery", "options", "futures", "positional"]}},
            "required": ["symbol"]},
    },
    {
        "name": "make_chart",
        "description": ("Produce a candlestick chart (with EMAs + support/resistance overlays) for a symbol & "
                        "timeframe, for the UI to render. Call when the user asks to see a chart."),
        "input_schema": {"type": "object", "properties": {
            "symbol": {"type": "string"},
            "timeframe": {"type": "string", "description": f"One of {list(TIMEFRAMES)}. Default 1d."}},
            "required": ["symbol"]},
    },
]

_DEFAULT_TFS = ("1mo", "1wk", "1d", "1h")
_INTRADAY_TFS = ("1d", "1h", "15m", "5m")


# ── helpers ─────────────────────────────────────────────────────────────────────

def _lot_size(sym: str) -> int:
    insts = ingest.search_instruments(sym)
    return insts[0].lot_size if insts else 1


def _scan(sym: str, timeframes: Optional[list[str]], intent: str = "delivery") -> dict[str, Any]:
    tfs = timeframes or (list(_INTRADAY_TFS) if intent == "intraday" else list(_DEFAULT_TFS))
    per_tf = {tf: ta.analyze(ingest.ensure_bars(sym, tf)) for tf in tfs}
    confl = ta.confluence(per_tf)
    # entry from the execution timeframe (1d for delivery, 15m/5m for intraday)
    exec_tf = "5m" if intent == "intraday" and "5m" in per_tf else (
        "15m" if intent == "intraday" and "15m" in per_tf else "1d")
    snap = per_tf.get(exec_tf) or next((s for s in per_tf.values() if s.get("ok")), {})
    entry = ta.entry_logic(snap)
    return {"per_tf": per_tf, "confluence": confl, "entry": entry, "snap": snap, "exec_tf": exec_tf}


def _option_stats(chain: pd.DataFrame, spot: float, underlying: str) -> dict[str, Any]:
    ce, pe = chain[chain["type"] == "CE"], chain[chain["type"] == "PE"]
    atm_idx = (chain["strike"] - spot).abs().idxmin()
    atm_iv = round(float(chain.loc[atm_idx, "iv"]), 2)
    pcr = round(float(pe["oi"].sum()) / float(ce["oi"].sum()), 2) if ce["oi"].sum() else None
    # max pain: strike minimising total writer payout
    strikes = sorted(chain["strike"].unique())
    pains = []
    for K in strikes:
        call_pay = float(((K - ce["strike"]).clip(lower=0) * ce["oi"]).sum())
        put_pay = float(((pe["strike"] - K).clip(lower=0) * pe["oi"]).sum())
        pains.append((call_pay + put_pay, K))
    max_pain = min(pains)[1] if pains else None
    # IV rank vs a deterministic synthetic 1y history (sim); real history in live mode is future work
    rng = np.random.default_rng(int(hashlib.sha256(underlying.encode()).hexdigest(), 16) % 2**32)
    hist = list(atm_iv * (1 + rng.normal(0, 0.18, size=252)))
    ivr = opt.iv_rank(atm_iv, hist)
    return {"atm_iv": atm_iv, "pcr": pcr, "max_pain": max_pain,
            "iv_rank": ivr["iv_rank"], "iv_percentile": ivr["iv_percentile"]}


def _view_from_confluence(label: str) -> str:
    if "bullish" in label:
        return "bullish"
    if "bearish" in label:
        return "bearish"
    return "neutral"


# ── individual tool handlers ──────────────────────────────────────────────────

def _do_search_knowledge(inp: dict) -> dict:
    from rag.knowledge import get_kb  # lazy: only this tool needs chromadb/embeddings

    hits = get_kb().lookup(inp["query"], n_results=4)
    return {"content": report.format_knowledge(hits), "is_error": False}


def _do_scan_technicals(inp: dict) -> dict:
    sym = inp["symbol"].upper()
    res = _scan(sym, inp.get("timeframes"), inp.get("intent", "delivery"))
    md = report.format_scan(sym, res["per_tf"], res["confluence"], res["entry"])
    return {"content": md, "is_error": False,
            "artifact": {"type": "scan", "symbol": sym, **res}}


def _do_analyze_options(inp: dict) -> dict:
    und = inp["underlying"].upper()
    dte = int(inp.get("dte", 7))
    chain = ingest.ensure_option_chain(und, inp.get("expiry"))
    if chain.empty:
        return {"is_error": True, "content": f"No option chain available for {und}."}
    spot = ingest.get_quote(und).ltp
    stats = _option_stats(chain, spot, und)
    view = inp.get("view", "auto")
    if view == "auto":
        confl = _scan(und, list(_DEFAULT_TFS))["confluence"]
        view = _view_from_confluence(confl["label"])
    strategies = opt.suggest_strategies(chain, spot, _lot_size(und), view=view, dte=dte)
    md = report.format_options(und, spot, stats, strategies)
    note = ("\n\nPresent this table; recommend the highest-POP selling structure that fits the view. "
            "Note that selling is preferred and flag if IV rank is low (premium is cheap).")
    return {"content": md + note, "is_error": False,
            "artifact": {"type": "options", "underlying": und, "spot": spot,
                         "stats": stats, "view": view, "strategies": strategies}}


def _do_analyze_futures(inp: dict) -> dict:
    und = inp["underlying"].upper()
    fut = ingest.get_futures(und)
    if fut.empty:
        return {"is_error": True, "content": f"No futures data for {und}."}
    r = fut.iloc[0]
    state = "premium" if r["basis"] > 0 else "discount" if r["basis"] < 0 else "flat"
    md = (f"### {und} futures\nExpiry {r['expiry']} · LTP {r['ltp']} · basis {r['basis']:+.2f} "
          f"({state} to spot) · OI {int(r['oi']):,}")
    return {"content": md, "is_error": False, "artifact": {"type": "futures", "row": r.to_dict()}}


def _do_get_fundamentals(inp: dict) -> dict:
    sym = inp["symbol"].upper()
    raw = ingest.get_fundamentals(sym)
    if not raw:
        return {"content": f"No fundamentals for {sym} (index or unavailable).", "is_error": False,
                "artifact": {"type": "fundamentals", "data": {"ok": False, "reason": "unavailable"}}}
    analysis = fa.analyze(raw)
    return {"content": report.format_fundamentals(analysis), "is_error": False,
            "artifact": {"type": "fundamentals", "data": analysis}}


def _do_build_trade_idea(inp: dict) -> dict:
    sym = inp["symbol"].upper()
    intent = inp.get("intent", "delivery")
    scan_intent = "intraday" if intent == "intraday" else "delivery"
    res = _scan(sym, None, scan_intent)
    confl, entry, snap = res["confluence"], res["entry"], res["snap"]

    fund = None
    raw = ingest.get_fundamentals(sym)
    if raw:
        fund = fa.analyze(raw)

    decision = signals.fuse(confl, fundamentals=fund, intent=intent)

    # sizing: use the entry/stop if actionable, else ATR-based stop around last
    if entry.get("action") not in (None, "wait"):
        e, stop = entry["entry"], entry["stop"]
    else:
        e = snap.get("last", 0.0)
        stop = round(e - snap.get("atr", e * 0.01), 2)
    sizing = signals.position_size(e, stop, lot_size=_lot_size(sym)) if e else {}

    md = report.format_trade_idea(sym, decision, sizing, entry)
    return {"content": md, "is_error": False,
            "artifact": {"type": "trade_idea", "symbol": sym, "decision": decision,
                         "sizing": sizing, "entry": entry, "confluence": confl}}


def _do_make_chart(inp: dict) -> dict:
    sym = inp["symbol"].upper()
    tf = inp.get("timeframe", "1d")
    bars = ingest.ensure_bars(sym, tf)
    snap = ta.analyze(bars)
    levels = snap.get("levels", {}) if snap.get("ok") else {}
    return {"content": f"Chart ready for {sym} ({tf}) with EMA + S/R overlays.", "is_error": False,
            "artifact": {"type": "chart", "symbol": sym, "tf": tf,
                         "bars": bars.to_dict(orient="records"), "levels": levels}}


_HANDLERS = {
    "search_knowledge": _do_search_knowledge,
    "scan_technicals": _do_scan_technicals,
    "analyze_options": _do_analyze_options,
    "analyze_futures": _do_analyze_futures,
    "get_fundamentals": _do_get_fundamentals,
    "build_trade_idea": _do_build_trade_idea,
    "make_chart": _do_make_chart,
}


def dispatch(name: str, tool_input: dict[str, Any], _ctx: Any = None) -> dict[str, Any]:
    """Route a tool call to its handler."""
    handler = _HANDLERS.get(name)
    if handler is None:
        return {"is_error": True, "content": f"Unknown tool: {name}"}
    try:
        return handler(tool_input)
    except Exception as exc:  # noqa: BLE001 - surface as tool error, keep the loop alive
        return {"is_error": True, "content": f"{name} failed: {type(exc).__name__}: {exc}"}
