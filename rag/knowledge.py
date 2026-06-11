"""
Market knowledge base — the *semantic* half of the hybrid design.

This vector store holds NO prices or signal *values* (those come deterministically
from DuckDB + analytics). It holds the knowledge the LLM needs to ground a request:
indicator definitions, strategy playbooks (selling-biased), options concepts, the
sector taxonomy with key players, and risk-management rules. Embeddings are local
(sentence-transformers, no API key); storage is ChromaDB — same pattern as tca-rag-app.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

CHROMA_DIR = os.getenv("CHROMA_DIR", ".chroma")
COLLECTION = "market_knowledge"

# kind ∈ {indicator, level, strategy, options, sector, risk, method}
KNOWLEDGE: list[dict[str, Any]] = [
    # ── indicators ──
    {"id": "ind_rsi", "kind": "indicator", "title": "RSI",
     "text": "RSI (14) is a momentum oscillator 0–100. >70 overbought, <30 oversold; "
             "55–70 bullish momentum, 30–45 bearish. Divergence vs price warns of reversal."},
    {"id": "ind_macd", "kind": "indicator", "title": "MACD",
     "text": "MACD = EMA12 − EMA26 with a 9-EMA signal line. Histogram > 0 is bullish "
             "momentum, < 0 bearish; zero-line crossovers and signal crossovers are triggers."},
    {"id": "ind_ema", "kind": "indicator", "title": "EMA stack / trend",
     "text": "Price above 20>50>200 EMA is a strong uptrend (stacked); reverse is a strong "
             "downtrend. 50/200 cross = golden/death cross. EMAs act as dynamic support/resistance."},
    {"id": "ind_atr", "kind": "indicator", "title": "ATR",
     "text": "ATR measures volatility (avg true range). Used to set stops (e.g. 1×ATR below "
             "entry) and targets, and to size positions so risk per trade is constant."},
    {"id": "ind_adx", "kind": "indicator", "title": "ADX",
     "text": "ADX measures trend strength (not direction). >25 trending, <20 choppy/range. "
             "Use trend strategies when ADX is high, mean-reversion when low."},
    {"id": "ind_vwap", "kind": "indicator", "title": "VWAP",
     "text": "VWAP is the volume-weighted average price for the session. Intraday traders buy "
             "pullbacks to VWAP in uptrends and sell rejections in downtrends; it is the fair-value anchor."},

    # ── support / resistance ──
    {"id": "lvl_sr", "kind": "level", "title": "Support & resistance",
     "text": "Support is a price where buyers historically step in (swing lows); resistance "
             "where sellers do (swing highs). Buy a bounce off support or a confirmed break of "
             "resistance with volume; sell the mirror. Prior day/week/month high-low also act as levels."},
    {"id": "lvl_cpr", "kind": "level", "title": "Pivot points & CPR",
     "text": "Floor pivots (P, R1/R2, S1/S2) derive from prior high/low/close. CPR (Central Pivot "
             "Range = pivot, BC, TC) is a popular India intraday tool: narrow CPR → trending day, "
             "wide CPR → rangebound. Price above CPR is bullish bias, below is bearish."},

    # ── options strategies (selling-biased) ──
    {"id": "opt_sell_bias", "kind": "strategy", "title": "Why sell options",
     "text": "Selling options collects premium and is positive-theta (time decay works for you). "
             "Prefer selling when IV is rich (high IV rank) so you sell expensive premium. Define "
             "risk with spreads. The desk default here is credit/selling structures over buying."},
    {"id": "opt_iron_condor", "kind": "strategy", "title": "Iron condor",
     "text": "Neutral, defined-risk: sell an OTM call spread AND an OTM put spread. Profits if price "
             "stays between the short strikes by expiry. Best in high IV rank, rangebound markets. "
             "Max loss = width − credit; keep POP high by widening strikes."},
    {"id": "opt_bull_put", "kind": "strategy", "title": "Bull put spread",
     "text": "Bullish, defined-risk credit spread: sell an OTM put, buy a further OTM put. Profits if "
             "price stays above the short put. Use when bias is up and IV is elevated."},
    {"id": "opt_bear_call", "kind": "strategy", "title": "Bear call spread",
     "text": "Bearish, defined-risk credit spread: sell an OTM call, buy a further OTM call. Profits if "
             "price stays below the short call. Use when bias is down and IV is elevated."},
    {"id": "opt_csp", "kind": "strategy", "title": "Cash-secured put / strangle",
     "text": "Cash-secured put: sell an OTM put to get paid to potentially buy a stock lower. Short "
             "strangle: sell OTM call + put for max premium (undefined risk) — only with strict risk limits."},

    # ── options concepts ──
    {"id": "opt_ivrank", "kind": "options", "title": "IV rank / IV percentile",
     "text": "IV rank places current implied vol within its 52-week hi-lo (0–100). IV percentile is the "
             "share of days IV was below today. Sell premium when IV rank is high (>50); avoid selling cheap vol."},
    {"id": "opt_pcr", "kind": "options", "title": "PCR, max pain, OI",
     "text": "Put-Call Ratio (OI or volume) > 1 can signal bearishness/oversold; < 0.7 bullishness/overbought. "
             "Max pain is the strike where most option value expires worthless — price often gravitates there near "
             "expiry. OI buildup: rising OI + rising price = long buildup; rising OI + falling price = short buildup."},
    {"id": "opt_greeks", "kind": "options", "title": "Greeks",
     "text": "Delta ≈ directional exposure / prob ITM; gamma = delta's sensitivity; theta = daily time decay "
             "(positive for sellers); vega = sensitivity to IV. Sellers want positive theta and short vega when IV is high."},

    # ── sector taxonomy + key players ──
    {"id": "sec_ai", "kind": "sector", "title": "Artificial Intelligence",
     "text": "AI theme spans semiconductors, data-center/compute, software, and AI-services. Global leaders: "
             "NVIDIA, Microsoft, Alphabet, AMD, TSMC, Broadcom. India plays: IT services (TCS, Infosys) for AI "
             "adoption, data-center builders, and power/cooling suppliers. Drivers: model capex, GPU demand, enterprise adoption."},
    {"id": "sec_ev", "kind": "sector", "title": "Electric Vehicles",
     "text": "EV value chain: OEMs, batteries, charging, and components. Global: Tesla, BYD, CATL. India: Tata "
             "Motors (EV leader), Mahindra, M&M, two-wheeler EVs (Ola, Bajaj, TVS), battery & ancillary makers. "
             "Drivers: FAME subsidies, battery cost decline, charging build-out, emission norms."},
    {"id": "sec_renew", "kind": "sector", "title": "Renewable Energy",
     "text": "Renewables: solar, wind, green hydrogen, transmission. India: Adani Green, Tata Power, JSW Energy, "
             "Suzlon (wind), Waaree/solar module makers. Drivers: PLI schemes, 500GW-by-2030 target, falling LCOE, "
             "corporate PPAs. Global: First Solar, Enphase, Orsted."},
    {"id": "sec_defense", "kind": "sector", "title": "Defense & Capex",
     "text": "Defense indigenisation theme: HAL, BEL, Bharat Dynamics, Mazagon Dock, L&T. Drivers: 'Make in India' "
             "defense orders, export push, capex cycle. Often event-driven (budget allocations, geopolitical flare-ups)."},
    {"id": "sec_semi", "kind": "sector", "title": "Semiconductors",
     "text": "Semis: foundries, fabless design, equipment, and India's fab/ATMP push (Vedanta, Tata, Micron Sanand). "
             "Global: TSMC, ASML, NVIDIA, AMD. Drivers: AI demand, supply-chain reshoring, India semiconductor mission subsidies."},

    # ── risk + method ──
    {"id": "risk_sizing", "kind": "risk", "title": "Position sizing & risk:reward",
     "text": "Risk a fixed % of capital per trade (e.g. 1%). Position size = (capital × risk%) ÷ (entry − stop). "
             "Target at least 1.5–2× the risk (R:R). Cap daily loss. Never widen a stop to avoid a loss."},
    {"id": "method_mtf", "kind": "method", "title": "Multi-timeframe analysis",
     "text": "Align timeframes: higher TFs (monthly/weekly/daily) set the trend/bias; lower TFs (1h/15m/5m) time the "
             "entry. A confluence of biases across TFs raises conviction. Trade in the direction of the higher-TF trend; "
             "for intraday use 15m/5m triggers within the daily bias."},
]


class KnowledgeBase:
    """Loads/queries the persistent ChromaDB market-knowledge collection."""

    def __init__(self, persist_dir: str = CHROMA_DIR) -> None:
        self._embed = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION, embedding_function=self._embed,
            metadata={"hnsw:space": "cosine"},
        )
        self._ensure_indexed()

    def _ensure_indexed(self) -> None:
        self._collection.upsert(
            ids=[d["id"] for d in KNOWLEDGE],
            documents=[d["text"] for d in KNOWLEDGE],
            metadatas=[{"kind": d["kind"], "title": d["title"]} for d in KNOWLEDGE],
        )

    def lookup(self, query: str, n_results: int = 4) -> list[dict[str, Any]]:
        n = max(1, min(n_results, self._collection.count()))
        res = self._collection.query(
            query_texts=[query], n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            out.append({"title": meta.get("title", ""), "kind": meta.get("kind", ""),
                        "text": text, "score": round(1 - dist, 3)})
        return out


@lru_cache(maxsize=1)
def get_kb() -> KnowledgeBase:
    """Process-wide singleton (building the embedding model is expensive)."""
    return KnowledgeBase()
