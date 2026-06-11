"""
Ingestion / market service — the only layer that talks to a MarketDataProvider.

It pulls from the configured provider, normalises + enriches (e.g. fills option
Greeks the free feeds lack), upserts into DuckDB, and returns the stored frame.
Analytics and the agent call THESE functions, so everything downstream depends on
DuckDB alone — switching providers (free → broker) changes nothing here downward.
"""

from __future__ import annotations

import datetime as dt
from typing import Optional

import pandas as pd

from analytics import options as opt
from providers.base import Quote, get_provider
from utils import db


def ensure_bars(sym: str, tf: str, start: Optional[str] = None,
                end: Optional[str] = None, refresh: bool = False) -> pd.DataFrame:
    """Return OHLCV for (sym, tf), fetching from the provider into DuckDB if absent."""
    end = end or dt.date.today().isoformat()
    start = start or (dt.date.today() - dt.timedelta(days=_default_lookback(tf))).isoformat()
    sym = sym.upper()

    if not refresh:
        cached = db.read_bars(sym, tf, start, end)
        if len(cached) >= 30:
            return cached

    provider = get_provider()
    fresh = provider.get_ohlcv(sym, tf, start, end)
    db.upsert_bars(fresh)
    return db.read_bars(sym, tf, start, end)


def ensure_option_chain(underlying: str, expiry: Optional[str] = None,
                        refresh: bool = False) -> pd.DataFrame:
    """Return the option chain with Greeks filled, stored in DuckDB."""
    underlying = underlying.upper()
    if not refresh:
        cached = db.read_options(underlying, expiry)
        if not cached.empty:
            return cached

    provider = get_provider()
    chain = provider.get_option_chain(underlying, expiry)
    spot = provider.get_quote(underlying).ltp
    chain = _enrich_greeks(chain, spot)
    db.upsert_options(chain)
    return db.read_options(underlying, expiry)


def get_quote(sym: str) -> Quote:
    return get_provider().get_quote(sym)


def get_futures(underlying: str, expiry: Optional[str] = None) -> pd.DataFrame:
    return get_provider().get_futures(underlying, expiry)


def search_instruments(query: str):
    return get_provider().search_instruments(query)


def get_fundamentals(sym: str) -> dict:
    """Financials dict for a symbol (empty for indices / when unavailable)."""
    provider = get_provider()
    if not hasattr(provider, "get_fundamentals"):
        return {}
    try:
        return provider.get_fundamentals(sym) or {}
    except Exception:  # noqa: BLE001 - degraded gracefully on free scrapes
        return {}


# ── helpers ─────────────────────────────────────────────────────────────────────

def _enrich_greeks(chain: pd.DataFrame, spot: float) -> pd.DataFrame:
    """Fill delta/gamma/theta/vega from IV + DTE (free feeds often omit them)."""
    chain = chain.copy()
    today = pd.Timestamp.today().normalize()
    for col in ("delta", "gamma", "theta", "vega"):
        chain[col] = 0.0
    for i, row in chain.iterrows():
        try:
            dte = max((pd.Timestamp(row["expiry"]).normalize() - today).days, 1)
            iv = float(row["iv"]) / 100.0 if row["iv"] else 0.2
            g = opt.greeks(spot, float(row["strike"]), dte / 365.0, iv,
                           "C" if row["type"] == "CE" else "P")
            for k, v in g.items():
                chain.at[i, k] = v
        except Exception:  # noqa: BLE001 - never let one bad row break the chain
            continue
    return chain


def _default_lookback(tf: str) -> int:
    """How many calendar days of history to pull by default, per timeframe."""
    return {"1mo": 365 * 6, "1wk": 365 * 3, "1d": 400,
            "1h": 60, "15m": 30, "5m": 20, "1m": 7}.get(tf, 365)
