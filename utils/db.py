"""
DuckDB store — low-level I/O for the normalized market tables (the single source of
truth). This module knows nothing about providers; it only reads/writes DuckDB.
``data/ingest.py`` sits on top, pulling from a MarketDataProvider and upserting here.

A process-wide connection is cached. DUCKDB_PATH=':memory:' gives an ephemeral store
(used by the offline test suite); any other value is an on-disk embedded file.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

import duckdb
import pandas as pd

_SCHEMA = Path(__file__).resolve().parent.parent / "data" / "schema.sql"


@lru_cache(maxsize=1)
def connect() -> duckdb.DuckDBPyConnection:
    """Return the cached DuckDB connection, schema initialised."""
    path = os.getenv("DUCKDB_PATH", ".market.duckdb")
    con = duckdb.connect(path)
    con.execute(_SCHEMA.read_text())
    return con


def reset_cache() -> None:
    """Drop the cached connection (tests that switch DUCKDB_PATH call this)."""
    connect.cache_clear()


# ── writers (idempotent upserts) ───────────────────────────────────────────────

def upsert_bars(df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    con = connect()
    for (sym, tf), g in df.groupby(["sym", "tf"]):
        lo, hi = g["time"].min(), g["time"].max()
        con.execute("DELETE FROM bars WHERE sym=? AND tf=? AND time BETWEEN ? AND ?",
                    [sym, tf, lo, hi])
    con.register("_incoming_bars", df[list(_BARS_COLS)])
    con.execute("INSERT INTO bars SELECT * FROM _incoming_bars")
    con.unregister("_incoming_bars")
    return len(df)


def upsert_options(df: pd.DataFrame) -> int:
    if df is None or df.empty:
        return 0
    con = connect()
    df = df.copy()
    if "time" not in df.columns:
        df["time"] = pd.Timestamp.now()
    for col in ("delta", "gamma", "theta", "vega"):
        if col not in df.columns:
            df[col] = None
    und = df["underlying"].iloc[0]
    con.execute("DELETE FROM options WHERE underlying=?", [und])
    con.register("_incoming_opt", df[list(_OPT_COLS)])
    con.execute("INSERT INTO options SELECT * FROM _incoming_opt")
    con.unregister("_incoming_opt")
    return len(df)


# ── readers ─────────────────────────────────────────────────────────────────────

def read_bars(sym: str, tf: str, start: Optional[str] = None,
              end: Optional[str] = None) -> pd.DataFrame:
    con = connect()
    q = "SELECT * FROM bars WHERE sym=? AND tf=?"
    params: list = [sym.upper(), tf]
    if start:
        q += " AND time >= ?"
        params.append(pd.Timestamp(start))
    if end:
        q += " AND time <= ?"
        params.append(pd.Timestamp(end))
    q += " ORDER BY time"
    return con.execute(q, params).df()


def read_options(underlying: str, expiry: Optional[str] = None) -> pd.DataFrame:
    con = connect()
    q = "SELECT * FROM options WHERE underlying=?"
    params: list = [underlying.upper()]
    if expiry:
        q += " AND expiry=?"
        params.append(expiry)
    return con.execute(q + " ORDER BY strike, type", params).df()


_BARS_COLS = ("sym", "tf", "time", "open", "high", "low", "close", "volume")
_OPT_COLS = ("underlying", "expiry", "strike", "type", "time", "ltp", "oi", "iv",
             "volume", "bid", "ask", "delta", "gamma", "theta", "vega")
