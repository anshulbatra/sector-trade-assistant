"""
MarketDataProvider — THE SWAP SEAM.

Every data source (synthetic simulation, free yfinance+NSE, or a paid broker like
Zerodha Kite / Upstox) implements this one interface. The ingestion layer
(``data/ingest.py``) normalises whatever a provider returns into the DuckDB store,
and *all* downstream analytics read only from DuckDB. Swapping the provider
therefore touches nothing but the adapter — see README "Switching the data provider".

Contract (column names every provider must produce):
  get_ohlcv      → DataFrame[sym, tf, time, open, high, low, close, volume]
  get_quote      → Quote(sym, ltp, bid, ask, time)
  get_option_chain → DataFrame[underlying, expiry, strike, type, ltp, oi, iv,
                                volume, bid, ask]   (Greeks filled by analytics if absent)
  get_futures    → DataFrame[underlying, expiry, time, ltp, oi, basis]
  search_instruments → list[Instrument]
  stream         → optional live ticks (no-op on free/simulation providers)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional, Protocol, runtime_checkable

import pandas as pd

# Canonical timeframes, coarse → fine. The simulation/yfinance providers resample
# higher frames from base candles; the labels are stable across every provider.
TIMEFRAMES: tuple[str, ...] = ("1mo", "1wk", "1d", "1h", "15m", "5m", "1m")

# Canonical OHLCV / option-chain columns (the cross-provider contract).
OHLCV_COLUMNS: tuple[str, ...] = ("sym", "tf", "time", "open", "high", "low", "close", "volume")
OPTION_COLUMNS: tuple[str, ...] = (
    "underlying", "expiry", "strike", "type", "ltp", "oi", "iv", "volume", "bid", "ask",
)


@dataclass(frozen=True)
class Instrument:
    """A tradable symbol the assistant can analyse."""

    sym: str
    name: str
    exchange: str            # NSE | BSE | NASDAQ | ...
    segment: str             # equity | index | future | option
    lot_size: int = 1
    tick: float = 0.05
    token: Optional[str] = None      # broker instrument token/key (Phase 4)


@dataclass(frozen=True)
class Quote:
    """Latest snapshot for a symbol."""

    sym: str
    ltp: float
    bid: float = 0.0
    ask: float = 0.0
    time: Optional[datetime] = None


@runtime_checkable
class MarketDataProvider(Protocol):
    """The single interface every data source implements."""

    name: str

    def get_ohlcv(self, sym: str, tf: str, start: str, end: str) -> pd.DataFrame: ...

    def get_quote(self, sym: str) -> Quote: ...

    def get_option_chain(self, underlying: str, expiry: Optional[str] = None) -> pd.DataFrame: ...

    def get_futures(self, underlying: str, expiry: Optional[str] = None) -> pd.DataFrame: ...

    def search_instruments(self, query: str) -> list[Instrument]: ...

    def stream(self, syms: list[str], on_tick: Callable[[dict], None]) -> None:
        """Live tick stream. No-op on free/simulation providers (broker websocket only)."""
        raise NotImplementedError(f"{getattr(self, 'name', 'provider')} has no live stream")


# ── registry ──────────────────────────────────────────────────────────────────

_PROVIDERS: dict[str, Callable[[], MarketDataProvider]] = {}


def register(name: str) -> Callable[[Callable[[], MarketDataProvider]], Callable[[], MarketDataProvider]]:
    """Decorator: register a provider factory under *name* (the DATA_PROVIDER value)."""

    def deco(factory: Callable[[], MarketDataProvider]) -> Callable[[], MarketDataProvider]:
        _PROVIDERS[name] = factory
        return factory

    return deco


def available() -> list[str]:
    return sorted(_PROVIDERS)


def get_provider(name: Optional[str] = None) -> MarketDataProvider:
    """Instantiate the configured provider (defaults to $DATA_PROVIDER or 'simulation')."""
    import os

    key = (name or os.getenv("DATA_PROVIDER", "simulation")).lower()
    if key not in _PROVIDERS:
        # Import side-effect modules so their @register decorators run.
        from providers import simulation  # noqa: F401
        try:
            from providers import yfinance_nse  # noqa: F401
        except Exception:  # optional [live] deps not installed
            pass
    if key not in _PROVIDERS:
        raise ValueError(f"Unknown DATA_PROVIDER={key!r}. Available: {available()}")
    return _PROVIDERS[key]()
