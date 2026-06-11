"""
Free live-data provider — yfinance (OHLCV, global + Indian) + NSE public endpoints
(option chain / OI / futures). Phase 1 adapter.

Heavy/optional third-party imports (yfinance, nsepython) are done lazily *inside*
methods so this module imports cleanly even when the ``[live]`` extra isn't
installed — the offline test suite never touches the network. When data is missing
or an endpoint breaks (NSE's are unofficial and rate-limited), methods raise a clear
RuntimeError that the agent surfaces as a graceful "data unavailable" message.

To go beyond what's free (true intraday ticks, full option depth, exact margins),
swap DATA_PROVIDER to a broker — see README "Switching the data provider".
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import pandas as pd

from providers.base import Instrument, MarketDataProvider, Quote, register

# our tf label → yfinance interval
_TF_YF = {"1mo": "1mo", "1wk": "1wk", "1d": "1d", "1h": "60m",
          "15m": "15m", "5m": "5m", "1m": "1m"}

# index symbols Yahoo knows by special tickers
_INDEX_YF = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "SENSEX": "^BSESN"}


def _yf_symbol(sym: str) -> str:
    s = sym.strip().upper()
    if s in _INDEX_YF:
        return _INDEX_YF[s]
    if "." in s or s.startswith("^"):
        return s
    # Heuristic: bare alphabetic tickers that look Indian get .NS; US stays as-is.
    return s if s in {"AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "GOOGL"} else f"{s}.NS"


class YFinanceNSEProvider:
    """Free provider: yfinance for OHLCV/quote, NSE endpoints for options/futures."""

    name = "yfinance_nse"

    # ── OHLCV ────────────────────────────────────────────────────────────────
    def get_ohlcv(self, sym: str, tf: str, start: str, end: str) -> pd.DataFrame:
        if tf not in _TF_YF:
            raise ValueError(f"unknown timeframe {tf!r}")
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover - env dependent
            raise RuntimeError("yfinance not installed — run `uv pip install .[live]`") from exc

        raw = yf.download(_yf_symbol(sym), start=start, end=end, interval=_TF_YF[tf],
                          progress=False, auto_adjust=False)
        if raw is None or raw.empty:
            raise RuntimeError(f"no OHLCV from yfinance for {sym} {tf} {start}..{end}")
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw.rename(columns=str.lower).reset_index()
        raw = raw.rename(columns={"date": "time", "datetime": "time"})
        raw["sym"] = sym.upper()
        raw["tf"] = tf
        return raw[["sym", "tf", "time", "open", "high", "low", "close", "volume"]]

    # ── quote ────────────────────────────────────────────────────────────────
    def get_quote(self, sym: str) -> Quote:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("yfinance not installed — run `uv pip install .[live]`") from exc
        t = yf.Ticker(_yf_symbol(sym))
        fast = getattr(t, "fast_info", {}) or {}
        ltp = float(fast.get("last_price") or fast.get("lastPrice") or 0.0)
        if not ltp:
            hist = t.history(period="1d")
            if hist.empty:
                raise RuntimeError(f"no quote for {sym}")
            ltp = float(hist["Close"].iloc[-1])
        return Quote(sym=sym.upper(), ltp=round(ltp, 2),
                     bid=round(ltp * 0.9995, 2), ask=round(ltp * 1.0005, 2), time=datetime.now())

    # ── option chain (NSE, unofficial) ───────────────────────────────────────
    def get_option_chain(self, underlying: str, expiry: Optional[str] = None) -> pd.DataFrame:
        records = self._nse_option_records(underlying)
        rows = []
        for item in records:
            strike = item.get("strikePrice")
            exp = item.get("expiryDate")
            for typ, key in (("CE", "CE"), ("PE", "PE")):
                leg = item.get(key)
                if not leg:
                    continue
                rows.append({
                    "underlying": underlying.upper(), "expiry": exp, "strike": float(strike),
                    "type": typ, "ltp": float(leg.get("lastPrice", 0)),
                    "oi": int(leg.get("openInterest", 0)),
                    "iv": float(leg.get("impliedVolatility", 0)),
                    "volume": int(leg.get("totalTradedVolume", 0)),
                    "bid": float(leg.get("bidprice", 0)), "ask": float(leg.get("askPrice", 0)),
                })
        df = pd.DataFrame(rows)
        if df.empty:
            raise RuntimeError(f"no option chain from NSE for {underlying}")
        if expiry:
            df = df[df["expiry"] == expiry]
        return df

    def get_futures(self, underlying: str, expiry: Optional[str] = None) -> pd.DataFrame:
        spot = self.get_quote(underlying).ltp
        # NSE derivative quote endpoint is fragile; return spot-as-proxy with zero basis
        # and let the analytics flag it. Broker upgrade gives real futures OI/basis.
        return pd.DataFrame([{
            "underlying": underlying.upper(), "expiry": expiry or "",
            "time": datetime.now(), "ltp": spot, "oi": 0, "basis": 0.0,
        }])

    def search_instruments(self, query: str) -> list[Instrument]:
        q = query.strip().upper()
        seg = "index" if q in _INDEX_YF else "equity"
        return [Instrument(sym=q, name=q, exchange="NSE", segment=seg)]

    def get_fundamentals(self, sym: str) -> dict:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("yfinance not installed — run `uv pip install .[live]`") from exc
        info = yf.Ticker(_yf_symbol(sym)).info or {}
        if not info:
            return {}
        return {
            "symbol": sym.upper(),
            "price": info.get("currentPrice"),
            "eps": info.get("trailingEps"),
            "book_value_per_share": info.get("bookValue"),
            "eps_growth_pct": _pct(info.get("earningsGrowth")),
            "revenue_cagr_pct": _pct(info.get("revenueGrowth")),
            "roe": _pct(info.get("returnOnEquity")),
            "debt_to_equity": info.get("debtToEquity") and info["debtToEquity"] / 100.0,
            "dividend_yield": _pct(info.get("dividendYield")),
            "ebitda": info.get("ebitda"),
            "enterprise_value": info.get("enterpriseValue"),
        }

    # ── helpers ──────────────────────────────────────────────────────────────
    @staticmethod
    def _nse_option_records(underlying: str) -> list[dict]:
        try:
            from nsepython import nse_optionchain_scrapper
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("nsepython not installed — run `uv pip install .[live]`") from exc
        try:
            data = nse_optionchain_scrapper(underlying.upper())
            return data["records"]["data"]
        except Exception as exc:  # noqa: BLE001 - NSE endpoints break often
            raise RuntimeError(f"NSE option chain fetch failed for {underlying}: {exc}") from exc


def _pct(v: Optional[float]) -> Optional[float]:
    return round(v * 100, 2) if isinstance(v, (int, float)) else None


@register("yfinance_nse")
def _factory() -> MarketDataProvider:
    return YFinanceNSEProvider()
