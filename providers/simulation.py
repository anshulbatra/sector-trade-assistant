"""
Simulation provider — deterministic synthetic market data (the offline default).

Generates seeded OHLCV (geometric Brownian motion with a per-symbol drift/vol),
resamples higher timeframes, synthesises limited intraday history (mirroring how
*free* data is intraday-poor), and builds a plausible option chain with a volatility
smile. Everything is deterministic per symbol, so tests and demos are reproducible
with no network, no API key, and no broker — exactly the offline-first property the
sister tca-rag-app relies on.
"""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

from providers.base import Instrument, MarketDataProvider, Quote, register

# ── synthetic universe ────────────────────────────────────────────────────────
# base price, annual drift, annual vol, exchange, segment, lot size
_UNIVERSE: dict[str, dict] = {
    # Indian indices
    "NIFTY":      dict(price=23000, drift=0.12, vol=0.14, exch="NSE", seg="index", lot=50),
    "BANKNIFTY":  dict(price=49000, drift=0.13, vol=0.18, exch="NSE", seg="index", lot=15),
    "FINNIFTY":   dict(price=21000, drift=0.12, vol=0.17, exch="NSE", seg="index", lot=40),
    "SENSEX":     dict(price=76000, drift=0.11, vol=0.13, exch="BSE", seg="index", lot=10),
    # Indian equities
    "RELIANCE":   dict(price=2900,  drift=0.10, vol=0.24, exch="NSE", seg="equity", lot=250),
    "TCS":        dict(price=3900,  drift=0.09, vol=0.21, exch="NSE", seg="equity", lot=175),
    "INFY":       dict(price=1600,  drift=0.08, vol=0.23, exch="NSE", seg="equity", lot=400),
    "HDFCBANK":   dict(price=1650,  drift=0.10, vol=0.20, exch="NSE", seg="equity", lot=550),
    "TATAMOTORS": dict(price=950,   drift=0.22, vol=0.34, exch="NSE", seg="equity", lot=700),
    # US equities (global coverage)
    "AAPL":       dict(price=195,   drift=0.14, vol=0.26, exch="NASDAQ", seg="equity", lot=1),
    "NVDA":       dict(price=120,   drift=0.45, vol=0.45, exch="NASDAQ", seg="equity", lot=1),
    "TSLA":       dict(price=250,   drift=0.05, vol=0.50, exch="NASDAQ", seg="equity", lot=1),
}

_NAMES = {
    "NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank", "FINNIFTY": "Nifty Financial",
    "SENSEX": "BSE Sensex", "RELIANCE": "Reliance Industries", "TCS": "Tata Consultancy",
    "INFY": "Infosys", "HDFCBANK": "HDFC Bank", "TATAMOTORS": "Tata Motors",
    "AAPL": "Apple Inc", "NVDA": "NVIDIA Corp", "TSLA": "Tesla Inc",
}

_TF_PANDAS = {"1mo": "MS", "1wk": "W-MON", "1d": "B", "1h": "60min",
              "15m": "15min", "5m": "5min", "1m": "1min"}
_INTRADAY = {"1h", "15m", "5m", "1m"}
_BARS_PER_DAY = {"1h": 7, "15m": 25, "5m": 75, "1m": 375}  # NSE ~6.25h session


def _seed(sym: str) -> int:
    return int(hashlib.sha256(sym.encode()).hexdigest(), 16) % (2**32)


def _params(sym: str) -> dict:
    s = sym.upper()
    if s not in _UNIVERSE:
        # Unknown symbol → derive stable pseudo-params so the app still responds.
        rng = np.random.default_rng(_seed(s))
        return dict(price=float(rng.uniform(100, 3000)), drift=float(rng.uniform(0, 0.2)),
                    vol=float(rng.uniform(0.18, 0.4)), exch="NSE", seg="equity", lot=1)
    return _UNIVERSE[s]


def _ohlc_from_closes(times, closes, rng) -> pd.DataFrame:
    """Build OHLCV candles around a close series (deterministic intrabar wiggle)."""
    closes = np.asarray(closes, dtype=float)
    opens = np.empty_like(closes)
    opens[0] = closes[0] * (1 + rng.normal(0, 0.001))
    opens[1:] = closes[:-1]
    body_hi = np.maximum(opens, closes)
    body_lo = np.minimum(opens, closes)
    wick = np.abs(rng.normal(0, 0.004, size=closes.shape)) + 0.0005
    highs = body_hi * (1 + wick)
    lows = body_lo * (1 - wick)
    vol = rng.integers(50_000, 500_000, size=closes.shape)
    return pd.DataFrame({
        "time": pd.to_datetime(times), "open": opens, "high": highs,
        "low": lows, "close": closes, "volume": vol,
    })


def _daily(sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Seeded daily GBM candles for [start, end]."""
    p = _params(sym)
    days = pd.bdate_range(start=start, end=end)
    if len(days) == 0:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
    rng = np.random.default_rng(_seed(sym))
    dt = 1 / 252
    mu, sig = p["drift"], p["vol"]
    shocks = rng.normal((mu - 0.5 * sig**2) * dt, sig * math.sqrt(dt), size=len(days))
    closes = p["price"] * np.exp(np.cumsum(shocks))
    return _ohlc_from_closes(days, closes, rng)


class SimulationProvider:
    """Deterministic synthetic provider implementing MarketDataProvider."""

    name = "simulation"

    # ── OHLCV ────────────────────────────────────────────────────────────────
    def get_ohlcv(self, sym: str, tf: str, start: str, end: str) -> pd.DataFrame:
        if tf not in _TF_PANDAS:
            raise ValueError(f"unknown timeframe {tf!r}")
        s, e = pd.Timestamp(start), pd.Timestamp(end)

        if tf in _INTRADAY:
            df = self._intraday(sym, tf, s, e)
        elif tf == "1d":
            df = _daily(sym, s, e)
        else:  # 1wk / 1mo → resample daily
            daily = _daily(sym, s, e).set_index("time")
            df = (daily.resample(_TF_PANDAS[tf])
                  .agg({"open": "first", "high": "max", "low": "min",
                        "close": "last", "volume": "sum"})
                  .dropna().reset_index())

        df.insert(0, "tf", tf)
        df.insert(0, "sym", sym.upper())
        return df[["sym", "tf", "time", "open", "high", "low", "close", "volume"]]

    def _intraday(self, sym: str, tf: str, s: pd.Timestamp, e: pd.Timestamp) -> pd.DataFrame:
        # Free-data realism: only the most recent ~30 sessions of intraday exist.
        window_days = min(30, _BARS_PER_DAY[tf] and 30)
        daily = _daily(sym, e - pd.Timedelta(days=window_days * 2), e)
        if daily.empty:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
        daily = daily.tail(window_days)
        rng = np.random.default_rng(_seed(sym) + hash(tf) % 1000)
        n = _BARS_PER_DAY[tf]
        times, closes = [], []
        prev_close = float(daily.iloc[0]["open"])
        for _, day in daily.iterrows():
            day_open = pd.Timestamp(day["time"]).normalize() + pd.Timedelta(hours=9, minutes=15)
            target = float(day["close"])
            # random walk from prev_close to the day's close
            steps = rng.normal(0, day["close"] * 0.0008, size=n)
            path = prev_close + np.cumsum(steps)
            path += np.linspace(0, target - path[-1], n)  # pin the close
            for i in range(n):
                times.append(day_open + i * _bar_delta(tf))
                closes.append(float(path[i]))
            prev_close = target
        out = _ohlc_from_closes(times, closes, rng)
        return out[(out["time"] >= s) & (out["time"] <= e)] if (e - s).days < window_days else out

    # ── quote ────────────────────────────────────────────────────────────────
    def get_quote(self, sym: str) -> Quote:
        end = pd.Timestamp.today().normalize()
        daily = _daily(sym, end - pd.Timedelta(days=10), end)
        ltp = float(daily.iloc[-1]["close"]) if not daily.empty else _params(sym)["price"]
        spread = ltp * 0.0005
        return Quote(sym=sym.upper(), ltp=round(ltp, 2),
                     bid=round(ltp - spread, 2), ask=round(ltp + spread, 2),
                     time=datetime.now())

    # ── option chain (with a volatility smile) ───────────────────────────────
    def get_option_chain(self, underlying: str, expiry: Optional[str] = None) -> pd.DataFrame:
        from analytics.options import bs_price  # local import avoids cycle at import time

        spot = self.get_quote(underlying).ltp
        p = _params(underlying)
        step = _strike_step(spot)
        atm = round(spot / step) * step
        strikes = [atm + i * step for i in range(-10, 11)]
        exp = pd.Timestamp(expiry) if expiry else _next_weekly_expiry()
        dte = max((exp.normalize() - pd.Timestamp.today().normalize()).days, 1)
        t = dte / 365.0
        rng = np.random.default_rng(_seed(underlying) + 7)
        base_iv = p["vol"]

        rows = []
        for k in strikes:
            moneyness = (k - spot) / spot
            iv = base_iv * (1 + 1.8 * moneyness**2)  # smile: richer wings
            for typ in ("CE", "PE"):
                ltp = bs_price(spot, k, t, iv, "C" if typ == "CE" else "P")
                oi = int(max(0, rng.normal(60_000, 25_000)) * math.exp(-8 * moneyness**2))
                rows.append({
                    "underlying": underlying.upper(), "expiry": exp.date().isoformat(),
                    "strike": float(k), "type": typ, "ltp": round(float(ltp), 2),
                    "oi": oi, "iv": round(float(iv) * 100, 2),
                    "volume": int(oi * rng.uniform(0.2, 0.8)),
                    "bid": round(float(ltp) * 0.99, 2), "ask": round(float(ltp) * 1.01, 2),
                })
        return pd.DataFrame(rows)

    # ── futures ──────────────────────────────────────────────────────────────
    def get_futures(self, underlying: str, expiry: Optional[str] = None) -> pd.DataFrame:
        spot = self.get_quote(underlying).ltp
        exp = pd.Timestamp(expiry) if expiry else _next_monthly_expiry()
        dte = max((exp.normalize() - pd.Timestamp.today().normalize()).days, 1)
        carry = 0.07 * dte / 365.0  # cost of carry → futures premium
        fut = spot * (1 + carry)
        rng = np.random.default_rng(_seed(underlying) + 11)
        return pd.DataFrame([{
            "underlying": underlying.upper(), "expiry": exp.date().isoformat(),
            "time": datetime.now(), "ltp": round(fut, 2),
            "oi": int(rng.uniform(2e6, 1e7)), "basis": round(fut - spot, 2),
        }])

    # ── fundamentals (synthetic but deterministic) ───────────────────────────
    def get_fundamentals(self, sym: str) -> dict:
        s = sym.upper()
        if s in _UNIVERSE and _UNIVERSE[s]["seg"] == "index":
            return {}  # indices have no company fundamentals
        rng = np.random.default_rng(_seed(s) + 99)
        price = self.get_quote(sym).ltp
        eps = price / float(rng.uniform(12, 45))      # implied P/E 12–45
        return {
            "symbol": s, "price": round(price, 2), "eps": round(eps, 2),
            "book_value_per_share": round(price / float(rng.uniform(2, 8)), 2),
            "eps_growth_pct": round(float(rng.uniform(-5, 30)), 1),
            "revenue_cagr_pct": round(float(rng.uniform(2, 28)), 1),
            "roe": round(float(rng.uniform(8, 26)), 1),
            "roce": round(float(rng.uniform(9, 28)), 1),
            "debt_to_equity": round(float(rng.uniform(0.1, 1.8)), 2),
            "interest_coverage": round(float(rng.uniform(1.5, 12)), 1),
            "dividend_yield": round(float(rng.uniform(0, 2.5)), 2),
            "promoter_pledge_pct": round(float(rng.choice([0, 0, 0, 12, 30])), 1),
            "margin_trend": str(rng.choice(["improving", "stable", "declining"])),
            "ebitda": round(price * float(rng.uniform(3, 9)), 0),
            "enterprise_value": round(price * float(rng.uniform(15, 40)), 0),
        }

    # ── instruments ──────────────────────────────────────────────────────────
    def search_instruments(self, query: str) -> list[Instrument]:
        q = query.strip().upper()
        out = []
        for sym, p in _UNIVERSE.items():
            if q in sym or q in _NAMES.get(sym, "").upper():
                out.append(Instrument(sym=sym, name=_NAMES.get(sym, sym), exchange=p["exch"],
                                      segment=p["seg"], lot_size=p["lot"]))
        return out


def _bar_delta(tf: str) -> pd.Timedelta:
    return {"1h": pd.Timedelta(hours=1), "15m": pd.Timedelta(minutes=15),
            "5m": pd.Timedelta(minutes=5), "1m": pd.Timedelta(minutes=1)}[tf]


def _strike_step(spot: float) -> float:
    if spot >= 20000:
        return 100.0
    if spot >= 2000:
        return 50.0
    if spot >= 500:
        return 10.0
    return 5.0


def _next_weekly_expiry(today: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    d = (today or pd.Timestamp.today()).normalize()
    # NSE weekly index expiry ~ Thursday (weekday 3)
    return d + pd.Timedelta(days=(3 - d.weekday()) % 7 or 7)


def _next_monthly_expiry(today: Optional[pd.Timestamp] = None) -> pd.Timestamp:
    d = (today or pd.Timestamp.today()).normalize()
    last = (d + pd.offsets.MonthEnd(0))
    while last.weekday() != 3:  # last Thursday
        last -= pd.Timedelta(days=1)
    return last if last >= d else _next_monthly_expiry(d + pd.offsets.MonthBegin(1))


@register("simulation")
def _factory() -> MarketDataProvider:
    return SimulationProvider()
