"""
Options analytics — deterministic, provider-agnostic.

Black-Scholes pricing + Greeks (no scipy: normal CDF via math.erf), implied vol,
IV rank/percentile, and a **selling-biased** strategy builder (the user prefers
option *selling*). Strategy economics — net credit, max profit/loss, breakevens,
probability-of-profit (POP), and a SPAN-lite margin estimate — are all computed
here so the LLM never invents an options number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd

OptType = Literal["C", "P"]
RISK_FREE = 0.065  # ~India 10y; affects pricing only marginally for short DTE


# ── Black-Scholes core ─────────────────────────────────────────────────────────

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1_d2(S: float, K: float, T: float, sigma: float, r: float = RISK_FREE):
    if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
        return None, None
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return d1, d1 - sigma * math.sqrt(T)


def bs_price(S: float, K: float, T: float, sigma: float, opt: OptType = "C",
             r: float = RISK_FREE) -> float:
    """Black-Scholes price of a European option."""
    d1, d2 = _d1_d2(S, K, T, sigma, r)
    if d1 is None:  # expired / degenerate → intrinsic
        return max(0.0, (S - K) if opt == "C" else (K - S))
    disc = math.exp(-r * T)
    if opt == "C":
        return S * _norm_cdf(d1) - K * disc * _norm_cdf(d2)
    return K * disc * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def greeks(S: float, K: float, T: float, sigma: float, opt: OptType = "C",
           r: float = RISK_FREE) -> dict[str, float]:
    """Per-share delta, gamma, theta (per day), vega (per 1 vol point)."""
    d1, d2 = _d1_d2(S, K, T, sigma, r)
    if d1 is None:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    disc = math.exp(-r * T)
    delta = _norm_cdf(d1) if opt == "C" else _norm_cdf(d1) - 1.0
    gamma = _norm_pdf(d1) / (S * sigma * math.sqrt(T))
    vega = S * _norm_pdf(d1) * math.sqrt(T) / 100.0
    term = -(S * _norm_pdf(d1) * sigma) / (2 * math.sqrt(T))
    if opt == "C":
        theta = (term - r * K * disc * _norm_cdf(d2)) / 365.0
    else:
        theta = (term + r * K * disc * _norm_cdf(-d2)) / 365.0
    return {"delta": round(delta, 4), "gamma": round(gamma, 6),
            "theta": round(theta, 4), "vega": round(vega, 4)}


def implied_vol(price: float, S: float, K: float, T: float, opt: OptType = "C",
                r: float = RISK_FREE) -> Optional[float]:
    """Implied volatility via bisection. Returns None if it can't bracket a root."""
    if price <= 0 or T <= 0:
        return None
    lo, hi = 1e-4, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        diff = bs_price(S, K, T, mid, opt, r) - price
        if abs(diff) < 1e-4:
            return round(mid, 4)
        if diff > 0:
            hi = mid
        else:
            lo = mid
    return round(0.5 * (lo + hi), 4)


# ── IV rank / percentile ───────────────────────────────────────────────────────

def iv_rank(current_iv: float, iv_history: list[float]) -> dict[str, float]:
    """IV rank (vs 52w hi/lo) and IV percentile (share of days below current)."""
    if not iv_history:
        return {"iv_rank": float("nan"), "iv_percentile": float("nan")}
    arr = np.asarray(iv_history, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    rank = 100.0 * (current_iv - lo) / (hi - lo) if hi > lo else 50.0
    pct = 100.0 * float((arr < current_iv).mean())
    return {"iv_rank": round(rank, 1), "iv_percentile": round(pct, 1)}


# ── strategy builder (selling-biased) ─────────────────────────────────────────

@dataclass
class Leg:
    type: OptType          # "C" or "P"
    strike: float
    action: Literal["sell", "buy"]
    premium: float
    qty: int = 1           # in lots


def _leg_payoff(leg: Leg, prices: np.ndarray) -> np.ndarray:
    intrinsic = np.maximum(prices - leg.strike, 0) if leg.type == "C" \
        else np.maximum(leg.strike - prices, 0)
    sign = 1 if leg.action == "buy" else -1
    # cash flow: premium received on sell, paid on buy; plus terminal intrinsic
    return sign * (intrinsic - leg.premium) * leg.qty


def payoff_curve(legs: list[Leg], lot_size: int, lo: float, hi: float, n: int = 241):
    prices = np.linspace(lo, hi, n)
    pnl = np.zeros_like(prices)
    for leg in legs:
        pnl += _leg_payoff(leg, prices)
    return prices, pnl * lot_size


def _net_credit(legs: list[Leg]) -> float:
    return sum((leg.premium if leg.action == "sell" else -leg.premium) * leg.qty for leg in legs)


def prob_of_profit(legs: list[Leg], lot_size: int, S: float, sigma: float, T: float) -> float:
    """POP = lognormal probability that terminal payoff > 0."""
    prices, pnl = payoff_curve(legs, lot_size, S * 0.5, S * 1.5, n=601)
    if T <= 0 or sigma <= 0:
        return float("nan")
    mu = math.log(S) + (RISK_FREE - 0.5 * sigma * sigma) * T
    sd = sigma * math.sqrt(T)
    dens = np.exp(-((np.log(prices) - mu) ** 2) / (2 * sd * sd)) / (prices * sd * math.sqrt(2 * math.pi))
    profit = pnl > 0
    dx = prices[1] - prices[0]
    pop = float(np.sum(dens[profit]) * dx)
    return round(max(0.0, min(1.0, pop)) * 100, 1)


def _summary(name: str, legs: list[Leg], lot_size: int, S: float, sigma: float,
             T: float, view: str) -> dict:
    credit = _net_credit(legs)
    prices, pnl = payoff_curve(legs, lot_size, S * 0.7, S * 1.3, n=601)
    max_profit = float(pnl.max())
    max_loss = float(pnl.min())
    # breakevens: sign changes of the payoff curve
    bes = [round(float(prices[i]), 2) for i in range(1, len(prices))
           if (pnl[i - 1] <= 0 < pnl[i]) or (pnl[i - 1] >= 0 > pnl[i])]
    # SPAN-lite margin: defined-risk → max loss; naked short → ~12% notional + premium
    defined = all(any(l2.action == "buy" and l2.type == leg.type for l2 in legs)
                  for leg in legs if leg.action == "sell")
    margin = abs(max_loss) if defined else round(0.12 * S * lot_size - credit * lot_size, 0)
    return {
        "strategy": name,
        "view": view,
        "legs": [vars(l) for l in legs],
        "net_credit": round(credit, 2),
        "net_credit_value": round(credit * lot_size, 2),
        "max_profit": round(max_profit, 2),
        "max_loss": round(max_loss, 2),
        "breakevens": sorted(set(bes)),
        "pop_pct": prob_of_profit(legs, lot_size, S, sigma, T),
        "margin_estimate": round(float(margin), 2),
        "defined_risk": defined,
        "note": "POP & margin are model estimates; exact margin needs a broker API.",
    }


def _nearest(chain: pd.DataFrame, typ: str, strike: float) -> Optional[pd.Series]:
    sub = chain[chain["type"] == typ]
    if sub.empty:
        return None
    idx = (sub["strike"] - strike).abs().idxmin()
    return sub.loc[idx]


def suggest_strategies(chain: pd.DataFrame, spot: float, lot_size: int, view: str = "neutral",
                       dte: int = 7, prefer_selling: bool = True) -> list[dict]:
    """
    Build candidate strategies for a directional *view*, biased toward SELLING
    (credit/theta) per the user's preference. view ∈ {neutral, bullish, bearish}.
    """
    if chain.empty:
        return []
    T = max(dte, 1) / 365.0
    step = float(np.median(np.diff(sorted(chain["strike"].unique())))) or 50.0
    atm = round(spot / step) * step
    iv_atm = float(chain[chain["type"] == "CE"]["iv"].median()) / 100.0 or 0.2

    def prem(typ: str, strike: float) -> Optional[float]:
        row = _nearest(chain, typ, strike)
        return float(row["ltp"]) if row is not None else None

    out: list[dict] = []
    otm = step  # short strikes one step OTM — real premium to sell, defined-risk wings beyond

    if view == "neutral" and prefer_selling:
        # Iron condor: sell OTM call + put, buy further wings (defined risk)
        sc, lp = atm + otm, atm - otm
        legs = [
            Leg("C", sc, "sell", prem("CE", sc) or 0),
            Leg("C", sc + 2 * step, "buy", prem("CE", sc + 2 * step) or 0),
            Leg("P", lp, "sell", prem("PE", lp) or 0),
            Leg("P", lp - 2 * step, "buy", prem("PE", lp - 2 * step) or 0),
        ]
        out.append(_summary("Iron Condor (sell wings)", legs, lot_size, spot, iv_atm, T, view))
        # Short strangle (naked, higher credit / undefined risk)
        legs2 = [Leg("C", sc, "sell", prem("CE", sc) or 0), Leg("P", lp, "sell", prem("PE", lp) or 0)]
        out.append(_summary("Short Strangle", legs2, lot_size, spot, iv_atm, T, view))

    elif view == "bullish":
        # Bull put spread: sell OTM put, buy lower put (credit, defined risk)
        sp = atm - otm
        legs = [Leg("P", sp, "sell", prem("PE", sp) or 0),
                Leg("P", sp - 2 * step, "buy", prem("PE", sp - 2 * step) or 0)]
        out.append(_summary("Bull Put Spread (credit)", legs, lot_size, spot, iv_atm, T, view))
        # Cash-secured put (selling), as an alternative
        out.append(_summary("Cash-Secured Put", [Leg("P", sp, "sell", prem("PE", sp) or 0)],
                            lot_size, spot, iv_atm, T, view))

    elif view == "bearish":
        # Bear call spread: sell OTM call, buy higher call (credit, defined risk)
        sc = atm + otm
        legs = [Leg("C", sc, "sell", prem("CE", sc) or 0),
                Leg("C", sc + 2 * step, "buy", prem("CE", sc + 2 * step) or 0)]
        out.append(_summary("Bear Call Spread (credit)", legs, lot_size, spot, iv_atm, T, view))

    if not prefer_selling and view in ("bullish", "bearish"):
        # Only when explicitly de-biased: a debit directional buy
        typ = "C" if view == "bullish" else "P"
        k = atm
        out.append(_summary(f"Long {('Call' if typ == 'C' else 'Put')} (debit)",
                            [Leg(typ, k, "buy", prem("CE" if typ == "C" else "PE", k) or 0)],
                            lot_size, spot, iv_atm, T, view))
    return out
