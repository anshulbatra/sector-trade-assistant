"""Black-Scholes, Greeks, implied vol, payoff, and selling-biased strategy builder."""

import math

import pandas as pd

from analytics import options as opt


def test_put_call_parity():
    S, K, T, sig = 100, 100, 0.5, 0.25
    c = opt.bs_price(S, K, T, sig, "C")
    p = opt.bs_price(S, K, T, sig, "P")
    # C - P == S - K e^{-rT}
    assert math.isclose(c - p, S - K * math.exp(-opt.RISK_FREE * T), abs_tol=1e-6)


def test_greeks_delta_ranges():
    call = opt.greeks(100, 100, 0.5, 0.25, "C")
    put = opt.greeks(100, 100, 0.5, 0.25, "P")
    assert 0 < call["delta"] < 1
    assert -1 < put["delta"] < 0
    assert call["gamma"] > 0 and call["vega"] > 0


def test_implied_vol_recovers_sigma():
    price = opt.bs_price(100, 105, 0.3, 0.32, "C")
    iv = opt.implied_vol(price, 100, 105, 0.3, "C")
    assert abs(iv - 0.32) < 0.01


def test_iv_rank():
    out = opt.iv_rank(0.30, [0.10, 0.20, 0.30, 0.40, 0.50])
    assert out["iv_rank"] == 50.0
    assert 0 <= out["iv_percentile"] <= 100


def test_long_call_payoff_shape():
    legs = [opt.Leg("C", 100, "buy", 5)]
    prices, pnl = opt.payoff_curve(legs, lot_size=1, lo=80, hi=120)
    assert pnl[0] < 0                       # loss below strike (premium paid)
    assert pnl[-1] > pnl[0]                  # rises with price
    assert math.isclose(pnl.min(), -5, abs_tol=1e-6)


def test_credit_spread_is_credit_and_defined():
    chain = _toy_chain(spot=100)
    strats = opt.suggest_strategies(chain, spot=100, lot_size=1, view="bullish", dte=7)
    assert strats
    bp = next(s for s in strats if "Bull Put" in s["strategy"])
    assert bp["net_credit"] > 0            # selling collects credit
    assert bp["defined_risk"] is True
    assert 0 <= bp["pop_pct"] <= 100


def test_neutral_prefers_selling():
    chain = _toy_chain(spot=100)
    strats = opt.suggest_strategies(chain, spot=100, lot_size=1, view="neutral", dte=7)
    names = [s["strategy"] for s in strats]
    assert any("Condor" in n for n in names)
    assert all(s["net_credit"] > 0 for s in strats)  # all selling structures


def _toy_chain(spot=100, step=5):
    rows = []
    for i in range(-6, 7):
        k = spot + i * step
        for typ in ("CE", "PE"):
            o = "C" if typ == "CE" else "P"
            ltp = opt.bs_price(spot, k, 7 / 365, 0.25, o)
            rows.append({"underlying": "TOY", "expiry": "2026-01-01", "strike": float(k),
                         "type": typ, "ltp": round(ltp, 2), "oi": 1000, "iv": 25.0,
                         "volume": 100, "bid": ltp * 0.99, "ask": ltp * 1.01})
    return pd.DataFrame(rows)
