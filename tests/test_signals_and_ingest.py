"""Position sizing, decision fusion, and the provider→DuckDB→read round-trip."""

from analytics import fundamentals as fa
from analytics import signals
from data import ingest
from utils import db


def test_position_size_respects_risk():
    out = signals.position_size(entry=100, stop=98, lot_size=1, capital=1_000_000, risk_pct=1.0)
    assert out["risk_amount"] == 10_000      # 1% of 1,000,000
    assert out["per_unit_risk"] == 2.0
    assert out["qty"] == 5000                # 10,000 / 2


def test_position_size_lots():
    out = signals.position_size(entry=500, stop=490, lot_size=50, capital=1_000_000, risk_pct=1.0)
    # risk 10,000 / 10 per unit = 1000 units → 20 lots of 50
    assert out["lots"] == 20 and out["qty"] == 1000


def test_fuse_bullish():
    confl = {"overall_bias": 0.6, "conviction": 70, "label": "strong bullish"}
    d = signals.fuse(confl, intent="delivery")
    assert d["direction"] == "buy"
    assert d["conviction"] > 0
    assert d["disclaimer"]


def test_fuse_bearish_with_weak_fundamentals():
    confl = {"overall_bias": -0.5, "conviction": 60, "label": "strong bearish"}
    fund = {"ok": True, "promising_score": 30}
    d = signals.fuse(confl, fundamentals=fund, intent="delivery")
    assert d["direction"] == "sell"


def test_ingest_round_trip_through_duckdb():
    df = ingest.ensure_bars("NIFTY", "1d")
    assert len(df) >= 30
    # second call is served from DuckDB (no re-fetch needed)
    again = db.read_bars("NIFTY", "1d")
    assert len(again) == len(df)


def test_ingest_option_chain_fills_greeks():
    chain = ingest.ensure_option_chain("BANKNIFTY")
    assert not chain.empty
    assert {"delta", "gamma", "theta", "vega"} <= set(chain.columns)
    assert chain["delta"].abs().sum() > 0     # Greeks were computed


def test_fundamentals_score():
    raw = ingest.get_fundamentals("RELIANCE")
    assert raw                                # simulation provides synthetic fundamentals
    analysis = fa.analyze(raw)
    assert analysis["ok"]
    assert 0 <= analysis["promising_score"] <= 100
    assert analysis["verdict"] in ("promising", "mixed", "weak", "insufficient data")
