"""Technical indicators, support/resistance, entry logic, and confluence."""

import numpy as np
import pandas as pd

from analytics import technicals as ta


def _trend_df(n=300, slope=0.5, noise=0.2, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 + slope * np.arange(n) + rng.normal(0, noise, n).cumsum()
    high = close + np.abs(rng.normal(0, 0.5, n))
    low = close - np.abs(rng.normal(0, 0.5, n))
    return pd.DataFrame({
        "time": pd.date_range("2023-01-01", periods=n, freq="D"),
        "open": close, "high": high, "low": low, "close": close,
        "volume": rng.integers(1000, 5000, n),
    })


def test_rsi_bounds():
    df = _trend_df()
    r = ta.rsi(df["close"])
    assert r.between(0, 100).all()


def test_ema_tracks_price():
    df = _trend_df()
    e = ta.ema(df["close"], 20)
    assert abs(e.iloc[-1] - df["close"].iloc[-1]) < df["close"].iloc[-1] * 0.1


def test_analyze_uptrend_is_bullish():
    snap = ta.analyze(_trend_df(slope=0.6))
    assert snap["ok"]
    assert snap["trend"] in ("up", "strong_up")
    assert snap["bias"] > 0


def test_analyze_downtrend_is_bearish():
    snap = ta.analyze(_trend_df(slope=-0.6, seed=7))
    assert snap["trend"] in ("down", "strong_down")
    assert snap["bias"] < 0


def test_insufficient_history():
    snap = ta.analyze(_trend_df(n=10))
    assert not snap["ok"]


def test_pivot_points_math():
    p = ta.pivot_points(110, 90, 100)
    assert p["pivot"] == 100.0
    assert p["r1"] == 110.0 and p["s1"] == 90.0
    assert p["cpr_top"] >= p["cpr_bottom"]


def test_swing_levels_and_nearest():
    df = _trend_df()
    levels = ta.swing_levels(df)
    assert "support" in levels and "resistance" in levels
    near = ta.nearest_levels(float(df["close"].iloc[-1]), levels)
    assert "nearest_support" in near and "nearest_resistance" in near


def test_entry_logic_shape():
    snap = ta.analyze(_trend_df(slope=0.6))
    e = ta.entry_logic(snap)
    assert e["action"] in ("buy", "sell", "wait")
    if e["action"] != "wait":
        assert e["risk_reward"] is None or e["risk_reward"] > 0


def test_confluence_aggregates_sign():
    bull = {tf: ta.analyze(_trend_df(slope=0.6, seed=i)) for i, tf in enumerate(("1d", "1wk", "1mo"))}
    conf = ta.confluence(bull)
    assert conf["overall_bias"] > 0
    assert 0 <= conf["conviction"] <= 100
    assert "bullish" in conf["label"]
