"""
Technical analysis engine — deterministic indicators, support/resistance, and
multi-timeframe confluence. Pure pandas/numpy so it computes identically in tests
and in production with no optional dependency. (pandas-ta/TA-Lib can be layered in
later, but the core signals the agent quotes are defined and validated here.)

Every function takes an OHLCV DataFrame with columns
[time, open, high, low, close, volume] (the cross-provider contract) and returns
exact values — the LLM narrates these, it does not compute them.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

# Higher timeframes carry more weight in the confluence score.
TF_WEIGHT = {"1mo": 5, "1wk": 4, "1d": 3, "1h": 2, "15m": 1.5, "5m": 1, "1m": 0.5}


# ── indicators ─────────────────────────────────────────────────────────────────

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return line, sig, line - sig


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std()
    return mid - k * sd, mid, mid + k * sd


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = atr(df, n)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / tr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / tr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    return (tp * df["volume"]).cumsum() / df["volume"].cumsum().replace(0, np.nan)


# ── support / resistance ────────────────────────────────────────────────────────

def swing_levels(df: pd.DataFrame, window: int = 5) -> dict[str, list[float]]:
    """Recent swing highs (resistance) and swing lows (support)."""
    highs, lows = df["high"].values, df["low"].values
    res, sup = [], []
    for i in range(window, len(df) - window):
        if highs[i] == max(highs[i - window:i + window + 1]):
            res.append(round(float(highs[i]), 2))
        if lows[i] == min(lows[i - window:i + window + 1]):
            sup.append(round(float(lows[i]), 2))
    # keep the most recent, de-duplicated, nearest-to-price levels
    return {"resistance": sorted(set(res))[-6:], "support": sorted(set(sup))[:6]}


def pivot_points(prev_high: float, prev_low: float, prev_close: float) -> dict[str, float]:
    """Classic floor pivots + CPR (Central Pivot Range) — popular for India intraday."""
    p = (prev_high + prev_low + prev_close) / 3
    bc = (prev_high + prev_low) / 2
    tc = 2 * p - bc
    return {
        "pivot": round(p, 2), "r1": round(2 * p - prev_low, 2), "s1": round(2 * p - prev_high, 2),
        "r2": round(p + (prev_high - prev_low), 2), "s2": round(p - (prev_high - prev_low), 2),
        "cpr_top": round(max(bc, tc), 2), "cpr_bottom": round(min(bc, tc), 2),
    }


def nearest_levels(price: float, levels: dict[str, list[float]]) -> dict[str, Optional[float]]:
    res = [r for r in levels.get("resistance", []) if r > price]
    sup = [s for s in levels.get("support", []) if s < price]
    return {"nearest_resistance": min(res) if res else None,
            "nearest_support": max(sup) if sup else None}


# ── per-timeframe analysis ──────────────────────────────────────────────────────

def analyze(df: pd.DataFrame) -> dict:
    """Indicator snapshot + a bias score in [-1, 1] for a single timeframe."""
    if df is None or len(df) < 30:
        return {"ok": False, "reason": "insufficient history"}
    close = df["close"]
    last = float(close.iloc[-1])
    e20, e50, e200 = ema(close, 20), ema(close, 50), ema(close, 200)
    r = float(rsi(close).iloc[-1])
    _, _, hist = macd(close)
    macd_hist = float(hist.iloc[-1])
    adx_v = float(adx(df).iloc[-1])
    a = float(atr(df).iloc[-1])
    levels = swing_levels(df)
    near = nearest_levels(last, levels)

    # trend: EMA stack alignment
    e20v, e50v, e200v = float(e20.iloc[-1]), float(e50.iloc[-1]), float(e200.iloc[-1])
    if last > e20v > e50v > e200v:
        trend, t_score = "strong_up", 1.0
    elif last > e50v and e20v > e50v:
        trend, t_score = "up", 0.5
    elif last < e20v < e50v < e200v:
        trend, t_score = "strong_down", -1.0
    elif last < e50v and e20v < e50v:
        trend, t_score = "down", -0.5
    else:
        trend, t_score = "sideways", 0.0

    # momentum: RSI + MACD histogram
    m_score = 0.0
    m_score += 0.5 if r > 55 else (-0.5 if r < 45 else 0.0)
    m_score += 0.5 if macd_hist > 0 else -0.5
    bias = float(np.clip(0.6 * t_score + 0.4 * m_score, -1, 1))

    return {
        "ok": True, "last": round(last, 2),
        "ema20": round(e20v, 2), "ema50": round(e50v, 2), "ema200": round(e200v, 2),
        "rsi": round(r, 1), "macd_hist": round(macd_hist, 3), "adx": round(adx_v, 1),
        "atr": round(a, 2), "trend": trend, "bias": round(bias, 2),
        "levels": levels, **near,
    }


def entry_logic(snapshot: dict) -> dict:
    """
    Buy-on-support-bounce vs buy-on-resistance-break (the user's explicit ask),
    using the per-timeframe snapshot. ATR-based stop & 1.5R target.
    """
    if not snapshot.get("ok"):
        return {"action": "wait", "reason": snapshot.get("reason", "no data")}
    price = snapshot["last"]
    atr_v = snapshot["atr"]
    sup = snapshot.get("nearest_support")
    res = snapshot.get("nearest_resistance")
    bias = snapshot["bias"]

    near_sup = sup is not None and abs(price - sup) <= 0.5 * atr_v
    break_res = res is not None and price >= res - 0.1 * atr_v and bias > 0

    if break_res:
        stop = round(res - 1.0 * atr_v, 2)
        return _trade("buy", "resistance_break", price, stop, atr_v,
                      f"price breaking resistance {res} with positive bias")
    if near_sup and bias >= 0:
        stop = round(sup - 1.0 * atr_v, 2)
        return _trade("buy", "support_bounce", price, stop, atr_v,
                      f"price testing support {sup}; favour a bounce entry")
    if bias <= -0.5 and res is not None and abs(price - res) <= 0.5 * atr_v:
        stop = round(res + 1.0 * atr_v, 2)
        return _trade("sell", "resistance_reject", price, stop, atr_v,
                      f"price rejecting resistance {res} with negative bias")
    return {"action": "wait", "reason": "no clean support/resistance setup right now"}


def _trade(side: str, kind: str, entry: float, stop: float, atr_v: float, why: str) -> dict:
    risk = abs(entry - stop)
    target = round(entry + (1.5 * risk if side == "buy" else -1.5 * risk), 2)
    rr = round(abs(target - entry) / risk, 2) if risk else None
    return {"action": side, "setup": kind, "entry": round(entry, 2), "stop": stop,
            "target": target, "risk_reward": rr, "reason": why}


# ── multi-timeframe confluence ──────────────────────────────────────────────────

def confluence(per_tf: dict[str, dict]) -> dict:
    """Aggregate per-timeframe biases into one weighted bias + conviction (0-100)."""
    num = den = 0.0
    contributing = []
    for tf, snap in per_tf.items():
        if not snap.get("ok"):
            continue
        w = TF_WEIGHT.get(tf, 1)
        num += w * snap["bias"]
        den += w
        contributing.append({"tf": tf, "trend": snap["trend"], "bias": snap["bias"]})
    if den == 0:
        return {"overall_bias": 0.0, "conviction": 0, "label": "no-data", "timeframes": []}
    overall = num / den
    label = ("strong bullish" if overall > 0.5 else "bullish" if overall > 0.15
             else "strong bearish" if overall < -0.5 else "bearish" if overall < -0.15
             else "neutral / mixed")
    # conviction: agreement across timeframes (how aligned the signs are)
    signs = [np.sign(c["bias"]) for c in contributing if c["bias"] != 0]
    agree = abs(sum(signs)) / len(signs) if signs else 0
    conviction = int(round(100 * (0.5 * abs(overall) + 0.5 * agree)))
    return {"overall_bias": round(overall, 2), "conviction": conviction,
            "label": label, "timeframes": contributing}
