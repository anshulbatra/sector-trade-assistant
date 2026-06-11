"""
Chart builders (Plotly) for the UI — candlesticks with EMA + support/resistance
overlays, and option-strategy payoff diagrams. Plotly is imported lazily so the
analytics/test layers don't depend on it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analytics import options as opt
from analytics import technicals as ta


def candlestick(bars: list[dict[str, Any]], levels: dict[str, list[float]],
                symbol: str, tf: str):
    """Candlestick chart with EMA20/50/200 and support/resistance lines."""
    import plotly.graph_objects as go

    df = pd.DataFrame(bars)
    if df.empty:
        return go.Figure()
    df["time"] = pd.to_datetime(df["time"])
    fig = go.Figure(go.Candlestick(
        x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name=symbol))

    close = df["close"]
    for n, color in ((20, "#2ca02c"), (50, "#ff7f0e"), (200, "#d62728")):
        if len(close) >= n:
            fig.add_trace(go.Scatter(x=df["time"], y=ta.ema(close, n), mode="lines",
                                     name=f"EMA{n}", line=dict(width=1, color=color)))

    for r in levels.get("resistance", []):
        fig.add_hline(y=r, line=dict(color="rgba(214,39,40,0.4)", dash="dot"))
    for s in levels.get("support", []):
        fig.add_hline(y=s, line=dict(color="rgba(44,160,44,0.4)", dash="dot"))

    fig.update_layout(title=f"{symbol} · {tf}", xaxis_rangeslider_visible=False,
                      height=520, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def payoff(strategy: dict[str, Any], spot: float, lot_size: int = 1):
    """Payoff-at-expiry diagram for a strategy dict from analytics.options."""
    import plotly.graph_objects as go

    legs = [opt.Leg(**{k: v for k, v in leg.items()}) for leg in strategy["legs"]]
    prices, pnl = opt.payoff_curve(legs, lot_size, spot * 0.85, spot * 1.15, n=241)
    fig = go.Figure(go.Scatter(x=prices, y=pnl, mode="lines", name="P&L",
                               line=dict(color="#1f77b4")))
    fig.add_hline(y=0, line=dict(color="gray", width=1))
    fig.add_vline(x=spot, line=dict(color="gray", dash="dot"))
    for be in strategy.get("breakevens", []):
        fig.add_vline(x=be, line=dict(color="orange", dash="dash"))
    fig.add_traces(go.Scatter(x=prices, y=np.where(pnl >= 0, pnl, np.nan), mode="lines",
                              fill="tozeroy", line=dict(width=0), fillcolor="rgba(44,160,44,0.2)",
                              showlegend=False))
    fig.update_layout(title=f"{strategy['strategy']} payoff (POP {strategy.get('pop_pct')}%)",
                      xaxis_title="Underlying at expiry", yaxis_title="P&L",
                      height=420, margin=dict(l=10, r=10, t=40, b=10))
    return fig
