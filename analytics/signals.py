"""
Decision / signal engine — fuses technical confluence, fundamentals, sector/event
context, and options positioning into one explainable recommendation, plus
risk-first position sizing. Every number is derived here; the rationale cites the
inputs so the advice is auditable (and always carries a not-financial-advice flag).
"""

from __future__ import annotations

import os
from typing import Optional


def position_size(entry: float, stop: float, lot_size: int = 1,
                  capital: Optional[float] = None, risk_pct: Optional[float] = None) -> dict:
    """Risk-based sizing: never risk more than risk_pct of capital on the stop distance."""
    capital = capital if capital is not None else float(os.getenv("ACCOUNT_CAPITAL", "1000000"))
    risk_pct = risk_pct if risk_pct is not None else float(os.getenv("RISK_PER_TRADE_PCT", "1.0"))
    risk_amount = capital * risk_pct / 100.0
    per_unit_risk = abs(entry - stop)
    if per_unit_risk <= 0:
        return {"error": "stop must differ from entry"}
    units = int(risk_amount // per_unit_risk)
    lots = max(0, units // lot_size) if lot_size > 1 else units
    qty = lots * lot_size if lot_size > 1 else units
    return {
        "capital": capital, "risk_pct": risk_pct, "risk_amount": round(risk_amount, 2),
        "per_unit_risk": round(per_unit_risk, 2), "qty": qty, "lots": lots,
        "deployed": round(qty * entry, 2),
    }


def fuse(confluence: dict, fundamentals: Optional[dict] = None,
         sector: Optional[dict] = None, options: Optional[dict] = None,
         intent: str = "delivery") -> dict:
    """
    Combine signals into a recommendation. Weights:
      technical 0.45 · fundamentals 0.25 · sector/event 0.20 · options positioning 0.10
    Components absent (e.g. fundamentals for an index) are renormalised out.
    """
    parts: list[tuple[float, float, str]] = []  # (weight, score[-1..1], note)

    tech = confluence.get("overall_bias", 0.0)
    parts.append((0.45, tech, f"technical confluence {confluence.get('label', '?')} "
                              f"(conviction {confluence.get('conviction', 0)})"))

    if fundamentals and fundamentals.get("ok"):
        fscore = (fundamentals.get("promising_score", 50) - 50) / 50.0  # 0..100 → -1..1
        parts.append((0.25, fscore, f"fundamentals score {fundamentals.get('promising_score')}/100"))

    if sector and "score" in sector:
        parts.append((0.20, float(sector["score"]), f"sector/event tilt {sector.get('label', '')}"))

    if options and "skew" in options:
        parts.append((0.10, float(options["skew"]), "options positioning (PCR/OI skew)"))

    wsum = sum(w for w, _, _ in parts)
    composite = sum(w * s for w, s, _ in parts) / wsum if wsum else 0.0
    direction = ("buy" if composite > 0.15 else "sell" if composite < -0.15 else "neutral")
    conviction = int(round(min(100, abs(composite) * 100 + 0.3 * confluence.get("conviction", 0))))

    return {
        "intent": intent,
        "direction": direction,
        "composite_score": round(composite, 2),
        "conviction": conviction,
        "rationale": [note for _, _, note in parts],
        "disclaimer": "Decision-support only — not financial advice. Validate and risk-manage.",
    }
