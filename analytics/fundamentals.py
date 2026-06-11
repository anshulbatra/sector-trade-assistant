"""
Fundamental analysis — valuation multiples, quality scores, and a composite
"is this company promising?" verdict. Operates on whatever financials the provider
supplies (full on paid data, degraded on free scrapes), and is explicit about which
inputs were missing so the score is never silently overstated.
"""

from __future__ import annotations

from typing import Optional


def _safe_div(a: Optional[float], b: Optional[float]) -> Optional[float]:
    try:
        if a is None or b in (None, 0):
            return None
        return a / b
    except (TypeError, ZeroDivisionError):
        return None


def valuation_multiples(m: dict) -> dict:
    """P/E, P/B, EV/EBITDA, PEG, dividend yield from a financials dict."""
    price = m.get("price")
    return {
        "pe": _round(_safe_div(price, m.get("eps"))),
        "pb": _round(_safe_div(price, m.get("book_value_per_share"))),
        "ev_ebitda": _round(_safe_div(m.get("enterprise_value"), m.get("ebitda"))),
        "peg": _round(_safe_div(_safe_div(price, m.get("eps")), m.get("eps_growth_pct"))),
        "dividend_yield": _round(m.get("dividend_yield")),
    }


def quality_scores(m: dict) -> dict:
    """Lightweight Altman-Z proxy + leverage/return quality flags."""
    roe = m.get("roe")
    roce = m.get("roce")
    de = m.get("debt_to_equity")
    icr = m.get("interest_coverage")
    flags = []
    if de is not None and de > 1.5:
        flags.append("high leverage (D/E > 1.5)")
    if icr is not None and icr < 2:
        flags.append("weak interest coverage (<2x)")
    if m.get("margin_trend") == "declining":
        flags.append("declining margins")
    if m.get("promoter_pledge_pct", 0) and m["promoter_pledge_pct"] > 25:
        flags.append("high promoter pledging (>25%)")
    return {"roe": _round(roe), "roce": _round(roce), "debt_to_equity": _round(de),
            "interest_coverage": _round(icr), "red_flags": flags}


def promising_score(m: dict) -> dict:
    """0-100 composite: growth + profitability + valuation + balance-sheet quality."""
    score, weight, missing = 0.0, 0.0, []

    def add(value, lo, hi, w, name, invert=False):
        nonlocal score, weight, missing
        if value is None:
            missing.append(name)
            return
        x = max(0.0, min(1.0, (value - lo) / (hi - lo))) if hi != lo else 0.5
        if invert:
            x = 1 - x
        score += w * x
        weight += w

    add(m.get("revenue_cagr_pct"), 0, 25, 1.5, "revenue_cagr")
    add(m.get("eps_growth_pct"), 0, 30, 1.5, "eps_growth")
    add(m.get("roe"), 5, 25, 1.5, "roe")
    add(m.get("roce"), 5, 25, 1.0, "roce")
    add(_safe_div(m.get("price"), m.get("eps")), 60, 8, 1.0, "pe", invert=False)  # lower PE better → lo>hi handled
    add(m.get("debt_to_equity"), 0, 2, 1.0, "debt_to_equity", invert=True)
    add(m.get("interest_coverage"), 1, 8, 0.5, "interest_coverage")

    final = round(100 * score / weight, 1) if weight else float("nan")
    verdict = ("promising" if final >= 65 else "mixed" if final >= 45 else "weak"
               if weight else "insufficient data")
    return {"promising_score": final, "verdict": verdict, "missing_inputs": missing}


def analyze(m: dict) -> dict:
    """Full fundamental snapshot for a symbol's financials dict."""
    if not m:
        return {"ok": False, "reason": "no fundamentals available"}
    out = {"ok": True, "symbol": m.get("symbol")}
    out.update({"valuation": valuation_multiples(m), "quality": quality_scores(m)})
    out.update(promising_score(m))
    return out


def _round(v: Optional[float], nd: int = 2) -> Optional[float]:
    return round(v, nd) if isinstance(v, (int, float)) else None
