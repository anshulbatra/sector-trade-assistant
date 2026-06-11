"""
Deterministic markdown formatters for tool outputs. Numbers are formatted HERE, not
by the LLM, so what the user sees is exactly what the analytics produced.
"""

from __future__ import annotations

from typing import Any

_DISCLAIMER = "_Decision-support research only — not financial advice._"


def format_scan(sym: str, per_tf: dict[str, dict], confluence: dict, entry: dict) -> str:
    head = f"### 📈 {sym} — multi-timeframe scan\n"
    rows = ["| TF | Trend | Last | RSI | ADX | Bias |", "|---|---|---|---|---|---|"]
    for tf, s in per_tf.items():
        if not s.get("ok"):
            rows.append(f"| {tf} | — | — | — | — | n/a |")
            continue
        rows.append(f"| {tf} | {s['trend']} | {s['last']} | {s['rsi']} | {s['adx']} | {s['bias']:+.2f} |")
    conf = (f"\n**Confluence:** {confluence['label']} "
            f"(bias {confluence['overall_bias']:+.2f}, conviction {confluence['conviction']}/100)")
    if entry.get("action") == "wait":
        setup = f"\n**Setup:** wait — {entry.get('reason', '')}"
    else:
        setup = (f"\n**Setup:** {entry['action'].upper()} on {entry['setup']} · "
                 f"entry {entry['entry']} · stop {entry['stop']} · target {entry['target']} · "
                 f"R:R {entry['risk_reward']}\n_{entry['reason']}_")
    return head + "\n".join(rows) + conf + setup + "\n\n" + _DISCLAIMER


def format_options(underlying: str, spot: float, stats: dict, strategies: list[dict]) -> str:
    head = (f"### 🎯 {underlying} — options analysis (spot {spot})\n"
            f"ATM IV ≈ {stats.get('atm_iv', '?')}% · IV rank {stats.get('iv_rank', '?')} · "
            f"PCR {stats.get('pcr', '?')} · Max pain {stats.get('max_pain', '?')}\n")
    if not strategies:
        return head + "\n> No suitable strategy for the requested view.\n\n" + _DISCLAIMER
    rows = ["| Strategy | Net credit | Max profit | Max loss | Breakevens | POP | Margin~ |",
            "|---|---|---|---|---|---|---|"]
    for s in strategies:
        rows.append(f"| {s['strategy']} | {s['net_credit']:+.2f} | {s['max_profit']:.0f} | "
                    f"{s['max_loss']:.0f} | {', '.join(map(str, s['breakevens'])) or '—'} | "
                    f"{s['pop_pct']}% | {s['margin_estimate']:.0f} |")
    note = "\n_Selling-biased; POP & margin are model estimates (exact margin needs a broker)._"
    return head + "\n".join(rows) + note + "\n\n" + _DISCLAIMER


def format_fundamentals(f: dict) -> str:
    if not f.get("ok"):
        return f"> Fundamentals unavailable: {f.get('reason', 'no data')}.\n\n{_DISCLAIMER}"
    v, q = f["valuation"], f["quality"]
    lines = [f"### 🏢 {f.get('symbol', '')} — fundamentals",
             f"**Verdict:** {f['verdict']} (score {f['promising_score']}/100)",
             f"- Valuation: P/E {v['pe']} · P/B {v['pb']} · EV/EBITDA {v['ev_ebitda']} · PEG {v['peg']}",
             f"- Quality: ROE {q['roe']}% · ROCE {q['roce']}% · D/E {q['debt_to_equity']} · "
             f"Int.cov {q['interest_coverage']}x"]
    if q["red_flags"]:
        lines.append(f"- ⚠️ Red flags: {', '.join(q['red_flags'])}")
    if f.get("missing_inputs"):
        lines.append(f"- _Missing inputs (score is partial): {', '.join(f['missing_inputs'])}_")
    return "\n".join(lines) + "\n\n" + _DISCLAIMER


def format_trade_idea(sym: str, decision: dict, sizing: dict, entry: dict) -> str:
    head = (f"### 🧭 {sym} — trade idea ({decision['intent']})\n"
            f"**Recommendation:** {decision['direction'].upper()} · "
            f"conviction {decision['conviction']}/100 (composite {decision['composite_score']:+.2f})")
    plan = ""
    if entry.get("action") not in (None, "wait"):
        plan = (f"\n**Plan:** entry {entry['entry']} · stop {entry['stop']} · target {entry['target']} "
                f"· R:R {entry['risk_reward']}")
    if sizing and "qty" in sizing:
        plan += (f"\n**Size:** {sizing['qty']} qty"
                 + (f" ({sizing['lots']} lots)" if sizing.get('lots') else "")
                 + f" · risking {sizing['risk_amount']} of {sizing['capital']}")
    why = "\n**Why:** " + "; ".join(decision["rationale"])
    return head + plan + why + "\n\n" + _DISCLAIMER


def format_knowledge(hits: list[dict[str, Any]]) -> str:
    return "Knowledge base:\n" + "\n".join(
        f"- ({h['kind']}) {h['title']} [score {h['score']}]: {h['text']}" for h in hits)
