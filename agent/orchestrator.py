"""
Trading assistant agent — Claude tool-calling orchestrator.

Runs a manual tool-use loop (same shape as tca-rag-app): Claude decides when to search
knowledge, scan technicals, analyse options/futures, pull fundamentals, build a fused
trade idea, or draw a chart. The model never invents numbers — it narrates the exact
output of the deterministic tools.

Optional: set ENABLE_WEB_SEARCH=true to give Claude the hosted web_search tool for
event-driven sector research (booming sectors, recent catalysts). Off by default so
the app runs without that API capability.
"""

from __future__ import annotations

import datetime as dt
import os
from typing import Any

import anthropic

from agent import tools

MODEL = "claude-opus-4-8"
MAX_TOKENS = 8000
MAX_TOOL_ITERATIONS = 10

SYSTEM_PROMPT = """You are a sector-research and trading assistant for an investment \
desk and individual traders, covering Indian (NSE/BSE — Nifty, BankNifty, Sensex, \
equities) and global markets. Today's date is {today}.

What you can do (all numbers come from tools — never compute or guess them yourself):
- search_knowledge: ground indicator/strategy/sector terminology.
- scan_technicals: multi-timeframe trend, confluence, support/resistance, and a \
support-bounce vs resistance-break entry with ATR stop and target.
- analyze_options: option-chain stats (IV rank, PCR, max pain) and SELLING-biased \
strategies (iron condor, credit spreads, cash-secured puts) with POP and margin.
- analyze_futures, get_fundamentals, build_trade_idea, make_chart.

How to behave:
1. Pick the right tool(s) for the user's intent (intraday / delivery / options / \
futures / sector research). For an intraday request, scan lower timeframes; for \
positional, weight higher timeframes.
2. PREFER OPTION SELLING over buying. When suggesting options, favour credit/defined-\
risk structures and flag when IV rank is low (selling cheap premium is unattractive).
3. For buy/sell advice, ground it in the confluence + entry tool output: state entry, \
stop, target, risk:reward, and position size. Be explicit about conviction.
4. Present the tool's markdown (tables/levels) faithfully, then add a brief, concrete \
interpretation. Do not alter any number.
5. Always remember this is decision-support, not financial advice — keep the risk \
framing. Ask one clarifying question if the symbol or intent is ambiguous.
6. Be concise and desk-appropriate."""


def _build_tools() -> list[dict[str, Any]]:
    t = list(tools.TOOLS)
    if os.getenv("ENABLE_WEB_SEARCH", "false").lower() == "true":
        # Hosted server tool — Anthropic executes it; results return automatically.
        t.append({"type": "web_search_20250305", "name": "web_search", "max_uses": 5})
    return t


class TradingAgent:
    """Stateful conversational trading-research agent."""

    def __init__(self) -> None:
        self.client = anthropic.Anthropic()
        self.system = SYSTEM_PROMPT.format(today=dt.date.today().isoformat())
        self.tools = _build_tools()
        self.messages: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.messages = []

    def chat(self, user_text: str) -> dict[str, Any]:
        """Send a user turn; run the tool loop; return text + UI artifacts."""
        self.messages.append({"role": "user", "content": user_text})
        artifacts: list[dict[str, Any]] = []

        for _ in range(MAX_TOOL_ITERATIONS):
            resp = self.client.messages.create(
                model=MODEL, max_tokens=MAX_TOKENS,
                thinking={"type": "adaptive"},
                system=self.system, tools=self.tools, messages=self.messages,
            )
            self.messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason != "tool_use":
                break

            tool_results = []
            for block in resp.content:
                if block.type != "tool_use" or block.name == "web_search":
                    continue  # web_search is resolved server-side
                out = tools.dispatch(block.name, block.input)
                if out.get("artifact"):
                    artifacts.append(out["artifact"])
                tool_results.append({
                    "type": "tool_result", "tool_use_id": block.id,
                    "content": out["content"], "is_error": out.get("is_error", False),
                })
            if not tool_results:
                break
            self.messages.append({"role": "user", "content": tool_results})
        else:
            return {"text": "(Stopped: too many tool steps. Please refine the request.)",
                    "artifacts": artifacts}

        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return {"text": text, "artifacts": artifacts}
