# Sector & Trading Assistant

A prototype **sector/industry research + multi-timeframe trading assistant** for Indian
(NSE/BSE — Nifty, BankNifty, Sensex, equities) and global markets. It spots
opportunities, scans technicals across timeframes, analyses **selling-biased** options,
checks fundamentals, and turns it all into an explainable buy/sell idea with risk-based
sizing.

It reuses the **hybrid design** from the sibling `tca-rag-app`: **semantic RAG for
knowledge, deterministic tools for numbers, Claude as the orchestrator that never
invents a number.** Knowledge (indicator/strategy/sector docs) lives in ChromaDB;
prices, levels, Greeks, POP and sizing are computed deterministically over **DuckDB**.

> ⚠️ **Decision-support research only — not financial advice.** Backtest and paper-trade
> before risking capital.

## Architecture

```
Streamlit chat → Claude orchestrator (tool loop) → tools:
  search_knowledge · scan_technicals · analyze_options · analyze_futures
  · get_fundamentals · build_trade_idea · make_chart
        │                                   │
   ChromaDB (RAG)                  analytics/ (technicals, options, signals, fundamentals)
                                            │   reads ONLY ↓
                                   DuckDB normalized store  ← single source of truth
                                            ↑ ingest
                                   MarketDataProvider  ← THE SWAP SEAM
                                   simulation | yfinance_nse | kite | upstox
```

Everything downstream reads only DuckDB, so swapping the data provider (free → broker)
is a contained change — see **Switching the data provider** below.

## Design principle

**Semantic RAG for *knowledge*, deterministic tools for *numbers*, Claude as the
orchestrator that never invents a number.**

- *Knowledge* (sector taxonomies, indicator definitions, strategy playbooks, news) →
  ChromaDB RAG.
- *Numbers/signals* (OHLCV, indicators, S/R levels, Greeks, payoffs, sizing) →
  deterministic Python over DuckDB, returning **exact** values.
- Claude (`claude-opus-4-8`, manual tool-use loop) decides which tools to call and
  narrates the result — but quotes only tool output. This is the same separation that
  makes the sibling `tca-rag-app` trustworthy, applied to markets.

## Full feature catalog

The whole surface is **designed in** — even what free data can't fully serve (it's
*degraded*, not cut). Data-fidelity tags: **[FREE]** works now · **[DEGRADED]** limited on
free data · **[PAID]** full fidelity needs a broker · **[LOCAL]** computed locally
regardless. Build status: ✅ working in this prototype · ◐ partial · ○ planned.

### A. Sector & industry research (agentic RAG + web)
- ◐ A1 Booming-sector detection (AI/EV/renewables/defense/semis), India + global **[FREE]**
- ◐ A2 Event-driven opportunity spotting (news/policy/budget/earnings → beneficiaries) **[FREE]**
- ◐ A3 Key-player mapping per sector **[FREE]**
- ◐ A4 Growth drivers / tailwinds & headwinds / TAM **[FREE]**
- ○ A5 Valuation multiples: sector P/E, P/B, EV/EBITDA vs history & peers **[FREE/DEGRADED]**
- ○ A6 Thematic basket builder **[FREE]**
- ○ A7 News sentiment per sector/stock **[FREE]**
- ○ A8 Sector rotation / relative-strength leaderboard **[LOCAL]**
- ◐ A9 Supply-chain beneficiary mapping **[FREE]**
- ◐ A10 Global→India linkage (e.g. US AI capex → Indian IT/data-center plays) **[FREE]**

  *(A1–A4, A9–A10 are served today from the sector knowledge docs + optional web search;
  the quantitative/sentiment pieces are planned.)*

### B. Fundamental analysis (is a company promising?)
- ✅ B1 Financials: growth, margins, ROE/ROCE, debt **[FREE/DEGRADED]**
- ✅ B2 Valuation: P/E, P/B, EV/EBITDA, PEG, dividend yield **[LOCAL]**
- ◐ B3 Quality scores: Altman-Z proxy ✅, Piotroski F-score ○ **[LOCAL]**
- ◐ B4 Growth: revenue/EPS CAGR, forward estimates **[DEGRADED]**
- ○ B5 Peer comparison vs sector **[LOCAL]**
- ◐ B6 Holding pattern: promoter pledge flag ✅, FII/DII ○ **[DEGRADED]**
- ✅ B7 Composite "promising?" score + verdict **[LOCAL]**
- ✅ B8 Red-flag detector (leverage, coverage, margins, pledging) **[LOCAL]**
- ○ B9 Corporate actions (dividend/split/bonus/buyback) **[FREE]**
- ○ B10 Earnings/results calendar **[FREE]**

### C. Technical analysis (multi-timeframe — core engine)
- ✅ C1 Multi-TF scan: monthly→5m **[FREE EOD+ / DEGRADED intraday]**
- ◐ C2 Trend: EMA 20/50/200 ✅, ADX ✅, Supertrend ○ **[LOCAL]**
- ◐ C3 Momentum: RSI ✅, MACD ✅; Stochastic/CCI/ROC ○ **[LOCAL]**
- ◐ C4 Volatility: Bollinger ✅, ATR ✅; Keltner/Donchian ○ **[LOCAL]**
- ◐ C5 Volume: VWAP ✅; OBV / volume profile / POC ○ **[LOCAL]**
- ◐ C6 Support/Resistance: swing H/L ✅, pivots + CPR ✅; Fib / supply-demand zones ○ **[LOCAL]**
- ◐ C7 Breakout/breakdown detection (basic, in entry logic) **[LOCAL]**
- ○ C8 Chart patterns (flags, triangles, H&S, double top/bottom) **[LOCAL]**
- ○ C9 Candlestick patterns (engulfing, doji, hammer) **[LOCAL]**
- ✅ C10 Multi-timeframe confluence score → bias + conviction **[LOCAL]**
- ✅ C11 Buy-on-support-bounce vs buy-on-resistance-break logic **[LOCAL]**
- ○ C12 Relative strength vs index/sector **[LOCAL]**
- ○ C13 Market breadth (A/D, % above MA) **[FREE]**
- ○ C14 Gap analysis (fill probability) **[LOCAL]**

### D. Intraday / scalping engine
- ◐ D1 1m/5m candles (free = polled/synthetic; **paid = websocket ticks**) **[DEGRADED→PAID]**
- ○ D2 Opening Range Breakout (ORB) **[LOCAL]**
- ○ D3 VWAP bounce/reject strategy (VWAP indicator ✅, signal ○) **[LOCAL]**
- ○ D4 CPR strategy (CPR levels ✅, day-type signal ○) **[LOCAL]**
- ○ D5 Intraday momentum & reversal signals **[LOCAL]**
- ○ D6 Live level-break alerts **[DEGRADED→PAID]**
- ○ D7 Index-lead correlation **[LOCAL]**

### E. Options analytics & strategy (prefer SELLING)
- ✅ E1 Option chain: strikes, OI, IV, volume, bid/ask **[FREE via NSE / DEGRADED depth]**
- ✅ E2 Greeks (delta/gamma/theta/vega) — Black-Scholes locally **[LOCAL]**
- ✅ E3 IV rank / IV percentile **[LOCAL]**
- ◐ E4 PCR ✅, max pain ✅; OI buildup (long/short) ○ **[FREE/DEGRADED]**
- ✅ E5 Strategy builder: iron condor, bull-put/bear-call spreads, CSP, short strangle **[LOCAL]**
- ✅ E6 Selling-biased selection (credit/theta) over buying **[LOCAL]**
- ✅ E7 Payoff diagrams, breakevens, max P/L, POP **[LOCAL]**
- ✅ E8 Margin estimate (SPAN-lite; exact needs broker) **[DEGRADED→PAID]**
- ◐ E9 Expiry analysis (weekly/monthly, DTE) **[FREE]**
- ○ E10 Adjustment suggestions (roll/hedge) **[LOCAL]**
- ○ E11 Volatility skew/smile **[LOCAL]**
- ○ E12 Event vol plays (earnings/budget) **[LOCAL]**

### F. Futures
- ◐ F1 Price, basis (premium/discount to spot) **[FREE/DEGRADED]**
- ○ F2 Rollover analysis, cost of carry **[DEGRADED]**
- ○ F3 Futures OI, long/short buildup **[DEGRADED]**
- ◐ F4 Index futures intraday + positional **[DEGRADED→PAID]**
- ○ F5 Inter-month spread **[LOCAL]**

### G. Instrument coverage
- ✅ Indices: Nifty, BankNifty, Sensex, FinNifty **[FREE]**
- ✅ Equities: NSE/BSE + global (US via yfinance) **[FREE]** — one pipeline, routed by metadata

### H. Decision / signal engine ("reliable buy/sell advice")
- ✅ H1 Fuse technical confluence + fundamentals (+ sector/options hooks) **[LOCAL]**
- ✅ H2 Entry, ATR-based stop, target, risk:reward **[LOCAL]**
- ✅ H3 Position sizing (% risk/trade) **[LOCAL]**
- ✅ H4 Trade-type routing (intraday/delivery/options/futures) **[LOCAL]**
- ✅ H5 Conviction score + explainable rationale **[LOCAL]**
- ✅ H6 Risk flags + disclaimer always attached **[LOCAL]**

### I. Risk & portfolio
- ✅ I1 Position-size calculator **[LOCAL]**
- ○ I2 Portfolio/holdings tracking, sector exposure **[FREE/PAID]**
- ○ I3 Correlation / diversification **[LOCAL]**
- ○ I4 Drawdown & P&L tracking (paper) **[LOCAL]**
- ○ I5 Max risk per trade/day guardrails **[LOCAL]**

### J. Backtesting & validation
- ○ J1 Backtest a strategy/signal over history **[LOCAL]**
- ○ J2 Walk-forward + metrics (Sharpe, win-rate, max DD, profit factor) **[LOCAL]**
- ○ J3 Paper-trading mode **[LOCAL]**

### K. Alerts, scheduling, automation
- ○ K1 Scheduled scans (pre/intra/post-market) **[FREE]**
- ○ K2 Price/level alerts, watchlist monitoring **[DEGRADED→PAID]**
- ○ K3 Daily digest email **[FREE]**

### L. Charting & visualization
- ✅ L1 Multi-TF candlesticks + EMA & S/R overlays (Plotly) **[LOCAL]**
- ○ L2 TradingView widget embed **[FREE]**
- ✅ L3 Options payoff diagrams **[LOCAL]**
- ○ L4 Sector heatmaps, relative-strength charts **[LOCAL]**

### M. Execution policy (phased; designed in, not cut)
- ✅ M1 Advice / research only (default) **[FREE]**
- ○ M2 Paper-trade execution (sandbox P&L) **[LOCAL]**
- ○ M3 Guarded live execution via broker API behind explicit confirm **[PAID]**

## Quick start

```bash
cp .env.example .env          # add ANTHROPIC_API_KEY
uv venv && uv pip install -e ".[dev]"   # core; add ".[live]" for real data
uv run streamlit run app.py
```

Runs fully offline by default (`DATA_PROVIDER=simulation`, synthetic deterministic
data, in-/on-disk DuckDB). Try: *"Find an option-selling setup on Nifty"*,
*"Scan RELIANCE for a positional buy"*, *"Is TATAMOTORS promising?"*.

Optional: `ENABLE_WEB_SEARCH=true` gives Claude the hosted web-search tool for
event-driven sector research.

## Tests

```bash
uv run pytest        # 34 tests, fully offline (no network, no API key, no broker)
```

`tests/test_provider_conformance.py` is the contract **every** provider must pass — the
safety net behind the broker swap.

## Data providers

| `DATA_PROVIDER` | Source | Notes |
|---|---|---|
| `simulation` (default) | synthetic, deterministic | offline; used by the test suite |
| `yfinance_nse` | yfinance + NSE public endpoints | free; install `.[live]`; intraday delayed, options via NSE (unofficial) |
| `kite` / `upstox` | broker APIs | Phase 4 — unlocks true intraday ticks, full option depth, exact margins |

What free data **can't** give you (and the broker upgrade unlocks): true real-time
intraday ticks, deep/reliable option chains, live alerts, exact SPAN margins. The
feature surface is designed in regardless — those paths are degraded, not missing.

### Free API stack (Phase 1)

| Need | Free source | Notes / fragility |
|---|---|---|
| OHLCV equities/indices (global + India `.NS/.BO`) | **yfinance** | EOD reliable; intraday limited history & delayed |
| Indian intraday, option chain, OI, futures | **NSE public endpoints** (`nsepython`) | unofficial, rate-limited, can break — cache aggressively |
| Greeks | **computed locally** (Black-Scholes, `analytics/options.py`) | provider-independent — always available |
| Fundamentals (India) | yfinance (`.info`) | screener/tickertape scrapes are fragile; isolate behind the provider |
| News / events | **Claude hosted web search** (`ENABLE_WEB_SEARCH=true`) | most robust path for event-spotting; RSS/GDELT/NewsAPI optional |
| True real-time intraday ticks | **not available free** — polled/synthetic only | the main thing the broker upgrade unlocks |

## Switching the data provider (free → Zerodha Kite / Upstox)

Because all analytics read only from DuckDB, only the adapter changes. Steps:

1. **Implement the adapter** — add `providers/kite.py` (or `upstox.py`) with a class
   that satisfies `providers/base.py::MarketDataProvider` and `@register("kite")`.
2. **Auth flow** — Kite: `api_key`/`api_secret` → daily `request_token` → `access_token`;
   Upstox: OAuth2. Keep it inside the adapter; put creds in `.env`.
3. **Instrument master** — load the daily instrument dump and map
   `symbol → instrument_token` (Kite) / `instrument_key` (Upstox).
4. **Rate limits / chunking** — Kite caps days-per-historical-call by interval; chunk
   requests inside the adapter.
5. **Websocket** — implement `stream()` for live ticks → enables true intraday & alerts.
6. **Option chain + Greeks** — map the broker's chain fields; switch Greeks from
   locally computed (`analytics.options`) to broker-supplied where available.
7. **Margins** — wire the broker margin/SPAN API for exact option-selling margin.
8. **Backfill** — normalise history into the DuckDB schema (`data/schema.sql`); no
   downstream schema change.
9. **Conformance** — run `pytest tests/test_provider_conformance.py` against the new
   provider; it must pass the same contract as `simulation`.
10. **Flip** — set `DATA_PROVIDER=kite` (+ creds) and smoke-test scans/options/charts.

## Layout

```
providers/   base.py (seam) · simulation.py · yfinance_nse.py   (+ kite/upstox later)
data/        schema.sql · ingest.py (provider → DuckDB service)
utils/       db.py (DuckDB I/O)
analytics/   technicals.py · options.py · signals.py · fundamentals.py
rag/         knowledge.py (ChromaDB: indicators, strategies, sectors, risk)
agent/       orchestrator.py · tools.py · report.py
charts/      plotting.py (Plotly candlesticks + payoff)
app.py       Streamlit chat UI
tests/       conformance + technicals + options + signals/ingest (offline)
```

## Roadmap (designed-in, phased)

- **Now:** sector research, multi-TF technicals, selling-biased options, fundamentals,
  trade-idea fusion, charts (advice-only).
- **Next:** richer intraday (ORB/VWAP/CPR), futures OI/rollover, IV-rank from stored
  history, backtesting, paper-trading.
- **Later:** broker provider (true intraday/options depth), scheduled scans/alerts,
  guarded live execution.
