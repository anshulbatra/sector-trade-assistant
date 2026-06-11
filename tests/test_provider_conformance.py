"""
Provider conformance — the contract EVERY provider must satisfy (simulation now;
kite/upstox must pass the same tests when added). This is the safety net that makes
the broker swap a contained change.
"""

import pandas as pd
import pytest

from providers.base import OHLCV_COLUMNS, OPTION_COLUMNS, Quote, get_provider

PROVIDER_NAMES = ["simulation"]  # offline-runnable providers


@pytest.fixture(params=PROVIDER_NAMES)
def provider(request):
    return get_provider(request.param)


def test_ohlcv_contract(provider):
    df = provider.get_ohlcv("NIFTY", "1d", "2024-01-01", "2024-12-31")
    assert list(df.columns) == list(OHLCV_COLUMNS)
    assert len(df) > 30
    assert df["time"].is_monotonic_increasing
    assert (df["high"] >= df["low"]).all()
    assert (df["high"] >= df["close"]).all() and (df["close"] >= df["low"]).all()


@pytest.mark.parametrize("tf", ["1mo", "1wk", "1d", "1h", "15m", "5m"])
def test_all_timeframes(provider, tf):
    df = provider.get_ohlcv("BANKNIFTY", tf, "2024-06-01", "2024-12-31")
    assert list(df.columns) == list(OHLCV_COLUMNS)
    assert len(df) > 0 and (df["tf"] == tf).all()


def test_quote_contract(provider):
    q = provider.get_quote("RELIANCE")
    assert isinstance(q, Quote)
    assert q.ltp > 0 and q.bid <= q.ltp <= q.ask


def test_option_chain_contract(provider):
    chain = provider.get_option_chain("NIFTY")
    for col in OPTION_COLUMNS:
        assert col in chain.columns, f"missing option column {col}"
    assert set(chain["type"].unique()) <= {"CE", "PE"}
    assert (chain["strike"] > 0).all()


def test_determinism(provider):
    a = provider.get_ohlcv("TCS", "1d", "2024-01-01", "2024-06-30")
    b = provider.get_ohlcv("TCS", "1d", "2024-01-01", "2024-06-30")
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_search_instruments(provider):
    res = provider.search_instruments("NIFTY")
    assert res and res[0].sym
