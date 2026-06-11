"""Shared test setup — force offline simulation + in-memory DuckDB before imports."""

import os

# Must be set before providers/db read them.
os.environ["DATA_PROVIDER"] = "simulation"
os.environ["DUCKDB_PATH"] = ":memory:"
os.environ["ACCOUNT_CAPITAL"] = "1000000"
os.environ["RISK_PER_TRADE_PCT"] = "1.0"

from utils import db  # noqa: E402

db.reset_cache()  # ensure the in-memory store is used
