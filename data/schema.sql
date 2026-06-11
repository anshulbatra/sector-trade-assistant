-- DuckDB schema — the normalized, provider-agnostic market store.
-- Every adapter (simulation / yfinance_nse / kite / upstox) writes THESE tables;
-- all analytics read only from here. Swapping the provider never changes this schema.

CREATE TABLE IF NOT EXISTS bars (
    sym      VARCHAR,
    tf       VARCHAR,          -- 1mo|1wk|1d|1h|15m|5m|1m
    time     TIMESTAMP,
    open     DOUBLE,
    high     DOUBLE,
    low      DOUBLE,
    close    DOUBLE,
    volume   BIGINT
);

CREATE TABLE IF NOT EXISTS options (
    underlying VARCHAR,
    expiry     VARCHAR,
    strike     DOUBLE,
    type       VARCHAR,        -- CE|PE
    time       TIMESTAMP,
    ltp        DOUBLE,
    oi         BIGINT,
    iv         DOUBLE,
    volume     BIGINT,
    bid        DOUBLE,
    ask        DOUBLE,
    delta      DOUBLE,
    gamma      DOUBLE,
    theta      DOUBLE,
    vega       DOUBLE
);

CREATE TABLE IF NOT EXISTS futures (
    underlying VARCHAR,
    expiry     VARCHAR,
    time       TIMESTAMP,
    ltp        DOUBLE,
    oi         BIGINT,
    basis      DOUBLE
);

CREATE TABLE IF NOT EXISTS fundamentals (
    sym        VARCHAR,
    period     VARCHAR,
    metric     VARCHAR,
    value      DOUBLE
);

CREATE TABLE IF NOT EXISTS news (
    time       TIMESTAMP,
    source     VARCHAR,
    tag        VARCHAR,        -- sym or sector
    headline   VARCHAR,
    url        VARCHAR,
    sentiment  DOUBLE
);

CREATE TABLE IF NOT EXISTS instruments (
    sym        VARCHAR,
    name       VARCHAR,
    exchange   VARCHAR,
    segment    VARCHAR,
    lot_size   INTEGER,
    tick       DOUBLE,
    token      VARCHAR
);
