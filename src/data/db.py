"""SQLite persistence for bars, features, predictions, and trades."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from ..config import cfg
from ..logging_setup import get_logger

log = get_logger(__name__)


def get_engine() -> Engine:
    c = cfg()
    db_path: Path = c.path("data.db_path")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(f"sqlite:///{db_path}", future=True)


def init_schema() -> None:
    """Create tables (idempotent)."""
    engine = get_engine()
    c = cfg()
    with engine.begin() as conn:
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {c.get('data.bars_table')} (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                tick_volume INTEGER NOT NULL,
                spread INTEGER NOT NULL,
                real_volume INTEGER NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
        """))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {c.get('data.features_table')} (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                payload BLOB NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
        """))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {c.get('data.predictions_table')} (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                p_down REAL NOT NULL,
                p_flat REAL NOT NULL,
                p_up REAL NOT NULL,
                signal INTEGER NOT NULL,
                PRIMARY KEY (symbol, timeframe, timestamp)
            )
        """))
        conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {c.get('data.trades_table')} (
                trade_id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                exit_time TEXT,
                entry_price REAL NOT NULL,
                exit_price REAL,
                lot REAL NOT NULL,
                sl REAL,
                tp REAL,
                pnl REAL,
                commission REAL,
                comment TEXT
            )
        """))
    log.info("SQLite schema initialised at %s", c.path("data.db_path"))


# ---------------------------------------------------------------------------
# Bars
# ---------------------------------------------------------------------------
def upsert_bars(df: pd.DataFrame, symbol: str, timeframe_name: str) -> int:
    """Insert OHLCV bars. Existing rows on the same key are replaced."""
    if df.empty:
        return 0
    c = cfg()
    engine = get_engine()
    table = c.get("data.bars_table")

    payload = df.copy()
    payload.index.name = "timestamp"
    payload = payload.reset_index()
    payload["timestamp"] = pd.to_datetime(payload["timestamp"], utc=True).astype(str)
    payload["symbol"] = symbol
    payload["timeframe"] = timeframe_name

    cols = ["symbol", "timeframe", "timestamp", "open", "high", "low", "close",
            "tick_volume", "spread", "real_volume"]
    payload = payload[cols]

    with engine.begin() as conn:
        # SQLite UPSERT
        conn.execute(text(f"""
            CREATE TEMP TABLE _stage (
                symbol TEXT, timeframe TEXT, timestamp TEXT,
                open REAL, high REAL, low REAL, close REAL,
                tick_volume INTEGER, spread INTEGER, real_volume INTEGER
            )
        """))
        payload.to_sql("_stage", conn, if_exists="append", index=False)
        conn.execute(text(f"""
            INSERT INTO {table} (symbol, timeframe, timestamp, open, high, low, close,
                                  tick_volume, spread, real_volume)
            SELECT symbol, timeframe, timestamp, open, high, low, close,
                   tick_volume, spread, real_volume FROM _stage
            WHERE true
            ON CONFLICT(symbol, timeframe, timestamp) DO UPDATE SET
                open=excluded.open, high=excluded.high, low=excluded.low,
                close=excluded.close, tick_volume=excluded.tick_volume,
                spread=excluded.spread, real_volume=excluded.real_volume
        """))
        conn.execute(text("DROP TABLE _stage"))
    log.info("Upserted %d bars into %s for %s/%s", len(payload), table, symbol, timeframe_name)
    return len(payload)


def load_bars(symbol: str, timeframe_name: str,
              start: str | None = None, end: str | None = None) -> pd.DataFrame:
    c = cfg()
    table = c.get("data.bars_table")
    engine = get_engine()
    sql = f"SELECT * FROM {table} WHERE symbol = :s AND timeframe = :tf"
    params = {"s": symbol, "tf": timeframe_name}
    if start:
        sql += " AND timestamp >= :start"
        params["start"] = start
    if end:
        sql += " AND timestamp <= :end"
        params["end"] = end
    sql += " ORDER BY timestamp ASC"
    df = pd.read_sql(text(sql), engine, params=params)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp").drop(columns=["symbol", "timeframe"])


def latest_bar_timestamp(symbol: str, timeframe_name: str) -> pd.Timestamp | None:
    c = cfg()
    engine = get_engine()
    table = c.get("data.bars_table")
    with engine.connect() as conn:
        row = conn.execute(text(
            f"SELECT MAX(timestamp) FROM {table} WHERE symbol=:s AND timeframe=:tf"
        ), {"s": symbol, "tf": timeframe_name}).fetchone()
    if row is None or row[0] is None:
        return None
    return pd.to_datetime(row[0], utc=True)


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def write_prediction(symbol: str, timeframe_name: str, ts: pd.Timestamp,
                     p_down: float, p_flat: float, p_up: float, signal: int) -> None:
    c = cfg()
    engine = get_engine()
    table = c.get("data.predictions_table")
    with engine.begin() as conn:
        conn.execute(text(f"""
            INSERT INTO {table} (symbol, timeframe, timestamp, p_down, p_flat, p_up, signal)
            VALUES (:s, :tf, :ts, :pd, :pf, :pu, :sig)
            ON CONFLICT(symbol, timeframe, timestamp) DO UPDATE SET
                p_down=excluded.p_down, p_flat=excluded.p_flat,
                p_up=excluded.p_up, signal=excluded.signal
        """), {"s": symbol, "tf": timeframe_name, "ts": str(ts),
               "pd": float(p_down), "pf": float(p_flat),
               "pu": float(p_up), "sig": int(signal)})


# ---------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------
def record_trade(trade: dict) -> None:
    c = cfg()
    engine = get_engine()
    table = c.get("data.trades_table")
    keys = ["trade_id", "symbol", "side", "entry_time", "exit_time",
            "entry_price", "exit_price", "lot", "sl", "tp", "pnl",
            "commission", "comment"]
    row = {k: trade.get(k) for k in keys}
    with engine.begin() as conn:
        placeholders = ", ".join(f":{k}" for k in keys)
        cols = ", ".join(keys)
        updates = ", ".join(f"{k}=excluded.{k}" for k in keys if k != "trade_id")
        conn.execute(text(
            f"INSERT INTO {table} ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT(trade_id) DO UPDATE SET {updates}"
        ), row)
