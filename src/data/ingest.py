"""End-to-end ingestion: MT5 → SQLite, with incremental updates."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from ..config import cfg
from ..logging_setup import get_logger
from . import db, mt5_connector

log = get_logger(__name__)


def download_history(symbol: str | None = None,
                     timeframe_name: str | None = None,
                     start: str | None = None) -> int:
    """Download from `start` (or config history_start) to now, upsert into DB."""
    c = cfg()
    symbol = symbol or c.get("symbol.name")
    timeframe_name = timeframe_name or c.get("symbol.primary_timeframe")
    start_str = start or c.get("symbol.history_start")
    start_dt = pd.to_datetime(start_str, utc=True).to_pydatetime()
    end_dt = datetime.now(tz=timezone.utc)

    db.init_schema()
    with mt5_connector.mt5_session():
        df = mt5_connector.fetch_bars(symbol, timeframe_name, start_dt, end_dt)
    if df.empty:
        log.warning("No bars to ingest")
        return 0
    return db.upsert_bars(df, symbol, timeframe_name)


def update_incremental(symbol: str | None = None,
                       timeframe_name: str | None = None,
                       lookback_minutes: int = 60 * 24 * 3) -> int:
    """Pull bars since the last stored timestamp (or `lookback_minutes` ago)."""
    c = cfg()
    symbol = symbol or c.get("symbol.name")
    timeframe_name = timeframe_name or c.get("symbol.primary_timeframe")

    db.init_schema()
    last = db.latest_bar_timestamp(symbol, timeframe_name)
    if last is None:
        start = datetime.now(tz=timezone.utc) - timedelta(minutes=lookback_minutes)
    else:
        # Re-fetch a small overlap to keep the most recent (often unsettled) bar fresh.
        start = (last - pd.Timedelta(minutes=15)).to_pydatetime()
    end = datetime.now(tz=timezone.utc)

    with mt5_connector.mt5_session():
        df = mt5_connector.fetch_bars(symbol, timeframe_name, start, end)
    if df.empty:
        return 0
    return db.upsert_bars(df, symbol, timeframe_name)
