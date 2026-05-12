"""Thin wrapper around the MetaTrader5 Python package.

Handles connect / disconnect, history download, and a single tick fetch.
All functions are safe to call without an active terminal as long as
MetaTrader 5 is installed on the same Windows machine.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

import pandas as pd

from ..config import cfg
from ..logging_setup import get_logger

log = get_logger(__name__)

# Lazy import — MetaTrader5 only installs on Windows.
try:
    import MetaTrader5 as mt5  # type: ignore
    _MT5_AVAILABLE = True
except Exception as exc:  # pragma: no cover - import guard
    mt5 = None  # type: ignore
    _MT5_AVAILABLE = False
    log.warning("MetaTrader5 package not importable: %s", exc)


# ---------------------------------------------------------------------------
# Timeframe mapping
# ---------------------------------------------------------------------------
def _tf_map() -> dict[str, int]:
    if not _MT5_AVAILABLE:
        return {}
    return {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
        "D1": mt5.TIMEFRAME_D1,
    }


def timeframe(name: str) -> int:
    name = name.upper()
    tfs = _tf_map()
    if name not in tfs:
        raise ValueError(f"Unsupported timeframe: {name}")
    return tfs[name]


# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------
@contextmanager
def mt5_session() -> Iterator[None]:
    """Context manager that initialises and shuts down the MT5 terminal link."""
    if not _MT5_AVAILABLE:
        raise RuntimeError(
            "MetaTrader5 package is not available. Install with "
            "`pip install MetaTrader5` on Windows with MT5 terminal present."
        )
    c = cfg()
    kwargs: dict = {}
    if c.get("mt5.terminal_path"):
        kwargs["path"] = c.get("mt5.terminal_path")
    if c.get("mt5.login"):
        kwargs["login"] = int(c.get("mt5.login"))
        kwargs["password"] = c.get("mt5.password")
        kwargs["server"] = c.get("mt5.server")
    kwargs["timeout"] = int(c.get("mt5.timeout_ms", 60000))

    log.info("Initialising MetaTrader5 (kwargs=%s)", {k: "***" if k == "password" else v for k, v in kwargs.items()})
    if not mt5.initialize(**kwargs):
        raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")
    try:
        info = mt5.account_info()
        if info is not None:
            log.info("Connected to account %s on %s (balance=%.2f)",
                     info.login, info.server, info.balance)
        yield
    finally:
        mt5.shutdown()
        log.info("MT5 shutdown complete")


# ---------------------------------------------------------------------------
# Symbol helpers
# ---------------------------------------------------------------------------
def ensure_symbol(symbol: str) -> None:
    """Make sure a symbol is visible in MarketWatch."""
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"Symbol {symbol} not found on this broker")
    if not info.visible:
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"Failed to enable symbol {symbol}")


def symbol_info(symbol: str) -> dict:
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"Symbol {symbol} not available")
    return info._asdict()


# ---------------------------------------------------------------------------
# History download
# ---------------------------------------------------------------------------
def fetch_bars(
    symbol: str,
    timeframe_name: str,
    start: datetime,
    end: datetime | None = None,
) -> pd.DataFrame:
    """Download OHLCV bars between [start, end] inclusive.

    Returns a DataFrame indexed by UTC timestamp with columns:
    open, high, low, close, tick_volume, spread, real_volume.
    """
    ensure_symbol(symbol)
    tf = timeframe(timeframe_name)

    if end is None:
        end = datetime.now(tz=timezone.utc)
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    if end.tzinfo is None:
        end = end.replace(tzinfo=timezone.utc)

    log.info("Fetching %s %s bars from %s to %s", symbol, timeframe_name, start, end)
    rates = mt5.copy_rates_range(symbol, tf, start, end)
    if rates is None or len(rates) == 0:
        log.warning("No rates returned for %s %s", symbol, timeframe_name)
        return pd.DataFrame()

    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"time": "timestamp"}).set_index("timestamp")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    log.info("Downloaded %d bars (%s → %s)", len(df), df.index[0], df.index[-1])
    return df


def fetch_latest_bars(symbol: str, timeframe_name: str, n: int) -> pd.DataFrame:
    """Pull the last `n` bars — used by the live bot."""
    ensure_symbol(symbol)
    tf = timeframe(timeframe_name)
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, n)
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.rename(columns={"time": "timestamp"}).set_index("timestamp").sort_index()
    return df


def latest_tick(symbol: str) -> dict | None:
    ensure_symbol(symbol)
    tick = mt5.symbol_info_tick(symbol)
    return tick._asdict() if tick is not None else None
