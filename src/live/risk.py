"""Risk controls used by the live bot."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from ..config import cfg
from ..logging_setup import get_logger

log = get_logger(__name__)


@dataclass
class RiskState:
    """Mutable bag carried across the live loop."""
    day_start_equity: float
    day_start_utc: datetime
    halted: bool = False
    halt_reason: str = ""


def new_day_state(equity: float) -> RiskState:
    return RiskState(
        day_start_equity=equity,
        day_start_utc=datetime.utcnow().replace(tzinfo=timezone.utc, hour=0, minute=0,
                                                second=0, microsecond=0),
    )


def in_trading_window(now: datetime | None = None) -> bool:
    c = cfg()
    win = c.get("live.trading_hours_utc", [0, 24])
    now = now or datetime.now(tz=timezone.utc)
    start_h, end_h = int(win[0]), int(win[1])
    return start_h <= now.hour < end_h


def check_kill_switch(state: RiskState, equity: float) -> bool:
    """Return True if the bot must stop new entries (and ideally flatten)."""
    c = cfg()
    max_dd = float(c.get("live.max_daily_loss_pct", 3.0)) / 100.0
    drop = (state.day_start_equity - equity) / max(state.day_start_equity, 1e-9)
    if drop >= max_dd:
        state.halted = True
        state.halt_reason = f"Daily loss limit hit: -{drop:.2%}"
        log.warning("KILL-SWITCH: %s", state.halt_reason)
        return True
    return state.halted


def position_size(equity: float, entry: float, stop: float) -> float:
    """ATR-distance position sizing — identical to the backtester."""
    c = cfg()
    risk_cash = equity * float(c.get("backtest.risk_per_trade", 0.01))
    contract = float(c.get("backtest.contract_size", 100))
    step = float(c.get("backtest.lot_step", 0.01))
    distance = abs(entry - stop)
    if distance <= 0:
        return 0.0
    lots = risk_cash / (distance * contract)
    lots = math.floor(lots / step) * step
    return min(
        max(lots, float(c.get("backtest.min_lot", 0.01))),
        float(c.get("backtest.max_lot", 5.0)),
    )
