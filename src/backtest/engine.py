"""Event-driven (bar-by-bar) backtester with ATR stops & realistic costs.

Logic:
  - Signals are derived from model probabilities the moment a bar closes.
  - Entry happens at the NEXT bar's open price.
  - A position has an ATR-based stop and take-profit set at entry.
  - Each subsequent bar is checked: did high touch TP first, or low touch SL?
    Tie goes to the SL (pessimistic).
  - On exit we book PnL after costs (spread + slippage + commission).
  - Only one position at a time (`max_concurrent_positions = 1` by default).

Outputs: equity curve (pd.Series) and trade ledger (pd.DataFrame).
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import cfg
from ..logging_setup import get_logger
from .metrics import summarise

log = get_logger(__name__)


@dataclass
class _Position:
    side: int                # +1 long, -1 short
    entry_idx: int
    entry_time: pd.Timestamp
    entry_price: float
    sl: float
    tp: float
    lot: float
    commission: float


def _position_size(equity: float, entry: float, stop: float, c) -> float:
    """Risk-based sizing: lose at most `risk_per_trade` × equity if stop hits."""
    risk_cash = equity * float(c.get("backtest.risk_per_trade", 0.01))
    contract = float(c.get("backtest.contract_size", 100))
    point = float(c.get("backtest.point_value", 0.01))
    stop_distance = abs(entry - stop)
    if stop_distance <= 0:
        return 0.0
    # PnL per 1.00 lot for `stop_distance` price units = stop_distance * contract
    pnl_per_lot = stop_distance * contract
    if pnl_per_lot <= 0:
        return 0.0
    lots = risk_cash / pnl_per_lot
    # Round to broker lot step
    step = float(c.get("backtest.lot_step", 0.01))
    lots = math.floor(lots / step) * step
    lots = min(max(lots, float(c.get("backtest.min_lot", 0.01))),
               float(c.get("backtest.max_lot", 5.0)))
    return lots


def _apply_costs(side: int, price: float, c) -> float:
    """Adjust execution price by spread + slippage (broker-side cost)."""
    point = float(c.get("backtest.point_value", 0.01))
    cost_points = (
        float(c.get("backtest.spread_points", 0))
        + float(c.get("backtest.slippage_points", 0))
    )
    cost = cost_points * point
    # Long pays the ask (higher), short receives the bid (lower).
    return price + side * cost


def run_backtest(features: pd.DataFrame, proba: pd.DataFrame) -> dict:
    """Execute a vectorised, bar-by-bar backtest.

    Parameters
    ----------
    features : DataFrame
        Must contain open, high, low, close, atr (one row per bar).
    proba : DataFrame
        Columns p_down, p_flat, p_up aligned to a subset of `features.index`.
    """
    c = cfg()
    th_long = float(c.get("backtest.prob_threshold_long", 0.55))
    th_short = float(c.get("backtest.prob_threshold_short", 0.55))
    stop_mult = float(c.get("backtest.stop_atr_mult", 2.0))
    take_mult = float(c.get("backtest.take_atr_mult", 2.0))
    contract = float(c.get("backtest.contract_size", 100))
    commission = float(c.get("backtest.commission_per_lot", 0.0))
    equity0 = float(c.get("backtest.initial_equity", 10_000))

    df = features.join(proba, how="left").copy()
    df = df.dropna(subset=["open", "close", "high", "low", "atr"])
    # Use the open of the NEXT bar as execution price
    df["next_open"] = df["open"].shift(-1)

    equity = equity0
    equity_curve: list[float] = []
    timestamps: list[pd.Timestamp] = []
    trades: list[dict] = []
    pos: _Position | None = None

    bars = df.itertuples()
    last_index = len(df) - 1

    for i, row in enumerate(bars):
        ts = row.Index
        price_o, price_h, price_l, price_c = row.open, row.high, row.low, row.close
        atr_v = row.atr

        # -----------------------------------------------------------------
        # If we have a position, see whether SL or TP fired this bar.
        # -----------------------------------------------------------------
        if pos is not None:
            hit_sl = price_l <= pos.sl if pos.side == 1 else price_h >= pos.sl
            hit_tp = price_h >= pos.tp if pos.side == 1 else price_l <= pos.tp
            exit_price: float | None = None
            if hit_sl and hit_tp:
                exit_price = pos.sl                    # pessimistic
            elif hit_sl:
                exit_price = pos.sl
            elif hit_tp:
                exit_price = pos.tp
            if exit_price is not None:
                fill = _apply_costs(-pos.side, exit_price, c)
                pnl = pos.side * (fill - pos.entry_price) * pos.lot * contract
                pnl -= pos.commission
                equity += pnl
                trades.append({
                    "trade_id": str(uuid.uuid4()),
                    "symbol": c.get("symbol.name"),
                    "side": "long" if pos.side == 1 else "short",
                    "entry_time": str(pos.entry_time),
                    "exit_time": str(ts),
                    "entry_price": pos.entry_price,
                    "exit_price": fill,
                    "lot": pos.lot,
                    "sl": pos.sl,
                    "tp": pos.tp,
                    "pnl": pnl,
                    "commission": pos.commission,
                    "comment": "backtest",
                })
                pos = None

        # -----------------------------------------------------------------
        # No open position → look for a new signal at THIS bar's close.
        # -----------------------------------------------------------------
        signal = 0
        p_up = getattr(row, "p_up", np.nan)
        p_dn = getattr(row, "p_down", np.nan)
        if pos is None and i < last_index and not np.isnan(p_up) and not np.isnan(p_dn):
            if p_up >= th_long and p_up > p_dn:
                signal = 1
            elif p_dn >= th_short and p_dn > p_up:
                signal = -1
        if signal != 0:
            next_open = row.next_open
            if not np.isnan(next_open):
                entry_px = _apply_costs(signal, next_open, c)
                sl = entry_px - signal * stop_mult * atr_v
                tp = entry_px + signal * take_mult * atr_v
                lot = _position_size(equity, entry_px, sl, c)
                if lot > 0:
                    comm = commission * lot * 2  # round-turn
                    pos = _Position(
                        side=signal,
                        entry_idx=i + 1,
                        entry_time=df.index[i + 1],
                        entry_price=entry_px,
                        sl=sl,
                        tp=tp,
                        lot=lot,
                        commission=comm,
                    )

        equity_curve.append(equity)
        timestamps.append(ts)

    # Close anything still open at the last bar
    if pos is not None:
        last_close = float(df["close"].iloc[-1])
        fill = _apply_costs(-pos.side, last_close, c)
        pnl = pos.side * (fill - pos.entry_price) * pos.lot * contract - pos.commission
        equity += pnl
        trades.append({
            "trade_id": str(uuid.uuid4()),
            "symbol": c.get("symbol.name"),
            "side": "long" if pos.side == 1 else "short",
            "entry_time": str(pos.entry_time),
            "exit_time": str(df.index[-1]),
            "entry_price": pos.entry_price,
            "exit_price": fill,
            "lot": pos.lot,
            "sl": pos.sl,
            "tp": pos.tp,
            "pnl": pnl,
            "commission": pos.commission,
            "comment": "backtest_force_close",
        })
        equity_curve[-1] = equity

    eq = pd.Series(equity_curve, index=pd.DatetimeIndex(timestamps, name="timestamp"))
    tr = pd.DataFrame(trades)
    metrics = summarise(eq, tr)
    log.info(
        "Backtest done: final=%.2f trades=%d Sharpe=%.2f MaxDD=%.2f%%",
        metrics["final_equity"], metrics["n_trades"],
        metrics["sharpe"] if not np.isnan(metrics["sharpe"]) else 0.0,
        100 * metrics["max_drawdown"],
    )
    return {"equity": eq, "trades": tr, "metrics": metrics}


def save_results(result: dict, out_dir: str | None = None) -> None:
    c = cfg()
    out = c.root / (out_dir or "backtests")
    out.mkdir(parents=True, exist_ok=True)
    result["equity"].to_csv(out / "equity.csv")
    result["trades"].to_csv(out / "trades.csv", index=False)
    import json
    (out / "metrics.json").write_text(json.dumps(result["metrics"], indent=2, default=str))
    log.info("Saved backtest results to %s", out)
