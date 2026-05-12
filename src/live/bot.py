"""Live (or demo) trading loop.

Loop:
  1. Sync recent bars from MT5 into the local DB.
  2. Rebuild features over the warm-up tail.
  3. Predict probabilities on the latest closed bar.
  4. Check open positions; if none, evaluate entry signal & risk.
  5. Sleep `poll_seconds` then repeat.

Safety:
  - `live.enabled` must be true in config.yaml.
  - `live.paper_mode` defaults to true → all order calls become no-ops that
    only log what would have happened.
  - Daily kill-switch (max_daily_loss_pct) halts new entries on the day.
"""
from __future__ import annotations

import signal
import time
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..config import cfg
from ..data import db, ingest, mt5_connector
from ..features.build import build_features, feature_columns
from ..logging_setup import get_logger
from ..models.train import load_artifacts, predict_proba
from . import risk

log = get_logger(__name__)

_SHOULD_STOP = False


def _install_signal_handlers() -> None:
    def _stop(*_):
        global _SHOULD_STOP
        log.info("Received stop signal — finishing loop cleanly")
        _SHOULD_STOP = True
    signal.signal(signal.SIGINT, _stop)
    try:
        signal.signal(signal.SIGTERM, _stop)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Order execution helpers
# ---------------------------------------------------------------------------
def _account_equity() -> float:
    import MetaTrader5 as mt5
    info = mt5.account_info()
    if info is None:
        raise RuntimeError("Cannot read account info")
    return float(info.equity)


def _open_positions(symbol: str, magic: int) -> list:
    import MetaTrader5 as mt5
    pos = mt5.positions_get(symbol=symbol) or []
    return [p for p in pos if p.magic == magic]


def _close_position(pos) -> None:
    import MetaTrader5 as mt5
    c = cfg()
    close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    tick = mt5.symbol_info_tick(pos.symbol)
    price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": pos.symbol,
        "volume": pos.volume,
        "type": close_type,
        "position": pos.ticket,
        "price": price,
        "deviation": 20,
        "magic": int(c.get("live.magic_number", 270512)),
        "comment": "close_by_bot",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    if c.get("live.paper_mode", True):
        log.info("[PAPER] would close position %s", pos.ticket)
        return
    res = mt5.order_send(req)
    log.info("Close response: retcode=%s comment=%s", res.retcode, res.comment)


def _place_order(symbol: str, side: int, lot: float, sl: float, tp: float) -> None:
    import MetaTrader5 as mt5
    c = cfg()
    order_type = mt5.ORDER_TYPE_BUY if side == 1 else mt5.ORDER_TYPE_SELL
    tick = mt5.symbol_info_tick(symbol)
    price = tick.ask if side == 1 else tick.bid
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": float(lot),
        "type": order_type,
        "price": price,
        "sl": float(sl),
        "tp": float(tp),
        "deviation": 20,
        "magic": int(c.get("live.magic_number", 270512)),
        "comment": c.get("live.comment", "xauusd_quant"),
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    if c.get("live.paper_mode", True):
        log.info("[PAPER] would %s %.2f %s @ %.3f SL=%.3f TP=%.3f",
                 "BUY" if side == 1 else "SELL", lot, symbol, price, sl, tp)
        db.record_trade({
            "trade_id": str(uuid.uuid4()),
            "symbol": symbol, "side": "long" if side == 1 else "short",
            "entry_time": str(datetime.now(tz=timezone.utc)),
            "entry_price": price, "lot": lot, "sl": sl, "tp": tp,
            "pnl": None, "commission": None, "comment": "paper_open",
        })
        return
    res = mt5.order_send(req)
    if res.retcode != mt5.TRADE_RETCODE_DONE:
        log.error("order_send failed: retcode=%s comment=%s", res.retcode, res.comment)
    else:
        log.info("Order filled: ticket=%s price=%.3f", res.order, res.price)
        db.record_trade({
            "trade_id": str(res.order), "symbol": symbol,
            "side": "long" if side == 1 else "short",
            "entry_time": str(datetime.now(tz=timezone.utc)),
            "entry_price": res.price, "lot": lot, "sl": sl, "tp": tp,
            "pnl": None, "commission": None, "comment": "live_open",
        })


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run() -> None:
    c = cfg()
    if not c.get("live.enabled", False):
        raise RuntimeError("live.enabled is false in config.yaml — refusing to start")

    symbol = c.get("symbol.name")
    tf = c.get("symbol.primary_timeframe")
    magic = int(c.get("live.magic_number", 270512))
    th_long = float(c.get("backtest.prob_threshold_long", 0.55))
    th_short = float(c.get("backtest.prob_threshold_short", 0.55))
    stop_mult = float(c.get("backtest.stop_atr_mult", 2.0))
    take_mult = float(c.get("backtest.take_atr_mult", 2.0))
    poll = int(c.get("live.poll_seconds", 30))

    artifacts = load_artifacts()
    log.info("Loaded model with %d features. paper_mode=%s",
             len(artifacts["features"]), c.get("live.paper_mode", True))

    db.init_schema()
    _install_signal_handlers()

    with mt5_connector.mt5_session():
        state = risk.new_day_state(_account_equity())
        last_bar_ts: pd.Timestamp | None = None

        while not _SHOULD_STOP:
            try:
                # Reset daily state at UTC midnight
                if datetime.now(tz=timezone.utc).date() != state.day_start_utc.date():
                    state = risk.new_day_state(_account_equity())

                # Pull a tail of recent bars (we only need enough for warm-up)
                ingest.update_incremental(symbol, tf, lookback_minutes=60 * 24 * 2)
                bars = db.load_bars(symbol, tf).tail(2000)
                if bars.empty:
                    time.sleep(poll)
                    continue

                last_ts = bars.index[-1]
                # Trade only when a NEW bar has closed
                if last_bar_ts is not None and last_ts == last_bar_ts:
                    time.sleep(poll)
                    continue
                last_bar_ts = last_ts

                # Build features and predict on the most recent COMPLETE bar
                feats = build_features(bars)
                ready = feats.dropna(subset=feature_columns(feats))
                if ready.empty:
                    log.warning("Feature frame empty after dropna — waiting for more bars")
                    time.sleep(poll)
                    continue
                latest = ready.iloc[[-1]]
                proba = predict_proba(latest, artifacts).iloc[-1]
                p_dn, p_fl, p_up = float(proba["p_down"]), float(proba["p_flat"]), float(proba["p_up"])
                signal_dir = 0
                if p_up >= th_long and p_up > p_dn:
                    signal_dir = 1
                elif p_dn >= th_short and p_dn > p_up:
                    signal_dir = -1

                db.write_prediction(symbol, tf, latest.index[-1], p_dn, p_fl, p_up, signal_dir)
                log.info("[%s] p_dn=%.3f p_fl=%.3f p_up=%.3f → signal=%d",
                         latest.index[-1], p_dn, p_fl, p_up, signal_dir)

                equity = _account_equity()
                if risk.check_kill_switch(state, equity):
                    log.warning("Kill-switch active — no new entries today")
                    time.sleep(poll)
                    continue
                if not risk.in_trading_window():
                    log.info("Outside trading window — skipping")
                    time.sleep(poll)
                    continue

                open_pos = _open_positions(symbol, magic)
                if signal_dir != 0 and not open_pos and len(open_pos) < int(c.get("live.max_open_positions", 1)):
                    atr_v = float(latest["atr"].iloc[-1])
                    if atr_v <= 0 or np.isnan(atr_v):
                        log.warning("Invalid ATR — skipping entry")
                    else:
                        # Use a fresh tick for the entry estimate
                        tick = mt5_connector.latest_tick(symbol)
                        entry = float(tick["ask"] if signal_dir == 1 else tick["bid"])
                        sl = entry - signal_dir * stop_mult * atr_v
                        tp = entry + signal_dir * take_mult * atr_v
                        lot = risk.position_size(equity, entry, sl)
                        if lot > 0:
                            _place_order(symbol, signal_dir, lot, sl, tp)
                        else:
                            log.warning("Computed lot=0 (likely stop too tight) — skipping")
            except Exception:
                log.exception("Live loop iteration failed — will retry after sleep")

            time.sleep(poll)

    log.info("Live loop exited cleanly")


if __name__ == "__main__":
    run()
