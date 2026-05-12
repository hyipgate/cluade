"""Run the backtest using the trained model and feature parquet."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest, save_results  # noqa: E402
from src.config import cfg  # noqa: E402
from src.features.build import feature_columns  # noqa: E402
from src.logging_setup import get_logger  # noqa: E402
from src.models.train import load_artifacts, predict_proba  # noqa: E402

log = get_logger(__name__)


def main() -> None:
    c = cfg()
    feats_path = c.root / "data" / "features.parquet"
    if not feats_path.exists():
        raise SystemExit("features.parquet missing — run 02_build_features.py first.")
    feats = pd.read_parquet(feats_path)

    artifacts = load_artifacts()
    proba = predict_proba(feats, artifacts)
    log.info("Predicted probabilities for %d bars", len(proba))

    # The backtester needs open/high/low/close + atr from `feats`
    bars_with_atr = feats[["open", "high", "low", "close", "atr"]].dropna()
    # ↑ build_features only set open/high/low/close on rows it computed atr for,
    # but to be defensive we also propagate open from the original bars frame
    # if needed.
    if "open" not in bars_with_atr.columns or bars_with_atr["open"].isna().any():
        # Pull missing opens from the bars table
        from src.data.db import load_bars
        raw = load_bars(c.get("symbol.name"), c.get("symbol.primary_timeframe"))
        bars_with_atr["open"] = bars_with_atr["open"].fillna(raw["open"])
        bars_with_atr["high"] = bars_with_atr["high"].fillna(raw["high"])
        bars_with_atr["low"] = bars_with_atr["low"].fillna(raw["low"])
        bars_with_atr["close"] = bars_with_atr["close"].fillna(raw["close"])

    result = run_backtest(bars_with_atr, proba)
    save_results(result)
    m = result["metrics"]
    log.info("=== Backtest summary ===")
    log.info("Final equity   : %.2f", m["final_equity"])
    log.info("Total return   : %.2f%%", 100 * m["total_return"])
    log.info("CAGR           : %.2f%%", 100 * m["cagr"])
    log.info("Sharpe         : %.2f", m["sharpe"])
    log.info("Sortino        : %.2f", m["sortino"])
    log.info("Max drawdown   : %.2f%%", 100 * m["max_drawdown"])
    log.info("Calmar         : %.2f", m["calmar"])
    log.info("Trades         : %d", m["n_trades"])
    log.info("Hit rate       : %.2f%%", 100 * m["hit_rate"])
    log.info("Profit factor  : %.2f", m["profit_factor"])


if __name__ == "__main__":
    main()
