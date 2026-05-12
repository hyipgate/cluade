"""End-to-end orchestrator: data → features → train → backtest.

Useful for a fresh run on a new machine. The live bot is NOT started here —
you must run scripts/05_live_bot.py separately after sanity-checking config.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.backtest.engine import run_backtest, save_results  # noqa: E402
from src.config import cfg  # noqa: E402
from src.data import db  # noqa: E402
from src.data.ingest import download_history  # noqa: E402
from src.features.build import build_features  # noqa: E402
from src.logging_setup import get_logger  # noqa: E402
from src.models.train import load_artifacts, predict_proba, train  # noqa: E402

log = get_logger(__name__)


def main() -> None:
    c = cfg()
    symbol = c.get("symbol.name")
    tf = c.get("symbol.primary_timeframe")

    log.info("STEP 1: download history")
    download_history()

    log.info("STEP 2: build features")
    bars = db.load_bars(symbol, tf)
    feats = build_features(bars)
    out = c.root / "data" / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out)

    log.info("STEP 3: train model")
    metrics = train(feats)
    log.info("OOF accuracy=%.3f F1=%.3f", metrics["oof_accuracy"], metrics["oof_f1_macro"])

    log.info("STEP 4: backtest")
    artifacts = load_artifacts()
    proba = predict_proba(feats, artifacts)
    result = run_backtest(feats[["open", "high", "low", "close", "atr"]].dropna(), proba)
    save_results(result)
    m = result["metrics"]
    log.info("Backtest Sharpe=%.2f MaxDD=%.2f%% Trades=%d",
             m["sharpe"], 100 * m["max_drawdown"], m["n_trades"])
    log.info("Pipeline complete. Launch dashboard with `streamlit run src/monitoring/dashboard.py`")


if __name__ == "__main__":
    main()
