"""Compute features (and triple-barrier labels) from stored bars.

The features DataFrame is cached as a parquet file under data/features.parquet
so subsequent steps don't recompute it from scratch.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import cfg  # noqa: E402
from src.data import db  # noqa: E402
from src.features.build import build_features  # noqa: E402
from src.logging_setup import get_logger  # noqa: E402

log = get_logger(__name__)


def main() -> None:
    c = cfg()
    symbol = c.get("symbol.name")
    tf = c.get("symbol.primary_timeframe")
    bars = db.load_bars(symbol, tf)
    if bars.empty:
        raise SystemExit("No bars in DB — run 01_download_data.py first.")
    feats = build_features(bars)
    out = c.root / "data" / "features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out)
    log.info("Wrote %s — %d rows × %d cols", out, *feats.shape)


if __name__ == "__main__":
    main()
