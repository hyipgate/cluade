"""Train the model from the cached feature parquet."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import cfg  # noqa: E402
from src.logging_setup import get_logger  # noqa: E402
from src.models.train import train  # noqa: E402

log = get_logger(__name__)


def main() -> None:
    c = cfg()
    feats_path = c.root / "data" / "features.parquet"
    if not feats_path.exists():
        raise SystemExit("features.parquet missing — run 02_build_features.py first.")
    feats = pd.read_parquet(feats_path)
    metrics = train(feats)
    log.info("Training complete — OOF accuracy %.3f, F1 %.3f",
             metrics["oof_accuracy"], metrics["oof_f1_macro"])
    log.info("Per-class report:\n%s", metrics.get("report", ""))
    log.info("Metrics also saved to %s",
             c.path("model.artifacts_dir") / "metrics.json")


if __name__ == "__main__":
    main()
