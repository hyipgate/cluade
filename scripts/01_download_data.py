"""Download historical bars from MT5 into the local SQLite DB."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ingest import download_history  # noqa: E402
from src.logging_setup import get_logger  # noqa: E402

log = get_logger(__name__)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", help="Override symbol (defaults to config)")
    ap.add_argument("--timeframe", help="Override timeframe")
    ap.add_argument("--start", help="History start (YYYY-MM-DD)")
    args = ap.parse_args()
    n = download_history(args.symbol, args.timeframe, args.start)
    log.info("Done — %d bars upserted", n)


if __name__ == "__main__":
    main()
