"""Start the live (or paper) trading loop. Refuses to run if config.live.enabled = false."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.live.bot import run  # noqa: E402


if __name__ == "__main__":
    run()
