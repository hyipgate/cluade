"""Round-trip test: random labels through the backtester should produce
metrics, equity, and trade ledger without crashing."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.features import technical


def _toy_bars(n: int = 800, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    drift = 0.0001
    rets = rng.normal(drift, 0.001, n)
    close = 2000 * np.exp(np.cumsum(rets))
    high = close * (1 + rng.uniform(0, 0.0006, n))
    low = close * (1 - rng.uniform(0, 0.0006, n))
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "open": op, "high": high, "low": low, "close": close,
    }, index=idx)


def test_backtest_roundtrip():
    bars = _toy_bars()
    bars["atr"] = technical.atr(bars["high"], bars["low"], bars["close"], 14)
    bars = bars.dropna()
    proba = pd.DataFrame({
        "p_down": np.full(len(bars), 0.2),
        "p_flat": np.full(len(bars), 0.3),
        "p_up": np.full(len(bars), 0.5),
    }, index=bars.index)
    # Force a few clear long signals
    proba.iloc[::40, 0] = 0.1
    proba.iloc[::40, 2] = 0.65
    result = run_backtest(bars, proba)
    assert "metrics" in result
    assert isinstance(result["equity"], pd.Series)
    assert isinstance(result["trades"], pd.DataFrame)
    # We injected up-signals so we expect at least one trade
    assert result["metrics"]["n_trades"] >= 1
