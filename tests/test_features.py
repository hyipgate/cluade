"""Smoke + correctness tests for indicators, labels, and feature pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import labels, technical
from src.features.build import build_features


def _toy_bars(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    rets = rng.normal(0, 0.0008, size=n)
    close = 2000 * np.exp(np.cumsum(rets))
    high = close * (1 + rng.uniform(0, 0.0008, n))
    low = close * (1 - rng.uniform(0, 0.0008, n))
    op = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "open": op, "high": high, "low": low, "close": close,
        "tick_volume": rng.integers(100, 1000, n),
        "spread": rng.integers(10, 40, n),
        "real_volume": np.zeros(n, dtype=int),
    }, index=idx)


def test_rsi_within_bounds():
    bars = _toy_bars()
    r = technical.rsi(bars["close"], 14).dropna()
    assert (r >= 0).all() and (r <= 100).all()


def test_atr_positive():
    bars = _toy_bars()
    a = technical.atr(bars["high"], bars["low"], bars["close"], 14).dropna()
    assert (a > 0).all()


def test_bb_lower_below_upper():
    bars = _toy_bars()
    bb = technical.bollinger_bands(bars["close"], 20, 2.0).dropna()
    assert (bb["bb_up"] >= bb["bb_lo"]).all()


def test_log_returns_no_lookahead():
    bars = _toy_bars(50)
    r = technical.log_returns(bars["close"], 1)
    # The first value must be NaN, no future leakage
    assert pd.isna(r.iloc[0])
    # Manual recomputation matches
    manual = np.log(bars["close"].iloc[1] / bars["close"].iloc[0])
    assert pytest.approx(manual, rel=1e-12) == r.iloc[1]


def test_triple_barrier_last_bars_nan():
    bars = _toy_bars(300)
    atr_s = technical.atr(bars["high"], bars["low"], bars["close"], 14)
    lab = labels.triple_barrier(bars["close"], atr_s, horizon=10, up_mult=2.0, dn_mult=2.0)
    assert lab.iloc[-10:].isna().all()
    valid = lab.dropna()
    assert set(valid.unique()).issubset({-1, 0, 1})


def test_build_features_runs():
    bars = _toy_bars(400)
    feats = build_features(bars)
    assert "atr" in feats.columns
    assert "rsi_14" in feats.columns
    assert "tb_label" in feats.columns
    # Should produce some rows with no NaN in core columns
    core = feats[["rsi_14", "atr", "macd"]].dropna()
    assert len(core) > 100
