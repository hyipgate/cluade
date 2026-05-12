"""Combine all features and the label into one model-ready DataFrame."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import cfg
from ..logging_setup import get_logger
from . import labels, technical

log = get_logger(__name__)


def build_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute features from OHLCV bars. Returns a leak-free DataFrame."""
    if bars.empty:
        return bars
    c = cfg()
    o, h, l, cl = bars["open"], bars["high"], bars["low"], bars["close"]
    v = bars["tick_volume"].astype(float)
    spread = bars["spread"].astype(float)

    out = pd.DataFrame(index=bars.index)

    # ---- price/return features --------------------------------------------
    for n in c.get("features.return_windows", [1, 3, 5, 12]):
        out[f"logret_{n}"] = technical.log_returns(cl, n)
    for w in c.get("features.vol_windows", [12, 48]):
        out[f"vol_{w}"] = technical.realized_vol(cl, w)

    # ---- moving-average distance ------------------------------------------
    for w in (20, 50, 100, 200):
        sma = technical.sma(cl, w)
        out[f"sma_{w}_dist"] = (cl - sma) / sma

    # ---- RSI --------------------------------------------------------------
    for n in c.get("features.rsi_periods", [7, 14, 21]):
        out[f"rsi_{n}"] = technical.rsi(cl, n)

    # ---- MACD -------------------------------------------------------------
    m = technical.macd(
        cl,
        fast=c.get("features.macd_fast", 12),
        slow=c.get("features.macd_slow", 26),
        signal=c.get("features.macd_signal", 9),
    )
    out = out.join(m)

    # ---- Bollinger --------------------------------------------------------
    bb = technical.bollinger_bands(
        cl, n=c.get("features.bb_period", 20), k=c.get("features.bb_std", 2.0)
    )
    out = out.join(bb)

    # ---- ATR (also used for stops & labels) -------------------------------
    atr_n = c.get("features.atr_period", 14)
    out["atr"] = technical.atr(h, l, cl, atr_n)
    out["atr_pct"] = out["atr"] / cl

    # ---- ADX & DI ---------------------------------------------------------
    out = out.join(technical.adx(h, l, cl, 14))

    # ---- Donchian breakouts -----------------------------------------------
    don = technical.donchian(h, l, 20)
    out = out.join(don)
    out["don_pos"] = (cl - don["don_lo"]) / (don["don_up"] - don["don_lo"]).replace(0, np.nan)

    # ---- Stochastic -------------------------------------------------------
    out = out.join(technical.stochastic(h, l, cl, 14, 3))

    # ---- Microstructure / session ----------------------------------------
    out["spread_norm"] = spread / spread.rolling(96, min_periods=12).mean()
    out["volume_norm"] = v / v.rolling(96, min_periods=12).mean()
    out["hour"] = bars.index.hour
    out["dow"] = bars.index.dayofweek
    # Three "trading sessions" expressed cyclically.
    out["sin_hour"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["cos_hour"] = np.cos(2 * np.pi * out["hour"] / 24.0)

    # ---- Candle structure ------------------------------------------------
    body = (cl - o)
    rng = (h - l).replace(0, np.nan)
    out["body_pct"] = body / rng
    out["upper_wick"] = (h - cl.where(cl > o, o)) / rng
    out["lower_wick"] = (cl.where(cl < o, o) - l) / rng

    # ---- Label ------------------------------------------------------------
    out["tb_label"] = labels.triple_barrier(
        cl,
        out["atr"],
        horizon=c.get("features.tb_horizon_bars", 24),
        up_mult=c.get("features.tb_upper_atr_mult", 2.0),
        dn_mult=c.get("features.tb_lower_atr_mult", 2.0),
        min_return=c.get("features.tb_min_return", 0.0),
    )

    # Carry close so the backtester can replay execution prices.
    out["close"] = cl
    out["high"] = h
    out["low"] = l

    log.info("Built %d feature columns over %d bars", out.shape[1], out.shape[0])
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All columns in `df` that should be fed to the model."""
    drop = {"close", "high", "low", "tb_label", "hour", "dow"}
    return [c for c in df.columns if c not in drop]
