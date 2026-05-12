"""Labelling: triple-barrier method (López de Prado, AFML ch. 3).

For each bar we set three barriers (upper, lower, vertical/time) and label
according to which one is hit first:
    +1  upper barrier hit  → favourable long
    -1  lower barrier hit  → favourable short
     0  vertical barrier   → no decision
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier(
    close: pd.Series,
    atr_series: pd.Series,
    horizon: int = 24,
    up_mult: float = 2.0,
    dn_mult: float = 2.0,
    min_return: float = 0.0,
) -> pd.Series:
    """Return an integer label series aligned with `close`.

    Parameters
    ----------
    close : pd.Series
        Mid/close prices indexed by timestamp.
    atr_series : pd.Series
        ATR aligned with `close` (volatility scale for barriers).
    horizon : int
        Maximum bars before the vertical barrier closes the trade.
    up_mult, dn_mult : float
        Barrier sizes in ATR multiples.
    min_return : float
        If neither barrier hit, label as 0; if the final pct return is
        less than this in abs value, label as 0 even at horizon end.
    """
    close = close.astype(float)
    atr_series = atr_series.astype(float)
    n = len(close)
    labels = np.zeros(n, dtype=np.int8)

    # Pre-compute arrays for speed
    c = close.values
    a = atr_series.values
    for i in range(n):
        sigma = a[i]
        if not np.isfinite(sigma) or sigma <= 0:
            labels[i] = 0
            continue
        up = c[i] + up_mult * sigma
        dn = c[i] - dn_mult * sigma
        end = min(i + horizon, n - 1)
        hit = 0
        for j in range(i + 1, end + 1):
            if c[j] >= up:
                hit = 1
                break
            if c[j] <= dn:
                hit = -1
                break
        if hit == 0:
            ret = (c[end] - c[i]) / c[i]
            if ret > min_return:
                hit = 1
            elif ret < -min_return:
                hit = -1
        labels[i] = hit
    out = pd.Series(labels, index=close.index, name="tb_label")
    # The last `horizon` bars don't have a settled label — mark them NaN so
    # they're excluded from training.
    out.iloc[-horizon:] = np.nan
    return out


def forward_return(close: pd.Series, n: int = 1) -> pd.Series:
    return (close.shift(-n) / close - 1.0).rename(f"fwd_ret_{n}")
