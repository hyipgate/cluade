"""Performance metrics for equity-curve backtests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def annualisation_factor(index: pd.DatetimeIndex) -> float:
    """Estimate bars-per-year for `index` (assumes mostly uniform sampling)."""
    if len(index) < 2:
        return 1.0
    delta = (index[-1] - index[0]).total_seconds()
    bars = len(index) - 1
    seconds_per_bar = delta / bars
    seconds_per_year = 365.25 * 24 * 3600
    return seconds_per_year / max(seconds_per_bar, 1.0)


def sharpe(returns: pd.Series, rf: float = 0.0) -> float:
    if returns.std() == 0 or returns.empty:
        return float("nan")
    ann = annualisation_factor(returns.index)
    mu = returns.mean() * ann
    sigma = returns.std() * np.sqrt(ann)
    return float((mu - rf) / sigma)


def sortino(returns: pd.Series, rf: float = 0.0) -> float:
    downside = returns[returns < 0]
    if downside.empty or downside.std() == 0:
        return float("nan")
    ann = annualisation_factor(returns.index)
    mu = returns.mean() * ann
    sigma = downside.std() * np.sqrt(ann)
    return float((mu - rf) / sigma)


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
    if equity.empty:
        return 0.0, None, None
    peak = equity.cummax()
    dd = (equity / peak) - 1.0
    trough = dd.idxmin()
    peak_at_trough = equity.loc[:trough].idxmax()
    return float(dd.min()), peak_at_trough, trough


def cagr(equity: pd.Series) -> float:
    if equity.empty or equity.iloc[0] <= 0:
        return float("nan")
    seconds = (equity.index[-1] - equity.index[0]).total_seconds()
    years = max(seconds / (365.25 * 24 * 3600), 1e-9)
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def calmar(equity: pd.Series) -> float:
    mdd, _, _ = max_drawdown(equity)
    if mdd == 0:
        return float("nan")
    return float(cagr(equity) / abs(mdd))


def hit_rate(trades: pd.DataFrame) -> float:
    if trades.empty:
        return float("nan")
    return float((trades["pnl"] > 0).mean())


def profit_factor(trades: pd.DataFrame) -> float:
    if trades.empty:
        return float("nan")
    wins = trades.loc[trades["pnl"] > 0, "pnl"].sum()
    losses = -trades.loc[trades["pnl"] < 0, "pnl"].sum()
    return float(wins / losses) if losses > 0 else float("inf")


def summarise(equity: pd.Series, trades: pd.DataFrame) -> dict:
    returns = equity.pct_change().dropna()
    mdd, peak, trough = max_drawdown(equity)
    return {
        "final_equity": float(equity.iloc[-1]) if not equity.empty else float("nan"),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1) if len(equity) > 1 else float("nan"),
        "cagr": cagr(equity),
        "sharpe": sharpe(returns),
        "sortino": sortino(returns),
        "max_drawdown": mdd,
        "drawdown_peak": str(peak) if peak is not None else None,
        "drawdown_trough": str(trough) if trough is not None else None,
        "calmar": calmar(equity),
        "n_trades": int(len(trades)),
        "hit_rate": hit_rate(trades),
        "profit_factor": profit_factor(trades),
        "avg_trade": float(trades["pnl"].mean()) if not trades.empty else float("nan"),
    }
