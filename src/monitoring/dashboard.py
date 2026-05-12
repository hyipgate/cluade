"""Streamlit dashboard — equity curve, recent predictions, open trades.

Run with:
    streamlit run src/monitoring/dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import text

from src.config import cfg
from src.data import db


st.set_page_config(page_title="XAUUSD Quant", layout="wide")


@st.cache_data(ttl=30)
def _load_predictions(symbol: str, tf: str) -> pd.DataFrame:
    c = cfg()
    engine = db.get_engine()
    sql = f"SELECT * FROM {c.get('data.predictions_table')} WHERE symbol=:s AND timeframe=:tf ORDER BY timestamp DESC LIMIT 500"
    try:
        df = pd.read_sql(text(sql), engine, params={"s": symbol, "tf": tf})
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp")


@st.cache_data(ttl=30)
def _load_trades(symbol: str) -> pd.DataFrame:
    c = cfg()
    engine = db.get_engine()
    sql = f"SELECT * FROM {c.get('data.trades_table')} WHERE symbol=:s ORDER BY entry_time DESC LIMIT 500"
    try:
        return pd.read_sql(text(sql), engine, params={"s": symbol})
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def _load_bars(symbol: str, tf: str) -> pd.DataFrame:
    return db.load_bars(symbol, tf).tail(500)


@st.cache_data(ttl=60)
def _load_model_metrics() -> dict | None:
    c = cfg()
    p = c.path("model.artifacts_dir") / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


@st.cache_data(ttl=60)
def _load_backtest() -> dict | None:
    root = cfg().root
    eq_path = root / "backtests" / "equity.csv"
    tr_path = root / "backtests" / "trades.csv"
    mt_path = root / "backtests" / "metrics.json"
    if not eq_path.exists():
        return None
    eq = pd.read_csv(eq_path, index_col=0, parse_dates=True).iloc[:, 0]
    trades = pd.read_csv(tr_path) if tr_path.exists() else pd.DataFrame()
    metrics = json.loads(mt_path.read_text()) if mt_path.exists() else {}
    return {"equity": eq, "trades": trades, "metrics": metrics}


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
c = cfg()
st.sidebar.title("XAUUSD Quant")
symbol = st.sidebar.text_input("Symbol", c.get("symbol.name"))
tf = st.sidebar.selectbox(
    "Timeframe",
    ["M5", "M15", "M30", "H1", "H4", "D1"],
    index=["M5", "M15", "M30", "H1", "H4", "D1"].index(c.get("symbol.primary_timeframe", "M15")),
)
st.sidebar.markdown("---")
paper = c.get("live.paper_mode", True)
enabled = c.get("live.enabled", False)
st.sidebar.metric("Live enabled", "yes" if enabled else "no")
st.sidebar.metric("Paper mode", "yes" if paper else "no")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_model, tab_backtest, tab_live = st.tabs(
    ["Overview", "Model", "Backtest", "Live"]
)


with tab_overview:
    st.subheader(f"{symbol} {tf} — recent bars")
    bars = _load_bars(symbol, tf)
    if bars.empty:
        st.info("No bars in DB yet. Run `scripts/01_download_data.py` first.")
    else:
        fig = go.Figure(go.Candlestick(
            x=bars.index, open=bars["open"], high=bars["high"],
            low=bars["low"], close=bars["close"],
        ))
        fig.update_layout(height=500, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=20, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(bars.tail(10), use_container_width=True)


with tab_model:
    st.subheader("Walk-forward OOF metrics")
    metrics = _load_model_metrics()
    if not metrics:
        st.info("No model metrics yet. Train with `scripts/03_train_model.py`.")
    else:
        cols = st.columns(3)
        cols[0].metric("OOF accuracy", f"{metrics['oof_accuracy']:.3f}")
        cols[1].metric("OOF F1 macro", f"{metrics['oof_f1_macro']:.3f}")
        cols[2].metric("Samples", metrics["n_samples"])
        st.markdown("**Class balance** (proportion of each label in the training set)")
        st.json(metrics.get("class_balance", {}))
        st.markdown("**Per-fold metrics**")
        st.dataframe(pd.DataFrame(metrics["folds"]), use_container_width=True)
        st.text(metrics.get("report", ""))


with tab_backtest:
    bt = _load_backtest()
    if bt is None:
        st.info("Run `scripts/04_backtest.py` to produce a backtest.")
    else:
        m = bt["metrics"]
        cols = st.columns(4)
        cols[0].metric("Final equity", f"${m['final_equity']:,.2f}")
        cols[1].metric("Sharpe", f"{m['sharpe']:.2f}" if isinstance(m['sharpe'], (int, float)) else str(m['sharpe']))
        cols[2].metric("Max drawdown", f"{m['max_drawdown']*100:.2f}%")
        cols[3].metric("Trades", m["n_trades"])
        eq = bt["equity"]
        fig = go.Figure(go.Scatter(x=eq.index, y=eq.values, mode="lines", name="Equity"))
        fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("**Recent trades**")
        st.dataframe(bt["trades"].tail(50), use_container_width=True)


with tab_live:
    st.subheader("Recent predictions")
    preds = _load_predictions(symbol, tf)
    if preds.empty:
        st.info("No predictions stored yet. Start the live bot with `scripts/05_live_bot.py`.")
    else:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=preds["timestamp"], y=preds["p_up"], name="p_up"))
        fig.add_trace(go.Scatter(x=preds["timestamp"], y=preds["p_down"], name="p_down"))
        fig.update_layout(height=350, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(preds.tail(30), use_container_width=True)

    st.subheader("Recent trades (paper or live)")
    trades = _load_trades(symbol)
    if trades.empty:
        st.info("No trade records yet.")
    else:
        st.dataframe(trades, use_container_width=True)
