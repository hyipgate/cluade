# XAUUSD Quant — End-to-End ML Trading on MetaTrader 5

A complete research-to-production pipeline for ML-based intraday gold trading.
Pulls bars from a local MetaTrader 5 terminal, engineers features, trains an
XGBoost classifier on triple-barrier labels, runs a realistic vectorised
backtest, and (optionally) drives a paper or live trading bot through MT5.

## What's in the box

```
xauusd_quant/
├── config.yaml              # All knobs in one place
├── requirements.txt
├── README.md
├── scripts/
│   ├── 01_download_data.py  # MT5 → SQLite
│   ├── 02_build_features.py # Indicators + triple-barrier labels
│   ├── 03_train_model.py    # Walk-forward XGBoost
│   ├── 04_backtest.py       # Vectorised backtest + metrics
│   ├── 05_live_bot.py       # Live / paper trading loop
│   └── run_pipeline.py      # One-shot data → backtest
├── src/
│   ├── config.py            # YAML config loader
│   ├── logging_setup.py     # Rotating-file logger
│   ├── data/                # MT5 connector, SQLite storage
│   ├── features/            # Indicators, triple-barrier labels, builder
│   ├── models/              # XGBoost training & inference
│   ├── backtest/            # Engine + performance metrics
│   ├── live/                # Live bot + risk / kill-switch
│   └── monitoring/          # Streamlit dashboard
└── tests/                   # pytest unit tests
```

## Prerequisites

- **Windows** (the `MetaTrader5` Python package is Windows-only).
- **MetaTrader 5** terminal installed and logged in to your broker (demo or
  live). Make sure XAUUSD (or your broker's gold symbol) is visible in Market
  Watch — adjust `symbol.name` in `config.yaml` if it has a suffix like
  `XAUUSD.m`, `XAUUSDpro`, etc.
- **Python 3.10+**.

## Setup

```powershell
cd xauusd_quant
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Then open `config.yaml` and review:

- `mt5.*` — leave `null` to use the currently logged-in terminal; fill in
  login/password/server to force a specific account.
- `symbol.name` — exact gold symbol on your broker.
- `symbol.history_start` — how far back to pull bars (XAUUSD M15 going to
  2018 ≈ 175k bars, very manageable).
- `backtest.spread_points`, `commission_per_lot` — match your broker's terms.
- `live.enabled` — leave **false** until you've validated the backtest.
- `live.paper_mode` — leave **true** for the first live runs. Orders are
  logged but not sent to the broker.

## Run the full pipeline

End-to-end on a fresh machine:

```powershell
python scripts/run_pipeline.py
```

This does, in order: download history → build features → walk-forward train
→ vectorised backtest. Outputs land in `data/`, `models/`, and `backtests/`.

Or step by step, which is what you'll do during research:

```powershell
python scripts/01_download_data.py
python scripts/02_build_features.py
python scripts/03_train_model.py
python scripts/04_backtest.py
```

Open the dashboard to inspect results:

```powershell
streamlit run src/monitoring/dashboard.py
```

## How the model decides

1. **Features** — log returns over 7 windows, RSI (3 periods), MACD, Bollinger,
   ATR, ADX/DMI, Donchian, stochastic, candle-structure, volume/spread
   normalisation, plus cyclical hour-of-day. ~50 columns total.
2. **Labels** — triple-barrier (López de Prado AFML ch. 3). For each bar,
   set an upper barrier at `+2 × ATR`, a lower at `−2 × ATR`, and a vertical
   barrier 24 bars (= 6 h on M15) out. Label = sign of the first barrier hit.
3. **Model** — XGBoost multinomial classifier producing
   `(p_down, p_flat, p_up)`.
4. **Validation** — 5-fold walk-forward with a 24-bar embargo between train
   and test to neutralise label-overlap leakage.
5. **Trading rule** — enter long when `p_up ≥ 0.55` and `p_up > p_down`.
   Mirror for short. Bracket trade with ATR-based SL/TP. One position at a
   time (configurable).
6. **Risk** — position size = `equity × risk_per_trade / stop_distance × contract`.
   Daily kill-switch flattens new entries if account drops more than
   `max_daily_loss_pct`.

## Going live — step by step

> **Read this section in full before flipping any switches.** A live bot can
> burn real money very fast.

1. **Validate on history.** Run the backtest. Aim for Sharpe ≥ 1.0 net of
   costs, Calmar ≥ 0.5, profit factor ≥ 1.3, and a *plausible* trade count
   (not 3 lucky outliers).
2. **Stress costs.** In `config.yaml`, double `spread_points` and
   `commission_per_lot` and rerun the backtest. If the strategy dies, it
   isn't real edge.
3. **Walk-forward validation, not just OOF.** Re-train every N bars and trade
   only on data the model has never seen. This is built into `scripts/
   03_train_model.py` via `walk_forward_splits`, but you should also retrain
   on rolling windows in production.
4. **Open a demo account.** Point MT5 at a demo server with realistic spreads.
   Set `live.enabled: true` and `live.paper_mode: true`. The bot will log
   what it *would* trade — review the log for at least a week.
5. **Switch to demo orders.** Set `paper_mode: false` on the demo account.
   The bot now places real orders, but on virtual money. Watch the dashboard.
6. **Production.** Only after the demo matches backtest behaviour reasonably
   well, switch MT5 to your live broker. Start with `risk_per_trade: 0.0025`
   (0.25%) and small `max_lot`. Increase only after consistent results.

To start the bot:

```powershell
python scripts/05_live_bot.py
```

Ctrl-C exits cleanly.

## Tests

```powershell
pytest -q
```

The tests cover indicator correctness, leak-freedom, label sanity, and a
backtest round-trip on synthetic bars — they don't require MT5.

## Common pitfalls (read before debugging in anger)

- **`Symbol XAUUSD not found`** — your broker's symbol has a suffix. Set
  `symbol.name` to whatever Market Watch shows.
- **Empty bars after download** — MT5 only serves history for symbols you've
  opened in Market Watch. Right-click → Show.
- **Probabilities all collapse to flat (label 0)** — class imbalance. Try
  reducing `tb_min_return`, increasing horizon, or training a binary model
  on direction only.
- **Backtest looks too good** — almost always lookahead. Check that any
  custom feature uses only `.shift(1)` or strictly backward-windowed ops.
  Re-run with very pessimistic `spread_points` (e.g. 50) to sanity-check.
- **Live and backtest diverge** — MT5 bars before the bar closes are still
  forming; predict only on the previous closed bar. The bot already does
  this via `last_bar_ts` tracking.

## Roadmap (where to extend)

- Add online retraining (every N days) and model registry.
- Multi-symbol portfolio with correlation-aware sizing.
- Replace XGBoost with a sequence model (LSTM/Transformer) once features
  are in good shape.
- Slack/Telegram alerts on entries, fills, and kill-switch triggers.

---

License: MIT. Not financial advice. Trade at your own risk.
