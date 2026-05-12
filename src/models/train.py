"""Train an XGBoost classifier on triple-barrier labels with walk-forward CV.

Persists:
  - models/model.joblib      — fitted classifier + scaler + class layout
  - models/feature_list.json — exact column order at training time
  - models/metrics.json      — out-of-fold metrics
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                              precision_score, recall_score)
from sklearn.preprocessing import StandardScaler

from ..config import cfg
from ..features.build import feature_columns
from ..logging_setup import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Label encoding ↔ class probabilities
# ---------------------------------------------------------------------------
# Internally we map labels {-1, 0, +1} → {0, 1, 2} for sklearn/XGBoost.
LABEL_TO_IDX = {-1: 0, 0: 1, 1: 2}
IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}


def _encode(y: pd.Series) -> np.ndarray:
    return y.map(LABEL_TO_IDX).astype(int).values


def _make_model() -> object:
    c = cfg()
    kind = c.get("model.type", "xgboost").lower()
    if kind == "xgboost":
        from xgboost import XGBClassifier
        params = dict(c.get("model.xgboost", {}))
        # Let XGBoost pick the right objective/num_class based on y so that
        # folds with only 2 of the 3 classes still train successfully.
        params.pop("num_class", None)
        params.pop("objective", None)
        return XGBClassifier(**params)
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=2000, n_jobs=-1, multi_class="multinomial")
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=42)
    raise ValueError(f"Unknown model type: {kind}")


# ---------------------------------------------------------------------------
# Walk-forward splits with an embargo gap
# ---------------------------------------------------------------------------
def walk_forward_splits(
    n: int, n_splits: int, embargo: int
) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) tuples for `n_splits` expanding-window folds."""
    fold = n // (n_splits + 1)
    for k in range(n_splits):
        train_end = fold * (k + 1)
        test_start = train_end + embargo
        test_end = min(test_start + fold, n)
        if test_start >= n:
            return
        yield np.arange(0, train_end), np.arange(test_start, test_end)


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------
def train(features: pd.DataFrame) -> dict:
    """Fit on `features` (the output of features.build.build_features)."""
    c = cfg()
    target = c.get("model.target", "tb_label")

    df = features.dropna(subset=[target]).copy()
    feat_cols = feature_columns(df)
    df = df.dropna(subset=feat_cols)
    log.info("Training on %d rows × %d features", len(df), len(feat_cols))

    X = df[feat_cols].values.astype(np.float32)
    y_raw = df[target].astype(int)
    y = _encode(y_raw)

    # ----- walk-forward OOF metrics ----------------------------------------
    n_splits = int(c.get("model.walkforward.n_splits", 5))
    embargo = int(c.get("model.walkforward.embargo_bars", 24))
    oof_pred = np.full_like(y, fill_value=-1)
    oof_proba = np.full((len(y), 3), np.nan)
    fold_metrics: list[dict] = []

    for fold_i, (tr_idx, te_idx) in enumerate(
        walk_forward_splits(len(df), n_splits, embargo), start=1
    ):
        scaler = StandardScaler().fit(X[tr_idx])
        Xtr = scaler.transform(X[tr_idx])
        Xte = scaler.transform(X[te_idx])
        # Re-encode this fold's labels to a contiguous 0..K-1 range so
        # XGBoost is happy when a class is missing from the training subset.
        present = np.unique(y[tr_idx])
        local_remap = {int(v): i for i, v in enumerate(present)}
        y_tr_local = np.array([local_remap[int(v)] for v in y[tr_idx]])
        model = _make_model()
        model.fit(Xtr, y_tr_local)
        if hasattr(model, "predict_proba"):
            raw_proba = model.predict_proba(Xte)
        else:  # pragma: no cover
            raw_proba = np.eye(len(present))[model.predict(Xte)]
        # Expand to a fixed (n, 3) shape even if a fold's training set was
        # missing one of the three classes — fill missing class with zeros.
        proba = np.zeros((raw_proba.shape[0], 3), dtype=raw_proba.dtype)
        for col, orig_cls in enumerate(present):
            proba[:, int(orig_cls)] = raw_proba[:, col]
        pred = proba.argmax(axis=1)
        oof_pred[te_idx] = pred
        oof_proba[te_idx] = proba
        fm = {
            "fold": fold_i,
            "n_train": int(len(tr_idx)),
            "n_test": int(len(te_idx)),
            "acc": float(accuracy_score(y[te_idx], pred)),
            "f1_macro": float(f1_score(y[te_idx], pred, average="macro")),
            "precision_macro": float(precision_score(y[te_idx], pred, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y[te_idx], pred, average="macro", zero_division=0)),
        }
        fold_metrics.append(fm)
        log.info("Fold %d: acc=%.3f f1=%.3f", fold_i, fm["acc"], fm["f1_macro"])

    valid = oof_pred != -1
    overall = {
        "n_samples": int(len(y)),
        "n_oof": int(valid.sum()),
        "oof_accuracy": float(accuracy_score(y[valid], oof_pred[valid])),
        "oof_f1_macro": float(f1_score(y[valid], oof_pred[valid], average="macro")),
        "class_balance": {
            str(IDX_TO_LABEL[i]): float(np.mean(y == i)) for i in range(3)
        },
        "folds": fold_metrics,
        "report": classification_report(
            y[valid], oof_pred[valid],
            target_names=[f"label_{IDX_TO_LABEL[i]}" for i in range(3)],
            zero_division=0,
        ),
    }

    # ----- final fit on all data -------------------------------------------
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    final_present = np.unique(y)
    final_remap = {int(v): i for i, v in enumerate(final_present)}
    y_local = np.array([final_remap[int(v)] for v in y])
    final_model = _make_model()
    final_model.fit(Xs, y_local)
    log.info("Trained final model on %d rows (classes present: %s)",
             len(Xs), list(map(int, final_present)))

    # ----- persist artefacts -----------------------------------------------
    art_dir: Path = c.path("model.artifacts_dir")
    art_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": final_model, "scaler": scaler,
         "classes_present": [int(v) for v in final_present]},
        art_dir / "model.joblib",
    )
    (art_dir / "feature_list.json").write_text(json.dumps(feat_cols, indent=2))
    (art_dir / "metrics.json").write_text(json.dumps(overall, indent=2, default=str))
    (art_dir / "trained_at.txt").write_text(datetime.utcnow().isoformat() + "Z")
    log.info("Saved model artefacts to %s", art_dir)

    return overall


# ---------------------------------------------------------------------------
# Inference helpers used by backtester + live bot
# ---------------------------------------------------------------------------
def load_artifacts() -> dict:
    c = cfg()
    art_dir = c.path("model.artifacts_dir")
    bundle = joblib.load(art_dir / "model.joblib")
    feat_cols = json.loads((art_dir / "feature_list.json").read_text())
    return {
        "model": bundle["model"],
        "scaler": bundle["scaler"],
        "features": feat_cols,
        "classes_present": bundle.get("classes_present", [0, 1, 2]),
    }


def predict_proba(features, artifacts=None):
    """Return per-row probabilities for classes (-1, 0, +1).

    Always returns three columns (p_down, p_flat, p_up) even if the trained
    model has fewer classes — missing class columns are filled with zeros.
    """
    artifacts = artifacts or load_artifacts()
    cols = artifacts["features"]
    df = features[cols].dropna()
    Xs = artifacts["scaler"].transform(df.values.astype(np.float32))
    raw = artifacts["model"].predict_proba(Xs)
    classes_present = artifacts.get("classes_present", [0, 1, 2])
    out = np.zeros((raw.shape[0], 3), dtype=raw.dtype)
    for col, orig_cls in enumerate(classes_present):
        out[:, int(orig_cls)] = raw[:, col]
    return pd.DataFrame(out, index=df.index, columns=["p_down", "p_flat", "p_up"])
