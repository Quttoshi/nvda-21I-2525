"""Causal feature engineering. Every feature at row t uses only rows <= t.

The label at row t (close[t+1] > close[t]) is the only forward-looking column and is
never used as an input; the last row has no label (NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import policy

FEATURES = [
    "ret_1", "ret_2", "ret_3", "ret_4", "ret_5",
    "vol_5", "vol_20",
    "ma10_ratio", "ma50_ratio",
    "hl_range",
    "volume_z20",
    "baseline",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: valid bars sorted ascending. Returns features + 'label' + 'date'."""
    out = pd.DataFrame({"date": df["date"].values})
    close = df["close"].astype(float).values
    logc = np.log(close)
    r = pd.Series(logc).diff()
    for k in range(1, 6):
        out[f"ret_{k}"] = r.shift(k - 1).values
    out["vol_5"] = r.rolling(5).std().values
    out["vol_20"] = r.rolling(20).std().values
    c = pd.Series(close)
    out["ma10_ratio"] = (c / c.rolling(10).mean() - 1.0).values
    out["ma50_ratio"] = (c / c.rolling(50).mean() - 1.0).values
    out["hl_range"] = ((df["high"].values - df["low"].values) / close)
    lv = pd.Series(np.log1p(df["volume"].astype(float).values))
    sd = lv.rolling(20).std().replace(0, np.nan)
    out["volume_z20"] = ((lv - lv.rolling(20).mean()) / sd).fillna(0.0).values

    nxt = c.shift(-1)
    label = (nxt > c).astype(float)
    label[nxt.isna()] = np.nan
    out["label"] = label.values

    # Causal baseline (spec scoring rule): UP fraction over up to 60 labeled transitions
    # that are already visible at t, i.e. labels of rows t-60..t-1.
    lo, hi = policy.BASELINE_CLIP
    prev = pd.Series(label).shift(1)
    base = prev.rolling(policy.BASELINE_WINDOW, min_periods=1).mean().fillna(0.5)
    out["baseline"] = base.clip(lo, hi).values
    return out


def training_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Rows with complete features and a known label."""
    f = build_features(df)
    return f.dropna(subset=FEATURES + ["label"]).reset_index(drop=True)


def latest_row(df: pd.DataFrame) -> pd.DataFrame | None:
    """Feature row for the last bar (prediction time); None if features incomplete."""
    if len(df) < policy.MIN_HISTORY_ROWS:
        return None
    f = build_features(df).iloc[[-1]]
    if f[FEATURES].isna().any(axis=None):
        return None
    return f
