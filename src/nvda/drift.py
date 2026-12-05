"""Drift / bias detection.

Data drift: two-sample KS test of the most recent valid bars versus a reference
window immediately preceding them, on log return, |log return| (volatility proxy)
and log volume. Performance drift (bias): rolling Brier of matured predictions
versus the causal baseline on the same outcomes. Malformed rows are excluded
before this runs, so data-quality failures are never counted as statistical drift.
"""
from __future__ import annotations

import bisect
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import policy


def _series(df: pd.DataFrame, removed: Iterable[str] = ()) -> pd.DataFrame:
    """Returns between consecutive valid bars. A return that spans a removed (invalid)
    bar is a multi-day return and is dropped, so data-quality gaps cannot fake drift."""
    r = np.log(df["close"].astype(float)).diff()
    s = pd.DataFrame({
        "log_return": r,
        "abs_return": r.abs(),
        "log_volume": np.log1p(df["volume"].astype(float)),
    })
    gaps = sorted(d for d in removed if isinstance(d, str))
    if gaps:
        dates = list(df["date"])
        spans = [i > 0 and bisect.bisect_right(gaps, dates[i - 1]) < bisect.bisect_left(gaps, dates[i])
                 for i in range(len(dates))]
        s = s[~np.array(spans)]
    return s.iloc[1:]


def data_drift(valid: pd.DataFrame, removed: Iterable[str] = ()) -> dict[str, Any]:
    s = _series(valid, removed)
    n_recent, n_ref = policy.DRIFT_RECENT_WINDOW, policy.DRIFT_REFERENCE_WINDOW
    out: dict[str, Any] = {
        "method": "ks_2samp", "recent_window": n_recent, "reference_window": n_ref,
        "p_threshold": policy.DRIFT_P_VALUE, "features": {},
    }
    if len(s) < policy.DRIFT_MIN_RECENT + 30:
        out.update(sufficient=False, detected=False, reason="insufficient_rows", rows=len(s))
        return out
    recent = s.iloc[-n_recent:]
    ref = s.iloc[max(0, len(s) - n_recent - n_ref): len(s) - n_recent]
    detected = False
    min_p = 1.0
    for f in policy.DRIFT_FEATURES:
        res = ks_2samp(recent[f].values, ref[f].values)
        p = float(res.pvalue)
        hit = p < policy.DRIFT_P_VALUE
        detected |= hit
        min_p = min(min_p, p)
        out["features"][f] = {"statistic": float(res.statistic), "p_value": p, "drift": hit,
                              "recent_mean": float(recent[f].mean()), "ref_mean": float(ref[f].mean())}
    out.update(sufficient=True, detected=detected, min_p_value=min_p,
               statistic=max(v["statistic"] for v in out["features"].values()),
               reference_rows=len(ref), recent_rows=len(recent))
    return out


def performance_drift(matured: list[dict[str, Any]]) -> dict[str, Any]:
    """matured: [{probability_up, baseline, label}] for settled PREDICTED events."""
    out: dict[str, Any] = {"min_matured": policy.PERF_MIN_MATURED, "window": policy.PERF_WINDOW,
                           "margin": policy.PERF_BRIER_MARGIN, "matured": len(matured)}
    if len(matured) < policy.PERF_MIN_MATURED:
        out.update(sufficient=False, detected=False)
        return out
    w = matured[-policy.PERF_WINDOW:]
    y = np.array([m["label"] for m in w], dtype=float)
    p = np.array([m["probability_up"] for m in w], dtype=float)
    b = np.array([m["baseline"] for m in w], dtype=float)
    mb, bb = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
    out.update(sufficient=True, model_brier=mb, baseline_brier=bb,
               accuracy=float(((p > 0.5) == (y == 1)).mean()),
               detected=mb > bb + policy.PERF_BRIER_MARGIN)
    return out


def drift_check(valid: pd.DataFrame, matured: list[dict[str, Any]],
                removed: Iterable[str] = ()) -> dict[str, Any]:
    d, p = data_drift(valid, removed), performance_drift(matured)
    return {"detected": bool(d["detected"] or p["detected"]),
            "statistic": d.get("statistic"), "threshold": policy.DRIFT_P_VALUE,
            "data": d, "performance": p}
