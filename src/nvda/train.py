"""Training, walk-forward evaluation, MLflow logging and the promotion quality gate."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import TimeSeriesSplit

from . import policy
from .data import canonical_sha256, df_to_bars
from .features import FEATURES, training_frame
from .model import MODEL_FAMILIES, ShrunkModel
from .registry import Registry, utcnow

log = logging.getLogger("nvda.train")


# ---------------------------------------------------------------- metrics
def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def score(p: np.ndarray, y: np.ndarray, base: np.ndarray) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) > 0.5).astype(int)
    b, bb = brier(p, y), brier(base, y)
    out = {
        "n": int(len(y)),
        "accuracy": float((pred == y).mean()) if len(y) else float("nan"),
        "brier": b,
        "baseline_brier": bb,
        "brier_skill": float(1 - b / bb) if bb > 0 else 0.0,
        "up_rate": float(y.mean()) if len(y) else float("nan"),
        "coverage": 1.0,
    }
    if len(np.unique(y)) == 2:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
    return out


# ---------------------------------------------------------------- selection
def walk_forward(tf: pd.DataFrame) -> dict[str, Any]:
    """Expanding-window, chronological CV. Returns OOF Brier for each family x alpha."""
    X, y = tf[FEATURES], tf["label"].values.astype(int)
    n_splits = min(policy.WALK_FORWARD_SPLITS, max(2, len(tf) // 100))
    tss = TimeSeriesSplit(n_splits=n_splits)
    results: dict[str, Any] = {}
    oof_base, oof_y = [], []
    raw: dict[str, list[np.ndarray]] = {f: [] for f in MODEL_FAMILIES}
    for tr, te in tss.split(X):
        oof_y.append(y[te])
        oof_base.append(X["baseline"].values[te])
        for fam in MODEL_FAMILIES:
            m = ShrunkModel(fam, alpha=1.0).fit(X.iloc[tr], y[tr])
            raw[fam].append(m.raw_proba(X.iloc[te]))
    yy, bb = np.concatenate(oof_y), np.concatenate(oof_base)
    lo, hi = policy.PROB_CLIP
    best = None
    for fam in MODEL_FAMILIES:
        rp = np.concatenate(raw[fam])
        for a in policy.SHRINK_ALPHA_GRID:
            p = np.clip(a * rp + (1 - a) * bb, lo, hi)
            s = score(p, yy, bb)
            results[f"{fam}@{a}"] = s
            if best is None or s["brier"] < best[2]["brier"] - 1e-12:
                best = (fam, a, s)
    assert best is not None
    return {"family": best[0], "alpha": best[1], "oof": best[2], "grid": results,
            "n_splits": n_splits, "oof_rows": int(len(yy))}


# ---------------------------------------------------------------- gate
def quality_gate(cand: dict[str, Any], incumbent_brier: float | None, train_rows: int) -> dict[str, Any]:
    checks = {
        "min_train_rows": {"value": train_rows, "threshold": policy.GATE_MIN_TRAIN_ROWS,
                           "pass": train_rows >= policy.GATE_MIN_TRAIN_ROWS},
        "probabilities_valid": {"value": cand["probs_valid"], "pass": bool(cand["probs_valid"])},
        "vs_baseline": {
            "candidate_brier": cand["brier"], "baseline_brier": cand["baseline_brier"],
            "max_delta": policy.GATE_MAX_BRIER_VS_BASELINE,
            "pass": cand["brier"] <= cand["baseline_brier"] + policy.GATE_MAX_BRIER_VS_BASELINE,
        },
    }
    if incumbent_brier is not None:
        checks["vs_incumbent"] = {
            "candidate_brier": cand["brier"], "incumbent_brier": incumbent_brier,
            "max_delta": policy.GATE_MAX_BRIER_VS_INCUMBENT,
            "pass": cand["brier"] <= incumbent_brier + policy.GATE_MAX_BRIER_VS_INCUMBENT,
        }
    return {"passed": all(c["pass"] for c in checks.values()), "checks": checks}


# ---------------------------------------------------------------- mlflow
def _mlflow_uri(uri: str | None, state_path: Path, wait_seconds: float = 60.0) -> str:
    """Use the tracking server if it becomes reachable within wait_seconds (it may still be
    starting when the app boots); otherwise fall back to a local file store so telemetry
    never blocks training."""
    if uri:
        import time

        import requests
        deadline, last = time.time() + wait_seconds, None
        while True:
            try:
                requests.get(uri.rstrip("/") + "/health", timeout=3).raise_for_status()
                return uri
            except Exception as exc:
                last = exc
            if time.time() >= deadline:
                break
            time.sleep(3)
        log.warning("MLflow server %s unreachable (%s); using local file store", uri, last)
    return (state_path / "mlruns").resolve().as_uri()


def log_mlflow(uri: str, run_name: str, params: dict, metrics: dict, tags: dict,
               artifacts: dict[str, Any], model_path: str | None) -> str | None:
    try:
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
        import mlflow
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()
                                if isinstance(v, (int, float)) and np.isfinite(v)})
            mlflow.set_tags({k: str(v) for k, v in tags.items()})
            with tempfile.TemporaryDirectory() as td:
                for name, obj in artifacts.items():
                    p = Path(td) / name
                    p.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
                    mlflow.log_artifact(str(p))
            if model_path:
                mlflow.log_artifact(model_path, artifact_path="model")
            return run.info.run_id
    except Exception as exc:
        log.warning("MLflow logging failed: %s", exc)
        return None


# ---------------------------------------------------------------- orchestration
@dataclass
class TrainOutcome:
    status: str                      # promoted | rejected | failed | blocked
    candidate_version: str | None = None
    serving_version: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


def train_and_gate(df: pd.DataFrame, registry: Registry, *, trigger: str, data_version: str,
                   mlflow_uri: str | None, state_path: Path, as_of: str | None = None,
                   min_new_labels_since: str | None = None, force_alpha: float | None = None,
                   fallback_on_bootstrap: bool = True) -> TrainOutcome:
    """Train a candidate on `df` (valid bars <= as_of), gate it and promote or reject."""
    if as_of is not None:
        df = df[df["date"] <= as_of].reset_index(drop=True)
    tf = training_frame(df)
    if min_new_labels_since is not None:
        # label of row t matures when row t+1 exists; trained_through is the last date used
        new = int((df["date"] > min_new_labels_since).sum())
        if new < policy.MIN_NEW_LABELED_ROWS:
            return TrainOutcome("blocked", details={
                "reason": "insufficient_new_labeled_data", "new_labeled_rows": new,
                "required": policy.MIN_NEW_LABELED_ROWS, "label_cutoff": min_new_labels_since})
    if len(tf) < policy.GATE_MIN_TRAIN_ROWS:
        return TrainOutcome("blocked", details={
            "reason": "insufficient_training_rows", "rows": len(tf),
            "required": policy.GATE_MIN_TRAIN_ROWS})

    data_sha = canonical_sha256(df_to_bars(df))
    trained_through = str(df["date"].iloc[-1])
    sel = walk_forward(tf)
    family, alpha = sel["family"], sel["alpha"] if force_alpha is None else force_alpha

    # held-out gate block: most recent labeled rows, never seen by the candidate fit
    H = min(policy.HOLDOUT_ROWS, len(tf) // 5)
    tr, ho = tf.iloc[:-H], tf.iloc[-H:]
    yho = ho["label"].values.astype(int)
    m_ho = ShrunkModel(family, alpha).fit(tr[FEATURES], tr["label"].values)
    p_ho = m_ho.predict_proba_up(ho)
    hold = score(p_ho, yho, ho["baseline"].values)
    hold["probs_valid"] = bool(np.all(np.isfinite(p_ho)) and np.all((p_ho >= 0) & (p_ho <= 1)))

    incumbent_brier, incumbent_version = None, None
    cur = registry.load_current()
    if cur is not None and as_of is not None and (cur[1].get("trained_through") or "") > as_of:
        # The serving model has seen data after as_of: it cannot serve this replay and
        # comparing on the holdout would be in-sample, so it is not a valid incumbent.
        cur = None
    if cur is not None:
        inc_model, inc_man = cur
        incumbent_version = inc_man["model_version"]
        incumbent_brier = brier(inc_model.predict_proba_up(ho), yho)
    gate = quality_gate(hold, incumbent_brier, len(tr))

    final = ShrunkModel(family, alpha).fit(tf[FEATURES], tf["label"].values)
    manifest = {
        "family": family, "alpha": alpha, "features": FEATURES,
        "trained_through": trained_through, "train_rows": int(len(tf)),
        "data_sha256": data_sha, "data_version": data_version,
        "data_first_date": str(df["date"].iloc[0]), "trigger": trigger,
        "walk_forward": {"family": family, "alpha": sel["alpha"], "oof": sel["oof"],
                         "n_splits": sel["n_splits"]},
        "holdout": hold, "gate": gate, "incumbent_version": incumbent_version,
        "incumbent_holdout_brier": incumbent_brier, "created_at": utcnow(),
    }
    reg = registry.register(final, manifest)
    version = reg["model_version"]
    run_id = log_mlflow(
        _mlflow_uri(mlflow_uri, state_path), run_name=version,
        params={"family": family, "alpha": alpha, "features": ",".join(FEATURES),
                "train_rows": len(tf), "trained_through": trained_through,
                "data_version": data_version, "data_sha256": data_sha, "trigger": trigger},
        metrics={**{f"wf_{k}": v for k, v in sel["oof"].items()},
                 **{f"holdout_{k}": v for k, v in hold.items() if k != "probs_valid"},
                 "gate_passed": float(gate["passed"])},
        tags={"model_version": version, "model_sha256": reg["model_sha256"],
              "incumbent_version": incumbent_version, "gate_passed": gate["passed"]},
        artifacts={"manifest.json": reg, "walk_forward_grid.json": sel["grid"]},
        model_path=reg["model_path"],
    )
    reg["mlflow_run_id"] = run_id
    (Path(reg["model_path"]).parent / "manifest.json").write_text(
        json.dumps(reg, indent=2, sort_keys=True), encoding="utf-8")

    if gate["passed"]:
        ptr = registry.promote(version, reason=f"gate passed; trigger={trigger}")
        return TrainOutcome("promoted", version, version, {"manifest": reg, "pointer": ptr})
    registry.reject(version, reason="quality gate failed", details=gate)
    if cur is None and fallback_on_bootstrap and alpha != 0.0:
        # Nothing is serving yet: fall back to the pure causal-baseline model (alpha=0),
        # which matches the baseline by construction, so the service is never model-less.
        fb = train_and_gate(df, registry, trigger=f"{trigger}:bootstrap_fallback",
                            data_version=data_version, mlflow_uri=mlflow_uri,
                            state_path=state_path, force_alpha=0.0, fallback_on_bootstrap=False)
        fb.details["rejected_candidate"] = version
        return fb
    return TrainOutcome("rejected", version, incumbent_version, {"manifest": reg})
