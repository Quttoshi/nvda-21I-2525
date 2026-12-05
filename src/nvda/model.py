"""Model wrapper: estimator probability shrunk toward the causal baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import policy
from .features import FEATURES

MODEL_FAMILIES = ("logreg", "hgb")


def make_estimator(family: str, seed: int = 42):
    if family == "logreg":
        return Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(C=0.05, max_iter=2000))]
        )
    if family == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=40,
            l2_regularization=1.0, random_state=seed,
        )
    raise ValueError(family)


class ShrunkModel:
    """p = alpha * estimator(x) + (1 - alpha) * baseline(x), clipped."""

    def __init__(self, family: str, alpha: float, seed: int = 42):
        self.family = family
        self.alpha = float(alpha)
        self.seed = seed
        self.features = list(FEATURES)
        self.estimator = make_estimator(family, seed)
        self.single_class: float | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ShrunkModel":
        y = np.asarray(y).astype(int)
        if len(np.unique(y)) < 2:
            self.single_class = float(y[0]) if len(y) else 0.5
        else:
            self.estimator.fit(X[self.features].values, y)
        return self

    def raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.single_class is not None:
            return np.full(len(X), self.single_class)
        return self.estimator.predict_proba(X[self.features].values)[:, 1]

    def predict_proba_up(self, X: pd.DataFrame) -> np.ndarray:
        base = X["baseline"].values.astype(float)
        p = self.alpha * self.raw_proba(X) + (1 - self.alpha) * base
        lo, hi = policy.PROB_CLIP
        return np.clip(p, lo, hi)
