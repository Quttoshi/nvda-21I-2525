import numpy as np
import pandas as pd

from nvda.data import validate_bars
from nvda.features import FEATURES, build_features, training_frame
from nvda.registry import Registry
from nvda.train import train_and_gate


def test_features_do_not_change_when_future_rows_are_appended(bars):
    df, _ = validate_bars(bars)
    short = build_features(df.iloc[:300])
    full = build_features(df)
    pd.testing.assert_frame_equal(short[FEATURES].iloc[:300], full[FEATURES].iloc[:300])


def test_label_is_next_close_greater_and_last_row_unlabeled(bars):
    df, _ = validate_bars(bars)
    f = build_features(df)
    assert np.isnan(f["label"].iloc[-1])
    c = df["close"].values
    expected = (c[1:] > c[:-1]).astype(float)
    assert np.array_equal(f["label"].values[:-1], expected)
    # ties are DOWN
    df2 = df.iloc[:3].copy()
    df2.loc[1, "close"] = df2.loc[0, "close"]
    assert build_features(df2)["label"].iloc[0] == 0.0


def test_baseline_uses_only_past_labels(bars):
    df, _ = validate_bars(bars)
    f = build_features(df)
    t = 200
    past = f["label"].iloc[t - 60:t].mean()
    assert abs(f["baseline"].iloc[t] - np.clip(past, 0.05, 0.95)) < 1e-12


def test_training_frame_excludes_unlabeled_final_row(bars):
    df, _ = validate_bars(bars)
    tf = training_frame(df)
    assert tf["date"].iloc[-1] == df["date"].iloc[-2]


def test_trained_through_never_exceeds_as_of(tmp_path, bars):
    df, _ = validate_bars(bars)
    as_of = df["date"].iloc[450]
    out = train_and_gate(df, Registry(tmp_path / "m"), trigger="test", data_version="t",
                         mlflow_uri=None, state_path=tmp_path, as_of=as_of)
    man = out.details["manifest"]
    assert man["trained_through"] <= as_of
