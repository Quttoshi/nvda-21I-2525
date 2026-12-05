from conftest import make_bars

from nvda.data import validate_bars
from nvda.drift import data_drift, drift_check, performance_drift


def test_no_drift_on_stationary_series():
    df, _ = validate_bars(make_bars(400, seed=3))
    assert not data_drift(df)["detected"]


def test_volatility_shift_detected():
    df, _ = validate_bars(make_bars(400, seed=3, vol_mult_after=(380, 5)))
    d = data_drift(df)
    assert d["detected"] and d["features"]["abs_return"]["drift"]


def test_insufficient_sample_no_decision():
    df, _ = validate_bars(make_bars(30))
    d = data_drift(df)
    assert d["sufficient"] is False and d["detected"] is False


def test_performance_drift_requires_matured_sample():
    few = [{"probability_up": 0.9, "baseline": 0.5, "label": 0}] * 5
    assert performance_drift(few)["sufficient"] is False
    bad = [{"probability_up": 0.9, "baseline": 0.5, "label": 0}] * 12
    assert performance_drift(bad)["detected"]
    good = [{"probability_up": 0.5, "baseline": 0.5, "label": i % 2} for i in range(12)]
    assert not performance_drift(good)["detected"]


def test_malformed_rows_do_not_count_as_drift():
    b = make_bars(400, seed=3)
    for i in range(380, 400, 3):
        b[i]["volume"] = -1          # data-quality failures, removed by validation
    df, rep = validate_bars(b)
    assert rep.n_invalid > 0
    assert not drift_check(df, [], removed=rep.invalid_dates())["detected"]
