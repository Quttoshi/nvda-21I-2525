from nvda import policy
from nvda.data import validate_bars
from nvda.registry import Registry
from nvda.train import quality_gate, train_and_gate


def _train(df, reg, tmp_path, **kw):
    return train_and_gate(df, reg, trigger="test", data_version="t", mlflow_uri=None,
                          state_path=tmp_path, **kw)


def test_gate_logic_pass_and_fail():
    cand = {"brier": 0.24, "baseline_brier": 0.25, "probs_valid": True}
    assert quality_gate(cand, 0.245, 500)["passed"]
    assert not quality_gate(cand, 0.20, 500)["passed"]             # much worse than incumbent
    assert not quality_gate({**cand, "brier": 0.26}, None, 500)["passed"]  # worse than baseline
    assert not quality_gate(cand, None, 100)["passed"]              # too few rows
    assert not quality_gate({**cand, "probs_valid": False}, None, 500)["passed"]


def test_passing_candidate_becomes_serving_model(tmp_path, bars):
    df, _ = validate_bars(bars)
    reg = Registry(tmp_path / "m")
    first = _train(df.iloc[:500], reg, tmp_path)
    assert first.status == "promoted"
    v1 = reg.current()["model_version"]
    second = _train(df, reg, tmp_path)
    assert second.status == "promoted"
    cur = reg.current()
    assert cur["model_version"] == second.candidate_version != v1
    assert cur["previous_version"] == v1
    model, man = reg.load_current()
    assert man["model_version"] == second.candidate_version
    assert man["model_sha256"] == cur["model_sha256"]


def test_failing_candidate_is_rejected_and_incumbent_keeps_serving(tmp_path, bars, monkeypatch):
    df, _ = validate_bars(bars)
    reg = Registry(tmp_path / "m")
    _train(df.iloc[:500], reg, tmp_path)
    incumbent = reg.current()
    monkeypatch.setattr(policy, "GATE_MAX_BRIER_VS_INCUMBENT", -1.0)  # impossible gate
    out = _train(df, reg, tmp_path)
    assert out.status == "rejected"
    assert reg.current() == incumbent
    assert reg.history()[-1]["action"] == "REJECT"
    assert (tmp_path / "m" / out.candidate_version / "model.joblib").exists()  # provenance kept


def test_bootstrap_failure_falls_back_to_baseline_model(tmp_path, bars, monkeypatch):
    df, _ = validate_bars(bars)
    reg = Registry(tmp_path / "m")
    import nvda.train as T
    real_gate = T.quality_gate
    monkeypatch.setattr(policy, "SHRINK_ALPHA_GRID", (1.0,))
    # simulate an unskilled model: any candidate that differs from the baseline fails
    monkeypatch.setattr(T, "quality_gate", lambda c, inc, n: {**real_gate(c, inc, n),
                        "passed": abs(c["brier"] - c["baseline_brier"]) < 1e-12})
    out = _train(df, reg, tmp_path)
    assert out.status == "promoted"
    assert reg.manifest(reg.current()["model_version"])["alpha"] == 0.0
    assert "rejected_candidate" in out.details


def test_rollback_restores_previous(tmp_path, bars):
    df, _ = validate_bars(bars)
    reg = Registry(tmp_path / "m")
    _train(df.iloc[:500], reg, tmp_path)
    _train(df, reg, tmp_path)
    prev = reg.current()["previous_version"]
    reg.rollback()
    assert reg.current()["model_version"] == prev


def test_retrain_blocked_without_new_labels(tmp_path, bars):
    df, _ = validate_bars(bars)
    reg = Registry(tmp_path / "m")
    out = _train(df, reg, tmp_path, min_new_labels_since=df["date"].iloc[-1])
    assert out.status == "blocked" and reg.current() is None
