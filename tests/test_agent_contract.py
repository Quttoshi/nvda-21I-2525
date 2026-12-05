"""Prediction contract, duplicates/idempotency and end-to-end agent behaviour against the mock."""
import json
import time

import pytest
from conftest import make_bars, settings_for

from nvda import policy
from nvda.agent import Agent
from nvda.data import canonical_sha256
from nvda.mock_server import MockMarket
from nvda.store import Store

REQUIRED = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date",
            "status", "direction", "probability_up", "model_version", "model_sha256",
            "trained_through", "data_sha256", "drift_detected", "reason_code"]


@pytest.fixture
def replay(tmp_path, csv_path, mock_server):
    """Mock with 450 warm-up bars (= the CSV prefix) and 12 events of fresh data."""
    allbars = make_bars(600)

    def build(scenario="clean", events=12):
        m = MockMarket(allbars, token="tok", session_id="s-1", warmup=450, events=events,
                       scenario=scenario, manual=True)
        url = mock_server(m)
        s = settings_for(tmp_path, csv_path, mode="replay", url=url, token="tok", session="s-1")
        return m, s
    return build


def run_events(agent, m, n):
    agent.poll_once()                        # WAITING -> warm-up
    for _ in range(n):
        m.release()
        agent.poll_once()
        agent.poll_once()                    # repeated poll must not create a new decision


def test_replay_requires_credentials(tmp_path, csv_path):
    s = settings_for(tmp_path, csv_path, mode="replay")
    with pytest.raises(Exception, match="MARKET_API_URL"):
        s.validate()


def test_payload_contract_and_one_decision_per_event(replay):
    m, s = replay("clean", events=5)
    agent = Agent(s)
    agent.start_common()
    run_events(agent, m, 5)
    assert len(m.predictions) == 5
    for rec in m.predictions.values():
        p = rec["payload"]
        assert list(sorted(p)) == sorted(REQUIRED)
        assert p["roll_no"] == "22I-0123" and p["symbol"] == "NVDA"
        if p["status"] == "PREDICTED":
            assert 0 <= p["probability_up"] <= 1
            assert p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
            assert p["trained_through"] <= p["as_of"]
            assert len(p["model_sha256"]) == 64 and len(p["data_sha256"]) == 64
    # data hash equals spec canonical hash of the archived raw snapshot
    raw = sorted((s.evidence_path / "raw").glob("s-1_evt-0005_*.json"))[0]
    body = json.loads(raw.read_text())
    last = [r for r in m.predictions.values() if r["payload"]["event_id"] == "evt-0005"][0]
    assert last["payload"]["data_sha256"] == canonical_sha256(body["bars"])
    # local logs
    lines = (s.evidence_path / "predictions.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    assert {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
            "http_status", "receipt", "error"} <= set(rec)
    assert "tok" not in (s.evidence_path / "predictions.jsonl").read_text()


def test_restart_does_not_change_accepted_decision(replay):
    m, s = replay("clean", events=3)
    a1 = Agent(s)
    a1.start_common()
    run_events(a1, m, 1)
    first = dict(m.predictions)
    a2 = Agent(s)                            # simulated container restart (same /state)
    a2.start_common()
    a2.poll_once()
    assert m.predictions == first
    assert a2.last_receipt_id == a1.last_receipt_id


def test_pending_payload_resent_identically_after_crash(replay):
    m, s = replay("clean", events=3)
    a = Agent(s)
    a.start_common()
    a.poll_once()
    m.release()
    m.fail_next_posts = 100                  # server down for this event
    a.poll_once()
    st = Store(s.state_path / "agent.sqlite")
    pending = st.get_decision("s-1", "evt-0001")
    assert pending["status"] == "PENDING" and not m.predictions
    m.fail_next_posts = 0
    b = Agent(s)                             # restart; must resend SAME payload
    b.start_common()
    b.poll_once()
    acc = st.get_decision("s-1", "evt-0001")
    assert acc["status"] == "ACCEPTED"
    assert list(m.predictions.values())[0]["payload"] == pending["payload"]


def test_conflicting_duplicate_rejected_by_server(replay):
    m, s = replay("clean", events=2)
    a = Agent(s)
    a.start_common()
    run_events(a, m, 1)
    p = dict(list(m.predictions.values())[0]["payload"])
    assert a.client.post("/v1/predictions", p).status == 200          # identical retry
    p["probability_up"] = 0.99 if p["probability_up"] != 0.99 else 0.98
    p["direction"] = "UP"
    p["status"] = "PREDICTED"
    assert a.client.post("/v1/predictions", p).status == 409          # conflicting


def test_malformed_as_of_row_abstains_invalid_data(replay):
    m, s = replay("malformed", events=3)
    a = Agent(s)
    a.start_common()
    run_events(a, m, 3)
    by_evt = {r["payload"]["event_id"]: r["payload"] for r in m.predictions.values()}
    assert by_evt["evt-0002"]["status"] == "ABSTAINED"
    assert by_evt["evt-0002"]["reason_code"] == "INVALID_DATA"
    assert by_evt["evt-0002"]["direction"] is None and by_evt["evt-0002"]["probability_up"] is None
    assert by_evt["evt-0003"]["status"] == "PREDICTED"   # repaired next release


def test_drift_triggers_retrain_and_lifecycle_evidence(replay, monkeypatch):
    monkeypatch.setattr(policy, "DRIFT_RECENT_WINDOW", 5)
    monkeypatch.setattr(policy, "DRIFT_MIN_RECENT", 5)
    m, s = replay("vol_shift", events=12)
    a = Agent(s)
    a.start_common()
    run_events(a, m, 12)
    if a._retrain_thread:
        a._retrain_thread.join(timeout=120)
    while a.deliver_evidence_once():
        pass
    actions = [json.loads(l)["action"] for l in
               (s.evidence_path / "agent_events.jsonl").read_text().splitlines()]
    for needed in ("DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK"):
        assert needed in actions, needed
    assert "PROMOTE" in actions or "REJECT" in actions
    central = [e["payload"]["action"] for e in m.evidence.values()]
    assert central.count("DRIFT_CHECK") == 12
    assert len(m.predictions) == 12           # predictions continued during retraining
    assert (s.evidence_path / "agent_receipts.jsonl").exists()


def test_offline_mode_never_calls_network(offline_settings, monkeypatch):
    import requests
    monkeypatch.setattr(requests.Session, "request",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("network call")))
    a = Agent(offline_settings)
    a.run()
    assert a.state == "OFFLINE_READY"
    assert a.latest_prediction["status"] == "PREDICTED"
    assert a.client is None


def test_overlapping_dev_csv_warmup_retrains_and_every_event_accepted(replay):
    """Regression (found in compose mock rehearsal): dev CSV extends past the replay start.
    The CSV-trained model must not serve or act as gate incumbent, malformed-event
    abstentions must not carry a trained_through after as_of, and every event is accepted."""
    m, s = replay("malformed", events=9)
    a = Agent(s)
    a.start_common()
    first_cutoff = a.registry.current()["trained_through"]
    run_events(a, m, 9)
    assert first_cutoff > m.bars_data[450]["date"]           # bootstrap model saw "future" bars
    assert a.registry.current()["trained_through"] <= m.bars_data[449]["date"]
    assert len(m.predictions) == 9                            # no 422s
    for rec in m.predictions.values():
        p = rec["payload"]
        assert p["trained_through"] is None or p["trained_through"] <= p["as_of"]
    codes = {r["payload"]["event_id"]: r["payload"]["reason_code"] for r in m.predictions.values()}
    assert codes["evt-0002"] == "INVALID_DATA" and codes["evt-0006"] == "INVALID_DATA"


def test_evidence_from_placeholder_session_is_never_sent(replay):
    """Agent first runs with placeholder credentials, then the instructor sets the real
    session: evidence queued under the placeholder session must not be posted."""
    from dataclasses import replace
    m, s = replay("clean", events=1)
    placeholder = replace(s, session_id="REPLACE_WITH_SESSION_ID",
                          market_api_url="https://replace-with-instructor-url.invalid")
    a = Agent(placeholder)
    a.poll_once()                                   # transport error -> ERROR evidence queued
    assert a.state == "API_ERROR"
    b = Agent(s)                                    # restarted with real credentials
    b.start_common()
    run_events(b, m, 1)
    while b.deliver_evidence_once():
        pass
    assert all(e["payload"]["session_id"] == "s-1" for e in m.evidence.values())
    assert len(m.predictions) == 1
