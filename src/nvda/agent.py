"""Operational agent: observes the market API / monitoring state, chooses tools
(fetch, validate, drift check, predict/abstain, submit, retrain) and records traces.

Decision policy (deterministic, no LLM):
  phase WAITING  -> warm-up fetch, merge history, make sure a usable model is serving
  phase OPEN     -> if event already decided: resend identical payload until receipt, else
                    FETCH -> verify identity -> VALIDATE -> settle matured labels ->
                    DRIFT_CHECK -> (actionable alert or pending blocked retrain -> RETRAIN in
                    background) -> PREDICT or ABSTAIN -> SUBMIT (persist first, retry same payload)
  phase CLOSED   -> no new decision; identical retry of a receipt-less pending payload
  phase FINISHED -> settle final labels, stop prediction polling, keep delivering evidence
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from . import metrics as M
from . import policy
from .client import MarketClient, parse_utc
from .config import Settings
from .data import (basis_consistent, canonical_sha256, df_to_bars, load_csv, merge_history,
                   validate_bars)
from .drift import drift_check
from .evidence import Evidence, utc_ts
from .features import latest_row
from .registry import Registry
from .store import Store
from .train import TrainOutcome, train_and_gate

log = logging.getLogger("nvda.agent")

ABSTAIN_CODES = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
MAX_EVIDENCE_BYTES = 60_000


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None):
        self.s = settings
        self.registry = Registry(settings.models_path)
        self.store = Store(settings.state_path / "agent.sqlite")
        self.ev = Evidence(settings.evidence_path, settings.roll_no)
        self.client = client
        if settings.replay and client is None:
            self.client = MarketClient(settings.market_api_url, settings.market_api_token)
        self.state = "STARTING"
        self.last_action: str | None = None
        self.last_event_id: str | None = self.store.get("last_event_id")
        self.last_receipt_id: str | None = self.store.get("last_receipt_id")
        self.drift_detected: bool = bool(self.store.get("drift_detected", False))
        self.latest_prediction: dict | None = self.store.get("latest_prediction")
        self.history = pd.DataFrame()
        self._retrain_lock = threading.Lock()
        self._retrain_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.evidence_deadline_ts: float | None = None
        self.prediction_polling = True

    # ================================================================ tracing
    def trace(self, event_id: str | None, action: str, outcome: str, details: dict[str, Any],
              session_id: str | None = None) -> str:
        sid = session_id or (self.s.session_id if self.s.replay else None)
        mv = self.serving_version()
        evidence_id = f"{event_id or 'session'}-{action.lower()}-{uuid.uuid4().hex[:10]}"
        self.ev.agent_event(sid, event_id, action, outcome, mv, {**details, "evidence_id": evidence_id})
        self.last_action = action
        if self.s.replay:
            payload = {"schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": sid,
                       "event_id": event_id,
                       "evidence_id": evidence_id,
                       "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                       "action": action, "outcome": outcome, "model_version": mv,
                       "details": details}
            raw = json.dumps(payload, default=str)
            if len(raw.encode("utf-8")) > MAX_EVIDENCE_BYTES:
                payload["details"] = {"truncated": True, "summary": str(details)[:2000]}
            payload = json.loads(json.dumps(payload, default=str))
            self.store.enqueue_evidence(payload["evidence_id"], payload)
        return evidence_id

    def serving_version(self) -> str | None:
        cur = self.registry.current()
        return cur["model_version"] if cur else None

    # ================================================================ model bootstrap
    def load_dev_history(self) -> pd.DataFrame:
        saved = self.s.state_path / "history.csv"
        if saved.exists():
            df = pd.read_csv(saved, dtype={"date": str})
            return df
        if self.s.dataset_path.exists():
            df, rep = load_csv(self.s.dataset_path)
            if rep.n_invalid:
                M.VALIDATION_FAILURES.inc(rep.n_invalid)
            return df
        return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

    def save_history(self) -> None:
        self.s.state_path.mkdir(parents=True, exist_ok=True)
        self.history.to_csv(self.s.state_path / "history.csv", index=False)

    def ensure_model(self, as_of: str | None = None, trigger: str = "bootstrap") -> None:
        cur = self.registry.current()
        if cur is not None and (as_of is None or (cur.get("trained_through") or "") <= as_of):
            self._refresh_model_metrics()
            return
        self.trace(None, "TRAIN", "STARTED", {"trigger": trigger, "rows": len(self.history),
                                              "as_of": as_of})
        out = self._train(trigger=trigger, as_of=as_of, label_cutoff=None)
        self._record_train_outcome(None, out, trigger_evidence=None)

    def _train(self, trigger: str, as_of: str | None, label_cutoff: str | None) -> TrainOutcome:
        hist = self.history.copy()
        data_version = f"sha256:{canonical_sha256(df_to_bars(hist)) or 'na'}"
        return train_and_gate(hist, self.registry, trigger=trigger, data_version=data_version,
                              mlflow_uri=self.s.mlflow_tracking_uri, state_path=self.s.state_path,
                              as_of=as_of, min_new_labels_since=label_cutoff)

    def _refresh_model_metrics(self) -> None:
        cur = self.registry.current()
        if not cur:
            return
        M.MODEL_INFO.info({"version": cur["model_version"], "sha256": cur["model_sha256"],
                           "trained_through": str(cur.get("trained_through"))})
        try:
            M.MODEL_TRAINED_THROUGH.set(
                datetime.fromisoformat(cur["trained_through"]).replace(tzinfo=timezone.utc).timestamp())
        except Exception:
            pass

    def _record_train_outcome(self, event_id: str | None, out: TrainOutcome,
                              trigger_evidence: str | None) -> None:
        d = out.details
        man = d.get("manifest", {})
        if out.status == "blocked":
            M.RETRAIN_BLOCKED.inc()
            self.trace(event_id, "TRAIN", "BLOCKED", {**d, "trigger_evidence_id": trigger_evidence})
            return
        if out.status == "failed":
            M.RETRAINS.labels(outcome="failed").inc()
            self.trace(event_id, "TRAIN", "FAILED", {**d, "trigger_evidence_id": trigger_evidence})
            return
        if "rejected_candidate" in d:
            # bootstrap fallback: original candidate was rejected first
            M.RETRAINS.labels(outcome="rejected").inc()
            self.trace(event_id, "REJECT", "REJECTED", {"candidate": d["rejected_candidate"],
                                                         "reason": "gate failed; baseline fallback trained"})
        self.trace(event_id, "TRAIN", "COMPLETED", {
            "candidate_version": out.candidate_version, "trigger_evidence_id": trigger_evidence,
            "data_version": man.get("data_version"), "data_sha256": man.get("data_sha256"),
            "label_cutoff": man.get("trained_through"), "train_rows": man.get("train_rows"),
            "family": man.get("family"), "alpha": man.get("alpha"),
            "mlflow_run_id": man.get("mlflow_run_id"), "walk_forward": man.get("walk_forward")})
        self.trace(event_id, "QUALITY_CHECK", "PASS" if man.get("gate", {}).get("passed") else "FAIL", {
            "candidate_version": out.candidate_version, "holdout": man.get("holdout"),
            "incumbent_version": man.get("incumbent_version"),
            "incumbent_holdout_brier": man.get("incumbent_holdout_brier"), "gate": man.get("gate")})
        if out.status == "promoted":
            M.RETRAINS.labels(outcome="promoted").inc()
            loaded = self.registry.load_current()
            serving = loaded[1] if loaded else {}
            ptr = d.get("pointer", {})
            self.trace(event_id, "PROMOTE", "DEPLOYED", {
                "old_version": ptr.get("previous_version"),
                "old_sha256": (self.registry.manifest(ptr["previous_version"])["model_sha256"]
                               if ptr.get("previous_version") else None),
                "new_version": out.candidate_version, "new_sha256": man.get("model_sha256"),
                "serving_version_after_reload": serving.get("model_version"),
                "serving_sha256_after_reload": serving.get("model_sha256"),
                "trained_through": man.get("trained_through"), "artifact": man.get("model_path")})
            self.store.set("retrain_pending", None)
            self._refresh_model_metrics()
        else:
            M.RETRAINS.labels(outcome="rejected").inc()
            self.trace(event_id, "REJECT", "REJECTED", {
                "candidate_version": out.candidate_version, "serving_version": out.serving_version,
                "gate": man.get("gate"), "artifact": man.get("model_path")})
            self.store.set("retrain_pending", None)

    # ================================================================ retraining
    def request_retrain(self, event_id: str | None, trigger_evidence: str, as_of: str,
                        reason: dict[str, Any]) -> None:
        self.store.set("retrain_pending", {"trigger": trigger_evidence, "event_id": event_id,
                                           "reason": reason})
        self._start_retrain(event_id, trigger_evidence, as_of)

    def _start_retrain(self, event_id: str | None, trigger_evidence: str, as_of: str) -> None:
        if self._retrain_thread and self._retrain_thread.is_alive():
            return  # one at a time; pending flag keeps the request alive
        t = threading.Thread(target=self._retrain_worker, args=(event_id, trigger_evidence, as_of),
                             name="retrain", daemon=True)
        self._retrain_thread = t
        t.start()

    def _retrain_worker(self, event_id: str | None, trigger_evidence: str, as_of: str) -> None:
        with self._retrain_lock:
            cur = self.registry.current()
            cutoff = cur.get("trained_through") if cur else None
            if cutoff and cutoff > as_of:
                cutoff = None  # serving model is ineligible for this replay; no new-label requirement
            self.trace(event_id, "TRAIN", "STARTED", {"trigger_evidence_id": trigger_evidence,
                                                      "as_of": as_of, "previous_label_cutoff": cutoff})
            try:
                out = self._train(trigger=f"drift:{trigger_evidence}", as_of=as_of, label_cutoff=cutoff)
            except Exception as exc:  # never crash the agent on training errors
                log.exception("retrain failed")
                out = TrainOutcome("failed", details={"error": f"{type(exc).__name__}: {exc}"})
            self._record_train_outcome(event_id, out, trigger_evidence)
            if out.status in ("failed",):
                self.store.set("retrain_pending", None)

    # ================================================================ labels
    def settle_matured(self) -> list[dict[str, Any]]:
        """Compute labels for past PREDICTED decisions whose next valid bar is now visible."""
        h = self.history
        if h.empty:
            return []
        closes = dict(zip(h["date"], h["close"]))
        dates = list(h["date"])
        idx = {d: i for i, d in enumerate(dates)}
        matured = []
        for d in self.store.all_decisions(self.s.session_id or None):
            p = d["payload"]
            if p.get("status") != "PREDICTED" or p.get("as_of") not in idx:
                continue
            i = idx[p["as_of"]]
            if i + 1 >= len(dates):
                continue
            nxt = dates[i + 1]
            if p.get("target_date") and nxt != p["target_date"]:
                continue  # target bar not valid/visible yet -> label not matured
            label = 1 if closes[nxt] > closes[p["as_of"]] else 0
            matured.append({"event_id": d["event_id"], "probability_up": p["probability_up"],
                            "baseline": d["baseline"] if d["baseline"] is not None else 0.5,
                            "label": label})
        M.MATURED.set(len(matured))
        if matured:
            import numpy as np
            w = matured[-policy.PERF_WINDOW:]
            y = np.array([m["label"] for m in w])
            M.ROLLING_BRIER.labels(kind="model").set(float(np.mean((np.array([m["probability_up"] for m in w]) - y) ** 2)))
            M.ROLLING_BRIER.labels(kind="baseline").set(float(np.mean((np.array([m["baseline"] for m in w]) - y) ** 2)))
        self.store.set("matured_summary", {"count": len(matured)})
        return matured

    # ================================================================ decision
    def decide(self, valid: pd.DataFrame, report, as_of: str, raw_bars: list) -> tuple[dict, float | None]:
        """Return (decision fields, baseline). Pure w.r.t. network."""
        data_sha = canonical_sha256(raw_bars)
        loaded = None
        try:
            loaded = self.registry.load_current()
        except Exception as exc:
            log.error("model load failed: %s", exc)
        base = {"model_version": None, "model_sha256": None, "trained_through": None}
        if loaded and (loaded[1].get("trained_through") or "") > as_of:
            loaded = None  # model saw data after as_of: unusable (and its fields must not be sent)
            cutoff_violation = True
        else:
            cutoff_violation = False
        if loaded:
            model, man = loaded
            base = {"model_version": man["model_version"], "model_sha256": man["model_sha256"],
                    "trained_through": man["trained_through"]}

        def abstain(code: str, why: dict) -> tuple[dict, None]:
            assert code in ABSTAIN_CODES
            return {**base, "status": "ABSTAINED", "direction": None, "probability_up": None,
                    "reason_code": code, "data_sha256": data_sha, "_why": why}, None

        if as_of in report.invalid_dates() or (valid.empty or as_of not in set(valid["date"])):
            return abstain("INVALID_DATA", {"as_of_row_invalid": True})
        if data_sha is None:
            return abstain("INVALID_DATA", {"snapshot_not_serializable": True})
        if not loaded:
            return abstain("MODEL_UNAVAILABLE", {"reason": "model cutoff after as_of" if cutoff_violation
                                                 else "no serving model"})
        hist = valid[valid["date"] <= as_of]
        row = latest_row(hist)
        if row is None:
            return abstain("INSUFFICIENT_DATA", {"valid_rows": len(hist), "required": policy.MIN_HISTORY_ROWS})
        p = float(model.predict_proba_up(row)[0])
        if not math.isfinite(p) or not 0 <= p <= 1:
            return abstain("MODEL_UNAVAILABLE", {"reason": "non-finite probability"})
        p = round(p, 6)
        return {**base, "status": "PREDICTED", "direction": "UP" if p > 0.5 else "DOWN",
                "probability_up": p, "reason_code": "OK", "data_sha256": data_sha,
                "_why": {"baseline": float(row["baseline"].iloc[0])}}, float(row["baseline"].iloc[0])

    def build_payload(self, sess: dict, decision: dict, drift: bool) -> dict:
        return {
            "schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": sess["session_id"],
            "event_id": sess["event_id"], "symbol": "NVDA", "as_of": sess["as_of"],
            "target_date": sess["next_session"], "status": decision["status"],
            "direction": decision["direction"], "probability_up": decision["probability_up"],
            "model_version": decision["model_version"], "model_sha256": decision["model_sha256"],
            "trained_through": decision["trained_through"], "data_sha256": decision["data_sha256"],
            "drift_detected": bool(drift), "reason_code": decision["reason_code"],
        }

    # ================================================================ submission
    def submit(self, session_id: str, event_id: str, payload: dict, deadline_ts: float | None) -> bool:
        assert self.client is not None

        def on_attempt(resp):
            attempt = self.store.record_attempt(
                session_id, event_id, "ACCEPTED" if resp.status in (200, 201) else "PENDING",
                resp.body if resp.status in (200, 201) else None, resp.error)
            self.ev.prediction_attempt(session_id, event_id, attempt, payload, resp.status,
                                       resp.body if resp.status in (200, 201) else None, resp.error)
            if resp.status not in (200, 201):
                M.SUBMISSION_FAILURES.inc()

        resp = self.client.post_with_retry("/v1/predictions", payload, deadline_ts, on_attempt)
        ok = resp.status in (200, 201) and isinstance(resp.body, dict) and resp.body.get("receipt_id")
        if ok:
            if resp.status == 201:
                M.PREDICTIONS.labels(status=payload["status"]).inc()
            self.last_receipt_id = resp.body["receipt_id"]
            self.store.set("last_receipt_id", self.last_receipt_id)
            self.trace(event_id, "SUBMIT", "ACCEPTED", {"http_status": resp.status,
                                                        "receipt_id": resp.body["receipt_id"]},
                       session_id)
        else:
            if resp.status in (401, 403, 409, 413, 422):
                self.store.record_attempt(session_id, event_id, "FAILED", None, resp.error)
            self.trace(event_id, "SUBMIT", "FAILED", {"http_status": resp.status, "error": resp.error},
                       session_id)
        return bool(ok)

    # ================================================================ event processing
    def ingest(self, body: dict, session_id: str, event_id: str | None, as_of: str | None):
        bars = body.get("bars", []) if isinstance(body, dict) else []
        ref = self.ev.archive_snapshot(session_id, event_id, as_of, body)
        valid, report = validate_bars(bars)
        M.VALID_ROWS.set(report.valid_rows)
        M.INVALID_ROWS.set(report.n_invalid)
        if report.n_invalid:
            M.VALIDATION_FAILURES.inc(report.n_invalid)
        snap_dates = [b.get("date") for b in bars if isinstance(b, dict)]
        if not basis_consistent(self.history, valid):
            log.warning("snapshot price basis differs from stored history; using snapshot only")
            self.history = valid.copy()
        else:
            self.history = merge_history(self.history, valid, snap_dates)
        # never keep bars later than what the server has made visible (no future data)
        visible = [d for d in snap_dates if isinstance(d, str)]
        if visible and not self.history.empty:
            self.history = self.history[self.history["date"] <= max(visible)].reset_index(drop=True)
        self.save_history()
        return bars, valid, report, ref

    def process_event(self, sess: dict) -> None:
        t0 = time.perf_counter()
        sid, eid, as_of = sess["session_id"], sess["event_id"], sess["as_of"]
        deadline_ts = parse_utc(sess.get("deadline_utc"))
        self.state = "PROCESSING"
        resp = self.client.bars(self.s.bars_limit)
        if resp.status != 200 or not isinstance(resp.body, dict):
            self.trace(eid, "FETCH", "FAILED", {"http_status": resp.status, "error": resp.error}, sid)
            return  # transient: re-poll and try again within the deadline
        body = resp.body
        if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != (sid, eid, as_of):
            self.trace(eid, "FETCH", "MISMATCH_DISCARDED", {
                "session": [sid, eid, as_of],
                "bars": [body.get("session_id"), body.get("event_id"), body.get("as_of")]}, sid)
            return
        bars, valid, report, ref = self.ingest(body, sid, eid, as_of)
        self.trace(eid, "FETCH", "OK", {"rows": len(bars), "snapshot_ref": ref,
                                        "data_sha256": canonical_sha256(bars)}, sid)
        self.trace(eid, "VALIDATE", "FAILED" if report.n_invalid else "PASS", report.to_dict(), sid)

        matured = self.settle_matured()
        dc = drift_check(self.history[self.history["date"] <= as_of], matured,
                         removed=report.invalid_dates())
        self.drift_detected = dc["detected"]
        self.store.set("drift_detected", self.drift_detected)
        M.DRIFT.set(1 if dc["detected"] else 0)
        if dc.get("statistic") is not None:
            M.DRIFT_STAT.set(dc["statistic"])
        if dc["data"].get("min_p_value") is not None:
            M.DRIFT_MIN_P.set(dc["data"]["min_p_value"])
        drift_eid = self.trace(eid, "DRIFT_CHECK", "DETECTED" if dc["detected"] else "NOT_DETECTED", dc, sid)

        # actionable alert = new detection, or sustained detection after cooldown
        events_since = int(self.store.get("events_since_trigger", 10**6))
        was = bool(self.store.get("prev_drift", False))
        actionable = dc["detected"] and (not was or events_since >= policy.DRIFT_COOLDOWN_EVENTS)
        self.store.set("prev_drift", dc["detected"])
        pending = self.store.get("retrain_pending")
        cur = self.registry.current()
        if cur and (cur.get("trained_through") or "") > as_of and not pending:
            pending = {"trigger": f"{eid}-model-cutoff", "event_id": eid}
            self.store.set("retrain_pending", pending)
        if actionable:
            self.store.set("events_since_trigger", 0)
            self.trace(eid, "RETRAIN_REQUESTED", "REQUESTED", {
                "trigger": "drift", "drift_check": drift_eid,
                "data_drift": dc["data"].get("detected"), "performance_drift": dc["performance"].get("detected"),
                "statistic": dc.get("statistic"), "threshold": policy.DRIFT_P_VALUE}, sid)
            self.request_retrain(eid, drift_eid, as_of, {"drift": dc["detected"]})
        else:
            self.store.set("events_since_trigger", events_since + 1)
            if pending:  # previously blocked attempt: resume automatically when data allows
                self._start_retrain(eid, pending["trigger"], as_of)

        # features use the merged authoritative history (snapshot wins on covered dates;
        # rows invalid in the snapshot were removed, so an invalid as_of row -> INVALID_DATA)
        decision, baseline = self.decide(self.history, report, as_of, bars)
        why = decision.pop("_why", {})
        payload = self.build_payload(sess, decision, dc["detected"])
        if payload["status"] == "PREDICTED":
            M.LAST_PROBABILITY.set(payload["probability_up"])
            self.trace(eid, "PREDICT", "PREDICTED", {"probability_up": payload["probability_up"],
                                                     "direction": payload["direction"], **why}, sid)
        else:
            self.trace(eid, "ABSTAIN", payload["reason_code"], why, sid)

        if deadline_ts is not None and time.time() > deadline_ts:
            self.trace(eid, "ERROR", "DEADLINE_PASSED", {"deadline_utc": sess.get("deadline_utc")}, sid)
            return
        stored = self.store.save_pending(sid, eid, payload, baseline)
        payload = stored["payload"]  # if a decision already existed, keep it exactly
        self.latest_prediction = payload
        self.store.set("latest_prediction", payload)
        self.last_event_id = eid
        self.store.set("last_event_id", eid)
        self.submit(sid, eid, payload, deadline_ts)
        M.EVENTS.inc()
        M.LATENCY.observe(time.perf_counter() - t0)
        self.state = "WAITING_NEXT_EVENT"

    def resend_pending(self, sess: dict, decided: dict) -> None:
        deadline_ts = parse_utc(sess.get("deadline_utc"))
        if decided["status"] == "PENDING" and (deadline_ts is None or time.time() < deadline_ts):
            self.submit(sess["session_id"], sess["event_id"], decided["payload"], deadline_ts)

    # ================================================================ phases
    def handle_waiting(self, sess: dict) -> None:
        self.state = "WAITING"
        key = f"warmup_done:{sess['session_id']}"
        if self.store.get(key):
            return
        resp = self.client.bars(self.s.bars_limit)
        if resp.status == 200 and isinstance(resp.body, dict) and resp.body.get("bars"):
            bars, valid, report, ref = self.ingest(resp.body, sess["session_id"], None, None)
            self.trace(None, "FETCH", "WARMUP", {"rows": len(bars), "valid": report.valid_rows,
                                                 "snapshot_ref": ref}, sess["session_id"])
            last = str(self.history["date"].iloc[-1]) if len(self.history) else None
            self.ensure_model(as_of=last, trigger="warmup")
            self.store.set(key, True)

    def handle_finished(self, sess: dict) -> None:
        resp = self.client.bars(self.s.bars_limit)
        if resp.status == 200 and isinstance(resp.body, dict):
            self.ingest(resp.body, sess["session_id"], "final", sess.get("as_of"))
        matured = self.settle_matured()
        self.trace(None, "VALIDATE", "FINAL_SETTLEMENT", {"matured": len(matured)}, sess["session_id"])
        self.prediction_polling = False
        self.state = "FINISHED"

    def poll_once(self) -> float:
        """One listener iteration. Returns seconds to sleep."""
        resp = self.client.session()
        if resp.status != 200 or not isinstance(resp.body, dict):
            self.state = "API_ERROR"
            if self.last_action != "ERROR":
                self.trace(None, "ERROR", "SESSION_POLL_FAILED", {"http_status": resp.status,
                                                                  "error": resp.error})
            return resp.retry_after or self.s.poll_seconds
        M.LAST_POLL.set(time.time())
        sess = resp.body
        poll = sess.get("poll_seconds") or self.s.poll_seconds
        if sess.get("evidence_deadline_utc"):
            self.evidence_deadline_ts = parse_utc(sess["evidence_deadline_utc"])
        if sess.get("session_id") != self.s.session_id:
            self.state = "SESSION_MISMATCH"
            if self.last_action != "ERROR":
                self.trace(None, "ERROR", "SESSION_ID_MISMATCH", {"expected": self.s.session_id,
                                                                  "got": sess.get("session_id")})
            return poll
        phase = sess.get("phase")
        if phase == "WAITING":
            self.handle_waiting(sess)
        elif phase == "OPEN" and sess.get("event_id"):
            decided = self.store.get_decision(sess["session_id"], sess["event_id"])
            if decided is None:
                self.process_event(sess)
            else:
                self.resend_pending(sess, decided)
                self.state = "WAITING_NEXT_EVENT"
        elif phase == "CLOSED":
            self.state = "CLOSED"
            if sess.get("event_id"):
                decided = self.store.get_decision(sess["session_id"], sess["event_id"])
                if decided and decided["status"] == "PENDING":
                    # identical retry may recover the receipt of an accepted payload
                    self.submit(sess["session_id"], sess["event_id"], decided["payload"], None)
        elif phase == "FINISHED":
            self.handle_finished(sess)
        return float(poll)

    # ================================================================ evidence delivery
    def deliver_evidence_once(self) -> int:
        if not self.client:
            return 0
        sent = 0
        for evid, payload in self.store.pending_evidence():
            if payload.get("session_id") != self.s.session_id:
                # queued under a previous configuration (e.g. placeholder credentials before
                # the instructor supplied the real session): never send it to another session
                self.store.mark_evidence(evid, "SKIPPED_OTHER_SESSION", None)
                continue
            resp = self.client.post("/v1/agent-events", payload)
            ok = resp.status in (200, 201)
            self.ev.agent_receipt(payload, resp.status, resp.body if ok else None, resp.error)
            if ok:
                self.store.mark_evidence(evid, "ACCEPTED", resp.body)
                M.EVIDENCE.labels(result="accepted").inc()
                sent += 1
            elif resp.status in (401, 403, 409, 413, 422):
                self.store.mark_evidence(evid, "FAILED", None)  # contract issue: no blind retry
                M.EVIDENCE.labels(result="failed").inc()
            else:
                M.EVIDENCE.labels(result="failed").inc()
                break  # transient: retry later
        return sent

    def evidence_loop(self) -> None:
        while not self._stop.is_set():
            if self.evidence_deadline_ts and time.time() > self.evidence_deadline_ts:
                self._stop.wait(30)
                continue
            try:
                self.deliver_evidence_once()
            except Exception:
                log.exception("evidence delivery error")
            self._stop.wait(2)

    # ================================================================ main loops
    def start_common(self) -> None:
        self.history = self.load_dev_history()
        self.trace(None, "FETCH", "LOCAL_HISTORY", {"rows": len(self.history),
                                                    "source": str(self.s.dataset_path)})
        self.ensure_model()

    def run_offline(self) -> None:
        """Offline mode: never contacts the instructor API."""
        self.state = "OFFLINE_STARTING"
        self.start_common()
        valid, report = validate_bars(df_to_bars(self.history))
        if len(valid):
            as_of = str(valid["date"].iloc[-1])
            decision, _ = self.decide(valid, report, as_of, df_to_bars(valid))
            why = decision.pop("_why", {})
            payload = self.build_payload({"session_id": "offline", "event_id": None, "as_of": as_of,
                                          "next_session": None}, decision, False)
            self.latest_prediction = payload
            self.trace(None, "PREDICT" if payload["status"] == "PREDICTED" else "ABSTAIN",
                       payload["status"], {"local_only": True, **why})
        self.state = "OFFLINE_READY"

    def run_replay(self) -> None:
        self.state = "REPLAY_STARTING"
        self.start_common()
        threading.Thread(target=self.evidence_loop, name="evidence", daemon=True).start()
        M.AGENT_UP.set(1)
        self.state = "LISTENING"
        while not self._stop.is_set() and self.prediction_polling:
            try:
                wait = self.poll_once()
            except Exception as exc:
                log.exception("agent loop error")
                self.trace(None, "ERROR", "LOOP_EXCEPTION", {"error": f"{type(exc).__name__}: {exc}"})
                wait = self.s.poll_seconds
            self._stop.wait(wait)
        M.AGENT_UP.set(0)

    def run(self) -> None:
        if self.s.replay:
            self.run_replay()
        else:
            self.run_offline()

    def stop(self) -> None:
        self._stop.set()

    def status(self) -> dict[str, Any]:
        return {"roll_no": self.s.roll_no, "last_event_id": self.last_event_id, "state": self.state,
                "last_action": self.last_action, "model_version": self.serving_version(),
                "drift_detected": self.drift_detected, "last_receipt_id": self.last_receipt_id}
