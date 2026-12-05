"""Local JSON Lines evidence (never contains bearer tokens) and raw snapshot archive."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .data import canonical_sha256

AGENT_ACTIONS = {
    "FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK",
    "PROMOTE", "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR",
}


def utc_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


class Evidence:
    def __init__(self, root: str | Path, roll_no: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "raw").mkdir(exist_ok=True)
        self.roll_no = roll_no
        self._lock = threading.Lock()

    def _append(self, name: str, rec: dict[str, Any]) -> None:
        line = json.dumps(rec, sort_keys=True, ensure_ascii=False, default=str)
        with self._lock, open(self.root / name, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def prediction_attempt(self, session_id: str, event_id: str, attempt_no: int, payload: dict,
                           http_status: int | None, receipt: dict | None, error: str | None) -> None:
        self._append("predictions.jsonl", {
            "timestamp_utc": utc_ts(), "roll_no": self.roll_no, "session_id": session_id,
            "event_id": event_id, "attempt_no": attempt_no, "payload": payload,
            "http_status": http_status, "receipt": receipt, "error": error})

    def agent_event(self, session_id: str | None, event_id: str | None, action: str, outcome: str,
                    model_version: str | None, details: dict[str, Any]) -> dict[str, Any]:
        assert action in AGENT_ACTIONS, action
        rec = {"timestamp_utc": utc_ts(), "roll_no": self.roll_no, "session_id": session_id,
               "event_id": event_id, "action": action, "outcome": outcome,
               "model_version": model_version, "details": details}
        self._append("agent_events.jsonl", rec)
        return rec

    def agent_receipt(self, payload: dict, http_status: int | None, receipt: dict | None,
                      error: str | None) -> None:
        self._append("agent_receipts.jsonl", {"timestamp_utc": utc_ts(), "payload": payload,
                                              "http_status": http_status, "receipt": receipt,
                                              "error": error})

    def archive_snapshot(self, session_id: str, event_id: str | None, as_of: str | None,
                         body: Any) -> str:
        """Store the exact received snapshot (immutable, content-addressed name)."""
        bars = body.get("bars", []) if isinstance(body, dict) else []
        h = canonical_sha256(bars) or "unhashable"
        name = f"{session_id}_{event_id or 'warmup'}_{as_of or 'na'}_{h[:12]}.json"
        p = self.root / "raw" / name
        if not p.exists():
            p.write_text(json.dumps(body, ensure_ascii=False, default=str), encoding="utf-8")
        return f"raw/{name}"
