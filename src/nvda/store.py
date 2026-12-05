"""Durable SQLite store: one decision per event, pending payloads, receipts, evidence outbox."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
  session_id TEXT NOT NULL,
  event_id   TEXT NOT NULL,
  payload    TEXT NOT NULL,
  receipt    TEXT,
  status     TEXT NOT NULL,           -- PENDING | ACCEPTED | FAILED
  attempts   INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  baseline   REAL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (session_id, event_id)
);
CREATE TABLE IF NOT EXISTS evidence_outbox (
  evidence_id TEXT PRIMARY KEY,
  payload     TEXT NOT NULL,
  receipt     TEXT,
  status      TEXT NOT NULL,          -- PENDING | ACCEPTED | FAILED
  attempts    INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT NOT NULL);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    # ------------------------------------------------------------ decisions
    def get_decision(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.db.execute(
                "SELECT payload, receipt, status, attempts, last_error, baseline FROM decisions "
                "WHERE session_id=? AND event_id=?", (session_id, event_id)).fetchone()
        if not row:
            return None
        return {"payload": json.loads(row[0]), "receipt": json.loads(row[1]) if row[1] else None,
                "status": row[2], "attempts": row[3], "last_error": row[4], "baseline": row[5]}

    def save_pending(self, session_id: str, event_id: str, payload: dict, baseline: float | None) -> dict:
        """Persist the decision BEFORE sending. Never overwrites an existing decision."""
        with self._lock:
            self.db.execute(
                "INSERT OR IGNORE INTO decisions(session_id,event_id,payload,status,baseline) "
                "VALUES (?,?,?,?,?)",
                (session_id, event_id, json.dumps(payload, sort_keys=True), "PENDING", baseline))
            return self.get_decision(session_id, event_id)  # type: ignore[return-value]

    def record_attempt(self, session_id: str, event_id: str, status: str,
                       receipt: dict | None, error: str | None) -> int:
        with self._lock:
            self.db.execute(
                "UPDATE decisions SET attempts=attempts+1, status=?, receipt=COALESCE(?,receipt), "
                "last_error=? WHERE session_id=? AND event_id=?",
                (status, json.dumps(receipt) if receipt else None, error, session_id, event_id))
            return self.db.execute("SELECT attempts FROM decisions WHERE session_id=? AND event_id=?",
                                   (session_id, event_id)).fetchone()[0]

    def all_decisions(self, session_id: str | None = None) -> list[dict[str, Any]]:
        q = "SELECT session_id,event_id,payload,receipt,status,baseline FROM decisions"
        args: tuple = ()
        if session_id:
            q += " WHERE session_id=?"
            args = (session_id,)
        with self._lock:
            rows = self.db.execute(q + " ORDER BY created_at, rowid", args).fetchall()
        return [{"session_id": r[0], "event_id": r[1], "payload": json.loads(r[2]),
                 "receipt": json.loads(r[3]) if r[3] else None, "status": r[4], "baseline": r[5]}
                for r in rows]

    # ------------------------------------------------------------ evidence outbox
    def enqueue_evidence(self, evidence_id: str, payload: dict) -> None:
        with self._lock:
            self.db.execute("INSERT OR IGNORE INTO evidence_outbox(evidence_id,payload,status) VALUES (?,?,?)",
                            (evidence_id, json.dumps(payload, sort_keys=True), "PENDING"))

    def pending_evidence(self, limit: int = 50) -> list[tuple[str, dict]]:
        with self._lock:
            rows = self.db.execute(
                "SELECT evidence_id,payload FROM evidence_outbox WHERE status='PENDING' "
                "ORDER BY created_at, rowid LIMIT ?", (limit,)).fetchall()
        return [(r[0], json.loads(r[1])) for r in rows]

    def mark_evidence(self, evidence_id: str, status: str, receipt: dict | None) -> None:
        with self._lock:
            self.db.execute("UPDATE evidence_outbox SET status=?, receipt=?, attempts=attempts+1 "
                            "WHERE evidence_id=?", (status, json.dumps(receipt) if receipt else None,
                                                    evidence_id))

    def evidence_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self.db.execute("SELECT status, COUNT(*) FROM evidence_outbox GROUP BY status").fetchall()
        return {r[0]: r[1] for r in rows}

    # ------------------------------------------------------------ kv
    def get(self, k: str, default: Any = None) -> Any:
        with self._lock:
            row = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, k: str, v: Any) -> None:
        with self._lock:
            self.db.execute("INSERT INTO kv(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
                            (k, json.dumps(v, default=str)))
