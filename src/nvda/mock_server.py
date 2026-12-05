"""Local mock of the instructor API contract v1/v2 — development and tests only.

Replays the tail of a CSV: the first `warmup` rows are visible in WAITING, then each
event releases one more bar. Scenarios inject contract-violating rows or a
volatility/volume shift so the agent's validation, drift and retraining paths run.

Env: MOCK_CSV, MOCK_TOKEN, MOCK_SESSION, MOCK_WARMUP, MOCK_EVENTS, MOCK_EVENT_SECONDS,
     MOCK_WAIT_SECONDS, MOCK_SCENARIO (clean|malformed|vol_shift|mixed), MOCK_DEADLINE_SECONDS
"""
from __future__ import annotations

import os
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MockMarket:
    def __init__(self, bars: list[dict], token: str = "test-token", session_id: str = "mock-01",
                 warmup: int = 1000, events: int = 30, scenario: str = "mixed",
                 deadline_seconds: float = 90.0, manual: bool = True,
                 event_seconds: float = 10.0, wait_seconds: float = 5.0):
        self.all = bars
        self.token, self.session_id = token, session_id
        self.warmup, self.events = warmup, min(events, len(bars) - warmup - 1)
        self.scenario = scenario
        self.deadline_seconds = deadline_seconds
        self.manual, self.event_seconds, self.wait_seconds = manual, event_seconds, wait_seconds
        self.k = 0                       # number of released events (0 = WAITING)
        self.phase = "WAITING"
        self.opened_at = time.time()
        self.predictions: dict[tuple, dict] = {}
        self.evidence: dict[tuple, dict] = {}
        self.lock = threading.RLock()
        self.fail_next_posts = 0         # inject transient 503s
        self.started = time.time()
        self.bars_data = self._apply_scenario([dict(b) for b in bars])

    # ---------------------------------------------------------------- scenario
    def _apply_scenario(self, bars: list[dict]) -> list[dict]:
        if self.scenario in ("vol_shift", "mixed"):
            rng = np.random.default_rng(7)
            start = self.warmup + max(3, self.events // 3)
            prev_close = bars[start - 1]["close"]
            for b in bars[start:]:
                r = rng.normal(0, 0.06)              # ~4x normal daily volatility
                c = round(prev_close * float(np.exp(r)), 4)
                o = round(prev_close * float(np.exp(rng.normal(0, 0.01))), 4)
                b.update(open=o, close=c, high=round(max(o, c) * 1.02, 4),
                         low=round(min(o, c) * 0.98, 4), volume=int(b["volume"] * 3))
                prev_close = c
        return bars

    def _malform(self, visible: list[dict]) -> list[dict]:
        """Inject malformed rows for specific events; repaired on the next release."""
        if self.scenario not in ("malformed", "mixed") or self.k == 0:
            return visible
        out = [dict(b) for b in visible]
        if self.k == 2:
            out[-1]["close"] = None                  # null close on the as_of row
        if self.k == 4:
            out[-2]["volume"] = -5                   # earlier row negative volume
        if self.k == 6:
            out.append(dict(out[-1]))                # duplicate date
        if self.k == 8:
            out[-1]["low"] = out[-1]["high"] * 1.1   # invalid OHLC
        return out

    # ---------------------------------------------------------------- clock
    def tick(self) -> None:
        if self.manual:
            return
        now = time.time()
        with self.lock:
            if self.phase == "WAITING" and now - self.started >= self.wait_seconds:
                self.release()
            elif self.phase in ("OPEN", "CLOSED") and now - self.opened_at >= self.event_seconds:
                self.release()
            elif self.phase == "OPEN" and now > self.opened_at + self.deadline_seconds:
                self.phase = "CLOSED"

    def release(self) -> None:
        with self.lock:
            if self.k >= self.events:
                self.phase = "FINISHED"
                self.k = self.events + 1
                return
            self.k += 1
            self.phase = "OPEN"
            self.opened_at = time.time()

    def close(self) -> None:
        with self.lock:
            if self.phase == "OPEN":
                self.phase = "CLOSED"

    # ---------------------------------------------------------------- views
    def n_visible(self) -> int:
        return self.warmup + min(self.k, self.events + 1)

    def event_id(self) -> str | None:
        return f"evt-{self.k:04d}" if self.phase in ("OPEN", "CLOSED") else None

    def session(self) -> dict[str, Any]:
        with self.lock:
            vis = self.bars_data[: self.n_visible()]
            as_of = vis[-1]["date"] if self.phase != "WAITING" else None
            nxt = self.bars_data[self.n_visible()]["date"] if self.phase in ("OPEN", "CLOSED") else None
            return {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY",
                    "phase": self.phase, "as_of": as_of, "next_session": nxt,
                    "event_id": self.event_id(),
                    "deadline_utc": iso(self.opened_at + self.deadline_seconds) if self.phase in ("OPEN", "CLOSED") else None,
                    "poll_seconds": 1, "evidence_deadline_utc": iso(time.time() + 3600)}

    def bars(self, limit: int) -> dict[str, Any]:
        with self.lock:
            vis = self.bars_data[: self.n_visible()]
            vis = self._malform(vis)[-limit:]
            s = self.session()
            return {"session_id": self.session_id, "event_id": s["event_id"], "as_of": s["as_of"],
                    "bars": vis}

    def truth(self) -> dict[str, int]:
        """Event -> realized label (mock only; the real server never exposes this)."""
        out = {}
        for k in range(1, self.events + 1):
            i = self.warmup + k - 1
            out[f"evt-{k:04d}"] = int(self.bars_data[i + 1]["close"] > self.bars_data[i]["close"])
        return out


def create_app(m: MockMarket) -> FastAPI:
    app = FastAPI(title="mock instructor API")

    def auth(h: str | None):
        if h != f"Bearer {m.token}":
            return JSONResponse({"error_code": "UNAUTHORIZED", "message": "bad token"}, 401)
        return None

    @app.get("/v1/session")
    def session(authorization: str | None = Header(None)):
        if (e := auth(authorization)):
            return e
        m.tick()
        return m.session()

    @app.get("/v1/bars")
    def bars(limit: int = 750, authorization: str | None = Header(None)):
        if (e := auth(authorization)):
            return e
        if not 1 <= limit <= 1500:
            return JSONResponse({"error_code": "INVALID", "message": "limit"}, 422)
        return m.bars(limit)

    @app.post("/v1/predictions")
    async def predictions(req: Request, authorization: str | None = Header(None)):
        if (e := auth(authorization)):
            return e
        if m.fail_next_posts > 0:
            m.fail_next_posts -= 1
            return JSONResponse({"error_code": "UNAVAILABLE", "message": "try again"}, 503,
                                headers={"Retry-After": "0"})
        p = await req.json()
        required = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of",
                    "target_date", "status", "direction", "probability_up", "model_version",
                    "model_sha256", "trained_through", "data_sha256", "drift_detected", "reason_code"]
        if any(k not in p for k in required) or p["symbol"] != "NVDA":
            return JSONResponse({"error_code": "INVALID_PAYLOAD", "message": "schema"}, 422)
        if p["status"] == "PREDICTED":
            pu = p["probability_up"]
            if not isinstance(pu, (int, float)) or not 0 <= pu <= 1 or \
                    p["direction"] != ("UP" if pu > 0.5 else "DOWN"):
                return JSONResponse({"error_code": "INVALID_PAYLOAD", "message": "probability"}, 422)
        if p["trained_through"] and p["trained_through"] > p["as_of"]:
            return JSONResponse({"error_code": "INVALID_PAYLOAD", "message": "trained_through"}, 422)
        key = (p["session_id"], p["roll_no"], p["event_id"])
        with m.lock:
            if key in m.predictions:
                prev = m.predictions[key]
                if prev["payload"] == p:
                    return JSONResponse(prev["receipt"], 200)
                return JSONResponse({"error_code": "CONFLICT", "message": "different payload"}, 409)
            s = m.session()
            if s["phase"] != "OPEN" or p["event_id"] != s["event_id"]:
                return JSONResponse({"error_code": "STALE", "message": "event closed"}, 409)
            rec = {"receipt_id": uuid.uuid4().hex, "accepted_at": iso(time.time()), "status": "ACCEPTED"}
            m.predictions[key] = {"payload": p, "receipt": rec}
            return JSONResponse(rec, 201)

    @app.post("/v1/agent-events")
    async def agent_events(req: Request, authorization: str | None = Header(None)):
        if (e := auth(authorization)):
            return e
        raw = await req.body()
        if len(raw) > 64 * 1024:
            return JSONResponse({"error_code": "TOO_LARGE", "message": "size"}, 413)
        p = await req.json()
        req_keys = ["schema_version", "roll_no", "session_id", "event_id", "evidence_id",
                    "timestamp_utc", "action", "outcome", "model_version", "details"]
        if any(k not in p for k in req_keys) or not isinstance(p["details"], dict):
            return JSONResponse({"error_code": "INVALID_PAYLOAD", "message": "schema"}, 422)
        key = (p["session_id"], p["roll_no"], p["evidence_id"])
        with m.lock:
            if key in m.evidence:
                prev = m.evidence[key]
                return JSONResponse(prev["receipt"], 200) if prev["payload"] == p else \
                    JSONResponse({"error_code": "CONFLICT", "message": "reuse"}, 409)
            rec = {"receipt_id": uuid.uuid4().hex, "accepted_at": iso(time.time()), "status": "ACCEPTED"}
            m.evidence[key] = {"payload": p, "receipt": rec}
            return JSONResponse(rec, 201)

    @app.get("/mock/state")
    def state():
        return {"phase": m.phase, "k": m.k, "predictions": len(m.predictions),
                "evidence": len(m.evidence), "scenario": m.scenario}

    return app


def from_env() -> FastAPI:
    df = pd.read_csv(os.environ.get("MOCK_CSV", "/data/nvda.csv"))
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    bars = [{"date": r.date, "open": float(r.open), "high": float(r.high), "low": float(r.low),
             "close": float(r.close), "volume": int(r.volume)} for r in df.itertuples()]
    m = MockMarket(bars, token=os.environ.get("MOCK_TOKEN", "test-token"),
                   session_id=os.environ.get("MOCK_SESSION", "mock-01"),
                   warmup=int(os.environ.get("MOCK_WARMUP", "1200")),
                   events=int(os.environ.get("MOCK_EVENTS", "40")),
                   scenario=os.environ.get("MOCK_SCENARIO", "mixed"),
                   deadline_seconds=float(os.environ.get("MOCK_DEADLINE_SECONDS", "90")),
                   manual=False, event_seconds=float(os.environ.get("MOCK_EVENT_SECONDS", "8")),
                   wait_seconds=float(os.environ.get("MOCK_WAIT_SECONDS", "20")))
    return create_app(m)
