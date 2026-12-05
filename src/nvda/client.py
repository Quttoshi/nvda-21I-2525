"""Instructor market API client (bearer auth, deadline-aware retries)."""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

log = logging.getLogger("nvda.client")

TRANSIENT = {429, 500, 502, 503, 504}


@dataclass
class Response:
    status: int | None        # None = transport error
    body: Any
    error: str | None
    retry_after: float | None = None


def parse_utc(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0,
                 session: requests.Session | None = None):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.http = session or requests.Session()
        self.http.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/json"})

    def _req(self, method: str, path: str, **kw) -> Response:
        try:
            r = self.http.request(method, self.base + path, timeout=self.timeout, **kw)
        except requests.RequestException as exc:
            return Response(None, None, f"transport: {type(exc).__name__}: {exc}")
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text[:500]}
        ra = None
        if "Retry-After" in r.headers:
            try:
                ra = float(r.headers["Retry-After"])
            except ValueError:
                ra = None
        err = None if r.status_code < 400 else f"{r.status_code}: {body}"
        return Response(r.status_code, body, err, ra)

    def session(self) -> Response:
        return self._req("GET", "/v1/session")

    def bars(self, limit: int) -> Response:
        return self._req("GET", "/v1/bars", params={"limit": limit})

    def post(self, path: str, payload: dict) -> Response:
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return self._req("POST", path, data=data.encode("utf-8"),
                         headers={"Content-Type": "application/json"})

    def post_with_retry(self, path: str, payload: dict, deadline_ts: float | None,
                        on_attempt=None, max_attempts: int = 20) -> Response:
        """Retry identical payload on transport/429/5xx until deadline. 4xx are final."""
        attempt, delay = 0, 0.5
        while True:
            attempt += 1
            resp = self.post(path, payload)
            if on_attempt:
                on_attempt(resp)
            if resp.status in (200, 201):
                return resp
            if resp.status is not None and resp.status not in TRANSIENT:
                return resp  # 401/403/409/413/422: configuration/contract issue -> no blind retry
            wait = resp.retry_after if resp.retry_after is not None else delay
            if attempt >= max_attempts:
                return resp
            if deadline_ts is not None and time.time() + wait > deadline_ts - 0.5:
                return resp
            time.sleep(max(0.0, min(wait, 30.0)))
            delay = min(delay * 2, 8.0)


def is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
