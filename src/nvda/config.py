"""Runtime configuration from environment variables.

Only connection/runtime settings live here. Decision criteria (drift thresholds,
quality gate) are frozen in policy.py and cannot be overridden by the environment.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    pass


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    if raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: int
    bars_limit: int
    evidence_path: Path
    state_path: Path
    mlflow_tracking_uri: str

    @property
    def replay(self) -> bool:
        return self.data_mode == "replay"

    @property
    def models_path(self) -> Path:
        return self.state_path / "models"

    def validate(self) -> None:
        if self.data_mode not in ("offline", "replay"):
            raise ConfigError("DATA_MODE must be 'offline' or 'replay'")
        if not self.roll_no:
            raise ConfigError("ROLL_NO is required")
        if not 1 <= self.bars_limit <= 1500:
            raise ConfigError("BARS_LIMIT must be between 1 and 1500")
        if self.poll_seconds <= 0:
            raise ConfigError("POLL_SECONDS must be positive")
        if self.replay:
            missing = [
                k
                for k, v in (
                    ("MARKET_API_URL", self.market_api_url),
                    ("MARKET_API_TOKEN", self.market_api_token),
                    ("SESSION_ID", self.session_id),
                )
                if not v
            ]
            if missing:
                raise ConfigError(
                    "Replay mode requires central credentials; missing: " + ", ".join(missing)
                )


def load_settings() -> Settings:
    s = Settings(
        roll_no=os.environ.get("ROLL_NO", "").strip(),
        data_mode=os.environ.get("DATA_MODE", "offline").strip().lower(),
        dataset_path=Path(os.environ.get("DATASET_PATH", "data/nvda.csv")),
        market_api_url=os.environ.get("MARKET_API_URL", "").strip().rstrip("/"),
        market_api_token=os.environ.get("MARKET_API_TOKEN", "").strip(),
        session_id=os.environ.get("SESSION_ID", "").strip(),
        poll_seconds=_int("POLL_SECONDS", 5),
        bars_limit=_int("BARS_LIMIT", 750),
        evidence_path=Path(os.environ.get("EVIDENCE_PATH", "evidence")),
        state_path=Path(os.environ.get("STATE_PATH", "state")),
        mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "").strip(),
    )
    s.validate()
    return s
