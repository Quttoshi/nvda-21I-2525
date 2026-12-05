import os
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda.config import Settings  # noqa: E402


def make_bars(n=600, seed=0, start="2015-01-02", vol=0.02, vol_mult_after=None, drift=0.0005):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    close = 100.0
    out = []
    for i, d in enumerate(dates):
        v = vol * (vol_mult_after[1] if vol_mult_after and i >= vol_mult_after[0] else 1)
        o = close * float(np.exp(rng.normal(0, v / 3)))
        close = close * float(np.exp(rng.normal(drift, v)))
        hi = max(o, close) * (1 + abs(rng.normal(0, v / 2)))
        lo = min(o, close) * (1 - abs(rng.normal(0, v / 2)))
        out.append({"date": d, "open": round(o, 4), "high": round(hi, 4), "low": round(lo, 4),
                    "close": round(close, 4), "volume": int(rng.integers(1e6, 5e6))})
    return out


@pytest.fixture
def bars():
    return make_bars()


@pytest.fixture
def csv_path(tmp_path, bars):
    p = tmp_path / "nvda.csv"
    pd.DataFrame(bars).to_csv(p, index=False)
    return p


def settings_for(tmp_path, csv_path, mode="offline", url="", token="", session=""):
    return Settings(roll_no="22I-0123", data_mode=mode, dataset_path=Path(csv_path),
                    market_api_url=url, market_api_token=token, session_id=session,
                    poll_seconds=1, bars_limit=750, evidence_path=tmp_path / "evidence",
                    state_path=tmp_path / "state", mlflow_tracking_uri="")


@pytest.fixture
def offline_settings(tmp_path, csv_path):
    return settings_for(tmp_path, csv_path)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def mock_server():
    """Start an in-process mock instructor API; yields (MockMarket, base_url)."""
    import uvicorn
    from nvda.mock_server import MockMarket, create_app

    servers = []

    def start(m: MockMarket):
        port = free_port()
        server = uvicorn.Server(uvicorn.Config(create_app(m), host="127.0.0.1", port=port,
                                               log_level="warning"))
        t = threading.Thread(target=server.run, daemon=True)
        t.start()
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        servers.append(server)
        return f"http://127.0.0.1:{port}"

    yield start
    for s in servers:
        s.should_exit = True
