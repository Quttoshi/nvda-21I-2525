"""Student-hosted REST API (port 8000). The agent starts automatically with the app."""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .agent import Agent
from .config import load_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("nvda.api")

settings = load_settings()  # fails fast with a clear message if replay credentials are missing
agent = Agent(settings)


@asynccontextmanager
async def lifespan(_: FastAPI):
    t = threading.Thread(target=agent.run, name="agent", daemon=True)
    t.start()
    log.info("agent started in %s mode", settings.data_mode)
    yield
    agent.stop()


app = FastAPI(title="NVDA Market Intelligence", version="1.0", lifespan=lifespan)


@app.get("/")
def root():
    """Landing page: what this service is and where to look."""
    return {
        "service": "NVDA Market Intelligence - autonomous next-session direction forecaster",
        "roll_no": settings.roll_no,
        "mode": settings.data_mode,
        "agent": agent.status(),
        "endpoints": {
            "/health": "process liveness",
            "/ready": "model loaded and ready (503 otherwise)",
            "/prediction/latest": "last attempted prediction envelope (404 before first event)",
            "/agent/status": "agent state, last event, model version, drift flag, last receipt",
            "/metrics": "Prometheus metrics (predictions, validation failures, drift, retrains, latency)",
            "/docs": "interactive API documentation",
        },
        "repository": "https://github.com/Quttoshi/nvda-21I-2525",
    }


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": settings.roll_no}


@app.get("/ready")
def ready():
    try:
        loaded = agent.registry.load_current()
    except Exception:
        loaded = None
    body = {"ready": loaded is not None, "model_version": loaded[1]["model_version"] if loaded else None}
    return JSONResponse(body, status_code=200 if loaded else 503)


@app.get("/prediction/latest")
def prediction_latest():
    if agent.latest_prediction is None:
        return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"},
                            status_code=404)
    return agent.latest_prediction


@app.get("/agent/status")
def agent_status():
    return agent.status()


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
