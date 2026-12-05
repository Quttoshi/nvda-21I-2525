# NVDA Market Intelligence — runs on its own

Every completed NVDA trading session, this service estimates **P(next close > today's close)** and submits it to the instructor API without anyone running anything. It also:
- validates the data it receives
- detects drift and bias
- retrains when drift is found, behind a fixed quality gate
- monitors itself, alerting to Slack

The output is a simulated research signal. **It is not investment advice and makes no trades.**

## Quick start
```bash
cp .env.example .env            # instructor supplies ROLL_NO / MARKET_API_* / SESSION_ID for replay
docker compose up --build -d    # app :8000, MLflow :5000, Prometheus :9090, Alertmanager :9093, Grafana :3000
curl localhost:8000/health
curl localhost:8000/ready
```
- **Offline** (`DATA_MODE=offline`) uses only the CSV at `DATASET_PATH` and never contacts the instructor API.
- **Replay** (`DATA_MODE=replay`) starts the listener automatically when the container starts. It refuses to start with a clear error if `MARKET_API_URL`, `MARKET_API_TOKEN` or `SESSION_ID` is missing.

| Command | What it does |
|---|---|
| `docker compose exec app make test` | full pytest suite (data quality, leakage, contract, duplicates, promotion/fallback, drift, agent end-to-end) |
| `docker compose exec app make train` | trains on the currently visible data (dev CSV offline, merged replay history in replay), applies the gate, promotes or rejects |
| `docker compose exec app make evidence` | exports the model manifest, registry history and MLflow runs to `evidence/` |
| `docker compose -f compose.yaml -f compose.mock.yaml up --build -d` | **local replay rehearsal** against the contract mock (malformed rows and a volatility shift). Uses its own volume and `evidence/mock_replay/` |

The dataset is versioned with DVC, using a remote packaged inside the repo at `dvc_store/`:
- To restore it: `dvc pull`.
- If `data/nvda.csv` is missing, the container restores it from the packaged cache on its own.
- Snapshot v1 (`data-v1`, through 2017-06-30) and snapshot v2 (`data-v2`, full history) are git tags.

## Live deployment
**https://nvda-21i-2525.onrender.com**: [/health](https://nvda-21i-2525.onrender.com/health), [/ready](https://nvda-21i-2525.onrender.com/ready), [/agent/status](https://nvda-21i-2525.onrender.com/agent/status), [/metrics](https://nvda-21i-2525.onrender.com/metrics), [/docs](https://nvda-21i-2525.onrender.com/docs)

- Hosted on Render's free tier from this repository's `Dockerfile`, in replay mode. The instructor API settings are `REPLACE_*` placeholders, set as Render environment variables.
- While the placeholders are set, `/agent/status` shows `state: API_ERROR`. That's expected.
- To start the replay: replace `MARKET_API_URL`, `MARKET_API_TOKEN` and `SESSION_ID` under Render → Environment, then save. Render redeploys automatically.
- Free-tier limits: the instance sleeps after 15 minutes without traffic (the first request after that takes about 50 s), and its storage resets on restart. The complete stack (MLflow, Prometheus, Grafana, Alertmanager) runs with `docker compose` as described below.

## Hosted live-replay deployment (Azure VM, alternative)
The service runs on an always-on Azure VM (Ubuntu 24.04, 2 vCPU / 4 GB) with the same `docker compose` stack:

| What | URL |
|---|---|
| Student API | `http://<VM_IP>:8000` (`/health`, `/ready`, `/prediction/latest`, `/agent/status`, `/metrics`) |
| Grafana dashboard (anonymous, read-only) | `http://<VM_IP>:3000/d/nvda-ops` |

- **Setup on a fresh VM:** `curl -fsSL https://raw.githubusercontent.com/Quttoshi/nvda-21I-2525/main/scripts/vm_setup.sh | bash`
- **Placeholders:** `.env` on the VM starts with `MARKET_API_URL`, `MARKET_API_TOKEN` and `SESSION_ID` set to `REPLACE_*` values.
- **While the placeholders are set:**
  - `/health` and `/ready` return 200 with the serving model
  - `/agent/status` reports `state: API_ERROR`, because the placeholder URL can't be reached
  - the agent keeps polling
- **To start the replay:** replace the three values in `.env` and run `docker compose up -d`. This recreates the app with the new settings, and the listener starts on its own. Don't use `restart`: it doesn't re-read `.env`.
- **Exposed ports:** only 22, 8000 and 3000 are open in the Azure network security group. MLflow, Prometheus and Alertmanager stay private; reach them over an SSH tunnel, e.g. `ssh -L 5000:localhost:5000 azureuser@<VM_IP>`.

## Architecture
```
              +-------------------- app container (:8000) ---------------------+
 instructor   |  agent thread: poll /v1/session -> FETCH -> VALIDATE -> settle  |
 API  <------>|  labels -> DRIFT_CHECK -> [RETRAIN thread] -> PREDICT/ABSTAIN   |
 (HTTPS GET   |  -> SUBMIT (SQLite: persist-then-send, receipts)               |
  polling)    |  evidence thread: outbox -> POST /v1/agent-events              |
              |  FastAPI: /health /ready /prediction/latest /metrics           |
              |           /agent/status                                        |
              |  registry: /state/models (current.json pointer, rollback)      |
              +-----+----------------------+------------------------------------+
                    | runs/artifacts       | /metrics
                 MLflow (:5000)      Prometheus (:9090) -> Alertmanager -> Slack
                                           |
                                      Grafana (:3000) dashboard "NVDA ... Operations"
```

Code layout:

| Module | Responsibility |
|---|---|
| [config.py](src/nvda/config.py) | environment settings |
| [policy.py](src/nvda/policy.py) | **frozen** thresholds |
| [data.py](src/nvda/data.py) | validation, canonical hash, snapshot merge |
| [features.py](src/nvda/features.py) | causal features and label |
| [train.py](src/nvda/train.py) | walk-forward selection, gate, MLflow |
| [registry.py](src/nvda/registry.py) | promote, reject, rollback |
| [drift.py](src/nvda/drift.py) | drift and bias checks |
| [agent.py](src/nvda/agent.py) | tool-choosing state machine |
| [client.py](src/nvda/client.py) | retries |
| [store.py](src/nvda/store.py) | exactly-once state |
| [mock_server.py](src/nvda/mock_server.py) | contract mock, for development only |

Agent `state` values reported by `/agent/status`:

| State | Meaning |
|---|---|
| `STARTING` | process starting |
| `OFFLINE_STARTING` / `OFFLINE_READY` | offline mode booting / ready |
| `REPLAY_STARTING` | replay mode booting |
| `LISTENING` | polling the instructor API |
| `WAITING` | session in warm-up phase |
| `PROCESSING` | handling an OPEN event |
| `WAITING_NEXT_EVENT` | event decided, waiting for the next one |
| `CLOSED` | event window closed |
| `FINISHED` | session over |
| `API_ERROR` | session poll failed (expected while the instructor API placeholders are still set) |
| `SESSION_MISMATCH` | server returned a different session ID |

`last_action` is one of the agent actions: FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR.

## Evidence (`./evidence`, bind-mounted)
| File | Contents |
|---|---|
| `predictions.jsonl` | every submission attempt, including failures (never the token) |
| `agent_events.jsonl` | local decision trace |
| `agent_receipts.jsonl` | central evidence receipts |
| `raw/` | every received snapshot, exactly as received |
| `model_manifest.json`, `mlflow_runs.json`, `models/` | lineage |
| `mock_replay/` | results of the rehearsal against the mock |
| `slack_alert_*` | proof of Alertmanager delivering to Slack |

## Monitoring
- **Metrics:** the required `nvda_*` metrics, plus the KS statistic and p-value, rolling Brier for model and baseline, matured-prediction count, model info, and evidence post counts.
- **Alerts:** data-validation failures, drift detected, submission failures, candidate rejected, app down. All go to Slack.
- **Webhook handling:** the Slack webhook comes only from `SLACK_WEBHOOK_URL` in `.env`. It is written to a tmpfs file inside the Alertmanager container and never committed.

## Limitations
- Next-day direction is close to random. Skill over the causal baseline on development data is small: about +0.7% Brier skill in walk-forward and +1.8% on the holdout. Probabilities sit deliberately near the base rate.
- **No guarantee of returns.** Data can be delayed or malformed, in which case the service abstains with a reason code.
- Drift detection on 20-bar windows has limited power, and labels mature one day late.
- See [DECISIONS.md](DECISIONS.md) for the alternatives considered, the risks and the debugging history.

## Drift dataset versions (DVC)
These copies are made from `data-v2` by `scripts/make_drift_versions.py` with a fixed seed. `scripts/drift_versions_report.py` runs validation, drift detection and the retraining gate on each one and writes the results to `evidence/drift_versions.json`.

| Version (git tag) | File | Change | Result |
|---|---|---|---|
| `drift-v3` | `data/drift/nvda_v3_volatility.csv` | daily moves ×4 over the last 60 sessions | **drift detected**: absolute-return KS 0.634 (p≈0), log-return KS 0.394 (p=0.004). The volatility test fires 14 sessions after the shift starts, and the retrained candidate passes the gate |
| `drift-v6` | `data/drift/nvda_v6_malformed.csv` | null close, negative volume, duplicate date, low > high | **5 invalid rows rejected, no drift**. Malformed data is a data-quality issue, not drift |

Clean `data-v2`: no drift (all p > 0.08).
