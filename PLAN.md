# Plan: NVDA Market Intelligence lab (target: done in under 3 hours)

## Context
The lab ([spec README](https://github.com/hammadmajeed/mlops_fall_26_open_lab)) asks for a service that runs on its own, marked out of 100. On each replay OPEN event it must:
- fetch NVDA daily bars
- validate them
- check for drift
- predict P(next close > close), or abstain with a reason
- submit to the instructor API exactly once per event
- log everything

Drift must trigger retraining automatically, and a quality gate decides whether the new model is promoted or rejected.

The work starts from an empty `d:\mlops-lab`, which holds only `all_stocks_5yr - all_stocks_5yr.csv`. That file is the Kaggle S&P 500 dataset: 619k rows, columns `date,open,high,low,close,volume,Name`. NVDA has 1,259 clean rows, 2013-02-08 to 2018-02-07, with no nulls.

Host machine:
- Python 3.12, Docker 29 and Compose v5, Git
- **No `make`, `dvc`, scikit-learn or MLflow.** These all run inside the container. The host only needs `pip install dvc` once, for snapshot commits.

Decisions so far:
- Publish images to GHCR using the built-in `GITHUB_TOKEN`.
- Skip the Kubernetes bonus.
- Slack webhook: not set up yet (step 0).
- Roll number: the user will provide it. Placeholder `<ROLL_NO>` until then. Repo name is `nvda-<ROLL_NO>`.

The 3-hour budget leaves about 60 minutes of the 240-minute lab for the individual `challenge.md` exercise and slack.

## Architecture (Docker Compose)
| Service | Image | Role |
|---|---|---|
| `app` | own Dockerfile (python:3.12-slim + make + dvc) | FastAPI on :8000, with the agent thread started automatically at app startup |
| `mlflow` | ghcr.io/mlflow/mlflow | SQLite backend and artifacts on named volume `mlflow_data`, port 5000 |
| `prometheus` | prom/prometheus | Scrapes `app:8000/metrics`, loads alert rules |
| `alertmanager` | prom/alertmanager | Entrypoint `sed` renders `SLACK_WEBHOOK_URL` into the config at start, so the URL never appears in Git |
| `grafana` | grafana/grafana | Provisioned datasource and dashboard JSON, port 3000 |
| `mock-market` | same image as `app`, `profiles: [mock]` | Local copy of the instructor API contract, for development and tests only |

Storage:
- Named volume `app_state` at `/state`: models, registry pointer, SQLite outbox and receipts.
- Bind mount `./evidence:/evidence`: logs that get exported and committed.
- `./data:/data:ro`.

The entrypoint restores `/data/nvda.csv` from the packaged DVC cache if it is missing. If no model is registered yet, it trains one first, so `/ready` turns 200 on its own.

## Repo layout (files to create)
```
src/nvda/config.py        env settings (ROLL_NO, DATA_MODE, MARKET_API_URL, ...); replay fails clearly if credentials are missing
src/nvda/policy.py        FROZEN constants: drift thresholds, windows, quality gate, shrinkage (not env-overridable)
src/nvda/data.py          load/normalize, row validation per spec table, canonical JSON + sha256, snapshot merge
src/nvda/features.py      causal features + label (last row has no label)
src/nvda/train.py         walk-forward evaluation, fit, MLflow logging, model artifact + manifest
src/nvda/registry.py      versioned models in /state/models, current.json pointer, promote/reject/rollback, history
src/nvda/drift.py         data drift + matured-performance drift
src/nvda/client.py        market API client: bearer auth, deadline-aware retries, Retry-After, 4xx handling
src/nvda/store.py         SQLite: per-event decision/payload/receipt, evidence outbox (survives restart)
src/nvda/evidence.py      predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl writers; central evidence sender
src/nvda/agent.py         phase state machine + tool-choosing policy; background retrain thread
src/nvda/metrics.py       required Prometheus metrics (+ model_version info, last brier, data rows)
src/nvda/api.py           /health /ready /prediction/latest /metrics /agent/status
src/nvda/mock_server.py   instructor contract mock driven by CSV tail; scenarios: clean, malformed, vol_shift
tests/                    test_data_validation, test_leakage, test_contract, test_duplicates_idempotency,
                          test_promotion_fallback, test_drift, test_agent_e2e (agent vs in-process mock)
monitoring/prometheus.yml, monitoring/alerts.yml, monitoring/alertmanager.tmpl.yml,
monitoring/grafana/provisioning/**, monitoring/grafana/dashboards/nvda.json
Dockerfile, compose.yaml, Makefile (inside container), .env.example, .gitignore, .gitattributes (eol=lf)
.github/workflows/ci.yml, .dvc/, data/nvda.csv.dvc, dvc_store/ (packaged local DVC remote, committed)
README.md PLAN.md DECISIONS.md challenge.md prompts.jsonl submission.json evidence/
```

## Key design choices (justified in DECISIONS.md)
- **Features (only data up to day t):**
  - log returns for lags 1–5
  - rolling volatility over 5 and 20 days
  - close/MA10 and close/MA50 ratios
  - high-low range divided by close
  - log volume z-score over 20 days
  - 60-day UP rate

  Label = `close[t+1] > close[t]`, counting only valid rows.
- **Model:** StandardScaler + LogisticRegression with strong L2, compared against HistGradientBoosting and the spec's causal baseline (60-day UP rate, clipped to [0.05, 0.95]). Pick by walk-forward Brier score using an expanding window with TimeSeriesSplit and no shuffling.
- **Shrink toward the baseline:** `p = α·model + (1−α)·baseline`, with α chosen on the walk-forward splits and frozen in `policy.py`. Daily direction is close to random, and the score is Brier compared with this same baseline, so shrinking toward it protects the 2 skill marks.
- **Validation:**
  - Reject rows that have a null or non-finite value, OHLC violations, negative or fractional volume, a duplicate date, or a date out of order.
  - The archive keeps the raw snapshot exactly as received.
  - If the `as_of` row is invalid, abstain with `INVALID_DATA`.
  - If there are fewer than 60 valid rows, abstain with `INSUFFICIENT_DATA`.
  - Malformed data counts toward validation failures, not drift.
- **Drift:**
  - Data drift: two-sample KS test on log return, absolute return and log volume, comparing the last 20 valid bars against a reference of the last 250 training bars. Drift if p < 0.01 on any feature. Requires at least 20 recent bars.
  - Performance drift: rolling Brier over at least 10 matured predictions, flagged when it exceeds baseline Brier by 0.03.
  - An *actionable* alert is a change from no drift to drift, or a new detection after a cooldown of 5 events. Each actionable alert sends RETRAIN_REQUESTED.
- **Retraining:**
  - Runs in a background thread, so polling and predicting carry on with the current model.
  - Trains on development history plus validated replay bars whose labels have matured, keeping `trained_through ≤ as_of`.
  - If there aren't enough new labeled rows, it logs a BLOCKED attempt and retries automatically on later events.
- **Quality gate (frozen):** all of these must hold on the most recent held-out block of 60 days:
  - the candidate is no more than 0.005 Brier worse than the current model
  - the candidate is no worse than the baseline's Brier
  - all probabilities are finite and in [0, 1]
  - the training set has at least 250 rows

  If it passes, update `current.json`, reload the model and log PROMOTE with the old and new version and hash. If it fails, log REJECT and keep the current model. The previous model stays available for rollback.
- **Exactly once per event:**
  - The SQLite row for each `(session_id, event_id)` stores the payload *before* the POST.
  - After a restart, the agent resends the stored payload rather than making a new forecast.
  - 201 or 200 stores the receipt.
  - 409, 422, 401 and 403 are logged and not retried blindly.
  - 429 and 503 are retried until the deadline.
- **Offline mode:** never makes network calls to the instructor. It trains or loads the model, serves the endpoints, and makes a local prediction for the last CSV row so `/prediction/latest` has something to show. Nothing is submitted.

## Timeline (~175 min)
| Time | Phase | Output | Commit |
|---|---|---|---|
| 0–10 | Setup | `git init`; NVDA rows extracted to `data/nvda.csv`; **PLAN.md committed first**; GitHub repo `nvda-<ROLL_NO>` created and pushed; Slack: create a free workspace, add the Incoming Webhooks app, put the webhook in `.env` (gitignored) | "Initial plan" |
| 10–40 | Data + ML | `config/policy/data/features/train/registry`, MLflow logging, `model_manifest.json`; tests for validation, leakage and promotion | 2–3 commits |
| 40–75 | Agent | `client/store/evidence/drift/agent/metrics/api`; `mock_server` with scenarios; `test_contract`, `test_duplicates`, `test_agent_e2e` passing locally in a venv | 2–3 commits |
| 75–100 | Containers | Dockerfile, compose with all services, Makefile (`make test`, `make train`, `make evidence`); `docker compose up --build -d` boots; `/ready` = 200; MLflow UI shows run 1 | 1–2 commits |
| 100–125 | Replay rehearsal + monitoring | `DATA_MODE=replay` against `--profile mock` with the malformed and vol_shift scenarios. Agent then: abstains on bad data, detects drift, retrains, promotes once and rejects once (forced through a mock scenario and also proven in tests). Prometheus rules (`ValidationFailures`, `DriftDetected`); Grafana dashboard covering data quality, drift, submissions, latency and model lifecycle; **real Slack alert received**, redacted screenshot/log saved to `evidence/` | 2 commits |
| 125–145 | DVC + CI | `dvc init`; v1 = NVDA through 2017-06-30, commit; v2 = full file, commit (hashes recorded); local remote `dvc_store/` committed; `ci.yml`: pytest, then docker build, then on main push `ghcr.io/<owner>/nvda-<roll>:{sha,latest}` with `permissions: packages: write`; check that the Actions run is green and the package exists | 2 commits |
| 145–175 | Docs + evidence | README (start/test/train/architecture/limitations), DECISIONS.md (alternatives, risks, debugging notes, policy reasons, walk-forward metrics: accuracy, balanced accuracy, Brier vs baseline, coverage), export MLflow runs and the mock replay logs to `evidence/`, `submission.json`, `prompts.jsonl` with a reflection, `.env.example` complete | 1–2 commits |
| lab time | Challenge | `challenge.md` answering the individual exercise, when it is handed out | 1 commit |

`prompts.jsonl` gets entries appended after each phase: P001, P002, and so on, with prompt, decision, verification and commit ref, so it isn't reconstructed at the end.

## Required interface checklist (from spec)
- **Endpoints:** `/health` → `{status, roll_no}`; `/ready` → 200 or 503 with `{ready, model_version}`; `/prediction/latest` → 404 before the first prediction; `/agent/status` → 7 fields.
- **Metrics:**
  - `nvda_predictions_total{status}`
  - `nvda_data_validation_failures_total`
  - `nvda_drift_detected`
  - `nvda_model_retrains_total{outcome}`
  - `nvda_prediction_latency_seconds`
  - `nvda_submission_failures_total`
- **Payload:** exact envelope (schema_version 1.0, model_sha256 of the joblib file, data_sha256 from `json.dumps(bars, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)` with bars sorted by date).
- **Agent events:** POST `/v1/agent-events` with a unique `evidence_id`, at least DRIFT_CHECK on every event, and the full lifecycle details.
- **Env keys:** ROLL_NO, DATA_MODE, DATASET_PATH, MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID, POLL_SECONDS, BARS_LIMIT, EVIDENCE_PATH, SLACK_WEBHOOK_URL.
- **Commands for submission.json:** `test_command = "docker compose exec app make test"`, `train_command = "docker compose exec app make train"`.

## Verification
1. `docker compose exec app make test`: the whole pytest suite passes, covering data quality, leakage, contract, duplicates, promotion/fallback, drift, and the agent end-to-end against the mock.
2. Offline boot: `docker compose up --build -d`, then `curl localhost:8000/health`, `/ready`, `/metrics`, `/agent/status`. Check MLflow at :5000 and Grafana at :3000.
3. Mock replay: `docker compose --profile mock up -d` with `DATA_MODE=replay` and `MARKET_API_URL=http://mock-market:9000`. Watch `evidence/predictions.jsonl` get exactly one accepted receipt per event. Restart `app` partway through and confirm the same payloads and receipts come back with no second decision. Confirm `agent_events.jsonl` shows DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, and PROMOTE or REJECT.
4. Slack: the malformed scenario fires the `DataValidationFailures` alert, and the Slack message arrives (save a redacted copy as evidence).
5. GitHub: the Actions run is green and the GHCR package has tags for the SHA and latest. Run `dvc pull` in a fresh clone and check it restores the data.
6. Final: no secrets show up when searching for the token and webhook, `.env` is untracked, push, and record the final SHA.

## Plan evolution log
- v1 (initial): plan above, committed before any code.
- v2: DVC was moved before the container build, because the Dockerfile copies the packaged DVC cache so the image can restore data on its own.
- v3: added `compose.mock.yaml`, an isolated rehearsal stack, after realising the mock should run under the real compose network and not only in pytest. The rehearsal found 3 bugs that unit tests missed (see DECISIONS §7.5).
- v4: the MLflow healthcheck and wait were added after the first boot logged run 1 to the local fallback store.
