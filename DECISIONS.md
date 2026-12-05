# DECISIONS.md — alternatives, risks, debugging, policy rationale

All decision criteria live in [src/nvda/policy.py](src/nvda/policy.py). Runtime environment variables cannot override them.

## 1. Problem framing
- **Target:** `1` if the next valid close is greater than today's close, otherwise `0`. Ties count as DOWN. The final visible row never gets a label.
- **Metric used to choose and gate models: Brier score.** The instructor scores probability skill as `1 − Brier_model / Brier_baseline` against a causal 60-day UP-rate baseline, so I optimise and gate on the same quantity. Accuracy and balanced accuracy are reported but never used for decisions. Daily direction is close to a coin flip, so accuracy is noisy.

## 2. Features and model
| Decision | Chosen | Alternatives considered | Why |
|---|---|---|---|
| Features | log returns for lags 1–5, volatility over 5 and 20 days, close/MA10 and close/MA50, high-low range divided by close, 20-day volume z-score, causal baseline | technical-indicator libraries, raw prices | Small, bounded and scale-free, so they survive price-level and split changes. Every value uses only rows ≤ t. Test: `test_features_do_not_change_when_future_rows_are_appended` |
| Model family | StandardScaler + LogisticRegression (C=0.05) **or** HistGradientBoosting, picked per training run by walk-forward Brier | LSTM/GRU, XGBoost, random forest | Both run on CPU and train in seconds, which matters because retraining happens inside a 90 s event window. On the development CSV, logistic regression wins |
| Shrinkage | `p = α·model + (1−α)·baseline`, α ∈ {0, .25, .5, .75, 1} chosen by walk-forward Brier | Platt or isotonic calibration | The signal is weak, so pulling the probability toward the baseline the score is measured against cuts Brier variance. On the dev data α = 0.25 |
| Evaluation | expanding-window `TimeSeriesSplit(5)`, no shuffling, plus the most recent 60 labeled rows held out for the gate | random K-fold (leaks future data) | Uses past data only, as the spec requires |
| Probability clip | [0.02, 0.98] | none | A wrong prediction at 0 or 1 costs a Brier loss of 1 |

Development results (v1, full CSV through 2018-02-07; numbers recorded in MLflow and `evidence/model_manifest.json`):

| Evaluation | Brier | Baseline Brier | Skill | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|
| Walk-forward, out of fold (1005 rows) | 0.2496 | 0.2514 | +0.7% | 0.531 | 0.493 |
| Holdout, last 60 rows | 0.2452 | 0.2498 | +1.8% | 0.567 | 0.500 |

Coverage is 100% offline. **Honest reading:** the model's skill over the baseline is small. Its value comes from being well calibrated and never doing worse than the baseline, not from predicting direction.

## 3. Data validation
- **Rejected, per spec:** non-finite or non-numeric prices, prices ≤ 0, OHLC inconsistencies, negative or fractional volume, invalid dates. Booleans are not accepted as numbers.
- **Duplicate dates:** every copy is dropped, because there's no way to tell which one is correct and the rule is never to invent observations.
- **The latest snapshot is authoritative for the dates it covers.** Corrected bars replace stored ones, and bars that are invalid in the snapshot are removed. History outside that range is kept. The raw snapshot is always archived exactly as received (`evidence/raw/`).
- **Abstentions:**
  - invalid `as_of` row → `INVALID_DATA`
  - fewer than 60 valid rows → `INSUFFICIENT_DATA`
  - no model, or the model's cutoff is after `as_of` → `MODEL_UNAVAILABLE`

  The service never abstains just because it's uncertain.
- **Price basis guard:** if a snapshot disagrees with stored history on overlapping dates (more than 1% relative difference on 5% or more of the shared dates), the snapshot replaces the history instead of being merged. This stops two adjustment bases being mixed.

## 4. Drift / bias policy
| Item | Value | Reason |
|---|---|---|
| Data drift test | two-sample KS on log return, absolute return (volatility) and log volume | Distribution-free and covers the three kinds of shift the spec names (return, volatility, volume) |
| Windows | last 20 valid bars compared with the 250 bars before them | 20 is about a trading month, the smallest sample where KS has reasonable power. 250 is about a year of reference |
| Threshold | p < 0.01 on any feature | Three tests at 0.01 give roughly a 3% family false-alarm rate per check |
| Performance drift (bias) | rolling Brier over the last 20 matured predictions, needing at least 10, flagged if it exceeds baseline Brier + 0.03 | Only uses labels that have actually matured. Ten is the minimum sample before judging |
| Actionable alert | change from no drift to drift, or still drifting 5 events after the last trigger | Stops a retrain storm while drift persists |
| Data quality vs drift | invalid rows are removed **and any return that spans a removed bar is excluded** | Found while debugging (see §7): gaps left by removed bars inflated returns and caused false volatility drift |

## 5. Retraining and promotion gate
- Every actionable alert logs `RETRAIN_REQUESTED` and starts a background training thread. Polling and predictions continue with the current model while it runs.
- **Training data:** all valid history up to `as_of`, so `trained_through ≤ as_of`.
- **Blocked attempts:** if no new labels have matured since the current model's cutoff, the attempt is logged as `TRAIN/BLOCKED`. The request stays pending and is retried automatically on later events.
- **Gate (frozen), checked on the most recent 60 held-out rows:**
  1. at least 250 training rows
  2. every probability is finite and in [0, 1]
  3. candidate Brier ≤ baseline Brier on the holdout
  4. candidate Brier ≤ current model's Brier + 0.005 on the same holdout
- **Pass:** `current.json` is updated atomically and the model is reloaded. A `PROMOTE` record logs the old and new versions and hashes, plus the version and hash actually loaded after reload as proof it is serving.
- **Fail:** a `REJECT` record is logged and the current model keeps serving. The rejected artifact is kept for provenance, and `Registry.rollback()` provides a fallback.
- **Bootstrap edge case:** if nothing is serving yet and the first candidate fails, an α = 0 model (exactly the causal baseline) is trained and promoted, so the service is never left without a model.
- **Risk:** the current model may have seen part of the holdout during its own training. That makes the gate *stricter*, which is the conservative direction.

## 6. Reliability decisions
- The decision row is saved to SQLite **before** the POST. After a restart, a pending payload is resent byte-for-byte rather than recomputed. 200 and 201 store the receipt. 401, 403, 409, 413 and 422 are final, with no blind retries. 429, 503 and transport errors are retried until the deadline, respecting `Retry-After`.
- If the bars response doesn't match the session's `session_id`/`event_id`/`as_of`, it is discarded and the agent polls again.
- Agent evidence goes through a durable outbox and a separate thread, so a prediction is never delayed by uploading logs. Delivery continues after FINISHED until `evidence_deadline_utc`.
- No future data: stored history is cut off at the newest date the server has made visible.

## 7. Debugging log (what broke and how it was found)
1. **Future data in history.** The end-to-end test used a CSV that went past the mock's replay start. The agent kept those later CSV bars, so the model's cutoff was after `as_of` and the mock rejected the payload with 422. *Fix:* cut history at the newest visible snapshot date, retrain when the cutoff is later than `as_of`, and send null model fields in that abstention. Covered by `test_payload_contract_and_one_decision_per_event`.
2. **False drift from malformed rows.** `test_malformed_rows_do_not_count_as_drift` failed with an absolute-return KS p-value of 0.0005, because removing 7 of the last 20 bars produced multi-day returns. *Fix:* drop any return that spans a removed date.
3. **Test oversight.** The first version of the bootstrap-fallback test also made the α = 0 fallback fail its gate. *Fix:* simulate an unskilled model by patching the gate, not the thresholds.
4. **MLflow startup race.** On the first compose boot, run 1 went to the local file-store fallback because the app trained before the MLflow server accepted connections. *Fix:* wait up to 60 s for `/health` before falling back, and add a compose healthcheck.
5. **Current model with a cutoff after `as_of`.** Found in the compose rehearsal against the mock; logs are in `evidence/mock_replay_run1_bugs/`. The dev CSV extends past the replay start, so the model trained on the CSV:
   - was used as the gate incumbent on rows it had already trained on, which caused the warm-up candidate to be rejected
   - made "new labels since cutoff" always 0, so retraining stayed BLOCKED forever
   - had its `trained_through` copied into INVALID_DATA abstentions, so the server rejected 3 of 10 events with 422

   *Fix:* a model with `trained_through > as_of` is never served, never used as an incumbent, and its fields are never sent. Covered by `test_overlapping_dev_csv_warmup_retrains_and_every_event_accepted`. Rehearsal run 2 (`evidence/mock_replay/`):
   - 40/40 events accepted
   - 3 correct INVALID_DATA abstentions
   - 6 drift-triggered retrains: 4 promoted, 4 rejected
   - 243/243 evidence posts accepted
   - a restart partway through did not change any accepted decision
6. **DVC remote path.** DVC stores a relative remote URL relative to `.dvc/config`, so `../dvc_store` resolved outside the repo. *Fix:* `dvc remote modify packaged url dvc_store`.

## 8. Risks and commercial limitations
- Next-day direction is close to random, and skill over the baseline is small and may not last. **No guarantee of returns. Not investment advice. No trading.**
- If the replay feed uses a different adjustment basis from the dev CSV, the basis guard switches to snapshot-only history. Features still work with 750 bars, but retraining has less data.
- KS tests on 20 points have limited power, so gradual drift is detected late. The performance-drift check backs this up once labels mature.
- In-process retraining on a CPU takes seconds. If it ever overran an event, the current model would keep serving and the decision would still be submitted on time.
