"""Prometheus metrics (required names plus operational extras)."""
from prometheus_client import Counter, Gauge, Histogram, Info

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Invalid bars observed")
DRIFT = Gauge("nvda_drift_detected", "1 if drift/bias currently detected")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration excluding polling",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts")

# extras
DRIFT_STAT = Gauge("nvda_drift_statistic", "Max KS statistic of the latest drift check")
DRIFT_MIN_P = Gauge("nvda_drift_min_p_value", "Min KS p-value of the latest drift check")
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Rolling Brier of matured predictions", ["kind"])
MATURED = Gauge("nvda_matured_predictions", "Number of matured (settled) predictions")
VALID_ROWS = Gauge("nvda_snapshot_valid_rows", "Valid bars in latest snapshot")
INVALID_ROWS = Gauge("nvda_snapshot_invalid_rows", "Invalid bars in latest snapshot")
EVENTS = Counter("nvda_events_processed_total", "OPEN events processed")
EVIDENCE = Counter("nvda_evidence_posts_total", "Central agent-event posts", ["result"])
RETRAIN_BLOCKED = Counter("nvda_retrain_blocked_total", "Retrain attempts blocked by insufficient data")
MODEL_INFO = Info("nvda_model", "Serving model")
MODEL_TRAINED_THROUGH = Gauge("nvda_model_trained_through_timestamp", "Serving model training cutoff (unix)")
LAST_PROBABILITY = Gauge("nvda_last_probability_up", "Last submitted probability_up")
AGENT_UP = Gauge("nvda_agent_running", "1 if the agent loop is running")
LAST_POLL = Gauge("nvda_last_poll_timestamp", "Unix time of last successful session poll")

for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=s)
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome=o)
for k in ("model", "baseline"):
    ROLLING_BRIER.labels(kind=k)
for r in ("accepted", "failed"):
    EVIDENCE.labels(result=r)
DRIFT.set(0)
