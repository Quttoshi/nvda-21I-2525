"""FROZEN decision policy. Rationale for every value is in DECISIONS.md.

These constants are deliberately NOT read from the environment: the spec requires
drift and quality criteria to be fixed in the submitted implementation and not
overridable by runtime settings during replay.
"""

# ---- Features / prediction -------------------------------------------------
MIN_HISTORY_ROWS = 60          # valid rows needed to compute features (MA50 + margin)
BASELINE_WINDOW = 60           # causal baseline: UP fraction over last 60 labeled transitions
BASELINE_CLIP = (0.05, 0.95)   # same clip as the instructor's scoring baseline
PROB_CLIP = (0.02, 0.98)       # never emit a 0/1 probability (Brier blow-up protection)

# Shrinkage toward the baseline: p = ALPHA * model + (1 - ALPHA) * baseline.
# Chosen by walk-forward Brier on the development CSV (see evidence/model_selection.json).
SHRINK_ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)

# ---- Evaluation --------------------------------------------------------------
WALK_FORWARD_SPLITS = 5
HOLDOUT_ROWS = 60              # most recent labeled rows used by the quality gate

# ---- Data drift (two-sample Kolmogorov-Smirnov) -----------------------------
DRIFT_RECENT_WINDOW = 20       # most recent valid bars
DRIFT_REFERENCE_WINDOW = 250   # ~1 trading year of reference bars before the recent window
DRIFT_MIN_RECENT = 20          # sample requirement before a data-drift decision is made
DRIFT_P_VALUE = 0.01           # per-feature KS p-value threshold
DRIFT_FEATURES = ("log_return", "abs_return", "log_volume")

# ---- Performance drift (on matured labels only) -----------------------------
PERF_MIN_MATURED = 10          # minimum matured predictions before judging
PERF_WINDOW = 20               # rolling window of matured predictions
PERF_BRIER_MARGIN = 0.03       # model Brier worse than baseline Brier by more than this => drift

# ---- Alerting / retraining ---------------------------------------------------
DRIFT_COOLDOWN_EVENTS = 5      # a sustained drift re-triggers retraining at most every 5 events
MIN_NEW_LABELED_ROWS = 1       # retrain blocked unless at least this many new matured labels exist

# ---- Quality gate (candidate promotion) -------------------------------------
GATE_MIN_TRAIN_ROWS = 250
GATE_MAX_BRIER_VS_INCUMBENT = 0.005   # candidate may be at most this much worse than incumbent
GATE_MAX_BRIER_VS_BASELINE = 0.0      # candidate must not be worse than causal baseline on holdout
