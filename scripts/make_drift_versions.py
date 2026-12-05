"""Create drifted dataset versions from the clean v2 snapshot (deterministic).

  data/drift/nvda_v3_volatility.csv : last 60 sessions with daily moves scaled x4
                                      (OHLC rebuilt consistently, volume unchanged)
  data/drift/nvda_v6_malformed.csv  : contract-violating rows injected (null close,
                                      negative volume, duplicate date, low > high)

Usage: python scripts/make_drift_versions.py [data/nvda.csv]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "data/nvda.csv")
OUT = Path("data/drift")
SHIFT_ROWS, SCALE = 60, 4.0

base = pd.read_csv(SRC)
OUT.mkdir(parents=True, exist_ok=True)

# ---- v3: volatility shift -------------------------------------------------------
v3 = base.copy()
start = len(v3) - SHIFT_ROWS
orig = base[["open", "high", "low", "close"]].to_numpy(float)
new_prev = orig[start - 1, 3]
for i in range(start, len(v3)):
    prev = orig[i - 1, 3]
    o, h, l, c = (new_prev * np.exp(SCALE * np.log(orig[i, k] / prev)) for k in range(4))
    hi, lo = max(o, h, l, c), min(o, h, l, c)
    v3.loc[i, ["open", "high", "low", "close"]] = [round(o, 4), round(hi, 4), round(lo, 4), round(c, 4)]
    new_prev = c
v3.to_csv(OUT / "nvda_v3_volatility.csv", index=False)

# ---- v6: malformed rows (data quality, not drift) ----------------------------------
v6 = base.copy().astype({"close": float})
v6.loc[len(v6) - 50, "close"] = np.nan                          # null close
v6.loc[len(v6) - 40, "volume"] = -1000                          # negative volume
v6.loc[len(v6) - 20, "low"] = v6.loc[len(v6) - 20, "high"] * 1.1  # low above high
dup = v6.iloc[[len(v6) - 30]]                                   # duplicate date
v6 = pd.concat([v6.iloc[: len(v6) - 29], dup, v6.iloc[len(v6) - 29:]], ignore_index=True)
v6.to_csv(OUT / "nvda_v6_malformed.csv", index=False)

print(f"v3: {len(v3)} rows, last {SHIFT_ROWS} with moves x{SCALE}")
print(f"v6: {len(v6)} rows, 4 injected violations")
