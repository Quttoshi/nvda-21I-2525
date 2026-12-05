"""Run validation, drift detection and the retraining gate on each dataset version.

For each version: validate -> drift check on the latest window -> first session at
which drift is detected -> train a candidate against an incumbent trained on clean v2
(temporary registry) -> gate decision. Writes evidence/drift_versions.json.
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nvda.data import load_csv  # noqa: E402
from nvda.drift import drift_check  # noqa: E402
from nvda.registry import Registry  # noqa: E402
from nvda.train import train_and_gate  # noqa: E402

VERSIONS = {
    "data-v2 (clean)": "data/nvda.csv",
    "drift-v3-volatility": "data/drift/nvda_v3_volatility.csv",
    "drift-v6-malformed": "data/drift/nvda_v6_malformed.csv",
}


def dvc_md5(path: str):
    p = Path(path + ".dvc")
    m = re.search(r"md5:\s*([0-9a-f]{32})", p.read_text()) if p.exists() else None
    return m.group(1) if m else None


clean, _ = load_csv("data/nvda.csv")
report = {}
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    reg = Registry(td / "models")
    train_and_gate(clean, reg, trigger="clean_v2_incumbent", data_version="data-v2",
                   mlflow_uri=None, state_path=td)
    incumbent = reg.current()["model_version"]
    for name, path in VERSIONS.items():
        df, rep = load_csv(path)
        removed = rep.invalid_dates()
        dc = drift_check(df, [], removed=removed)
        # detection lag of the volatility test (abs_return KS) inside the last-60 window,
        # i.e. how many sessions after the injected shift starts the test first fires
        first = None
        for t in range(len(df) - 60, len(df) + 1):
            feats = drift_check(df.iloc[:t], [], removed=removed)["data"]["features"]
            if feats.get("abs_return", {}).get("drift"):
                first = {"session": str(df["date"].iloc[t - 1]), "sessions_into_window": t - (len(df) - 60)}
                break
        out = train_and_gate(df, reg, trigger=f"drift_version:{name}", data_version=name,
                             mlflow_uri=None, state_path=td)
        man = out.details.get("manifest", {})
        report[name] = {
            "path": path, "dvc_md5": dvc_md5(path),
            "validation": {"total_rows": rep.total_rows, "invalid_rows": rep.n_invalid,
                           "reasons": [i["reasons"] for i in rep.invalid]},
            "drift_detected": dc["detected"],
            "features": {f: {"ks_statistic": round(v["statistic"], 4), "p_value": round(v["p_value"], 6),
                             "drift": v["drift"]} for f, v in dc["data"]["features"].items()},
            "p_threshold": dc["threshold"],
            "volatility_test_first_fires": first,
            "retrain": {"outcome": out.status, "candidate": out.candidate_version,
                        "incumbent": incumbent, "gate_passed": man.get("gate", {}).get("passed"),
                        "candidate_holdout_brier": man.get("holdout", {}).get("brier"),
                        "baseline_holdout_brier": man.get("holdout", {}).get("baseline_brier"),
                        "incumbent_holdout_brier": man.get("incumbent_holdout_brier")},
        }
        incumbent = reg.current()["model_version"]

Path("evidence").mkdir(exist_ok=True)
Path("evidence/drift_versions.json").write_text(json.dumps(report, indent=2))
for k, v in report.items():
    print(f"{k:24s} invalid={v['validation']['invalid_rows']} drift={v['drift_detected']} "
          f"vol_first={v['volatility_test_first_fires']} retrain={v['retrain']['outcome']}")
    for f, s in v["features"].items():
        print(f"    {f:11s} KS={s['ks_statistic']:.3f} p={s['p_value']:.4g} drift={s['drift']}")
