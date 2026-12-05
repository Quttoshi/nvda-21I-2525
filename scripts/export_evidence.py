"""Export model manifest, registry history and MLflow runs into the evidence directory.

Run inside the app container (`make evidence`). Writes:
  $EVIDENCE_PATH/model_manifest.json   serving model: path/version/hash, cutoff, data hash,
                                       DVC revision, MLflow run id, validation metrics
  $EVIDENCE_PATH/registry_history.jsonl
  $EVIDENCE_PATH/models/<version>.manifest.json
  $EVIDENCE_PATH/mlflow_runs.json
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

state = Path(os.environ.get("STATE_PATH", "state"))
ev = Path(os.environ.get("EVIDENCE_PATH", "evidence"))
models = state / "models"
(ev / "models").mkdir(parents=True, exist_ok=True)

cur = json.loads((models / "current.json").read_text())
man = json.loads((models / cur["model_version"] / "manifest.json").read_text())
dvc_md5 = None
dvc_file = Path("/app/data/nvda.csv.dvc")
if dvc_file.exists():
    for line in dvc_file.read_text().splitlines():
        if "md5:" in line:
            dvc_md5 = line.split("md5:")[1].strip()
manifest = {
    "model_version": man["model_version"], "model_path": man["model_path"],
    "model_sha256": man["model_sha256"], "family": man["family"], "alpha": man["alpha"],
    "trained_through": man["trained_through"], "train_rows": man["train_rows"],
    "data_sha256": man["data_sha256"], "data_version": man["data_version"],
    "dvc": {"file": "data/nvda.csv.dvc", "md5": dvc_md5, "git_tags": ["data-v1", "data-v2"],
            "remote": "dvc_store (packaged in repository)"},
    "mlflow_run_id": man.get("mlflow_run_id"),
    "validation_metrics": {"walk_forward": man["walk_forward"], "holdout": man["holdout"]},
    "promotion": cur,
}
(ev / "model_manifest.json").write_text(json.dumps(manifest, indent=2))
for d in models.iterdir():
    if d.is_dir() and (d / "manifest.json").exists():
        shutil.copyfile(d / "manifest.json", ev / "models" / f"{d.name}.manifest.json")
if (models / "history.jsonl").exists():
    shutil.copyfile(models / "history.jsonl", ev / "registry_history.jsonl")

try:
    import mlflow
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or (state / "mlruns").resolve().as_uri())
    runs = mlflow.search_runs(experiment_names=["nvda-direction"], output_format="list")
    out = [{"run_id": r.info.run_id, "run_name": r.info.run_name, "status": r.info.status,
            "start_time": r.info.start_time, "params": r.data.params, "metrics": r.data.metrics,
            "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
            "artifact_uri": r.info.artifact_uri} for r in runs]
    (ev / "mlflow_runs.json").write_text(json.dumps(out, indent=2))
    print(f"exported {len(out)} MLflow runs")
except Exception as exc:
    print("MLflow export failed:", exc)
print("serving", manifest["model_version"], manifest["model_sha256"])
