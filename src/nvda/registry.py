"""File-based model registry with an explicit serving pointer and rollback.

state/models/<version>/model.joblib   immutable artifact
state/models/<version>/manifest.json  provenance (data hash, cutoff, metrics, MLflow run)
state/models/current.json             pointer to the serving model
state/models/history.jsonl            every promote/reject/rollback decision
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from .data import file_sha256

_lock = threading.RLock()


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: tuple[str, Any] | None = None

    # ------------------------------------------------------------ versions
    def next_version(self) -> str:
        nums = []
        for p in self.root.iterdir():
            if p.is_dir() and p.name.startswith("nvda-v"):
                try:
                    nums.append(int(p.name[len("nvda-v"):]))
                except ValueError:
                    pass
        return f"nvda-v{max(nums, default=0) + 1}"

    def register(self, model: Any, manifest: dict[str, Any]) -> dict[str, Any]:
        """Persist a candidate artifact. Returns manifest with version/path/sha256."""
        with _lock:
            version = self.next_version()
            d = self.root / version
            d.mkdir(parents=True)
            path = d / "model.joblib"
            joblib.dump(model, path)
            manifest = dict(manifest)
            manifest.update(
                model_version=version,
                model_path=str(path),
                model_sha256=file_sha256(path),
                registered_at=utcnow(),
            )
            _atomic_write_json(d / "manifest.json", manifest)
            return manifest

    def manifest(self, version: str) -> dict[str, Any]:
        return json.loads((self.root / version / "manifest.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------ serving pointer
    def current(self) -> dict[str, Any] | None:
        p = self.root / "current.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def load_current(self) -> tuple[Any, dict[str, Any]] | None:
        """Load the serving model; verifies the artifact hash. Cached per version."""
        with _lock:
            cur = self.current()
            if cur is None:
                return None
            if self._cache and self._cache[0] == cur["model_version"]:
                return self._cache[1], cur
            man = self.manifest(cur["model_version"])
            if file_sha256(man["model_path"]) != man["model_sha256"]:
                raise RuntimeError(f"artifact hash mismatch for {cur['model_version']}")
            model = joblib.load(man["model_path"])
            self._cache = (cur["model_version"], model)
            return model, man

    def _log(self, rec: dict[str, Any]) -> None:
        with open(self.root / "history.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    def promote(self, version: str, reason: str) -> dict[str, Any]:
        with _lock:
            old = self.current()
            man = self.manifest(version)
            pointer = {
                "model_version": version,
                "model_sha256": man["model_sha256"],
                "trained_through": man.get("trained_through"),
                "promoted_at": utcnow(),
                "previous_version": old["model_version"] if old else None,
                "reason": reason,
            }
            _atomic_write_json(self.root / "current.json", pointer)
            self._cache = None
            self._log({"action": "PROMOTE", **pointer})
            return pointer

    def reject(self, version: str, reason: str, details: dict[str, Any]) -> None:
        self._log({"action": "REJECT", "model_version": version, "reason": reason,
                   "details": details, "at": utcnow()})

    def rollback(self) -> dict[str, Any] | None:
        """Re-point serving to the previous version (fallback capability)."""
        cur = self.current()
        if not cur or not cur.get("previous_version"):
            return None
        return self.promote(cur["previous_version"], reason=f"rollback from {cur['model_version']}")

    def history(self) -> list[dict[str, Any]]:
        p = self.root / "history.jsonl"
        if not p.exists():
            return []
        return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
