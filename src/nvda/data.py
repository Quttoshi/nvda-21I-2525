"""Data ingestion, normalization, validation, canonical hashing and snapshot merging."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLS = ["open", "high", "low", "close"]


# ---------------------------------------------------------------- hashing
def canonical_json(bars: list[dict[str, Any]]) -> str:
    """Spec reference serialization: bars sorted by date (stable), sorted keys, compact."""
    ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_sha256(bars: list[dict[str, Any]]) -> str | None:
    """Lowercase sha256 of canonical input; None if not serializable (e.g. NaN)."""
    try:
        return hashlib.sha256(canonical_json(bars).encode("utf-8")).hexdigest()
    except (ValueError, TypeError):
        return None


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- validation
@dataclass
class ValidationReport:
    total_rows: int = 0
    valid_rows: int = 0
    invalid: list[dict[str, Any]] = field(default_factory=list)  # {index, date, reasons}
    unsorted: bool = False

    @property
    def n_invalid(self) -> int:
        return len(self.invalid)

    def invalid_dates(self) -> set[str]:
        return {str(i["date"]) for i in self.invalid if i.get("date") is not None}

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "valid_rows": self.valid_rows,
            "invalid_rows": self.n_invalid,
            "unsorted": self.unsorted,
            "invalid": self.invalid[:20],
        }


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _valid_date(v: Any) -> bool:
    if not isinstance(v, str) or len(v) != 10:
        return False
    try:
        _date.fromisoformat(v)
        return True
    except ValueError:
        return False


def row_problems(bar: Any) -> list[str]:
    """Return a list of contract violations for one bar (empty list = valid)."""
    if not isinstance(bar, dict):
        return ["not_an_object"]
    problems: list[str] = []
    missing = [c for c in COLUMNS if c not in bar]
    if missing:
        problems.append("missing:" + ",".join(missing))
    if not _valid_date(bar.get("date")):
        problems.append("bad_date")
    for c in PRICE_COLS:
        v = bar.get(c)
        if not _is_number(v):
            problems.append(f"{c}_not_finite_number")
        elif v <= 0:
            problems.append(f"{c}_not_positive")
    vol = bar.get("volume")
    if not _is_number(vol):
        problems.append("volume_not_number")
    else:
        if vol < 0:
            problems.append("volume_negative")
        if float(vol) != math.floor(float(vol)):
            problems.append("volume_fractional")
    if not any(p.startswith(tuple(PRICE_COLS)) for p in problems):
        o, h, l, c = (bar["open"], bar["high"], bar["low"], bar["close"])
        if l > h:
            problems.append("low_above_high")
        if not (l <= o <= h):
            problems.append("open_outside_range")
        if not (l <= c <= h):
            problems.append("close_outside_range")
    return problems


def validate_bars(bars: list[Any]) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate raw bars. Returns (clean ascending DataFrame, report).

    Rows with any violation are dropped. All copies of a duplicated date are dropped,
    because we cannot know which copy is correct (never fabricate observations).
    """
    report = ValidationReport(total_rows=len(bars))
    dates = [b.get("date") if isinstance(b, dict) else None for b in bars]
    date_strs = [d for d in dates if isinstance(d, str)]
    report.unsorted = date_strs != sorted(date_strs)
    counts: dict[str, int] = {}
    for d in date_strs:
        counts[d] = counts.get(d, 0) + 1

    good: list[dict[str, Any]] = []
    for i, bar in enumerate(bars):
        problems = row_problems(bar)
        d = dates[i]
        if isinstance(d, str) and counts.get(d, 0) > 1:
            problems.append("duplicate_date")
        if problems:
            report.invalid.append({"index": i, "date": d, "reasons": problems})
        else:
            good.append({c: bar[c] for c in COLUMNS})

    df = pd.DataFrame(good, columns=COLUMNS)
    if not df.empty:
        df["volume"] = df["volume"].astype("int64")
        for c in PRICE_COLS:
            df[c] = df[c].astype(float)
        df = df.sort_values("date", kind="stable").reset_index(drop=True)
    report.valid_rows = len(df)
    return df, report


def df_to_bars(df: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for r in df.itertuples(index=False):
        out.append(
            {
                "date": str(r.date),
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": int(r.volume),
            }
        )
    return out


def load_csv(path: str | Path) -> tuple[pd.DataFrame, ValidationReport]:
    """Load the development CSV, normalize column names and validate like API bars."""
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    raw = raw[COLUMNS].copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    bars: list[dict[str, Any]] = []
    for rec in raw.to_dict(orient="records"):
        v = rec["volume"]
        if isinstance(v, float) and math.isfinite(v) and v.is_integer():
            rec["volume"] = int(v)
        bars.append(rec)
    return validate_bars(bars)


# ---------------------------------------------------------------- merging
def merge_history(history: pd.DataFrame, snapshot_valid: pd.DataFrame, snapshot_dates: Iterable[str]) -> pd.DataFrame:
    """Merge an authoritative snapshot into stored valid history.

    For dates covered by the snapshot (min..max of all snapshot dates, valid or not),
    the snapshot wins: corrected bars replace old ones and bars that are invalid in
    the snapshot are removed. History outside that range is kept.
    """
    dates = sorted(d for d in snapshot_dates if isinstance(d, str))
    if not dates:
        return history.copy()
    lo, hi = dates[0], dates[-1]
    keep = history[(history["date"] < lo) | (history["date"] > hi)] if not history.empty else history
    merged = pd.concat([keep, snapshot_valid], ignore_index=True)
    merged = merged.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    return merged


def basis_consistent(a: pd.DataFrame, b: pd.DataFrame, tol: float = 0.01) -> bool:
    """True if two series agree (within tol relative close) on overlapping dates.

    Used to avoid mixing price series with different adjustment bases.
    """
    if a.empty or b.empty:
        return True
    m = a.merge(b, on="date", suffixes=("_a", "_b"))
    if m.empty:
        return True
    rel = (m["close_a"] - m["close_b"]).abs() / m["close_b"].abs()
    return bool((rel <= tol).mean() >= 0.95)
