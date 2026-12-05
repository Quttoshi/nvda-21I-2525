import hashlib
import json

import pandas as pd

from nvda.data import canonical_sha256, load_csv, merge_history, validate_bars


def test_clean_bars_all_valid(bars):
    df, rep = validate_bars(bars)
    assert rep.n_invalid == 0 and len(df) == len(bars)
    assert list(df["date"]) == sorted(df["date"])


def test_each_contract_violation_is_rejected(bars):
    b = [dict(x) for x in bars[:10]]
    b[1]["close"] = None                       # null close
    b[2]["volume"] = -1                        # negative volume
    b[3]["volume"] = 1.5                       # fractional volume
    b[4]["low"] = b[4]["high"] + 1             # low above high
    b[5]["open"] = b[5]["high"] * 2            # open outside range
    b[6]["close"] = float("nan")               # non-finite
    b[7]["date"] = "2015-02-30"                # invalid date
    df, rep = validate_bars(b)
    bad = {i["index"] for i in rep.invalid}
    assert bad == {1, 2, 3, 4, 5, 6, 7}
    assert len(df) == 3


def test_duplicate_dates_drop_all_copies(bars):
    b = [dict(x) for x in bars[:5]] + [dict(bars[4], close=bars[4]["close"])]
    df, rep = validate_bars(b)
    assert bars[4]["date"] not in set(df["date"])
    assert any("duplicate_date" in i["reasons"] for i in rep.invalid)


def test_zero_volume_allowed_and_bool_rejected(bars):
    b = [dict(x) for x in bars[:3]]
    b[0]["volume"] = 0
    b[1]["close"] = True
    df, rep = validate_bars(b)
    assert len(df) == 2 and rep.invalid[0]["index"] == 1


def test_canonical_hash_matches_spec_reference(bars):
    b = list(reversed(bars[:5]))
    ref = hashlib.sha256(json.dumps(sorted(b, key=lambda x: x["date"]), sort_keys=True,
                                    separators=(",", ":"), ensure_ascii=False,
                                    allow_nan=False).encode("utf-8")).hexdigest()
    assert canonical_sha256(b) == ref
    assert canonical_sha256([{"date": "2020-01-01", "close": float("nan")}]) is None


def test_snapshot_repairs_and_removes_within_covered_range(bars):
    hist, _ = validate_bars(bars[:20])
    snap = [dict(x) for x in bars[15:21]]
    snap[0]["close"] = snap[0]["close"]          # unchanged
    snap[1] = dict(snap[1], volume=-3)           # now invalid -> removed from history
    snap[2] = dict(snap[2], close=snap[2]["close"], high=snap[2]["high"] + 1)  # corrected
    valid, _ = validate_bars(snap)
    merged = merge_history(hist, valid, [s["date"] for s in snap])
    assert snap[1]["date"] not in set(merged["date"])
    assert merged.loc[merged["date"] == snap[2]["date"], "high"].item() == snap[2]["high"]
    assert merged["date"].iloc[-1] == bars[20]["date"]
    assert merged["date"].is_unique


def test_load_csv_normalizes(tmp_path, bars):
    p = tmp_path / "x.csv"
    df = pd.DataFrame(bars[:30]).rename(columns={"close": "Close"})
    df.to_csv(p, index=False)
    out, rep = load_csv(p)
    assert len(out) == 30 and rep.n_invalid == 0 and out["volume"].dtype == "int64"
