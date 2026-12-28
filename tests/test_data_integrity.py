"""Data integrity, timezone alignment, and anti-leakage tests."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
NY_TZ = ZoneInfo("America/New_York")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def test_processed_artifacts_and_checksums() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    for fname, meta in manifest["files"].items():
        fpath = DATA_DIR / fname
        assert fpath.exists(), fname
        assert fpath.stat().st_size == meta["bytes"]
        assert _sha256(fpath) == meta["sha256"]
    # Keep committed demo snapshot compact (< 5 MB)
    total_bytes = sum(p.stat().st_size for p in DATA_DIR.glob("*.json"))
    assert total_bytes < 5 * 1024 * 1024


def test_releases_utc_and_dst_alignment() -> None:
    releases = json.loads((DATA_DIR / "releases.json").read_text(encoding="utf-8"))
    assert len(releases) >= 40
    for rel in releases:
        utc_dt = dt.datetime.fromisoformat(rel["utc_iso"])
        et_dt = dt.datetime.fromisoformat(rel["local_time_et"])
        assert utc_dt.tzinfo is not None and utc_dt.utcoffset() == dt.timedelta(0)
        assert et_dt.astimezone(dt.UTC) == utc_dt
        assert int(utc_dt.timestamp()) == int(rel["timestamp_s"])
        if rel["category"] == "fomc":
            # FOMC statements are published at 14:00 ET (19:00Z EST, 18:00Z EDT)
            assert et_dt.hour == 14 and et_dt.minute == 0
            expected_utc_h = 18 if et_dt.astimezone(NY_TZ).dst() else 19
            assert utc_dt.hour == expected_utc_h


def test_no_temporal_leakage_or_window_overlap() -> None:
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    windows = json.loads((DATA_DIR / "windows.json").read_text(encoding="utf-8"))
    releases = json.loads((DATA_DIR / "releases.json").read_text(encoding="utf-8"))
    cutoff_ts = dt.datetime.fromisoformat(manifest["date_span"]["cutoff_utc"]).timestamp()
    all_rel_ts = [float(r["timestamp_s"]) for r in releases]

    # Event windows must not overlap each other (zero double-counted jumps)
    evt_wins = sorted([w for w in windows if w["kind"] == "event"], key=lambda w: w["start_ts"])
    for prev, cur in zip(evt_wins, evt_wins[1:], strict=False):
        assert cur["start_ts"] >= prev["end_ts"], (prev["window_id"], cur["window_id"])

    evt_slot = {w["pair_id"]: w["clock_slot"] for w in evt_wins}
    for w in windows:
        if w["split"] == "train":
            assert w["end_ts"] <= cutoff_ts + 1.0, w["window_id"]
        else:
            assert w["start_ts"] >= cutoff_ts - 1.0, w["window_id"]

        if w["kind"] == "control":
            assert w["news_rel_min"] == []
            assert w["clock_slot"] == evt_slot[w["pair_id"]], w["window_id"]
            assert all(abs(w["anchor_ts"] - r_ts) >= 4 * 3600 for r_ts in all_rel_ts)

        dur = float(w["duration_min"])
        for t_n in w["news_rel_min"]:
            assert 0.0 < t_n < dur
        for cand in w["candidate_jumps"]:
            rel_min, z_abs, _ret, n_tr = cand
            assert 0.0 < rel_min <= dur + 1e-6
            assert z_abs >= 2.0
            assert n_tr >= 0
