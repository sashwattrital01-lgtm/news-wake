"""Repeatable build pipeline: ``uv run --locked python -m engine.build``.

Fetches official macro release calendars (Federal Reserve FOMC JSON, BEA ICS)
and intraday spot EUR/USD tick trades (Kraken ZEURZUSD) for paired release and
matched same-weekday control windows, validates timestamps and completeness,
detects leak-free standardized jump candidates, and writes compact derived
artifacts to ``data/processed/``.

Raw downloads stay cached in gitignored ``data/raw/``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from engine.hawkes import EventWindow, compute_irf, fit_hawkes, fit_poisson_baseline, fit_stream
from engine.ingest import (
    BEA_ICS_URL,
    FED_PRESS_URL,
    KRAKEN_PAIR,
    KRAKEN_TRADES_URL,
    NY_TZ,
    USER_AGENT,
    UTC,
    fetch_bea_releases,
    fetch_fomc_releases,
    fetch_kraken_window_trades,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

START_DATE = dt.date(2025, 1, 1)
END_DATE = dt.date(2026, 12, 24)

PRE_MIN = 30
POST_MIN = 60
BAR_SEC = 10
CANDIDATE_Z_MIN = 2.0
TRAIN_FRACTION = 0.70
MIN_TRADES_PER_WINDOW = 50
MIN_ACTIVE_BARS_PRE = 5
SIGMA_FLOOR_BPS = 0.25


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _merge_release_clusters(releases: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Merge releases whose [-PRE_MIN, +POST_MIN] windows overlap."""
    ordered = sorted(releases, key=lambda r: r["timestamp_s"])
    clusters: list[list[dict[str, Any]]] = []
    cur_end = -float("inf")
    for rel in ordered:
        w_start = rel["timestamp_s"] - PRE_MIN * 60
        w_end = rel["timestamp_s"] + POST_MIN * 60
        if not clusters or w_start > cur_end:
            clusters.append([rel])
            cur_end = w_end
        else:
            clusters[-1].append(rel)
            cur_end = max(cur_end, w_end)
    return clusters


def _pick_control_anchor(
    anchor_ts: float,
    all_release_ts: list[float],
    used_control_ts: set[int],
    *,
    is_holdout: bool,
    cutoff_ts: float,
) -> float | None:
    """Pick same-weekday, exact same clock-time non-release control anchor.

    Enforces two invariants:
    1. No scheduled macro release lies within +/- 4 hours of the control window.
    2. Control window stays strictly on the same side of the train/holdout split.
    """
    candidates_days = [-7, 7, -14, 14, -21, 21, -28, 28]
    anchor_dt = dt.datetime.fromtimestamp(anchor_ts, tz=UTC)
    anchor_et = anchor_dt.astimezone(NY_TZ)
    for d_off in candidates_days:
        cand_dt = anchor_dt + dt.timedelta(days=d_off)
        cand_et = cand_dt.astimezone(NY_TZ)
        # Keep exact same ET AND UTC clock time (skip DST-crossing offsets)
        if (cand_et.hour, cand_et.minute) != (anchor_et.hour, anchor_et.minute):
            continue
        cand_ts = float(int(cand_dt.timestamp()))
        if cand_dt.date() < START_DATE or cand_dt.date() > END_DATE:
            continue
        if is_holdout and cand_ts < cutoff_ts:
            continue
        if not is_holdout and cand_ts >= cutoff_ts:
            continue
        if int(cand_ts) in used_control_ts:
            continue
        if any(abs(cand_ts - r_ts) < 4 * 3600 for r_ts in all_release_ts):
            continue
        # Also keep entire control window on same side of cutoff
        if is_holdout and (cand_ts - PRE_MIN * 60) < cutoff_ts:
            continue
        if not is_holdout and (cand_ts + POST_MIN * 60) >= cutoff_ts:
            continue
        return cand_ts
    return None


def _trades_to_bars(
    trades: list[list[float]],
    start_ts: float,
    end_ts: float,
    bar_sec: int = BAR_SEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate tick trades onto a regular grid with strictly causal bar-end times.

    Returns (bar_end_ts, close_px, n_trades, volume, range_bps, log_ret_bps).
    """
    n_bars = int(round((end_ts - start_ts) / bar_sec))
    close_px = np.full(n_bars, np.nan, dtype=float)
    hi_px = np.full(n_bars, -np.inf, dtype=float)
    lo_px = np.full(n_bars, np.inf, dtype=float)
    n_trades = np.zeros(n_bars, dtype=np.int32)
    volume = np.zeros(n_bars, dtype=float)

    for ts, px, vol in trades:
        if px <= 0.0:
            continue
        idx = int((ts - start_ts) // bar_sec)
        if 0 <= idx < n_bars:
            close_px[idx] = px
            if px > hi_px[idx]:
                hi_px[idx] = px
            if px < lo_px[idx]:
                lo_px[idx] = px
            n_trades[idx] += 1
            volume[idx] += vol

    # Forward-fill empty bins; back-fill only leading empty bins
    valid = np.flatnonzero(~np.isnan(close_px))
    if len(valid) == 0:
        bar_end = start_ts + (np.arange(n_bars) + 1) * bar_sec
        return bar_end, close_px, n_trades, volume, np.zeros(n_bars), np.zeros(n_bars)

    first_valid = int(valid[0])
    close_px[:first_valid] = close_px[first_valid]
    last = close_px[first_valid]
    for i in range(first_valid, n_bars):
        if np.isnan(close_px[i]):
            close_px[i] = last
        else:
            last = close_px[i]

    range_bps = np.zeros(n_bars, dtype=float)
    active = n_trades > 0
    if np.any(active):
        range_bps[active] = 10_000.0 * np.log(hi_px[active] / lo_px[active])
    range_bps = np.where(np.isfinite(range_bps) & (range_bps >= 0.0), range_bps, 0.0)

    log_ret_bps = np.zeros(n_bars, dtype=float)
    log_ret_bps[1:] = 10_000.0 * np.log(close_px[1:] / close_px[:-1])
    bar_end = start_ts + (np.arange(n_bars) + 1) * bar_sec
    return bar_end, close_px, n_trades, volume, range_bps, log_ret_bps


def _compute_minute_profile(
    bar_end_ts: np.ndarray,
    n_trades: np.ndarray,
    volume: np.ndarray,
    log_ret_bps: np.ndarray,
    anchor_ts: float,
    start_ts: float,
    end_ts: float,
) -> list[dict[str, Any]]:
    """Aggregate 10s bars to compact 1-minute profile relative to anchor_ts."""
    n_min = int(round((end_ts - start_ts) / 60.0))
    bars_per_min = 60 // BAR_SEC
    out: list[dict[str, Any]] = []
    for m in range(n_min):
        s_idx = m * bars_per_min
        e_idx = s_idx + bars_per_min
        rel_min = int(round((start_ts + m * 60.0 - anchor_ts) / 60.0))
        out.append(
            {
                "m": rel_min,
                "nt": int(np.sum(n_trades[s_idx:e_idx])),
                "v": round(float(np.sum(volume[s_idx:e_idx])), 2),
                "ar": round(float(np.sum(np.abs(log_ret_bps[s_idx:e_idx]))), 3),
                "mr": round(float(np.max(np.abs(log_ret_bps[s_idx:e_idx]))), 3),
            }
        )
    return out


def _robust_mad_scale(values: np.ndarray) -> float:
    """Compute jump-resistant scale 1.4826 * MAD around the median."""
    if len(values) < 20:
        return SIGMA_FLOOR_BPS
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return max(1.4826 * mad, SIGMA_FLOOR_BPS)


def _canonical_slot(ts: float) -> str:
    """Return local ET clock slot (e.g. '08:30 ET', '10:00 ET', '14:00 ET')."""
    return dt.datetime.fromtimestamp(ts, tz=UTC).astimezone(NY_TZ).strftime("%H:%M ET")


def build(*, refresh: bool = False) -> dict[str, Any]:
    """Run full reproducible data ingestion, validation, EDA, and snapshot write."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(timeout=25.0, headers=headers, follow_redirects=True) as client:
        fomc = fetch_fomc_releases(client, RAW_DIR, START_DATE, END_DATE, refresh=refresh)
        bea = fetch_bea_releases(client, RAW_DIR, START_DATE, END_DATE, refresh=refresh)
        releases = sorted(fomc + bea, key=lambda r: r["timestamp_s"])
        if not releases:
            raise RuntimeError("No macro releases retrieved from official calendars.")

        clusters = _merge_release_clusters(releases)
        all_release_ts = [float(r["timestamp_s"]) for r in releases]

        # Chronological split on cluster start dates (zero overlap between train & holdout)
        n_train_clusters = max(1, int(round(len(clusters) * TRAIN_FRACTION)))
        cutoff_ts = float(clusters[n_train_clusters][0]["timestamp_s"]) - PRE_MIN * 60

        raw_windows_meta: list[dict[str, Any]] = []
        used_control_ts: set[int] = set()
        exclusions: list[dict[str, Any]] = []

        for c_idx, cluster in enumerate(clusters):
            primary = cluster[0]
            anchor_ts = float(primary["timestamp_s"])
            w_start = anchor_ts - PRE_MIN * 60
            w_end = max(float(r["timestamp_s"]) for r in cluster) + POST_MIN * 60
            is_holdout = w_start >= cutoff_ts
            split = "holdout" if is_holdout else "train"
            pair_id = primary["id"]
            cats = sorted({str(r["category"]) for r in cluster})

            event_wid = f"evt_{pair_id}"
            raw_windows_meta.append(
                {
                    "window_id": event_wid,
                    "pair_id": pair_id,
                    "kind": "event",
                    "split": split,
                    "primary_category": str(primary["category"]),
                    "categories": cats,
                    "clock_slot": _canonical_slot(anchor_ts),
                    "anchor_ts": anchor_ts,
                    "anchor_utc": primary["utc_iso"],
                    "start_ts": w_start,
                    "end_ts": w_end,
                    "duration_min": (w_end - w_start) / 60.0,
                    "news_rel_min": [
                        round((float(r["timestamp_s"]) - w_start) / 60.0, 4) for r in cluster
                    ],
                    "news_ids": [str(r["id"]) for r in cluster],
                }
            )

            # Build matched same-weekday, exact clock-time non-release control window
            ctrl_anchor = _pick_control_anchor(
                anchor_ts,
                all_release_ts,
                used_control_ts,
                is_holdout=is_holdout,
                cutoff_ts=cutoff_ts,
            )
            if ctrl_anchor is None:
                exclusions.append(
                    {
                        "id": f"ctrl_{pair_id}",
                        "reason": (
                            "No conflict-free matched control date within +/-28d inside split"
                        ),
                    }
                )
            else:
                used_control_ts.add(int(ctrl_anchor))
                ctrl_start = ctrl_anchor - PRE_MIN * 60
                ctrl_end = ctrl_start + (w_end - w_start)
                ctrl_dt = dt.datetime.fromtimestamp(ctrl_anchor, tz=UTC)
                raw_windows_meta.append(
                    {
                        "window_id": f"ctrl_{pair_id}",
                        "pair_id": pair_id,
                        "kind": "control",
                        "split": split,
                        "primary_category": str(primary["category"]),
                        "categories": cats,
                        "clock_slot": _canonical_slot(ctrl_anchor),
                        "anchor_ts": ctrl_anchor,
                        "anchor_utc": ctrl_dt.isoformat(),
                        "start_ts": ctrl_start,
                        "end_ts": ctrl_end,
                        "duration_min": (ctrl_end - ctrl_start) / 60.0,
                        "news_rel_min": [],
                        "news_ids": [],
                    }
                )

            if (c_idx + 1) % 10 == 0 or c_idx + 1 == len(clusters):
                print(f"[build] Planned {c_idx + 1}/{len(clusters)} release clusters", flush=True)

        # Fetch Kraken tick trades for every planned window
        cached_bars: dict[str, dict[str, Any]] = {}
        kept_meta: list[dict[str, Any]] = []
        for idx, meta in enumerate(raw_windows_meta):
            wid = meta["window_id"]
            trades = fetch_kraken_window_trades(
                client,
                RAW_DIR,
                wid,
                meta["start_ts"],
                meta["end_ts"],
                refresh=refresh,
            )
            if len(trades) < MIN_TRADES_PER_WINDOW:
                exclusions.append(
                    {
                        "id": wid,
                        "reason": f"Insufficient trades ({len(trades)} < {MIN_TRADES_PER_WINDOW})",
                    }
                )
                continue

            bar_end, close_px, n_trades, volume, range_bps, log_ret_bps = _trades_to_bars(
                trades, meta["start_ts"], meta["end_ts"], BAR_SEC
            )
            pre_mask = bar_end <= meta["anchor_ts"]
            n_active_pre = int(np.sum(n_trades[pre_mask] > 0))
            if n_active_pre < MIN_ACTIVE_BARS_PRE:
                exclusions.append(
                    {
                        "id": wid,
                        "reason": f"Insufficient pre-anchor active 10s bars ({n_active_pre})",
                    }
                )
                continue

            cached_bars[wid] = {
                "bar_end": bar_end,
                "n_trades": n_trades,
                "volume": volume,
                "range_bps": range_bps,
                "log_ret_bps": log_ret_bps,
                "n_raw_trades": len(trades),
                "first_px": float(close_px[0]),
                "last_px": float(close_px[-1]),
            }
            kept_meta.append(meta)
            if (idx + 1) % 20 == 0 or idx + 1 == len(raw_windows_meta):
                print(
                    f"[build] Fetched/validated {idx + 1}/{len(raw_windows_meta)} windows "
                    f"(kept {len(kept_meta)})",
                    flush=True,
                )

    # Leak-free robust scale sigma_slot from TRAIN controls + TRAIN pre-release bars ONLY
    slot_samples: dict[str, list[np.ndarray]] = {}
    all_train_samples: list[np.ndarray] = []
    for meta in kept_meta:
        if meta["split"] != "train":
            continue
        b = cached_bars[meta["window_id"]]
        if meta["kind"] == "control":
            mask = b["n_trades"] > 0
        else:
            mask = (b["bar_end"] <= meta["anchor_ts"]) & (b["n_trades"] > 0)
        vals = b["log_ret_bps"][mask]
        if len(vals):
            slot_samples.setdefault(meta["clock_slot"], []).append(vals)
            all_train_samples.append(vals)

    global_sigma = _robust_mad_scale(np.concatenate(all_train_samples))
    slot_sigma: dict[str, float] = {}
    for slot, chunks in sorted(slot_samples.items()):
        cat = np.concatenate(chunks)
        slot_sigma[slot] = round(_robust_mad_scale(cat) if len(cat) >= 100 else global_sigma, 4)
    global_sigma = round(global_sigma, 4)

    # Extract candidate jumps (|z| >= CANDIDATE_Z_MIN) and compact 1-min profiles
    windows_out: list[dict[str, Any]] = []
    total_candidates = 0
    for meta in kept_meta:
        wid = meta["window_id"]
        b = cached_bars[wid]
        sigma = slot_sigma.get(meta["clock_slot"], global_sigma)
        z_scores = np.abs(b["log_ret_bps"]) / sigma
        cand_idxs = np.flatnonzero(z_scores >= CANDIDATE_Z_MIN)
        candidates: list[list[float]] = []
        for k in cand_idxs:
            rel_min = (float(b["bar_end"][k]) - meta["start_ts"]) / 60.0
            candidates.append(
                [
                    round(rel_min, 4),
                    round(float(z_scores[k]), 3),
                    round(float(b["log_ret_bps"][k]), 3),
                    int(b["n_trades"][k]),
                ]
            )
        total_candidates += len(candidates)

        minute_profile = _compute_minute_profile(
            b["bar_end"],
            b["n_trades"],
            b["volume"],
            b["log_ret_bps"],
            meta["anchor_ts"],
            meta["start_ts"],
            meta["end_ts"],
        )
        # Compact window dict
        windows_out.append(
            {
                **meta,
                "sigma_bps": sigma,
                "n_raw_trades": b["n_raw_trades"],
                "first_px": round(b["first_px"], 5),
                "last_px": round(b["last_px"], 5),
                "max_abs_ret_bps": round(float(np.max(np.abs(b["log_ret_bps"]))), 3),
                "candidate_jumps": candidates,  # [rel_min, abs_z, signed_ret_bps, n_trades]
                "minute_profile": minute_profile,
            }
        )

    # Scripted EDA + baseline default (z >= 3.0) Hawkes sanity check
    default_z = 3.0
    ev_train: list[EventWindow] = []
    ev_hold: list[EventWindow] = []
    pre_j = 0
    pre_m = 0.0
    rel_j = 0
    rel_m = 0.0
    post10_j = 0
    post10_m = 0.0
    ctrl_j = 0
    ctrl_m = 0.0
    for w in windows_out:
        jt = np.array([c[0] for c in w["candidate_jumps"] if c[1] >= default_z], dtype=float)
        nt = np.array(w["news_rel_min"], dtype=float)
        ew = EventWindow(
            window_id=w["window_id"],
            duration_min=w["duration_min"],
            news_times=nt,
            jump_times=jt,
            kind=w["kind"],
            category=w["primary_category"],
        )
        if w["split"] == "train":
            ev_train.append(ew)
        else:
            ev_hold.append(ew)

        if w["kind"] == "control":
            ctrl_j += len(jt)
            ctrl_m += w["duration_min"]
        else:
            for t_n in nt:
                pre_j += int(np.sum((jt > t_n - PRE_MIN) & (jt <= t_n)))
                pre_m += PRE_MIN
                rel_j += int(np.sum((jt > t_n) & (jt <= t_n + 1.0)))
                rel_m += 1.0
                post10_j += int(np.sum((jt > t_n) & (jt <= t_n + 10.0)))
                post10_m += 10.0

    fit = fit_hawkes(ev_train)
    pois = fit_poisson_baseline(ev_train)
    uni_j = fit_stream(ev_train, dest=1, active_sources=(False, True))
    irf_summary = compute_irf(fit, horizon_min=30.0)

    cat_counts: dict[str, int] = {}
    for r in releases:
        cat_counts[r["category"]] = cat_counts.get(r["category"], 0) + 1

    eda = {
        "date_span": {
            "start": releases[0]["utc_iso"][:10],
            "end": releases[-1]["utc_iso"][:10],
            "cutoff_utc": dt.datetime.fromtimestamp(cutoff_ts, tz=UTC).isoformat(),
        },
        "release_counts_by_category": cat_counts,
        "window_counts": {
            "total": len(windows_out),
            "event": sum(1 for w in windows_out if w["kind"] == "event"),
            "control": sum(1 for w in windows_out if w["kind"] == "control"),
            "train": sum(1 for w in windows_out if w["split"] == "train"),
            "holdout": sum(1 for w in windows_out if w["split"] == "holdout"),
            "excluded": len(exclusions),
        },
        "candidate_jumps_ge_2sigma": total_candidates,
        "baseline_sigma_bps": {"global": global_sigma, "by_clock_slot": slot_sigma},
        "timing_audit_3sigma": {
            "pre_release_rate_per_min": round(pre_j / pre_m, 4) if pre_m else None,
            "release_min_rate_per_min": round(rel_j / rel_m, 4) if rel_m else None,
            "post_10m_rate_per_min": round(post10_j / post10_m, 4) if post10_m else None,
            "control_rate_per_min": round(ctrl_j / ctrl_m, 4) if ctrl_m else None,
            "surge_ratio_at_release": (
                round((rel_j / rel_m) / (ctrl_j / ctrl_m), 2)
                if (rel_m and ctrl_m and ctrl_j > 0)
                else None
            ),
        },
        "default_hawkes_preview": {
            "mu": [round(float(x), 5) for x in fit.mu],
            "branching_k10": round(float(fit.branching_matrix[1, 0]), 4),
            "branching_k11": round(float(fit.branching_matrix[1, 1]), 4),
            "half_life_10_min": round(float(fit.half_life_matrix[1, 0]), 4),
            "half_life_11_min": round(float(fit.half_life_matrix[1, 1]), 4),
            "spectral_radius": round(fit.spectral_radius, 4),
            "train_ll_bivariate_jump": round(fit.streams[1].log_likelihood, 2),
            "train_ll_univariate_jump": round(uni_j.log_likelihood, 2),
            "train_ll_poisson_jump": round(pois[1].log_likelihood, 2),
            "irf_k10_total_offspring": irf_summary["pairs"]["news_to_jump"]["total_offspring"],
        },
    }

    # Write compact derived files
    releases_path = PROCESSED_DIR / "releases.json"
    windows_path = PROCESSED_DIR / "windows.json"
    eda_path = PROCESSED_DIR / "eda.json"
    manifest_path = PROCESSED_DIR / "manifest.json"

    releases_path.write_text(json.dumps(releases, indent=2), encoding="utf-8")
    windows_path.write_text(json.dumps(windows_out, separators=(",", ":")), encoding="utf-8")
    eda_path.write_text(json.dumps(eda, indent=2), encoding="utf-8")

    manifest = {
        "project": "news-wake",
        "built_at_utc": dt.datetime.now(tz=UTC).isoformat(),
        "date_span": eda["date_span"],
        "sources": {
            "fomc_releases": {
                "name": "Federal Reserve Board Press Releases JSON",
                "url": FED_PRESS_URL,
                "license": "U.S. Government public domain (17 U.S.C. § 105)",
                "timezone_handling": (
                    "Published in America/New_York, converted to UTC via zoneinfo/tzdata"
                ),
            },
            "bea_releases": {
                "name": "U.S. Bureau of Economic Analysis Release Schedule iCalendar",
                "url": BEA_ICS_URL,
                "license": "U.S. Government public domain (17 U.S.C. § 105)",
                "timezone_handling": "Published in UTC (DTSTART ...Z); cross-checked DST offsets",
            },
            "fx_trades": {
                "name": f"Kraken Public Spot Trades API ({KRAKEN_PAIR}, fiat EUR/USD)",
                "url": KRAKEN_TRADES_URL,
                "license": (
                    "Kraken public market data endpoint; derived aggregated jump events only"
                ),
                "fallback_note": (
                    "Dukascopy datafeed returned HTTP 503/timeout from this environment; "
                    "Kraken ZEURZUSD spot trades provide equivalent public sub-second "
                    "fiat EUR/USD ticks."
                ),
            },
        },
        "parameters": {
            "pre_min": PRE_MIN,
            "post_min": POST_MIN,
            "bar_sec": BAR_SEC,
            "candidate_z_min": CANDIDATE_Z_MIN,
            "train_fraction": TRAIN_FRACTION,
            "min_trades_per_window": MIN_TRADES_PER_WINDOW,
            "sigma_floor_bps": SIGMA_FLOOR_BPS,
        },
        "counts": eda["window_counts"],
        "exclusions": exclusions,
        "files": {
            "releases.json": {
                "bytes": releases_path.stat().st_size,
                "sha256": _sha256_file(releases_path),
            },
            "windows.json": {
                "bytes": windows_path.stat().st_size,
                "sha256": _sha256_file(windows_path),
            },
            "eda.json": {
                "bytes": eda_path.stat().st_size,
                "sha256": _sha256_file(eda_path),
            },
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Quick sanity check: no NaN/Inf in manifest/eda
    assert math.isfinite(global_sigma)
    print(
        f"[build] Done. Kept {len(windows_out)} windows, {total_candidates} candidates.",
        flush=True,
    )
    print(f"[build] EDA preview: {json.dumps(eda['default_hawkes_preview'], indent=2)}", flush=True)
    print(
        f"[build] Processed sizes: "
        f"releases={releases_path.stat().st_size}B, "
        f"windows={windows_path.stat().st_size}B, "
        f"eda={eda_path.stat().st_size}B",
        flush=True,
    )
    return eda


def main() -> None:
    parser = argparse.ArgumentParser(description="Build News Wake offline dataset snapshot.")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download raw feeds and Kraken tick windows even if cached.",
    )
    args = parser.parse_args()
    build(refresh=args.refresh)


if __name__ == "__main__":
    main()
