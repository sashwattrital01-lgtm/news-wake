"""Offline analytical interface for News Wake (catalog + analyze)."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from engine.hawkes import (
    EventWindow,
    compute_irf,
    evaluate_stream_ll,
    fit_hawkes,
    fit_poisson_baseline,
    fit_stream,
    time_rescaling_diagnostics,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

VALID_CATEGORIES = ("all", "fomc", "gdp", "pce", "trade")
VALID_SAMPLES = ("paired", "events_only")
VALID_IRF_PAIRS = ("news_to_jump", "jump_to_jump", "news_to_news", "jump_to_news")

PAIR_LABELS = {
    "news_to_jump": ("News → FX jumps", "jumps/min"),
    "jump_to_jump": ("FX jump → FX jumps", "jumps/min"),
    "news_to_news": ("News → News", "releases/min"),
    "jump_to_news": ("FX jump → News", "releases/min"),
}


@lru_cache(maxsize=1)
def _load_snapshot() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]
]:
    releases = json.loads((DATA_DIR / "releases.json").read_text(encoding="utf-8"))
    windows = json.loads((DATA_DIR / "windows.json").read_text(encoding="utf-8"))
    eda = json.loads((DATA_DIR / "eda.json").read_text(encoding="utf-8"))
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    return releases, windows, eda, manifest


def catalog() -> dict[str, Any]:
    """Return service catalog metadata and interactive control definitions."""
    _releases, _windows, eda, manifest = _load_snapshot()
    span = eda["date_span"]
    n_evt = eda["window_counts"]["event"]
    n_ctrl = eda["window_counts"]["control"]
    return {
        "title": "News Wake",
        "description": (
            "Two-stream exponential Hawkes excitation analysis of verified scheduled U.S. macro "
            "announcements (FOMC, BEA GDP, PCE, Trade) and sub-second spot EUR/USD price jumps "
            f"across {n_evt} release windows and {n_ctrl} matched same-clock-time control windows "
            f"({span['start']} to {span['end']})."
        ),
        "source": (
            "Federal Reserve FOMC JSON, BEA Release Schedule ICS, and Kraken Spot EUR/USD "
            "Trades API (ZEURZUSD)"
        ),
        "source_url": "https://www.federalreserve.gov/json/ne-press.json",
        "snapshot": f"{span['start']}..{span['end']} (built {manifest['built_at_utc'][:10]})",
        "methods": [
            (
                "Two-stream exponential Hawkes process with exact O(N) recursive log-likelihood "
                "and analytical gradients (L-BFGS-B multi-start), separating direct exogenous "
                "macro excitation from endogenous jump self-excitation."
            ),
            (
                "Causal 10-second jump detection using leak-free robust 1.4826×MAD return scale "
                "estimated strictly from training control and pre-release windows by ET clock slot."
            ),
            (
                "Chronological 70/30 train/holdout split with matched same-weekday, exact "
                "clock-time non-release control windows kept strictly within the same split."
            ),
            (
                "Matrix Volterra renewal solver for total cascading impulse response functions "
                "R(tau) across all four (source, destination) pairs, verified against Leontief "
                "total offspring (I - K)^-1 K."
            ),
            (
                "Ogata (1988) time-rescaling residual diagnostics (KS test vs Exp(1), lag-1 "
                "autocorrelation) and holdout log-likelihood comparison vs Poisson and univariate "
                "self-exciting jump Hawkes baselines."
            ),
        ],
        "controls": [
            {
                "key": "category",
                "label": "Release category",
                "type": "select",
                "default": "all",
                "options": [
                    {"value": "all", "label": "All macro releases"},
                    {"value": "fomc", "label": "FOMC statements"},
                    {"value": "gdp", "label": "BEA GDP"},
                    {"value": "pce", "label": "BEA PCE inflation"},
                    {"value": "trade", "label": "BEA Trade balance"},
                ],
            },
            {
                "key": "jump_sigma",
                "label": "Jump threshold",
                "type": "range",
                "min": 2.0,
                "max": 4.5,
                "step": 0.5,
                "default": 3.0,
                "unit": "σ",
            },
            {
                "key": "sample",
                "label": "Window scope",
                "type": "select",
                "default": "paired",
                "options": [
                    {"value": "paired", "label": "Release + matched controls"},
                    {"value": "events_only", "label": "Release windows only"},
                ],
            },
            {
                "key": "horizon_min",
                "label": "IRF horizon",
                "type": "range",
                "min": 10,
                "max": 60,
                "step": 5,
                "default": 30,
                "unit": "min",
            },
            {
                "key": "irf_pair",
                "label": "Impulse pair",
                "type": "select",
                "default": "news_to_jump",
                "options": [
                    {"value": "news_to_jump", "label": "News → FX jumps"},
                    {"value": "jump_to_jump", "label": "FX jump → FX jumps"},
                    {"value": "news_to_news", "label": "News → News"},
                    {"value": "jump_to_news", "label": "FX jump → News"},
                ],
            },
        ],
    }


def _normalize_params(params: dict[str, Any] | None) -> dict[str, Any]:
    defaults = {c["key"]: c["default"] for c in catalog()["controls"]}
    merged = {**defaults, **(params or {})}

    category = str(merged["category"]).strip().lower()
    if category not in VALID_CATEGORIES:
        raise ValueError(f"Invalid category '{category}'. Expected one of {VALID_CATEGORIES}.")

    sample = str(merged["sample"]).strip().lower()
    if sample not in VALID_SAMPLES:
        raise ValueError(f"Invalid sample '{sample}'. Expected one of {VALID_SAMPLES}.")

    irf_pair = str(merged["irf_pair"]).strip().lower()
    if irf_pair not in VALID_IRF_PAIRS:
        raise ValueError(f"Invalid irf_pair '{irf_pair}'. Expected one of {VALID_IRF_PAIRS}.")

    try:
        jump_sigma = float(merged["jump_sigma"])
    except (TypeError, ValueError) as exc:
        raise ValueError("jump_sigma must be numeric.") from exc
    if not math.isfinite(jump_sigma) or not (2.0 <= jump_sigma <= 4.5):
        raise ValueError("jump_sigma must be between 2.0 and 4.5.")

    try:
        horizon_min = float(merged["horizon_min"])
    except (TypeError, ValueError) as exc:
        raise ValueError("horizon_min must be numeric.") from exc
    if not math.isfinite(horizon_min) or not (10.0 <= horizon_min <= 60.0):
        raise ValueError("horizon_min must be between 10 and 60 minutes.")

    return {
        "category": category,
        "jump_sigma": round(jump_sigma, 2),
        "sample": sample,
        "horizon_min": int(round(horizon_min)),
        "irf_pair": irf_pair,
    }


def _finite_or_none(val: float | None, ndigits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def _to_event_window(w: dict[str, Any], jump_sigma: float) -> EventWindow:
    jt = np.array([c[0] for c in w["candidate_jumps"] if c[1] >= jump_sigma], dtype=float)
    jt.sort()
    nt = np.array(w["news_rel_min"], dtype=float)
    nt.sort()
    return EventWindow(
        window_id=w["window_id"],
        duration_min=float(w["duration_min"]),
        news_times=nt,
        jump_times=jt,
        kind=str(w["kind"]),
        category=str(w["primary_category"]),
    )


def _empirical_excess_curve(
    windows: list[EventWindow],
    src_stream: int,
    dst_stream: int,
    horizon_min: float,
    bin_min: float = 1.0,
    baseline_rate: float = 0.0,
) -> list[tuple[float, float | None, float | None, float | None]]:
    """Compute empirical excess destination rate (events/min) after source events.

    Returns list of (bin_center_min, excess_rate, lo, hi) using Poisson 95% SE band.
    Only counts source events with full horizon coverage inside the window? No:
    divides each bin strictly by the number of source events whose window extends
    past the bin end (exact exposure normalization, zero edge bias!).
    """
    n_bins = int(round(horizon_min / bin_min))
    counts = np.zeros(n_bins, dtype=float)
    exposure = np.zeros(n_bins, dtype=float)

    for win in windows:
        src_t = win.news_times if src_stream == 0 else win.jump_times
        dst_t = win.news_times if dst_stream == 0 else win.jump_times
        if len(src_t) == 0:
            continue
        T = win.duration_min
        for ts in src_t:
            rem = T - ts
            # Add exact exposure in each bin covered by [ts, T]
            for b in range(n_bins):
                lo_t = b * bin_min
                hi_t = lo_t + bin_min
                if rem >= hi_t:
                    exposure[b] += bin_min
                elif rem > lo_t:
                    exposure[b] += rem - lo_t
            if len(dst_t) == 0:
                continue
            lags = dst_t - ts
            # Strictly positive lags so self-event at lag=0 never counts
            pos = lags[(lags > 0.0) & (lags <= horizon_min)]
            for lag in pos:
                b_idx = min(n_bins - 1, int(lag // bin_min))
                counts[b_idx] += 1.0

    out: list[tuple[float, float | None, float | None, float | None]] = []
    for b in range(n_bins):
        center = (b + 0.5) * bin_min
        exp_b = exposure[b]
        if exp_b <= 0.0:
            out.append((center, None, None, None))
            continue
        rate = counts[b] / exp_b
        se = math.sqrt(max(counts[b], 1.0)) / exp_b
        excess = rate - baseline_rate
        out.append((center, excess, excess - 1.96 * se, excess + 1.96 * se))
    return out


@lru_cache(maxsize=64)
def _fit_subset(category: str, jump_sigma: float, sample: str) -> dict[str, Any]:
    """Deterministically fit Hawkes & baselines for a (category, sigma, sample) slice."""
    _releases, windows_raw, _eda, _manifest = _load_snapshot()
    selected_raw: list[dict[str, Any]] = []
    for w in windows_raw:
        if sample == "events_only" and w["kind"] != "event":
            continue
        if category != "all" and category not in w["categories"]:
            continue
        selected_raw.append(w)

    train_wins = [_to_event_window(w, jump_sigma) for w in selected_raw if w["split"] == "train"]
    hold_wins = [_to_event_window(w, jump_sigma) for w in selected_raw if w["split"] == "holdout"]
    all_wins = train_wins + hold_wins

    fit = fit_hawkes(train_wins)
    pois_0, pois_1 = fit_poisson_baseline(train_wins)
    uni_1 = fit_stream(train_wins, dest=1, active_sources=(False, True))

    irf_30 = compute_irf(fit, horizon_min=30.0, dt_min=0.05, output_step_min=0.5)
    p10_30 = irf_30["pairs"]["news_to_jump"]["total"]
    exp_excess_30m = float(
        np.trapezoid(
            [p["rate"] for p in p10_30],
            [p["tau_min"] for p in p10_30],
        )
    )

    diag_j_tr = time_rescaling_diagnostics(fit.streams[1], train_wins)
    diag_j_ho = (
        time_rescaling_diagnostics(fit.streams[1], hold_wins)
        if hold_wins
        else {
            "n": 0,
            "mean": None,
            "std": None,
            "ks_stat": None,
            "ks_pvalue": None,
            "lag1_autocorr": None,
        }
    )
    diag_n_tr = time_rescaling_diagnostics(fit.streams[0], train_wins)

    return {
        "selected_raw": selected_raw,
        "train_wins": train_wins,
        "hold_wins": hold_wins,
        "all_wins": all_wins,
        "fit": fit,
        "pois_0": pois_0,
        "pois_1": pois_1,
        "uni_1": uni_1,
        "exp_excess_30m": exp_excess_30m,
        "diag_j_tr": diag_j_tr,
        "diag_j_ho": diag_j_ho,
        "diag_n_tr": diag_n_tr,
    }


def _build_evidence_rows(
    releases: list[dict[str, Any]],
    selected_windows: list[dict[str, Any]],
    jump_sigma: float,
    exp_excess_30m: float | None,
) -> list[dict[str, Any]]:
    """Build flat per-release evidence rows ordered most recent first."""
    rel_by_id = {str(r["id"]): r for r in releases}
    ctrl_by_pair = {w["pair_id"]: w for w in selected_windows if w["kind"] == "control"}
    evt_windows = [w for w in selected_windows if w["kind"] == "event"]

    rows: list[dict[str, Any]] = []
    for w in evt_windows:
        ctrl = ctrl_by_pair.get(w["pair_id"])
        jt = np.array([c[0] for c in w["candidate_jumps"] if c[1] >= jump_sigma], dtype=float)
        ctrl_rate = None
        if ctrl is not None:
            c_jt = [c[0] for c in ctrl["candidate_jumps"] if c[1] >= jump_sigma]
            ctrl_rate = len(c_jt) / float(ctrl["duration_min"])

        # Map minute profile for fast trade surge lookup
        prof_map = {int(p["m"]): p for p in w["minute_profile"]}
        ctrl_prof_map = {int(p["m"]): p for p in ctrl["minute_profile"]} if ctrl else {}

        for nid, rel_t in zip(w["news_ids"], w["news_rel_min"], strict=True):
            rel = rel_by_id.get(nid)
            if rel is None:
                continue
            pre_jumps = int(np.sum((jt > rel_t - 30.0) & (jt <= rel_t)))
            post_10 = int(np.sum((jt > rel_t) & (jt <= rel_t + 10.0)))
            post_30 = int(np.sum((jt > rel_t) & (jt <= rel_t + 30.0)))

            # Peak signed return inside [0, +10m] post release
            post_cands = [c for c in w["candidate_jumps"] if rel_t < c[0] <= rel_t + 10.0]
            if post_cands:
                peak_cand = max(post_cands, key=lambda c: abs(c[2]))
                peak_ret_bps = round(float(peak_cand[2]), 2)
                peak_z = round(float(peak_cand[1]), 2)
            else:
                peak_ret_bps = 0.0
                peak_z = 0.0

            # Release-minute offset relative to cluster anchor
            offset_min = int(round((float(rel["timestamp_s"]) - float(w["anchor_ts"])) / 60.0))
            rel_bar = prof_map.get(offset_min)
            ctrl_bar = ctrl_prof_map.get(offset_min)
            trades_at_rel = int(rel_bar["nt"]) if rel_bar else 0
            trades_ctrl = int(ctrl_bar["nt"]) if ctrl_bar else 0
            surge_ratio = round(trades_at_rel / trades_ctrl, 2) if trades_ctrl > 0 else None

            expected_excess = (
                round(float(exp_excess_30m), 2) if exp_excess_30m is not None else None
            )
            excess_obs_30 = (
                round(post_30 - ctrl_rate * 30.0, 2)
                if ctrl_rate is not None
                else round(post_30 - pre_jumps, 2)
            )
            rows.append(
                {
                    "release_utc": str(rel["utc_iso"])[:16].replace("T", " "),
                    "category": str(rel["category"]).upper(),
                    "split": str(w["split"]),
                    "clock_slot": str(rel["clock_slot"]),
                    "pre_30m_jumps": pre_jumps,
                    "post_10m_jumps": post_10,
                    "post_30m_jumps": post_30,
                    "obs_excess_30m": excess_obs_30,
                    "hawkes_exp_excess_30m": expected_excess,
                    "peak_10s_bps": peak_ret_bps,
                    "peak_z": peak_z,
                    "rel_min_trades": trades_at_rel,
                    "trade_surge_vs_ctrl": surge_ratio,
                    "source": str(rel["source"]),
                }
            )

    rows.sort(key=lambda r: r["release_utc"], reverse=True)
    return rows


def analyze(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run deterministic offline Hawkes analysis and return API-contract payload."""
    cfg = _normalize_params(params)
    releases, windows_raw, eda, manifest = _load_snapshot()

    if not any(
        (cfg["sample"] != "events_only" or w["kind"] == "event")
        and (cfg["category"] == "all" or cfg["category"] in w["categories"])
        for w in windows_raw
    ):
        empty_detail = "No windows match filters."
        return {
            "metrics": [
                {
                    "label": "News→Jump branching",
                    "value": None,
                    "unit": "jumps/news",
                    "detail": empty_detail,
                },
                {
                    "label": "News→Jump half-life",
                    "value": None,
                    "unit": "min",
                    "detail": empty_detail,
                },
                {
                    "label": "Holdout ΔLL vs Poisson",
                    "value": None,
                    "unit": "nats",
                    "detail": empty_detail,
                },
                {
                    "label": "Spectral radius ρ(K)",
                    "value": None,
                    "unit": "ratio",
                    "detail": empty_detail,
                },
            ],
            "chart": {
                "title": "Impulse response (empty selection)",
                "unit": "events/min",
                "a": "Observed",
                "b": "Hawkes IRF",
                "points": [],
            },
            "rows": [],
            "note": "No observation windows match the selected filters.",
            "extra": {"params": cfg, "impulse_response": {"pairs": {}}},
        }

    bundle = _fit_subset(cfg["category"], cfg["jump_sigma"], cfg["sample"])
    selected_raw = bundle["selected_raw"]
    train_wins = bundle["train_wins"]
    hold_wins = bundle["hold_wins"]
    all_wins = bundle["all_wins"]
    fit = bundle["fit"]
    pois_0 = bundle["pois_0"]
    pois_1 = bundle["pois_1"]
    uni_1 = bundle["uni_1"]
    exp_excess_30m = bundle["exp_excess_30m"]
    diag_j_tr = bundle["diag_j_tr"]
    diag_j_ho = bundle["diag_j_ho"]
    diag_n_tr = bundle["diag_n_tr"]

    n_train_news = sum(len(w.news_times) for w in train_wins)
    n_train_jumps = sum(len(w.jump_times) for w in train_wins)
    n_hold_news = sum(len(w.news_times) for w in hold_wins)
    n_hold_jumps = sum(len(w.jump_times) for w in hold_wins)

    # Exact train and holdout log-likelihoods (unpenalized)
    tr_pois_j = pois_1.log_likelihood
    tr_uni_j = uni_1.log_likelihood
    tr_bi_j = fit.streams[1].log_likelihood
    tr_pois_tot = pois_0.log_likelihood + pois_1.log_likelihood
    tr_bi_tot = fit.log_likelihood

    # Information criteria for jump stream (Poisson=1, Uni=3, Bivariate=5 params)
    n_j_obs = max(n_train_jumps, 1)
    aic_pois = 2 * 1 - 2 * tr_pois_j
    aic_uni = 2 * 3 - 2 * tr_uni_j
    aic_bi = 2 * 5 - 2 * tr_bi_j
    bic_bi = 5 * math.log(n_j_obs) - 2 * tr_bi_j

    if hold_wins:
        ho_pois_0 = evaluate_stream_ll(pois_0, hold_wins)
        ho_pois_1 = evaluate_stream_ll(pois_1, hold_wins)
        ho_uni_1 = evaluate_stream_ll(uni_1, hold_wins)
        ho_bi_0 = evaluate_stream_ll(fit.streams[0], hold_wins)
        ho_bi_1 = evaluate_stream_ll(fit.streams[1], hold_wins)
        ho_j_gain_pois = ho_bi_1 - ho_pois_1
        ho_j_gain_uni = ho_bi_1 - ho_uni_1
        ho_tot_gain_pois = (ho_bi_0 + ho_bi_1) - (ho_pois_0 + ho_pois_1)
        nats_per_jump = ho_j_gain_pois / n_hold_jumps if n_hold_jumps > 0 else None
    else:
        ho_pois_0 = ho_pois_1 = ho_uni_1 = ho_bi_0 = ho_bi_1 = 0.0
        ho_j_gain_pois = ho_j_gain_uni = ho_tot_gain_pois = None
        nats_per_jump = None

    # Exact impulse response across all 4 (source, destination) pairs
    irf = compute_irf(fit, horizon_min=float(cfg["horizon_min"]), dt_min=0.05, output_step_min=0.5)
    pair_info = irf["pairs"][cfg["irf_pair"]]
    p10 = irf["pairs"]["news_to_jump"]
    p11 = irf["pairs"]["jump_to_jump"]

    # Timing audit for current filter & jump threshold
    pre_j = rel_j = post10_j = ctrl_j = 0
    pre_m = rel_m = post10_m = ctrl_m = 0.0
    for w in all_wins:
        if w.kind == "control":
            ctrl_j += len(w.jump_times)
            ctrl_m += w.duration_min
        else:
            for t_n in w.news_times:
                pre_j += int(np.sum((w.jump_times > t_n - 30.0) & (w.jump_times <= t_n)))
                pre_m += 30.0
                rel_j += int(np.sum((w.jump_times > t_n) & (w.jump_times <= t_n + 1.0)))
                rel_m += 1.0
                post10_j += int(np.sum((w.jump_times > t_n) & (w.jump_times <= t_n + 10.0)))
                post10_m += 10.0

    # Baseline rate for empirical excess curve (matched control rate when available, else mu)
    src_name, dst_name = cfg["irf_pair"].split("_to_")
    src_idx = 0 if src_name == "news" else 1
    dst_idx = 0 if dst_name == "news" else 1
    if dst_idx == 1 and ctrl_m > 0:
        emp_base = ctrl_j / ctrl_m
    else:
        emp_base = float(fit.mu[dst_idx])

    # 1-min bins for crisp empirical vs model IRF comparison (10..60 points)
    emp_curve = _empirical_excess_curve(
        all_wins,
        src_idx,
        dst_idx,
        float(cfg["horizon_min"]),
        bin_min=1.0,
        baseline_rate=emp_base,
    )
    irf_lookup = {pt["tau_min"]: pt["rate"] for pt in pair_info["total"]}

    chart_points: list[dict[str, Any]] = []
    for center_min, emp_val, lo, hi in emp_curve:
        # Match nearest 0.5-min IRF grid value (center_min is 0.5, 1.5, ...)
        irf_key = round(round(center_min * 2.0) / 2.0, 4)
        model_val = irf_lookup.get(irf_key)
        pt: dict[str, Any] = {
            "x": f"+{center_min:.1f}m",
            "a": _finite_or_none(emp_val, 4),
            "b": _finite_or_none(model_val, 4),
        }
        if lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi):
            pt["lo"] = round(float(lo), 4)
            pt["hi"] = round(float(hi), 4)
        chart_points.append(pt)

    pair_title, pair_unit = PAIR_LABELS[cfg["irf_pair"]]
    cat_label = cfg["category"].upper() if cfg["category"] != "all" else "All releases"

    # Metrics (strictly 4)
    k10 = float(p10["branching_k"])
    m10 = p10["total_offspring"]
    rho = fit.spectral_radius
    hl10 = p10["half_life_min"]
    hl11 = p11["half_life_min"]
    decay90 = round(hl10 * math.log(10.0) / math.log(2.0), 2) if hl10 is not None else None

    m10_str = f"{m10:.2f}" if m10 is not None else "non-stationary"
    hl10_detail = (
        f"90% decay {decay90:.1f} min; Jump→Jump t½ {hl11:.2f} min"
        if (decay90 is not None and hl11 is not None)
        else (
            f"90% decay {decay90:.1f} min"
            if decay90 is not None
            else "Zero estimated news→jump excitation"
        )
    )
    ll_detail = (
        f"vs univariate Hawkes: {ho_j_gain_uni:+.1f} nats across {n_hold_jumps} holdout jumps"
        if ho_j_gain_uni is not None
        else "Insufficient holdout windows"
    )
    ks_p = diag_j_ho["ks_pvalue"] if diag_j_ho["ks_pvalue"] is not None else diag_j_tr["ks_pvalue"]
    ks_d = diag_j_ho["ks_stat"] if diag_j_ho["ks_stat"] is not None else diag_j_tr["ks_stat"]
    ks_scope = "holdout" if diag_j_ho["ks_pvalue"] is not None else "train"
    rho_detail = (
        f"{'Stationary' if fit.stationary else 'Unstable'}; "
        f"{ks_scope} Ogata KS D={ks_d:.3f} (p={ks_p:.3f})"
        if (ks_d is not None and ks_p is not None)
        else ("Stationary" if fit.stationary else "Unstable")
    )

    metrics = [
        {
            "label": "News→Jump branching",
            "value": _finite_or_none(k10, 3),
            "unit": "jumps/news",
            "detail": f"Total cascading offspring M₁₀={m10_str}; baseline μ₁={fit.mu[1]:.3f}/min",
        },
        {
            "label": "News→Jump half-life",
            "value": _finite_or_none(hl10, 2),
            "unit": "min",
            "detail": hl10_detail,
        },
        {
            "label": "Holdout ΔLL vs Poisson",
            "value": _finite_or_none(ho_j_gain_pois, 2),
            "unit": "nats",
            "detail": ll_detail,
        },
        {
            "label": "Spectral radius ρ(K)",
            "value": _finite_or_none(rho, 3),
            "unit": "ratio",
            "detail": rho_detail,
        },
    ]

    rows = _build_evidence_rows(releases, selected_raw, cfg["jump_sigma"], exp_excess_30m)

    n_excl = len(manifest.get("exclusions", []))
    base_desc = "matched control rate" if (dst_idx == 1 and ctrl_m > 0) else "fitted baseline μ"
    note = (
        f"Scope: {cat_label}, {cfg['sample'].replace('_', ' ')}, jump threshold "
        f"{cfg['jump_sigma']:.1f}σ (10s Kraken ZEURZUSD bars, training-only MAD scale). "
        f"Units: rates in events/min, half-life in min, log-likelihood in nats. "
        f"Empirical excess is subtracted against {base_desc}; "
        f"{n_excl} windows excluded upstream (see manifest). "
        f"Dukascopy returned HTTP 503; Kraken spot EUR/USD ticks used as equivalent public FX feed."
    )

    extra = {
        "impulse_response": irf,
        "hawkes_fit": {
            "mu": {"news": round(float(fit.mu[0]), 6), "jump": round(float(fit.mu[1]), 6)},
            "alpha": [[round(float(x), 6) for x in row] for row in fit.alpha],
            "beta": [[round(float(x), 6) for x in row] for row in fit.beta],
            "half_life_min": [
                [
                    round(float(fit.half_life_matrix[d, s]), 4) if fit.alpha[d, s] > 0 else None
                    for s in (0, 1)
                ]
                for d in (0, 1)
            ],
            "branching_matrix": [[round(float(x), 6) for x in row] for row in fit.branching_matrix],
            "total_offspring_matrix": (
                None
                if fit.total_offspring_matrix is None
                else [[round(float(x), 6) for x in row] for row in fit.total_offspring_matrix]
            ),
            "spectral_radius": round(rho, 6),
            "stationary": bool(fit.stationary),
            "converged": bool(fit.converged),
            "optimizer_nit": int(fit.total_nit),
            "train_windows": len(train_wins),
            "holdout_windows": len(hold_wins),
            "train_news_events": int(n_train_news),
            "train_jump_events": int(n_train_jumps),
            "holdout_news_events": int(n_hold_news),
            "holdout_jump_events": int(n_hold_jumps),
        },
        "model_comparison": {
            "train": {
                "poisson_jump_ll": round(tr_pois_j, 3),
                "univariate_jump_ll": round(tr_uni_j, 3),
                "bivariate_jump_ll": round(tr_bi_j, 3),
                "poisson_joint_ll": round(tr_pois_tot, 3),
                "bivariate_joint_ll": round(tr_bi_tot, 3),
                "jump_ll_gain_vs_poisson": round(tr_bi_j - tr_pois_j, 3),
                "jump_ll_gain_vs_univariate": round(tr_bi_j - tr_uni_j, 3),
                "aic_poisson_jump": round(aic_pois, 2),
                "aic_univariate_jump": round(aic_uni, 2),
                "aic_bivariate_jump": round(aic_bi, 2),
                "bic_bivariate_jump": round(bic_bi, 2),
            },
            "holdout": {
                "poisson_jump_ll": round(ho_pois_1, 3),
                "univariate_jump_ll": round(ho_uni_1, 3),
                "bivariate_jump_ll": round(ho_bi_1, 3),
                "poisson_joint_ll": round(ho_pois_0 + ho_pois_1, 3),
                "bivariate_joint_ll": round(ho_bi_0 + ho_bi_1, 3),
                "jump_ll_gain_vs_poisson": _finite_or_none(ho_j_gain_pois, 3),
                "jump_ll_gain_vs_univariate": _finite_or_none(ho_j_gain_uni, 3),
                "joint_ll_gain_vs_poisson": _finite_or_none(ho_tot_gain_pois, 3),
                "nats_per_jump_gain": _finite_or_none(nats_per_jump, 4),
            },
        },
        "diagnostics": {
            "jump_residuals_train": diag_j_tr,
            "jump_residuals_holdout": diag_j_ho,
            "news_residuals_train": diag_n_tr,
            "timing_audit": {
                "pre_release_rate_per_min": _finite_or_none(pre_j / pre_m if pre_m else None, 4),
                "release_min_rate_per_min": _finite_or_none(rel_j / rel_m if rel_m else None, 4),
                "post_10m_rate_per_min": _finite_or_none(
                    post10_j / post10_m if post10_m else None, 4
                ),
                "control_rate_per_min": _finite_or_none(ctrl_j / ctrl_m if ctrl_m else None, 4),
                "surge_ratio_at_release": _finite_or_none(
                    (rel_j / rel_m) / (ctrl_j / ctrl_m)
                    if (rel_m and ctrl_m and ctrl_j > 0)
                    else None,
                    2,
                ),
            },
        },
        "params": cfg,
        "eda_summary": eda,
        "data_provenance": manifest["sources"],
    }

    return {
        "metrics": metrics,
        "chart": {
            "title": f"{pair_title} ({cat_label}, ≥{cfg['jump_sigma']:.1f}σ)",
            "unit": pair_unit,
            "a": "Observed",
            "b": "Hawkes IRF",
            "points": chart_points,
        },
        "rows": rows,
        "note": note,
        "extra": extra,
    }
