"""Mathematical correctness tests for engine.hawkes."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import check_grad

from engine.hawkes import (
    EventWindow,
    HawkesFit,
    StreamFit,
    compute_irf,
    fit_hawkes,
    fit_poisson_baseline,
    stream_nll_and_grad,
    time_rescaling_diagnostics,
)


def _simulate_bivariate_hawkes(
    mu: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    n_windows: int,
    duration: float,
    seed: int = 42,
) -> list[EventWindow]:
    """Simulate independent windows via Ogata thinning for ground-truth checks."""
    rng = np.random.default_rng(seed)
    windows: list[EventWindow] = []
    for w in range(n_windows):
        t = 0.0
        r = np.zeros((2, 2), dtype=float)
        events: list[list[float]] = [[], []]
        while t < duration:
            lam_bar = mu + np.sum(alpha * r, axis=1)
            total_bar = float(np.sum(lam_bar))
            if total_bar <= 0.0:
                break
            dt = float(rng.exponential(1.0 / total_bar))
            t_cand = t + dt
            if t_cand >= duration:
                break
            # Decay intensity state to t_cand
            r_cand = r * np.exp(-beta * dt)
            lam_cand = mu + np.sum(alpha * r_cand, axis=1)
            total_cand = float(np.sum(lam_cand))
            if rng.uniform(0.0, total_bar) <= total_cand:
                d = 0 if rng.uniform(0.0, total_cand) < lam_cand[0] else 1
                events[d].append(t_cand)
                r_cand[:, d] += 1.0
            r = r_cand
            t = t_cand
        windows.append(
            EventWindow(
                window_id=f"sim_{w}",
                duration_min=duration,
                news_times=np.array(events[0], dtype=float),
                jump_times=np.array(events[1], dtype=float),
            )
        )
    return windows


def test_stream_gradient_matches_finite_difference() -> None:
    """Exact O(N) analytical gradient must match finite differences."""
    wins = [
        EventWindow(
            window_id="w1",
            duration_min=20.0,
            news_times=np.array([2.0, 8.5, 14.0]),
            jump_times=np.array([2.0, 2.3, 3.1, 8.9, 9.0, 15.2]),
        ),
        EventWindow(
            window_id="w2",
            duration_min=15.0,
            news_times=np.array([5.0]),
            jump_times=np.array([1.2, 5.4, 5.8, 12.1]),
        ),
    ]
    x = np.array([math.log(0.18), 0.75, 0.42, math.log(1.3), math.log(0.85)])
    for dest in (0, 1):
        err = check_grad(
            lambda p, d=dest: stream_nll_and_grad(p, wins, d, (True, True), beta_reg=1e-3)[0],
            lambda p, d=dest: stream_nll_and_grad(p, wins, d, (True, True), beta_reg=1e-3)[1],
            x,
        )
        grad_norm = float(
            np.linalg.norm(stream_nll_and_grad(x, wins, dest, (True, True), beta_reg=1e-3)[1])
        )
        assert err / max(grad_norm, 1.0) < 1e-5


def test_synthetic_hawkes_recovery_and_ogata_diagnostics() -> None:
    """Optimizer recovers known bivariate parameters and residuals pass Exp(1) KS."""
    mu_true = np.array([0.08, 0.15])
    alpha_true = np.array([[0.0, 0.0], [1.2, 0.45]])
    beta_true = np.array([[1.0, 1.0], [1.5, 1.2]])
    wins = _simulate_bivariate_hawkes(
        mu_true, alpha_true, beta_true, n_windows=120, duration=60.0, seed=123
    )

    fit = fit_hawkes(wins, beta_reg=0.0)
    pois = fit_poisson_baseline(wins)

    assert fit.converged
    assert fit.stationary
    assert fit.streams[1].log_likelihood > pois[1].log_likelihood + 50.0
    # Cross-excitation K10 = 1.2/1.5 = 0.80, self-excitation K11 = 0.45/1.2 = 0.375
    assert fit.branching_matrix[1, 0] == pytest.approx(0.80, abs=0.18)
    assert fit.branching_matrix[1, 1] == pytest.approx(0.375, abs=0.15)
    assert fit.half_life_matrix[1, 0] == pytest.approx(math.log(2) / 1.5, abs=0.18)
    assert fit.mu[1] == pytest.approx(0.15, abs=0.05)

    # Ogata time-rescaling residuals on stream 1 should be close to Exp(1)
    diag = time_rescaling_diagnostics(fit.streams[1], wins)
    assert diag["mean"] == pytest.approx(1.0, abs=0.08)
    assert diag["std"] == pytest.approx(1.0, abs=0.12)
    assert diag["ks_pvalue"] is not None and diag["ks_pvalue"] > 0.01


def test_irf_integral_matches_leontief_offspring_matrix() -> None:
    """Numerical integral of Volterra IRF R(tau) matches exact (I - K)^-1 K."""
    s0 = StreamFit(
        dest=0,
        mu=0.05,
        alpha=(0.05, 0.02),
        beta=(0.8, 1.0),
        log_likelihood=0.0,
        converged=True,
        nit=0,
        n_events=10,
    )
    s1 = StreamFit(
        dest=1,
        mu=0.12,
        alpha=(0.90, 0.40),
        beta=(1.2, 1.0),
        log_likelihood=0.0,
        converged=True,
        nit=0,
        n_events=100,
    )
    fit = HawkesFit(streams=(s0, s1), log_likelihood=0.0, converged=True, total_nit=0)
    assert fit.stationary

    irf = compute_irf(fit, horizon_min=40.0, dt_min=0.05, output_step_min=0.25)
    M_exact = fit.total_offspring_matrix
    assert M_exact is not None

    stream_idx = {"news": 0, "jump": 1}
    for key, info in irf["pairs"].items():
        s = stream_idx[info["source"]]
        d = stream_idx[info["destination"]]
        taus = np.array([p["tau_min"] for p in info["total"]])
        rates = np.array([p["rate"] for p in info["total"]])
        direct = np.array([p["rate"] for p in info["direct"]])
        integral = float(np.trapezoid(rates, taus))
        assert integral == pytest.approx(float(M_exact[d, s]), rel=0.04, abs=0.01), key
        assert np.all(rates >= direct - 1e-6), key


def test_empty_window_and_ties_are_finite() -> None:
    """Edge cases with zero events and simultaneous timestamps remain finite."""
    wins = [
        EventWindow(
            window_id="empty",
            duration_min=10.0,
            news_times=np.empty(0),
            jump_times=np.empty(0),
        ),
        EventWindow(
            window_id="ties",
            duration_min=10.0,
            news_times=np.array([5.0, 5.0]),
            jump_times=np.array([5.0, 5.0, 5.2]),
        ),
    ]
    fit = fit_hawkes(wins)
    assert math.isfinite(fit.log_likelihood)
    assert math.isfinite(fit.spectral_radius)
    irf = compute_irf(fit, horizon_min=10.0)
    assert set(irf["pairs"]) == {"news_to_news", "jump_to_news", "news_to_jump", "jump_to_jump"}
