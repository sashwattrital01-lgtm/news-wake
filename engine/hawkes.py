"""Two-stream exponential Hawkes process fitting, baselines, IRF, and diagnostics.

All timestamps and rates operate in MINUTES for numerical conditioning and
direct interpretability (alpha in events/min, beta in 1/min, half-life in min).

Observation windows are treated as independent realizations of the same point
process over [0, T_w]. State variables reset cleanly at the start of each window.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import kstest

STREAM_NAMES = ("news", "jump")
BETA_MIN = 0.02  # half-life <= 34.66 min
BETA_MAX = 20.0  # half-life >= 0.035 min (2.08 sec)
MU_MIN = 1e-6
EPS = 1e-12


@dataclass(frozen=True)
class EventWindow:
    """Single continuous observation window mapped to [0, duration_min]."""

    window_id: str
    duration_min: float
    news_times: np.ndarray  # sorted float64 in [0, duration_min]
    jump_times: np.ndarray  # sorted float64 in [0, duration_min]
    kind: str = "event"  # "event" or "control"
    category: str = "all"


@dataclass(frozen=True)
class StreamFit:
    """Fitted conditional intensity parameters for a single destination stream d."""

    dest: int
    mu: float
    alpha: tuple[float, float]  # (alpha_{d,0}, alpha_{d,1})
    beta: tuple[float, float]  # (beta_{d,0}, beta_{d,1})
    log_likelihood: float
    converged: bool
    nit: int
    n_events: int


@dataclass(frozen=True)
class HawkesFit:
    """Complete two-stream exponential Hawkes model fit."""

    streams: tuple[StreamFit, StreamFit]
    log_likelihood: float
    converged: bool
    total_nit: int

    @property
    def mu(self) -> np.ndarray:
        return np.array([self.streams[0].mu, self.streams[1].mu], dtype=float)

    @property
    def alpha(self) -> np.ndarray:
        return np.array([self.streams[0].alpha, self.streams[1].alpha], dtype=float)

    @property
    def beta(self) -> np.ndarray:
        return np.array([self.streams[0].beta, self.streams[1].beta], dtype=float)

    @property
    def branching_matrix(self) -> np.ndarray:
        return self.alpha / self.beta

    @property
    def half_life_matrix(self) -> np.ndarray:
        return math.log(2.0) / self.beta

    @property
    def spectral_radius(self) -> float:
        eigvals = np.linalg.eigvals(self.branching_matrix)
        return float(np.max(np.abs(eigvals)))

    @property
    def stationary(self) -> bool:
        return self.spectral_radius < 1.0

    @property
    def total_offspring_matrix(self) -> np.ndarray | None:
        if not self.stationary:
            return None
        K = self.branching_matrix
        return np.linalg.solve(np.eye(2) - K, K)


def _merge_window_events(win: EventWindow) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted (times, streams) arrays for a window."""
    n0 = len(win.news_times)
    n1 = len(win.jump_times)
    if n0 == 0 and n1 == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=np.int8)
    times = np.concatenate([win.news_times, win.jump_times]).astype(float, copy=False)
    streams = np.concatenate([np.zeros(n0, dtype=np.int8), np.ones(n1, dtype=np.int8)])
    order = np.argsort(times, kind="mergesort")
    return times[order], streams[order]


@dataclass(frozen=True)
class _PreparedWindow:
    """Pre-merged event arrays for fast repeated NLL/gradient evaluations."""

    duration_min: float
    news_rem: np.ndarray  # T - news_times
    jump_rem: np.ndarray  # T - jump_times
    times: np.ndarray
    streams: np.ndarray


def _prepare_windows(windows: list[EventWindow]) -> list[_PreparedWindow]:
    prepared: list[_PreparedWindow] = []
    for win in windows:
        T = float(win.duration_min)
        if T <= 0.0:
            continue
        times, streams = _merge_window_events(win)
        prepared.append(
            _PreparedWindow(
                duration_min=T,
                news_rem=T - win.news_times,
                jump_rem=T - win.jump_times,
                times=times,
                streams=streams,
            )
        )
    return prepared


def _prepared_nll_and_grad(
    params: np.ndarray,
    prepared: list[_PreparedWindow],
    dest: int,
    active_sources: tuple[bool, bool] = (True, True),
    beta_reg: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Exact NLL and gradient over pre-merged windows."""
    log_mu = float(params[0])
    mu = math.exp(log_mu)
    a0 = float(params[1]) if active_sources[0] else 0.0
    a1 = float(params[2]) if active_sources[1] else 0.0
    b0 = math.exp(float(params[3]))
    b1 = math.exp(float(params[4]))
    inv_b0 = 1.0 / b0
    inv_b1 = 1.0 / b1

    ll = 0.0
    g_mu = 0.0
    g_a0 = 0.0
    g_a1 = 0.0
    g_b0 = 0.0
    g_b1 = 0.0

    for pw in prepared:
        T = pw.duration_min
        ll -= mu * T
        g_mu -= T

        if active_sources[0] and len(pw.news_rem) > 0:
            rem = pw.news_rem
            e = np.exp(-b0 * rem)
            s_ome = float(np.sum(1.0 - e))
            s_re = float(np.sum(rem * e))
            ll -= a0 * inv_b0 * s_ome
            g_a0 -= inv_b0 * s_ome
            g_b0 -= (a0 * inv_b0 * inv_b0) * (b0 * s_re - s_ome)

        if active_sources[1] and len(pw.jump_rem) > 0:
            rem = pw.jump_rem
            e = np.exp(-b1 * rem)
            s_ome = float(np.sum(1.0 - e))
            s_re = float(np.sum(rem * e))
            ll -= a1 * inv_b1 * s_ome
            g_a1 -= inv_b1 * s_ome
            g_b1 -= (a1 * inv_b1 * inv_b1) * (b1 * s_re - s_ome)

        times = pw.times
        streams = pw.streams
        n = len(times)
        if n == 0:
            continue
        r0 = 0.0
        r1 = 0.0
        d0 = 0.0
        d1 = 0.0
        t_prev = 0.0
        i = 0
        act0, act1 = active_sources
        while i < n:
            t_cur = float(times[i])
            dt = t_cur - t_prev
            if dt > 0.0:
                if act0 and r0 != 0.0:
                    e0 = math.exp(-b0 * dt)
                    d0 = e0 * (d0 - dt * r0)
                    r0 = e0 * r0
                if act1 and r1 != 0.0:
                    e1 = math.exp(-b1 * dt)
                    d1 = e1 * (d1 - dt * r1)
                    r1 = e1 * r1
                t_prev = t_cur

            j = i
            n_dest = 0
            add0 = 0
            add1 = 0
            while j < n and float(times[j]) == t_cur:
                s = int(streams[j])
                if s == dest:
                    n_dest += 1
                if s == 0:
                    add0 += 1
                else:
                    add1 += 1
                j += 1

            if n_dest > 0:
                lam = mu + a0 * r0 + a1 * r1
                if lam <= EPS:
                    lam = EPS
                ll += n_dest * math.log(lam)
                w = n_dest / lam
                g_mu += w
                if act0:
                    g_a0 += w * r0
                    g_b0 += w * a0 * d0
                if act1:
                    g_a1 += w * r1
                    g_b1 += w * a1 * d1

            if act0 and add0:
                r0 += add0
            if act1 and add1:
                r1 += add1
            i = j

    nll = -ll
    grad = np.array(
        [
            -g_mu * mu,
            -g_a0 if active_sources[0] else 0.0,
            -g_a1 if active_sources[1] else 0.0,
            -g_b0 * b0 if active_sources[0] else 0.0,
            -g_b1 * b1 if active_sources[1] else 0.0,
        ],
        dtype=float,
    )
    if beta_reg > 0.0:
        if active_sources[0]:
            nll += 0.5 * beta_reg * (float(params[3]) ** 2)
            grad[3] += beta_reg * float(params[3])
        if active_sources[1]:
            nll += 0.5 * beta_reg * (float(params[4]) ** 2)
            grad[4] += beta_reg * float(params[4])
    return nll, grad


def stream_nll_and_grad(
    params: np.ndarray,
    windows: list[EventWindow],
    dest: int,
    active_sources: tuple[bool, bool] = (True, True),
    beta_reg: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Exact negative log-likelihood and gradient for one destination stream.

    Parameter vector: [log_mu, a0, a1, log_b0, log_b1] where a_s = alpha_{d,s}
    and beta_{d,s} = exp(log_b_s). If active_sources[s] is False, alpha_{d,s}
    is forced to 0 and its gradients are zeroed.
    """
    return _prepared_nll_and_grad(params, _prepare_windows(windows), dest, active_sources, beta_reg)


def fit_stream(
    windows: list[EventWindow],
    dest: int,
    active_sources: tuple[bool, bool] = (True, True),
    beta_reg: float = 1e-4,
    beta_bounds: tuple[float, float] = (BETA_MIN, BETA_MAX),
) -> StreamFit:
    """Fit one destination stream by multi-start L-BFGS-B with exact gradients."""
    total_T = sum(max(0.0, float(w.duration_min)) for w in windows)
    n_events = sum(len(w.news_times) if dest == 0 else len(w.jump_times) for w in windows)
    if total_T <= 0.0:
        raise ValueError("Total observation duration must be positive.")

    rate = max(n_events / total_T, MU_MIN)
    if n_events == 0:
        return StreamFit(
            dest=dest,
            mu=MU_MIN,
            alpha=(0.0, 0.0),
            beta=(1.0, 1.0),
            log_likelihood=0.0,
            converged=True,
            nit=0,
            n_events=0,
        )

    # Check if each active source has any events; if not, force it inactive
    eff_sources = list(active_sources)
    for s_idx in (0, 1):
        n_src = sum(len(w.news_times) if s_idx == 0 else len(w.jump_times) for w in windows)
        if n_src == 0:
            eff_sources[s_idx] = False
    eff = (eff_sources[0], eff_sources[1])

    if not any(eff):
        ll_pois = n_events * math.log(rate) - rate * total_T
        return StreamFit(
            dest=dest,
            mu=rate,
            alpha=(0.0, 0.0),
            beta=(1.0, 1.0),
            log_likelihood=ll_pois,
            converged=True,
            nit=0,
            n_events=n_events,
        )

    lb = math.log(beta_bounds[0])
    ub = math.log(beta_bounds[1])
    bounds = [
        (math.log(MU_MIN), math.log(max(rate * 10.0, 10.0))),
        (0.0, 50.0) if eff[0] else (0.0, 0.0),
        (0.0, 50.0) if eff[1] else (0.0, 0.0),
        (lb, ub),
        (lb, ub),
    ]

    # Deterministic multi-start spanning fast and slow decay regimes
    starts = [
        np.array(
            [
                math.log(max(rate * 0.5, MU_MIN)),
                0.2 if eff[0] else 0.0,
                0.2 if eff[1] else 0.0,
                math.log(0.5),
                math.log(0.5),
            ]
        ),
        np.array(
            [
                math.log(max(rate * 0.35, MU_MIN)),
                0.8 if eff[0] else 0.0,
                0.5 if eff[1] else 0.0,
                math.log(2.0),
                math.log(2.0),
            ]
        ),
        np.array(
            [
                math.log(max(rate * 0.75, MU_MIN)),
                0.05 if eff[0] else 0.0,
                0.05 if eff[1] else 0.0,
                math.log(0.15),
                math.log(1.0),
            ]
        ),
    ]

    prepared = _prepare_windows(windows)
    best_x: np.ndarray | None = None
    best_obj = float("inf")
    best_ok = False
    best_nit = 0

    for x0 in starts:
        res = minimize(
            _prepared_nll_and_grad,
            x0,
            args=(prepared, dest, eff, beta_reg),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 400},
        )
        if np.isfinite(res.fun) and res.fun < best_obj:
            best_obj = float(res.fun)
            best_x = res.x.copy()
            best_ok = bool(res.success)
            best_nit = int(res.nit)

    assert best_x is not None
    # Evaluate exact unpenalized log-likelihood
    mu = math.exp(float(best_x[0]))
    a0 = float(best_x[1]) if eff[0] else 0.0
    a1 = float(best_x[2]) if eff[1] else 0.0
    b0 = math.exp(float(best_x[3])) if eff[0] else 1.0
    b1 = math.exp(float(best_x[4])) if eff[1] else 1.0

    # Zero tiny numerical dust on inactive-equivalent amplitudes
    if a0 < 1e-7:
        a0 = 0.0
    if a1 < 1e-7:
        a1 = 0.0
    # Recompute exact unpenalized LL after dust cleanup
    clean_x = np.array([math.log(mu), a0, a1, math.log(b0), math.log(b1)], dtype=float)
    unpen_nll, _ = _prepared_nll_and_grad(clean_x, prepared, dest, (a0 > 0.0, a1 > 0.0), 0.0)

    return StreamFit(
        dest=dest,
        mu=mu,
        alpha=(a0, a1),
        beta=(b0, b1),
        log_likelihood=-float(unpen_nll),
        converged=best_ok,
        nit=best_nit,
        n_events=n_events,
    )


def fit_hawkes(
    windows: list[EventWindow],
    beta_reg: float = 1e-4,
    beta_bounds: tuple[float, float] = (BETA_MIN, BETA_MAX),
) -> HawkesFit:
    """Fit full two-stream exponential Hawkes model across windows."""
    s0 = fit_stream(
        windows, dest=0, active_sources=(True, True), beta_reg=beta_reg, beta_bounds=beta_bounds
    )
    s1 = fit_stream(
        windows, dest=1, active_sources=(True, True), beta_reg=beta_reg, beta_bounds=beta_bounds
    )
    return HawkesFit(
        streams=(s0, s1),
        log_likelihood=s0.log_likelihood + s1.log_likelihood,
        converged=s0.converged and s1.converged,
        total_nit=s0.nit + s1.nit,
    )


def fit_poisson_baseline(windows: list[EventWindow]) -> tuple[StreamFit, StreamFit]:
    """Fit homogeneous Poisson baselines for both streams."""
    s0 = fit_stream(windows, dest=0, active_sources=(False, False), beta_reg=0.0)
    s1 = fit_stream(windows, dest=1, active_sources=(False, False), beta_reg=0.0)
    return s0, s1


def evaluate_stream_ll(fit: StreamFit, windows: list[EventWindow]) -> float:
    """Evaluate exact out-of-sample log-likelihood of a fitted stream."""
    if fit.n_events == 0 and fit.mu <= MU_MIN and fit.alpha == (0.0, 0.0):
        return 0.0
    x = np.array(
        [
            math.log(max(fit.mu, MU_MIN)),
            fit.alpha[0],
            fit.alpha[1],
            math.log(max(fit.beta[0], 1e-6)),
            math.log(max(fit.beta[1], 1e-6)),
        ],
        dtype=float,
    )
    nll, _ = stream_nll_and_grad(
        x, windows, fit.dest, (fit.alpha[0] > 0.0, fit.alpha[1] > 0.0), beta_reg=0.0
    )
    return -float(nll)


def compute_irf(
    fit: HawkesFit,
    horizon_min: float = 30.0,
    dt_min: float = 0.05,
    output_step_min: float = 0.5,
) -> dict[str, Any]:
    """Solve matrix Volterra renewal equation for direct & cascading Hawkes IRF.

    R(tau) = Phi(tau) + integral_0^tau Phi(tau - u) R(u) du
    where Phi_{d,s}(tau) = alpha_{d,s} * exp(-beta_{d,s} * tau).
    """
    if horizon_min <= 0.0 or dt_min <= 0.0:
        raise ValueError("horizon_min and dt_min must be positive.")

    n_steps = int(round(horizon_min / dt_min)) + 1
    grid = np.linspace(0.0, (n_steps - 1) * dt_min, n_steps)
    A = fit.alpha
    B = fit.beta

    # Direct kernel tensor Phi[k, d, s]
    Phi = np.empty((n_steps, 2, 2), dtype=float)
    for d in (0, 1):
        for s in (0, 1):
            Phi[:, d, s] = A[d, s] * np.exp(-B[d, s] * grid)

    # Trapezoidal Volterra solve:
    # (I - 0.5*dt*Phi[0]) R[k] = Phi[k] + dt * (0.5*Phi[k]@R[0] + sum_{j=1}^{k-1} Phi[k-j]@R[j])
    R = np.zeros_like(Phi)
    lhs = np.eye(2) - 0.5 * dt_min * Phi[0]
    lhs_inv = np.linalg.inv(lhs)
    R[0] = lhs_inv @ Phi[0]

    for k in range(1, n_steps):
        acc = 0.5 * (Phi[k] @ R[0])
        if k > 1:
            # Vectorized convolution sum_{j=1}^{k-1} Phi[k-j] @ R[j]
            acc = acc + np.einsum("jab,jbc->ac", Phi[k - 1 : 0 : -1], R[1:k])
        R[k] = lhs_inv @ (Phi[k] + dt_min * acc)

    # Downsample cleanly for JSON payloads while preserving tau=0 and tau=horizon
    stride = max(1, int(round(output_step_min / dt_min)))
    idxs = list(range(0, n_steps, stride))
    if idxs[-1] != n_steps - 1:
        idxs.append(n_steps - 1)

    K = fit.branching_matrix
    M = fit.total_offspring_matrix
    H = fit.half_life_matrix

    pairs: dict[str, Any] = {}
    for s_idx, src_name in enumerate(STREAM_NAMES):
        for d_idx, dst_name in enumerate(STREAM_NAMES):
            key = f"{src_name}_to_{dst_name}"
            a_val = float(A[d_idx, s_idx])
            b_val = float(B[d_idx, s_idx])
            hl = float(H[d_idx, s_idx]) if a_val > 0.0 else None
            total_off = None if M is None else float(M[d_idx, s_idx])
            pairs[key] = {
                "source": src_name,
                "destination": dst_name,
                "alpha": round(a_val, 6),
                "beta": round(b_val, 6),
                "half_life_min": round(hl, 4) if hl is not None else None,
                "branching_k": round(float(K[d_idx, s_idx]), 6),
                "total_offspring": round(total_off, 6) if total_off is not None else None,
                "direct": [
                    {
                        "tau_min": round(float(grid[k]), 4),
                        "rate": round(float(Phi[k, d_idx, s_idx]), 6),
                    }
                    for k in idxs
                ],
                "total": [
                    {
                        "tau_min": round(float(grid[k]), 4),
                        "rate": round(float(R[k, d_idx, s_idx]), 6),
                    }
                    for k in idxs
                ],
            }

    return {
        "units": {"tau": "min", "response": "events/min", "integral": "events"},
        "horizon_min": round(float(grid[-1]), 4),
        "dt_min": round(float(dt_min), 4),
        "output_step_min": round(float(output_step_min), 4),
        "pairs": pairs,
    }


def time_rescaling_diagnostics(
    fit: StreamFit,
    windows: list[EventWindow],
) -> dict[str, Any]:
    """Compute Ogata (1988) time-rescaling compensator residuals and tests."""
    dest = fit.dest
    mu = fit.mu
    a0, a1 = fit.alpha
    b0, b1 = fit.beta

    residuals: list[float] = []
    for win in windows:
        times, streams = _merge_window_events(win)
        if len(times) == 0:
            continue
        r0 = 0.0
        r1 = 0.0
        t_prev = 0.0
        cum_comp = 0.0
        i = 0
        n = len(times)
        while i < n:
            t_cur = float(times[i])
            dt = t_cur - t_prev
            if dt > 0.0:
                e0 = math.exp(-b0 * dt) if a0 > 0.0 else 1.0
                e1 = math.exp(-b1 * dt) if a1 > 0.0 else 1.0
                comp_inc = mu * dt
                if a0 > 0.0 and r0 != 0.0:
                    comp_inc += (a0 / b0) * r0 * (1.0 - e0)
                    r0 *= e0
                if a1 > 0.0 and r1 != 0.0:
                    comp_inc += (a1 / b1) * r1 * (1.0 - e1)
                    r1 *= e1
                cum_comp += comp_inc
                t_prev = t_cur

            j = i
            add0 = 0
            add1 = 0
            n_dest = 0
            while j < n and times[j] == t_cur:
                s = int(streams[j])
                if s == dest:
                    n_dest += 1
                if s == 0:
                    add0 += 1
                else:
                    add1 += 1
                j += 1

            for k in range(n_dest):
                if k == 0:
                    residuals.append(cum_comp)
                    cum_comp = 0.0
                else:
                    residuals.append(0.0)

            r0 += add0
            r1 += add1
            i = j

    # Drop the very first waiting time only if strictly zero? No, keep all inter-arrivals
    # measured from window start t=0 (valid Exp(1) under the time-rescaling theorem!).
    arr = np.array(residuals, dtype=float)
    if len(arr) < 5:
        return {
            "n": int(len(arr)),
            "mean": round(float(np.mean(arr)), 4) if len(arr) else None,
            "std": round(float(np.std(arr, ddof=1)), 4) if len(arr) > 1 else None,
            "ks_stat": None,
            "ks_pvalue": None,
            "lag1_autocorr": None,
        }

    ks_res = kstest(arr, "expon", args=(0.0, 1.0))
    u = 1.0 - np.exp(-arr)
    if np.std(u[:-1]) > 0.0 and np.std(u[1:]) > 0.0:
        ac1 = float(np.corrcoef(u[:-1], u[1:])[0, 1])
    else:
        ac1 = 0.0

    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr, ddof=1)), 4),
        "ks_stat": round(float(ks_res.statistic), 4),
        "ks_pvalue": round(float(ks_res.pvalue), 4),
        "lag1_autocorr": round(ac1, 4),
    }
