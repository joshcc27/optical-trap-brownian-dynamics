"""Fast checks of the particle simulation and the escape-time estimators."""

import numpy as np
import pytest

from trapsim.langevin import reflect, reflect_cylinder, simulate_escape, wall_distance_box_1d
from trapsim.stats import bootstrap_escape, escape_time_estimate, fit_exp


def zero_drift(X):
    return np.zeros_like(X)


def free_escape_times(bridge, seed=1, M=20000, steps_across=10.0):
    """Free diffusion from a uniform start in [-1, 1] (D = 1) with a coarse time step:
    the half-width is steps_across step sizes sqrt(2 D dt)."""
    D, half = 1.0, 1.0
    dt = (half / steps_across) ** 2 / (2 * D)
    rng = np.random.default_rng(seed)
    X0 = rng.uniform(-half, half, (M, 1))
    times = simulate_escape(X0, zero_drift, D, dt, 50.0, wall_distance_box_1d(half), rng,
                            bridge=bridge)
    return times, half**2 / (3 * D)


def test_bridge_correction_removes_wall_bias():
    """End-of-step checking overestimates the escape time; the bridge correction
    recovers L^2 / (3D) within sampling error."""
    times_c, exact = free_escape_times(bridge=True)
    times_u, _ = free_escape_times(bridge=False)
    tau_c, _ = escape_time_estimate(times_c, 50.0)
    tau_u, _ = escape_time_estimate(times_u, 50.0)
    se = times_c.std() / np.sqrt(len(times_c))
    assert abs(tau_c - exact) < 3 * se
    assert tau_u - exact > 10 * se


def test_escape_estimator_on_censored_exponential():
    """With most samples censored, the estimator still recovers the mean of an
    exponential, and the bootstrap standard error matches tau / sqrt(n_events)."""
    rng = np.random.default_rng(3)
    tau_true, t_max = 3.0, 1.0
    times = rng.exponential(tau_true, 4000)
    times[times > t_max] = np.inf
    tau, extrap = escape_time_estimate(times, t_max)
    reps = bootstrap_escape(times, t_max, 400, rng)
    n_events = np.isfinite(times).sum()
    assert extrap == pytest.approx(np.exp(-t_max / tau_true), abs=0.05)
    assert reps.std() == pytest.approx(tau_true / np.sqrt(n_events), rel=0.35)
    assert abs(tau - tau_true) < 3 * reps.std()


def test_fit_exp_recovers_time_constant():
    t = np.linspace(0.0, 10.0, 500)
    N = 0.9 - 0.7 * np.exp(-t / 1.7)
    tau, A = fit_exp(t, N, 0.9)
    assert tau == pytest.approx(1.7, rel=1e-6)
    assert A == pytest.approx(0.7, rel=1e-6)


def test_reflections_stay_inside():
    rng = np.random.default_rng(0)
    X = rng.uniform(-1.5, 1.5, (1000, 3))
    assert np.all(np.abs(reflect(X, -1.0, 1.0)) <= 1.0)
    Y = reflect_cylinder(X, 1.0, 1.0)
    assert np.all(np.hypot(Y[:, 0], Y[:, 1]) <= 1.0 + 1e-12)
    assert np.all(np.abs(Y[:, 2]) <= 1.0)
