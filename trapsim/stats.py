"""Fits, escape-time estimators and bootstrap standard errors.

Every particle-simulation number in the study comes with a standard error from a
bootstrap over particles: the particles are independent, so resampling them with
replacement and recomputing the estimate reproduces its sampling spread, including the
effect of correlations along each trajectory. The standard error covers sampling noise
only, not time-step error.
"""

import numpy as np


def fit_exp(t, N, N_inf, skip_frac=0.05, floor=1e-4):
    """Fit N(t) ~ N_inf - A exp(-t / tau) by linear regression of log(N_inf - N) on t.

    The regression is weighted by the residual r = N_inf - N: for a curve with additive
    noise sigma, the logarithm has standard deviation sigma / r, so small residuals carry
    little information. skip_frac drops the earliest points (fast transients) and floor
    drops points with r below it, where the logarithm of a noisy residual is unreliable.
    Returns (tau, A)."""
    resid = N_inf - N
    i0 = int(skip_frac * len(t))
    mask = np.zeros(len(t), dtype=bool)
    mask[i0:] = resid[i0:] > floor
    slope, icept = np.polyfit(t[mask], np.log(resid[mask]), 1, w=resid[mask])
    return -1.0 / slope, np.exp(icept)


def bootstrap_weights(M, B, rng):
    """B rows of resampling multiplicities for M particles (each row sums to M)."""
    return rng.multinomial(M, np.full(M, 1.0 / M), size=B).astype(np.float32)


def resampled_curves(inside, B, rng):
    """Loaded-fraction curves of B bootstrap resamples of the particles.

    inside is the (n_rec, M) boolean record from langevin.simulate_loading. Returns an
    array of shape (B, n_rec)."""
    M = inside.shape[1]
    W = bootstrap_weights(M, B, rng)
    return (W @ inside.T.astype(np.float32)) / M


def tail_mean(N, tail_frac):
    """Steady-state estimate: the mean of the last tail_frac of a relaxation curve."""
    return N[-max(1, int(tail_frac * len(N))):].mean()


def area_relaxation_time(t, N, N_inf):
    """Integral relaxation time tau_area = int (N_inf - N) dt / (N_inf - N(0)). For a
    single exponential it equals the time constant; it needs no fit."""
    return np.trapezoid(N_inf - N, t) / (N_inf - N[0])


def escape_time_estimate(times, t_max, window_start_frac=0.25):
    """Mean escape time from simulated escape times (np.inf where still inside at t_max).

    The observed part is the integral of the empirical survival curve up to t_max, which
    equals mean(min(t_i, t_max)). If particles remain at t_max, the survival curve is
    continued as S(t_max) exp(-lam (t - t_max)), with the escape rate lam estimated over
    [window_start_frac * t_max, t_max] as escapes per unit particle-time at risk (the
    maximum-likelihood rate for an exponential). Returns (tau, extrapolated_fraction)."""
    capped = np.minimum(times, t_max)
    observed = capped.mean()
    S_end = np.mean(times > t_max)
    tail = 0.0
    if S_end > 0:
        t_a = window_start_frac * t_max
        events = np.count_nonzero((times > t_a) & (times <= t_max))
        exposure = np.clip(capped - t_a, 0.0, None).sum()
        tail = S_end * exposure / events
    tau = observed + tail
    return tau, tail / tau


def bootstrap_escape(times, t_max, B, rng, window_start_frac=0.25):
    """Bootstrap replicates of escape_time_estimate, resampling particles."""
    M = len(times)
    return np.array([
        escape_time_estimate(times[rng.integers(0, M, M)], t_max, window_start_frac)[0]
        for _ in range(B)
    ])


def summarise(value, replicates):
    """(value, standard error, 95% percentile interval) from bootstrap replicates."""
    lo, hi = np.percentile(replicates, [2.5, 97.5])
    return value, replicates.std(ddof=1), (lo, hi)


def survival_integral(t, S):
    """Mean escape time from a deterministic survival curve S(t) sampled at t (without
    t = 0, where S = 1): trapezoid integral plus an exponential tail whose rate is fitted
    to the second half of the curve. Returns (tau, extrapolated_fraction)."""
    tt = np.concatenate([[0.0], t])
    SS = np.concatenate([[1.0], S])
    observed = np.trapezoid(SS, tt)
    i0 = len(t) // 2
    slope = np.polyfit(t[i0:], np.log(S[i0:]), 1)[0]
    tail = S[-1] / (-slope)
    return observed + tail, tail / (observed + tail)


def n_se(a, b, se):
    """|a - b| in units of the standard error se."""
    return abs(a - b) / se
