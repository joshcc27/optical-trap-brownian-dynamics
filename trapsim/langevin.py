"""Euler-Maruyama particle simulations of dX = v(X) dt + sqrt(2D) dW.

Positions are arrays of shape (M, ndim). Particles do not interact, so each one is an
independent sample, which is what the bootstrap standard errors in stats rely on.
"""

import numpy as np

# Mean overshoot of a Gaussian random walk past a wall, in units of its step size
# sqrt(2 D dt) (Siegmund's constant -zeta(1/2)/sqrt(2 pi)). Checking the wall only at the
# end of each step moves an absorbing wall outwards by roughly this times the step size.
WALL_SHIFT_COEFF = 0.5826


def reflect(X, lo, hi):
    """Fold positions back into [lo, hi] off reflecting walls, coordinate by coordinate."""
    X = np.where(X > hi, 2.0 * hi - X, X)
    return np.where(X < lo, 2.0 * lo - X, X)


def reflect_cylinder(X, R, Zw):
    """Fold Cartesian 3D positions back into the cylinder rho <= R, |z| <= Zw: radially
    off the side wall and along z off the end caps."""
    X = X.copy()
    r = np.hypot(X[:, 0], X[:, 1])
    over = r > R
    if over.any():
        X[over, :2] *= ((2.0 * R - r[over]) / r[over])[:, None]
    X[:, 2] = reflect(X[:, 2], -Zw, Zw)
    return X


def sample_cells(rng, M, w, trap):
    """Draw M starting points from flat-grid cell weights w: pick cells with probability
    w and place each point uniformly within its cell."""
    k = rng.choice(len(trap.nodes), size=M, p=w)
    return trap.nodes[k] + rng.uniform(-0.5, 0.5, (M, trap.nodes.shape[1])) * trap.spacing


def simulate_loading(X0, drift, D, dt, n_steps, fold, in_region, rng, record_every=1):
    """Run particles in a closed domain and record which are inside the trap region.

    fold(X) applies the reflecting walls and in_region(X) returns a boolean per particle.
    Returns (t_rec, inside, X_final). inside has shape (n_rec, M) and row 0 is t = 0,
    so per-particle resampling of the curve is possible afterwards."""
    X = X0.copy()
    amp = np.sqrt(2.0 * D * dt)
    n_rec = n_steps // record_every + 1
    inside = np.empty((n_rec, len(X)), dtype=bool)
    inside[0] = in_region(X)
    k = 1
    for step in range(1, n_steps + 1):
        X = fold(X + drift(X) * dt + amp * rng.standard_normal(X.shape))
        if step % record_every == 0:
            inside[k] = in_region(X)
            k += 1
    t_rec = dt * record_every * np.arange(n_rec)
    return t_rec, inside, X


def simulate_escape(X0, drift, D, dt, t_max, wall_distance, rng, bridge=True):
    """First-passage times of particles to absorbing walls.

    wall_distance(X) returns an (n_walls, M) array of distances to each wall, positive
    inside the domain (walls first, because reductions over a short last axis are slow
    in NumPy). A particle escapes when a distance becomes non-positive at the end
    of a step. With bridge=True it can also escape during a step whose end points are
    both inside: for a Brownian path pinned at distances a and b from a flat wall, the
    probability of touching the wall in between is exp(-a b / (D dt)). Sampling that
    event removes the outward wall shift (about WALL_SHIFT_COEFF * sqrt(2 D dt)) that
    end-of-step checking alone causes. The drift is neglected within one step, which is
    accurate here because the force is close to zero near the walls.

    Returns escape times, with np.inf for particles still inside at t_max. An escape in
    step n is recorded at (n - 1/2) dt."""
    X = X0.copy()
    ids = np.arange(len(X))
    times = np.full(len(X), np.inf)
    amp = np.sqrt(2.0 * D * dt)
    near = 6.0 * amp  # beyond this the crossing probability is below exp(-72)
    d_old = wall_distance(X)
    for step in range(1, int(round(t_max / dt)) + 1):
        if ids.size == 0:
            break
        X = X + drift(X) * dt + amp * rng.standard_normal(X.shape)
        d_new = wall_distance(X)
        d_min = d_new.min(axis=0)
        out = d_min <= 0.0
        if bridge:
            cand = np.nonzero(~out & (d_min < near))[0]
            if cand.size:
                a = d_old[:, cand]
                b = d_new[:, cand]
                p_stay = np.prod(1.0 - np.exp(-a * b / (D * dt)), axis=0)
                out[cand[rng.random(cand.size) > p_stay]] = True
        if out.any():
            times[ids[out]] = (step - 0.5) * dt
            keep = ~out
            X, ids, d_new = X[keep], ids[keep], d_new[:, keep]
        d_old = d_new
    return times


def wall_distance_box_1d(half_width):
    """Distances to the walls at -half_width and +half_width, for (M, 1) positions."""

    def dist(X):
        x = X[:, 0]
        return np.stack([half_width - x, x + half_width])

    return dist


def wall_distance_cylinder(R, Zw):
    """Distances to the side wall rho = R and the end caps z = +-Zw, for (M, 3) positions.
    The side wall is treated as locally flat within one step (R is ~100 step sizes)."""

    def dist(X):
        r = np.hypot(X[:, 0], X[:, 1])
        return np.stack([R - r, Zw - X[:, 2], X[:, 2] + Zw])

    return dist
