"""Chang-Cooper finite-volume discretisation of the Fokker-Planck equation, and the
solvers built on the resulting generator matrix (dP/dt = L @ P).

The flux J = v P - D dP/dx through each cell face uses exponential fitting with the face
Peclet number v(x_face) dx / D. For a gradient drift the discrete steady state matches
the Boltzmann density exp(-beta U) to second order in dx: the scheme effectively
integrates U' across each cell with the midpoint rule.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import eigs, eigsh, splu, spsolve


def bernoulli(z):
    """B(z) = z / (e^z - 1), with B(0) = 1: the Chang-Cooper exponential-fitting weight."""
    safe_z = np.where(z == 0.0, 1.0, z)   # dodge the removable 0/0 at z = 0
    return np.where(z == 0.0, 1.0, safe_z / np.expm1(safe_z))


def boltzmann(U_vals, beta, dV):
    """Normalised equilibrium density exp(-beta U) on the flat grid (sum * dV = 1)."""
    w = np.exp(-beta * (U_vals - U_vals.min()))
    return w / (w.sum() * dV)


def chang_cooper_faces(x, dx, v_func, D):
    """Face coefficients (alpha, face_beta) of P_i and P_{i+1} in the flux through the
    face between cells i and i+1, for J = v P - D dP/dx on a uniform grid."""
    x_face = 0.5 * (x[:-1] + x[1:])
    Pe = v_func(x_face) * dx / D        # face Peclet number
    b = bernoulli(Pe)
    return (D / dx) * (b + Pe), (D / dx) * b


def _line_stencil(coord, d, v_line, D):
    """Reflecting Chang-Cooper stencil along one grid line: (lower, diag, upper), the
    coefficients of P_{i-1}, P_i and P_{i+1} in row i of the 1D generator."""
    alpha, face_beta = chang_cooper_faces(coord, d, v_line, D)
    n = len(coord)
    lower, diag, upper = np.zeros(n), np.zeros(n), np.zeros(n)
    lower[1:-1] = alpha[:-1] / d
    diag[1:-1] = -(alpha[1:] + face_beta[:-1]) / d
    upper[1:-1] = face_beta[1:] / d
    # zero-flux faces at both ends of the line
    diag[0] = -alpha[0] / d
    upper[0] = face_beta[0] / d
    lower[-1] = alpha[-1] / d
    diag[-1] = -face_beta[-1] / d
    return lower, diag, upper


def chang_cooper_generator(grids, v_funcs, D, bc, axis_mirror=False):
    """Chang-Cooper generator L (dP/dt = L @ P) on a uniform 1D or 2D tensor grid.

    bc is "reflecting" or "absorbing". In 1D it may also be a pair (bc_left, bc_right).
    With "absorbing", the outermost nodes are removed from the unknown vector (p = 0
    there) and the generator is restricted to the remaining interior nodes.

    axis_mirror=True marks a 2D (rho, z) grid whose first column is the beam axis. Those
    cells stay in the domain under "absorbing"; only the outer rho wall and the two z
    ends absorb. Without it, an absorbing 2D generator would wrongly make the beam axis
    an absorbing wall.

    Returns (L_op, interior), where interior marks the kept nodes of the full grid."""
    if isinstance(bc, tuple):
        if len(grids) != 1:
            raise ValueError("mixed boundary conditions are only supported in 1D")
        bc_left, bc_right = bc
    else:
        bc_left = bc_right = bc
    if not {bc_left, bc_right} <= {"reflecting", "absorbing"}:
        raise ValueError(f"unknown bc {bc!r}")
    if axis_mirror and len(grids) != 2:
        raise ValueError("axis_mirror applies to 2D (rho, z) grids only")

    rows, cols, vals = [], [], []

    def add_line(k, lower, diag, upper):
        rows.extend([k, k[1:], k[:-1]])
        cols.extend([k, k[:-1], k[1:]])
        vals.extend([diag, lower[1:], upper[:-1]])

    if len(grids) == 1:
        (x,) = grids
        (v,) = v_funcs
        n = len(x)
        add_line(np.arange(n), *_line_stencil(x, x[1] - x[0], v, D))
        interior = np.ones(n, dtype=bool)
        interior[0] = bc_left != "absorbing"
        interior[-1] = bc_right != "absorbing"
    else:
        # Flattened with the first coordinate fastest. L = Lx + Ly exactly, so the matrix
        # is assembled from 1D line stencils.
        x, y = grids
        vx, vy = v_funcs
        dx, dy = x[1] - x[0], y[1] - y[0]
        Nx, Ny = len(x), len(y)
        n = Nx * Ny
        for j in range(Ny):
            add_line(np.arange(Nx) + Nx * j,
                     *_line_stencil(x, dx, lambda xf, yj=y[j]: vx(xf, yj), D))
        for i in range(Nx):
            add_line(i + Nx * np.arange(Ny),
                     *_line_stencil(y, dy, lambda yf, xi=x[i]: vy(xi, yf), D))
        ii = np.tile(np.arange(Nx), Ny)
        jj = np.repeat(np.arange(Ny), Nx)
        low_x_ok = np.ones(n, dtype=bool) if axis_mirror else ii > 0
        interior = low_x_ok & (ii < Nx - 1) & (jj > 0) & (jj < Ny - 1)

    L_op = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n, n)).tocsc()

    # Discrete mass conservation: each column of the reflecting operator sums to zero
    col_err = np.abs(np.asarray(L_op.sum(axis=0))).max()
    scale = np.abs(L_op.diagonal()).max()
    assert col_err < 1e-10 * scale, f"reflecting generator loses mass, max col sum {col_err:.2e}"

    if bc_left == bc_right == "reflecting":
        return L_op, np.ones(n, dtype=bool)
    return L_op.tocsr()[interior][:, interior].tocsc(), interior


def restrict_generator(L_op, mask, bc):
    """Restrict a reflecting tensor-grid generator to the cells where mask is True, so the
    mask edge becomes the domain boundary.

    "absorbing": plain restriction. Flux out through an edge face leaves the system, which
    is the same as p = 0 at the centre of the first dropped cell.
    "reflecting": the lost outflow is put back on the diagonal, so each edge face carries
    zero flux and the columns again sum to zero."""
    L_r = L_op.tocsr()[mask][:, mask].tocsc()
    if bc == "reflecting":
        L_r = (L_r - diags(np.asarray(L_r.sum(axis=0)).ravel())).tocsc()
    elif bc != "absorbing":
        raise ValueError(f"unknown bc {bc!r}")
    return L_r


def make_cn_stepper(L_op, dt):
    """One Crank-Nicolson step (I - dt/2 L) P^{n+1} = (I + dt/2 L) P^n. The left side is
    factorised once, so each step is one sparse product and two triangular solves."""
    n = L_op.shape[0]
    lu = splu((identity(n, format="csc") - 0.5 * dt * L_op).tocsc())

    def step(P):
        return lu.solve(P + 0.5 * dt * (L_op @ P))

    return step


def run_loading(L_op, p_init, dt, n_steps, in_R, dV, snap_steps=()):
    """Crank-Nicolson time stepping of a reflecting problem from p_init.

    Returns (t, N, max_mass_error, snaps): the loaded fraction N(t) = mass inside in_R
    after each step, the largest drift of the total mass from 1, and copies of p at the
    requested step numbers as (step, p) pairs."""
    step = make_cn_stepper(L_op, dt)
    snap_steps = set(snap_steps)
    p = p_init / (p_init.sum() * dV)
    t = dt * np.arange(1, n_steps + 1)
    N = np.empty(n_steps)
    mass_err = 0.0
    snaps = []
    for i in range(n_steps):
        p = step(p)
        N[i] = p[in_R].sum() * dV
        mass_err = max(mass_err, abs(p.sum() * dV - 1.0))
        if i + 1 in snap_steps:
            snaps.append((i + 1, p.copy()))
    return t, N, mass_err, snaps


def resolvent_mfpt(L_abs, p0, dV):
    """Mean escape time tau = int_0^inf S(t) dt with S(t) = sum(exp(L t) p0) dV, which
    equals -1^T L^{-1} p0 dV: one sparse linear solve."""
    return spsolve(L_abs, -p0).sum() * dV


def backward_mfpt(L_abs):
    """Discrete backward-Kolmogorov escape-time field, the solution of L^T T = -1.

    Averaging T over p0 gives (L^{-T} 1)^T p0 = 1^T L^{-1} p0, so this route returns the
    resolvent value exactly (up to round-off); it is a check on the linear algebra, not
    an independent estimate."""
    return spsolve(L_abs.T.tocsc(), -np.ones(L_abs.shape[0]))


def leading_mode(L_abs, p0, dV):
    """Slowest decay rate lam1 of the absorbing generator and the weight c1 of the start
    p0 on that mode. The survival curve tends to c1 exp(-lam1 t), so tau ~ c1 / lam1,
    which differs from the resolvent value only by the contribution of faster modes."""
    lam, psi = eigs(L_abs, k=1, sigma=0.0, which="LM")
    _, phi = eigs(L_abs.T, k=1, sigma=0.0, which="LM")
    lam1 = -lam[0].real
    psi1 = psi[:, 0].real     # right eigenvector: the quasi-stationary density
    phi1 = phi[:, 0].real     # left eigenvector: weights the initial condition
    c1 = (phi1 @ p0) / (phi1 @ psi1) * psi1.sum() * dV
    return lam1, c1


def reflecting_steady_state(L_op, dV):
    """Null vector of the reflecting generator, normalised to sum * dV = 1, found by
    replacing one row with the normalisation constraint."""
    n = L_op.shape[0]
    Lmat = L_op.tolil()
    Lmat[0, :] = dV
    rhs = np.zeros(n)
    rhs[0] = 1.0
    return spsolve(Lmat.tocsc(), rhs)


def mfpt_quadrature(x, phi, D):
    """Mean escape time for 1D overdamped diffusion on [x[0], x[-1]] with both ends
    absorbing, in the effective potential F = -kB T ln phi.

    The backward equation D (phi T')' = -phi with T = 0 at both ends integrates twice to

        T(x) = C K(x) - J(x) / D,   K = int 1/phi,   I = int phi,   J = int I/phi,
        C = J(x_end) / (D K(x_end)),

    evaluated with the trapezoid rule. Returns (T_profile, tau), where tau is T averaged
    over the start density phi / int(phi)."""
    K = cumulative_trapezoid(1.0 / phi, x, initial=0.0)
    I_cum = cumulative_trapezoid(phi, x, initial=0.0)
    J = cumulative_trapezoid(I_cum / phi, x, initial=0.0)
    T_prof = (J[-1] / (D * K[-1])) * K - J / D
    tau = np.trapezoid(T_prof * phi, x) / np.trapezoid(phi, x)
    return T_prof, tau


def symmetrized_modes(L_op, pi_weights, k, sigma):
    """Eigenpairs of the generator through the detailed-balance symmetrisation
    H = Pi^{-1/2} L Pi^{1/2}, Pi = diag(pi). Returns (lam, vecs, s) with lam = -eig in
    ascending order; right eigenvectors of L are s[:, None] * vecs. Valid only for a
    gradient drift, where pi is the reflecting steady state."""
    s = np.sqrt(pi_weights)
    H = (diags(1.0 / s) @ L_op @ diags(s)).tocsc()
    H = 0.5 * (H + H.T)     # remove the O(dx^2) asymmetry from the face-Peclet rule
    vals, vecs = eigsh(H, k=k, sigma=sigma)
    lam = -vals
    order = np.argsort(lam)
    return lam[order], vecs[:, order], s


def survival_expansion(L_int, pi_int, p0_int, dV, k=40):
    """Mode rates lam_m and weights c_m with S(t) = sum_m c_m exp(-lam_m t)."""
    lam, vecs, s = symmetrized_modes(L_int, pi_int, k, sigma=0.0)
    coeff = vecs.T @ (p0_int / s)                 # expansion coefficients of p0
    mass = (vecs * s[:, None]).sum(axis=0) * dV   # integral of each mode
    return lam, coeff * mass
