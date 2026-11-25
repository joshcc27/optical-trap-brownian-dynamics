"""Fast checks of the finite-volume generator and the solvers built on it."""

import numpy as np
import pytest

from trapsim.fokker_planck import (
    backward_mfpt,
    boltzmann,
    chang_cooper_generator,
    make_cn_stepper,
    mfpt_quadrature,
    reflecting_steady_state,
    resolvent_mfpt,
    restrict_generator,
)
from trapsim.params import DEPTH_KT, D, L, beta
from trapsim.traps import gaussian_trap_1d, make_beam_case


def steady_state_error(Nx):
    trap = gaussian_trap_1d(Nx=Nx, depth_kT=DEPTH_KT)
    L_op, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
    p_ss = reflecting_steady_state(L_op, trap.dV)
    p_b = boltzmann(trap.U_grid, beta, trap.dV)
    return np.abs(p_ss - p_b).sum() / p_b.sum()


def test_boltzmann_steady_state_is_second_order():
    """The discrete steady state approaches exp(-beta U) with error O(dx^2)."""
    e_coarse, e_fine = steady_state_error(101), steady_state_error(201)
    assert e_coarse < 2e-2
    assert np.log2(e_coarse / e_fine) == pytest.approx(2.0, abs=0.1)


def test_mfpt_quadrature_free_diffusion():
    """Free diffusion on [-L, L] with absorbing ends: T(x) = (L^2 - x^2) / (2D), and the
    average over a uniform start is L^2 / (3D)."""
    x = np.linspace(-L, L, 2001)
    T_prof, tau = mfpt_quadrature(x, np.ones_like(x), D)
    np.testing.assert_allclose(T_prof, (L**2 - x**2) / (2 * D), rtol=0, atol=1e-6 * L**2 / D)
    assert tau == pytest.approx(L**2 / (3 * D), rel=1e-6)


def test_resolvent_free_diffusion():
    """With zero drift the grid resolvent reproduces L^2 / (3D) to O(dx^2)."""
    x = np.linspace(-L, L, 401)
    dx = x[1] - x[0]
    L_abs, interior = chang_cooper_generator((x,), (np.zeros_like,), D, "absorbing")
    p0 = np.full(interior.sum(), 1.0 / (2 * L))   # uniform; the wall nodes have T = 0
    assert resolvent_mfpt(L_abs, p0, dx) == pytest.approx(L**2 / (3 * D), rel=1e-3)


def test_backward_equals_resolvent():
    """1^T L^-1 p0 = (L^-T 1)^T p0, so the two grid read-outs agree to round-off."""
    trap = gaussian_trap_1d(Nx=201, depth_kT=4.0)
    L_abs, interior = chang_cooper_generator(trap.grids, trap.v_funcs, D, "absorbing")
    p0 = boltzmann(trap.U_grid, beta, trap.dV)[interior]
    tau_back = (backward_mfpt(L_abs) * p0).sum() * trap.dV
    assert tau_back == pytest.approx(resolvent_mfpt(L_abs, p0, trap.dV), rel=1e-10)


@pytest.mark.parametrize("ndim", [1, 2])
def test_reflecting_generator_conserves_probability(ndim):
    """Columns of the reflecting generator sum to zero, and Crank-Nicolson keeps mass."""
    if ndim == 1:
        trap = gaussian_trap_1d(Nx=101, depth_kT=DEPTH_KT, v_push=1e-4)
        L_op, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
    else:
        case = make_beam_case(DEPTH_KT, Nrho=21, Nz=41)
        trap = case.trap
        L_full, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
        L_op = restrict_generator(L_full, case.mask, "reflecting")
    col = np.abs(np.asarray(L_op.sum(axis=0))).max()
    assert col < 1e-10 * np.abs(L_op.diagonal()).max()
    p = np.random.default_rng(0).random(L_op.shape[0])
    p /= p.sum() * trap.dV
    step = make_cn_stepper(L_op, dt=1e-5)
    for _ in range(50):
        p = step(p)
    assert p.sum() * trap.dV == pytest.approx(1.0, abs=1e-10)


def test_absorbing_cylindrical_generator_keeps_axis():
    """On a (rho, z) grid the axis is a mirror: with axis_mirror=True the cells next to
    it stay in the domain and lose no probability through the axis face."""
    case = make_beam_case(DEPTH_KT, Nrho=21, Nz=41)
    trap = case.trap
    Nrho, Nz = len(trap.grids[0]), len(trap.grids[1])
    L_abs, interior = chang_cooper_generator(trap.grids, trap.v_funcs, D, "absorbing",
                                             axis_mirror=trap.axis_mirror)
    ii = np.tile(np.arange(Nrho), Nz)
    jj = np.repeat(np.arange(Nz), Nrho)
    assert interior[(ii == 0) & (jj > 0) & (jj < Nz - 1)].all()
    assert not interior[ii == Nrho - 1].any()
    assert not interior[(jj == 0) | (jj == Nz - 1)].any()

    # An axis cell away from the other walls has only kept neighbours, so its column
    # still sums to zero: no probability leaves through the axis.
    kept_index = np.cumsum(interior) - 1
    k_axis = kept_index[(ii == 0) & (jj == Nz // 2)][0]
    col_sums = np.asarray(L_abs.sum(axis=0)).ravel()
    assert abs(col_sums[k_axis]) < 1e-10 * abs(L_abs.diagonal()).max()

    # Without the flag the axis ring is dropped (the plain Cartesian behaviour)
    _, interior_cart = chang_cooper_generator(trap.grids, trap.v_funcs, D, "absorbing")
    assert not interior_cart[ii == 0].any()


def test_axis_mirror_rejected_in_1d():
    trap = gaussian_trap_1d(Nx=11, depth_kT=DEPTH_KT)
    with pytest.raises(ValueError):
        chang_cooper_generator(trap.grids, trap.v_funcs, D, "absorbing", axis_mirror=True)
