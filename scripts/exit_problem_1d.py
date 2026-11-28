"""Escape in 1D.

A particle starts from the Boltzmann steady state of the loading problem, and the walls at
x = +-L are now absorbing. The script computes the mean time until it first reaches a
wall.

The routes, grouped by what they test:

  * Closed-form double quadrature of the backward equation (exact up to quadrature error).
  * One finite-volume discretisation, read three ways: the resolvent -1^T L^-1 p0, the
    backward solve L^T T = -1 averaged over p0, and the slowest-mode estimate c1/lam1.
    The first two are equal by the identity 1^T L^-1 p0 = (L^-T 1)^T p0, and the third
    differs only by the weight of the faster modes. They check the linear algebra and the
    single-mode picture. The quadrature checks the discretisation.
  * Langevin particles with a Brownian-bridge correction at the walls, reported with a
    bootstrap standard error and the fraction of the estimate that is extrapolated.

Writes figures/mfpt_profile_1d.png and figures/survival_modes_1d.png.
"""

import time

import numpy as np

from trapsim.fokker_planck import (
    backward_mfpt,
    boltzmann,
    chang_cooper_generator,
    leading_mode,
    mfpt_quadrature,
    reflecting_steady_state,
    resolvent_mfpt,
    survival_expansion,
)
from trapsim.langevin import WALL_SHIFT_COEFF, sample_cells, simulate_escape, wall_distance_box_1d
from trapsim.params import DEPTH_KT, D, L, beta, t_diff, tau_relax, w0
from trapsim.plotting import C_EXACT, C_FP, C_SDE, GRID, SECONDARY, save_fig, setup_figures
from trapsim.stats import bootstrap_escape, escape_time_estimate, summarise
from trapsim.traps import gaussian_trap_1d

N_BOOT = 2000
K_SE = 3.0


def quadrature_tau(half_width, Nx=1001):
    """Closed-form escape time for the 1D trap with absorbing walls at +-half_width."""
    trap = gaussian_trap_1d(Nx=Nx, depth_kT=DEPTH_KT, half_width=half_width)
    x = trap.grids[0]
    phi = np.exp(-beta * (trap.U_grid - trap.U_grid.min()))
    return x, mfpt_quadrature(x, phi, D)


def main():
    t_start = time.perf_counter()
    trap = gaussian_trap_1d(Nx=1001, depth_kT=DEPTH_KT)
    dV = trap.dV
    x, (T_quad, tau_quad) = quadrature_tau(L)

    # One finite-volume discretisation with absorbing walls
    L_abs, interior = chang_cooper_generator(trap.grids, trap.v_funcs, D, "absorbing")
    p0 = boltzmann(trap.U_grid, beta, dV)  # loading-problem steady state
    p0_int = p0[interior]  # wall nodes carry ~exp(-50) of the mass
    tau_res = resolvent_mfpt(L_abs, p0_int, dV)
    T_back = backward_mfpt(L_abs)
    tau_back = (T_back * p0_int).sum() * dV
    lam1, c1 = leading_mode(L_abs, p0_int, dV)

    L_ref, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
    p_ss = reflecting_steady_state(L_ref, dV)
    rel_l1_ss = np.abs(p_ss - p0).sum() / p0.sum()

    # Particles, started from the same density
    M = 2000
    dt_sde = tau_relax / 20.0
    t_max = 4.0  # about 1.3 mean escape times
    rng = np.random.default_rng(42)
    cell_prob = np.where(interior, p0 * dV, 0.0)
    X0 = sample_cells(rng, M, cell_prob / cell_prob.sum(), trap)
    times = simulate_escape(X0, trap.sde_drift, D, dt_sde, t_max, wall_distance_box_1d(L), rng)
    tau_sde, extrap = escape_time_estimate(times, t_max)
    se_sde, (ci_lo, ci_hi) = summarise(
        bootstrap_escape(times, t_max, N_BOOT, np.random.default_rng(7))
    )
    n_escaped = np.isfinite(times).sum()

    # The bias that end-of-step wall checking alone would cause. The wall moves out by
    # about 0.58 sqrt(2 D dt), and the quadrature can evaluate that directly.
    shift = WALL_SHIFT_COEFF * np.sqrt(2.0 * D * dt_sde)
    _, (_, tau_shifted) = quadrature_tau(L + shift)

    print("=== Escape from a finite-depth Gaussian-beam trap (1D, absorbing walls) ===")
    print(f"  depth          = {DEPTH_KT:.1f} kT")
    print(f"  w0             = {w0 * 1e9:.1f} nm,  L = {L * 1e9:.1f} nm ({L / w0:.1f} w0)")
    print(f"  tau_relax      = {tau_relax * 1e6:.2f} us,  t_diff = {t_diff * 1e3:.2f} ms")
    print()
    print("  Analytic")
    print(f"    closed-form quadrature          {tau_quad * 1e3:10.2f} ms")
    print("  Finite volumes (one discretisation, three read-outs; consistency checks)")
    print(f"    resolvent  -1^T L^-1 p0          {tau_res * 1e3:10.2f} ms")
    print(
        f"    backward solve, averaged over p0 {tau_back * 1e3:10.2f} ms  "
        "(equal to the resolvent by construction)"
    )
    print(
        f"    slowest mode c1/lam1             {c1 / lam1 * 1e3:10.2f} ms  "
        f"(c1 = {c1:.4f}, 1/lam1 = {1e3 / lam1:.2f} ms)"
    )
    print("  Particles (independent of the grid)")
    print(
        f"    Langevin ensemble                {tau_sde * 1e3:10.0f} +- {se_sde * 1e3:.0f} ms  "
        f"(95% CI {ci_lo * 1e3:.0f} to {ci_hi * 1e3:.0f})"
    )
    print(
        f"    M = {M}, simulated to {t_max:.1f} s, {n_escaped} escapes; "
        f"{extrap:.0%} of the estimate is the extrapolated exponential tail"
    )
    print(
        f"    wall checks include a Brownian-bridge correction; without it the wall would "
        f"sit ~{shift * 1e9:.0f} nm further out,"
    )
    print(
        f"    biasing tau by {tau_shifted / tau_quad - 1:+.2%} (quadrature with the shifted wall)"
    )
    print()
    rel_res_quad = abs(tau_res - tau_quad) / tau_quad
    rel_back_res = abs(tau_back - tau_res) / tau_res
    rel_mode_res = abs(c1 / lam1 - tau_res) / tau_res
    z_sde = abs(tau_sde - tau_res) / se_sde
    print(f"  grid vs quadrature: {rel_res_quad:.1e} relative;  particles vs grid: {z_sde:.1f} SE")
    print(f"  steady state vs Boltzmann, rel. L1 = {rel_l1_ss:.2e}")

    assert rel_res_quad < 1e-3, f"resolvent and quadrature differ by {rel_res_quad:.1e}"
    assert rel_back_res < 1e-8, f"backward solve and resolvent differ by {rel_back_res:.1e}"
    assert rel_mode_res < 1e-2, f"c1/lam1 and resolvent differ by {rel_mode_res:.1%}"
    assert z_sde < K_SE, f"particles and resolvent differ by {z_sde:.1f} SE"
    assert rel_l1_ss < 1e-2, f"steady state and Boltzmann differ, rel. L1 = {rel_l1_ss:.2e}"

    plt = setup_figures()

    # Escape-time field T(x): quadrature (line) with the backward solve (points) on top
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axvspan(-1, 1, color=GRID, lw=0)  # trap region |x| < w0
    ax.plot(x / w0, T_quad * 1e3, color=C_EXACT, lw=1.6, label="closed-form quadrature")
    ax.plot(
        x[interior][::40] / w0,
        T_back[::40] * 1e3,
        "o",
        color=C_FP,
        ms=4.2,
        mew=0,
        label="backward-equation grid solve",
    )
    ax.text(
        0.0,
        T_quad.max() * 1e3,
        "trap region",
        color=SECONDARY,
        fontsize=9,
        ha="center",
        va="bottom",
    )
    ax.set_xlim(x[0] / w0, x[-1] / w0)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"start position  $x / w_0$")
    ax.set_ylabel(r"mean escape time  $T$  (ms)")
    ax.legend(loc="lower center", handletextpad=0.6)
    save_fig(fig, "mfpt_profile_1d.png")

    # Survival curve: 40-mode expansion, slowest mode alone, and the particle ensemble
    lam_m, c_m = survival_expansion(L_abs, p_ss[interior], p0_int, dV)
    t_S = np.linspace(0.0, 4.5 / lam_m[0], 500)
    S = np.exp(-np.outer(t_S, lam_m)) @ c_m
    print(
        f"  survival modes: sum c/lam = {np.sum(c_m / lam_m) * 1e3:.2f} ms, S(0) = {c_m.sum():.4f}"
    )
    t_emp = np.linspace(0.0, t_max, 400)
    S_emp = (times[None, :] > t_emp[:, None]).mean(axis=1)

    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.semilogy(t_S * 1e3, S, color=C_FP, lw=2.4, label=rf"$S(t)$, {len(lam_m)}-mode expansion")
    ax.semilogy(
        t_S * 1e3,
        c_m[0] * np.exp(-lam_m[0] * t_S),
        "--",
        color=C_EXACT,
        lw=1.4,
        label=r"slowest mode  $c_1\, e^{-\lambda_1 t}$",
    )
    ax.semilogy(
        t_emp * 1e3,
        S_emp,
        color=C_SDE,
        lw=1.3,
        drawstyle="steps-post",
        label=f"Langevin ensemble (M = {M})",
    )
    ax.set_ylim(1e-3, 1.4)
    ax.set_xlim(0, t_S[-1] * 1e3)
    ax.set_xlabel(r"time  $t$  (ms)")
    ax.set_ylabel(r"survival probability  $S(t)$")
    ax.text(
        0.035,
        0.11,
        rf"$1/\lambda_1 = {1e3 / lam_m[0]:.0f}$ ms"
        "\n"
        rf"$c_1 = {c_m[0]:.3f}$",
        transform=ax.transAxes,
        fontsize=9.5,
        color=SECONDARY,
        va="bottom",
        linespacing=1.4,
    )
    ax.legend(loc="upper right", handletextpad=0.6)
    save_fig(fig, "survival_modes_1d.png")

    print(f"  runtime        = {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
