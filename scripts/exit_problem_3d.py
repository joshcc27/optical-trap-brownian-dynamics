"""Escape in 3D.

A particle starts from the Boltzmann steady state of the 3D trap (with the same constant
axial stand-in force as the loading script), and the cylinder walls are now absorbing.
The script computes the mean time until it first reaches a wall.

The depth is 4 kB T here rather than the 8 kB T used for loading, as in the report, to
keep the particle run short. Escape time rises steeply with depth, approaching the
Kramers exp(depth) scaling for deep wells. The script prints the grid values at 8 and
12 kB T for comparison. At 4 kB T the mean escape time is a few milliseconds, so 10^4
particles can be followed until every one has escaped and nothing is extrapolated.

Routes:
  * Finite volumes on the (rho, z) half-plane: the resolvent -1^T L^-1 p0, and the
    survival curve from Crank-Nicolson time stepping, integrated over time. Both use the
    same spatial discretisation, so their agreement checks the time integration only.
  * Cartesian 3D Langevin particles with walls at the same positions as the grid's
    absorbing walls and a Brownian-bridge crossing correction, with a bootstrap
    standard error.
  * A deep-trap analytic reference at 12 kB T (see pmf_axial_tau).

Writes figures/potential_beam.png and figures/survival_validation_beam.png (also docs/).
"""

import time

import numpy as np
from scipy.special import expi

from trapsim.fokker_planck import (
    boltzmann,
    chang_cooper_generator,
    make_cn_stepper,
    mfpt_quadrature,
    reflecting_steady_state,
    resolvent_mfpt,
    restrict_generator,
)
from trapsim.langevin import (
    WALL_SHIFT_COEFF,
    sample_cells,
    simulate_escape,
    wall_distance_cylinder,
)
from trapsim.params import DEPTH_KT, D, L, Lz, T, beta, kB, tau_relax, w0
from trapsim.plotting import C_EXACT, C_FP, C_SDE, SECONDARY, save_fig, seq_cmap, setup_figures
from trapsim.stats import bootstrap_escape, escape_time_estimate, summarise, survival_integral
from trapsim.traps import TRAP_EDGE_KT, make_beam_case

DEPTH_ESCAPE_KT = 4.0
DEPTH_DEEP_KT = 12.0
N_BOOT = 2000
K_SE = 3.0


def cylinder_generators(case):
    """Absorbing and reflecting generators on the cylinder, from one full-grid operator."""
    trap = case.trap
    L_full, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
    return (
        restrict_generator(L_full, case.mask, "absorbing"),
        restrict_generator(L_full, case.mask, "reflecting"),
    )


def grid_escape_time(case):
    """Resolvent escape time on the cylinder, starting from the Boltzmann density."""
    p0 = boltzmann(case.trap.U_grid[case.mask], beta, case.trap.dV)
    L_abs, _ = cylinder_generators(case)
    return resolvent_mfpt(L_abs, p0, case.trap.dV)


def pmf_axial_tau(case, Nz1d=4001):
    """Escape time from the axial potential of mean force, a deep-trap approximation.

    When the well is deep, escape happens almost entirely along the beam axis. If the
    transverse motion is assumed to equilibrate instantly, the transverse disk can be
    integrated out, leaving a 1D free energy F(z) = -kB T ln Z_perp(z) - F_z z, and the
    exact 1D quadrature applies. The disk integral has a closed form:

        Z_perp(z) = (pi / b) [Ei(a) - Ei(a exp(-b R^2))],  a = depth s(z),  b = 2 s(z) / w0^2,

    with s(z) = (w0 / w(z))^2 and R the radial wall. Because real transverse motion is
    only about 2 (zR/w0)^2 ~ 7.7 times faster than axial motion, the reference should
    come out above the full 2D result by a modest amount."""
    R, Zw = case.rho_absorb, case.z_absorb
    z = np.linspace(-Zw, Zw, Nz1d)
    s = 1.0 / (1.0 + (z / case.zR) ** 2)
    a = case.depth_kT * s
    b = 2.0 * s / w0**2
    Z_perp = (np.pi / b) * (expi(a) - expi(a * np.exp(-b * R**2)))
    F = -case.F_z * z - kB * T * np.log(Z_perp)
    _, tau = mfpt_quadrature(z, np.exp(-beta * (F - F.min())), D)
    return tau


def main():
    t_start = time.perf_counter()
    case = make_beam_case(DEPTH_ESCAPE_KT)
    trap, mask = case.trap, case.mask
    dV = trap.dV
    L_abs, L_ref = cylinder_generators(case)

    p_ss = reflecting_steady_state(L_ref, dV)
    p0 = boltzmann(trap.U_grid[mask], beta, dV)
    rel_l1_boltz = np.abs(p_ss - p0).sum() / p0.sum()

    tau_res = resolvent_mfpt(L_abs, p0, dV)

    # Survival curve by Crank-Nicolson stepping, integrated with an exponential tail
    dt_S = tau_relax / 10.0
    n_S = int(6.0 * tau_res / dt_S)
    step = make_cn_stepper(L_abs, dt_S)
    p = p0.copy()
    t_curve = dt_S * np.arange(1, n_S + 1)
    S_curve = np.empty(n_S)
    for i in range(n_S):
        p = step(p)
        S_curve[i] = p.sum() * dV
    tau_step, extrap_step = survival_integral(t_curve, S_curve)

    # Particles in Cartesian 3D, absorbed at the grid's absorbing-wall positions
    M = 10000
    dt_sde = tau_relax / 20.0
    t_max = 40.0 * tau_res  # long enough for every particle to escape
    rng = np.random.default_rng(42)
    w_full = np.zeros(len(trap.nodes))
    w_full[mask] = p0 * dV
    RZ = sample_cells(rng, M, w_full / w_full.sum(), trap)
    az = rng.uniform(0.0, 2.0 * np.pi, M)
    X0 = np.stack([RZ[:, 0] * np.cos(az), RZ[:, 0] * np.sin(az), RZ[:, 1]], axis=1)
    walls = wall_distance_cylinder(case.rho_absorb, case.z_absorb)
    times = simulate_escape(X0, trap.sde_drift, D, dt_sde, t_max, walls, rng)
    tau_sde, extrap_sde = escape_time_estimate(times, t_max)
    se_sde, (ci_lo, ci_hi) = summarise(
        bootstrap_escape(times, t_max, N_BOOT, np.random.default_rng(7))
    )
    shift = WALL_SHIFT_COEFF * np.sqrt(2.0 * D * dt_sde)

    rel_step = abs(tau_step - tau_res) / tau_res
    z_sde = abs(tau_sde - tau_res) / se_sde

    print("=== Escape from the 3D Gaussian-beam trap (constant axial stand-in force) ===")
    print(f"  depth          = {DEPTH_ESCAPE_KT:.1f} kT")
    print(f"  w0             = {w0 * 1e9:.1f} nm,  zR = {case.zR * 1e9:.1f} nm")
    print(
        f"  F_z            = {case.F_z * 1e15:.2f} fN  "
        f"({case.F_z * Lz / (kB * T):.2f} kT of work over Lz)"
    )
    print(
        f"  absorbing walls (first cells outside the cylinder): rho = "
        f"{case.rho_absorb * 1e9:.1f} nm, |z| = {case.z_absorb * 1e9:.1f} nm "
        f"(L = {L * 1e9:.0f}, Lz = {Lz * 1e9:.0f})"
    )
    print(f"  cylinder cells = {mask.sum()} of {len(mask)} grid cells")
    print(f"  steady state vs Boltzmann, rel. L1 = {rel_l1_boltz:.1e}")
    print()
    print("  Finite volumes (one spatial discretisation, two time integrations)")
    print(f"    resolvent  -1^T L^-1 p0          {tau_res * 1e3:8.3f} ms")
    print(
        f"    time-stepped survival integral   {tau_step * 1e3:8.3f} ms  "
        f"({extrap_step:.1%} extrapolated tail)"
    )
    print("  Particles (independent of the grid)")
    print(
        f"    Langevin ensemble                {tau_sde * 1e3:8.3f} +- {se_sde * 1e3:.3f} ms  "
        f"(95% CI {ci_lo * 1e3:.3f} to {ci_hi * 1e3:.3f})"
    )
    print(
        f"    M = {M}, {np.isfinite(times).sum()} escapes by {t_max * 1e3:.0f} ms, "
        f"{extrap_sde:.0%} extrapolated; Brownian-bridge wall correction "
        f"(uncorrected wall shift would be ~{shift * 1e9:.0f} nm)"
    )
    print(
        f"  time stepping vs resolvent: {rel_step:.1e} relative;  "
        f"particles vs resolvent: {z_sde:.1f} SE ({tau_sde / tau_res - 1:+.1%})"
    )
    print()

    assert rel_l1_boltz < 1e-2, f"steady state and Boltzmann differ, rel. L1 = {rel_l1_boltz:.2e}"
    assert rel_step < 1e-2, f"time-stepped survival and resolvent differ by {rel_step:.1%}"
    assert z_sde < K_SE, f"particles and resolvent differ by {z_sde:.1f} SE"

    # Grid value at the loading depth, for comparison
    tau_res_8 = grid_escape_time(make_beam_case(DEPTH_KT))
    print(
        f"  For comparison, the grid escape time at 8 kT is {tau_res_8 * 1e3:.1f} ms "
        f"({tau_res_8 / tau_res:.1f} times the 4 kT value)"
    )
    print()

    # Deep-trap reference: full 2D resolvent against the axial PMF quadrature
    case_d = make_beam_case(DEPTH_DEEP_KT)
    tau_res_deep = grid_escape_time(case_d)
    tau_pmf_deep = pmf_axial_tau(case_d)
    rel_pmf = tau_pmf_deep / tau_res_deep - 1.0

    print(f"  Deep-trap reference (depth {DEPTH_DEEP_KT:.0f} kT)")
    print(f"    2D resolvent                     {tau_res_deep * 1e3:8.1f} ms")
    print(
        f"    axial PMF quadrature             {tau_pmf_deep * 1e3:8.1f} ms  "
        f"({rel_pmf:+.1%}; expected above, since it assumes instant transverse relaxation)"
    )
    print()
    assert 0.0 < rel_pmf < 0.30, f"axial PMF reference off by {rel_pmf:+.1%} (expected 0 to +30%)"

    plt = setup_figures()
    Nrho = len(trap.grids[0])
    rho_c, z_c = trap.grids[0] * 1e6, trap.grids[1] * 1e6

    # The tilted beam potential in units of kB T, with the trap-region boundary
    U_phys = case.tilted_well_kT_grid().reshape(-1, Nrho)
    fig, ax = plt.subplots(figsize=(4.3, 5.0))
    levels = np.linspace(-DEPTH_ESCAPE_KT, 0.0, 17)
    cf = ax.contourf(rho_c, z_c, U_phys, levels=levels, cmap=seq_cmap().reversed())
    ax.contour(
        rho_c, z_c, U_phys, levels=[-3, -2, -0.3], colors="white", linewidths=0.6, alpha=0.55
    )
    ax.contour(rho_c, z_c, U_phys, levels=[TRAP_EDGE_KT], colors=[C_EXACT], linewidths=1.8)
    for zr in (case.zR, -case.zR):
        ax.axhline(zr * 1e6, color="white", lw=0.9, ls=(0, (4, 3)), alpha=0.85)
    ax.text(1.28, case.zR * 1e6, r"$z_R$", color="white", fontsize=10, va="bottom", ha="right")
    ax.plot([], [], color=C_EXACT, lw=1.8, label=r"trap edge  $U=-k_BT$")
    ax.set_xlim(0, 1.35)
    ax.set_ylim(-2.6, 2.6)
    ax.grid(False)
    ax.set_xlabel(r"$\rho$ ($\mu$m)")
    ax.set_ylabel(r"$z$ ($\mu$m, beam axis)")
    ax.legend(loc="upper right", handletextpad=0.6)
    cb = fig.colorbar(cf, ax=ax, shrink=0.9, pad=0.03, ticks=range(-int(DEPTH_ESCAPE_KT), 1))
    cb.set_label(r"potential  $U / k_B T$")
    cb.outline.set_visible(False)
    save_fig(fig, "potential_beam.png")

    # Survival: time-stepped grid solve against the particle ensemble
    t_emp = np.linspace(0.0, t_curve[-1], 600)
    S_emp = (times[None, :] > t_emp[:, None]).mean(axis=1)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.semilogy(
        t_emp * 1e3,
        S_emp,
        color=C_SDE,
        lw=1.5,
        drawstyle="steps-post",
        label=f"Langevin ensemble (3D, M = {M})",
    )
    ax.semilogy(
        np.concatenate([[0.0], t_curve]) * 1e3,
        np.concatenate([[1.0], S_curve]),
        color=C_FP,
        lw=2.2,
        label="Fokker–Planck (time-stepped)",
    )
    ax.set_ylim(1e-3, 1.4)
    ax.set_xlim(0, t_curve[-1] * 1e3)
    ax.set_xlabel(r"time  $t$  (ms)")
    ax.set_ylabel(r"survival probability  $S(t)$")
    ax.text(
        0.035,
        0.11,
        rf"$\tau_{{\mathrm{{exit}}}} = {tau_res * 1e3:.2f}$ ms (FP)"
        "\n"
        rf"$\tau_{{\mathrm{{exit}}}} = {tau_sde * 1e3:.2f} \pm {se_sde * 1e3:.2f}$ ms "
        "(particles)",
        transform=ax.transAxes,
        fontsize=9.5,
        color=SECONDARY,
        va="bottom",
        linespacing=1.4,
    )
    ax.legend(loc="upper right", handletextpad=0.6)
    save_fig(fig, "survival_validation_beam.png", readme=True)

    print(f"  runtime        = {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
