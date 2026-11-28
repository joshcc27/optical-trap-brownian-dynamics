"""Loading in 1D.

Particles start uniformly distributed over the closed box [-L, L] (reflecting walls) with
the trap at the centre. The script measures how quickly the fraction N(t) inside the
trap region |x| < w0 approaches its steady-state value, and what that value is.

There are two routes, a Crank-Nicolson finite-volume solve of the Fokker-Planck equation
and an ensemble of Langevin trajectories. Each route fits a single-exponential time
constant to its own curve, using its own steady-state value. The particle numbers carry
bootstrap standard errors, and the asserts compare the routes in units of that error.

Writes figures/loading_curve_1d.png (also docs/) and figures/density_relaxation_1d.png.
"""

import time

import numpy as np

from trapsim.fokker_planck import boltzmann, chang_cooper_generator, run_loading
from trapsim.langevin import reflect, simulate_loading
from trapsim.params import DEPTH_KT, D, L, beta, gamma, t_diff, tau_relax, w0
from trapsim.plotting import (
    BASELINE,
    C_EXACT,
    C_FP,
    C_SDE,
    SECONDARY,
    SEQ,
    save_fig,
    setup_figures,
)
from trapsim.stats import fit_exp, resampled_curves, tail_mean
from trapsim.traps import gaussian_trap_1d

MASS_TOL = 1e-8  # Crank-Nicolson mass-conservation tolerance
FP_FLOOR = 1e-4  # the grid curve has no sampling noise, so fit down to this residual
FLOOR_SIGMAS = 10.0  # particle fit stops at 10 binomial standard errors of N_inf
TAIL_FRAC = 1.0 / 3.0  # steady state taken as the mean of the last third of the run
N_BOOT = 300  # bootstrap resamples
K_SE = 3.0  # agreement tolerance, in standard errors


def particle_fit(t, N, M):
    """Time constant from a particle loading curve, using its own steady state.

    The residual N_inf - N carries binomial noise of about sqrt(N_inf (1 - N_inf) / M),
    so the fit stops once the residual falls to FLOOR_SIGMAS times that."""
    N_inf = tail_mean(N, TAIL_FRAC)
    floor = FLOOR_SIGMAS * np.sqrt(N_inf * (1.0 - N_inf) / M)
    tau, _ = fit_exp(t, N, N_inf, floor=floor)
    return tau, N_inf, floor


def main():
    t_start = time.perf_counter()
    trap = gaussian_trap_1d(Nx=1001, depth_kT=DEPTH_KT)
    dV = trap.dV
    in_R = np.abs(trap.nodes[:, 0]) < w0  # trap region on the grid
    t_final = 6.0 * t_diff

    # Finite-volume route: Chang-Cooper generator, Crank-Nicolson stepping
    dt = tau_relax / 50.0
    L_op, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
    snap_times = (1e-3, 3e-3, 8e-3, 20e-3, 50e-3)
    snap_steps = {max(1, int(ts / dt)): ts for ts in snap_times}
    p_init = np.ones(len(trap.U_grid))
    t_fp, N_fp, mass_err, snaps = run_loading(
        L_op, p_init, dt, int(t_final / dt), in_R, dV, snap_steps
    )
    assert mass_err < MASS_TOL, f"FP mass not conserved: max |sum(p) dV - 1| = {mass_err:.2e}"

    w_eq = boltzmann(trap.U_grid, beta, dV)
    N_inf_fp = w_eq[in_R].sum() * dV
    tau_fp, A_fp = fit_exp(t_fp, N_fp, N_inf_fp, floor=FP_FLOOR)

    # Particle route: Euler-Maruyama, uniform start, reflecting walls
    M = 10000
    dt_sde = tau_relax / 40.0
    n_steps_sde = int(t_final / dt_sde)
    rng = np.random.default_rng(42)
    X0 = rng.uniform(-L, L, (M, 1))
    t_sde, inside, _ = simulate_loading(
        X0,
        trap.sde_drift,
        D,
        dt_sde,
        n_steps_sde,
        fold=lambda X: reflect(X, -L, L),
        in_region=lambda X: np.abs(X[:, 0]) < w0,
        rng=rng,
        record_every=max(1, n_steps_sde // 1000),
    )
    N_sde = inside.mean(axis=1)
    tau_sde, N_inf_sde, floor_sde = particle_fit(t_sde, N_sde, M)

    boot = np.array(
        [
            particle_fit(t_sde, Nb, M)[:2]
            for Nb in resampled_curves(inside, N_BOOT, np.random.default_rng(7))
        ]
    )
    se_tau, se_N = boot.std(axis=0, ddof=1)

    print("=== Loading into a finite-depth Gaussian-beam trap (1D) ===")
    print(f"  depth            = {DEPTH_KT:.1f} kT")
    print(f"  w0               = {w0 * 1e9:.1f} nm,  L = {L * 1e9:.1f} nm ({L / w0:.1f} w0)")
    print(f"  gamma            = {gamma:.4e} kg/s,  D = {D:.4e} m^2/s")
    print(f"  tau_relax        = {tau_relax * 1e6:.2f} us  (gamma/kappa)")
    print(f"  t_diff           = {t_diff * 1e3:.2f} ms  (L^2/2D)")
    print()
    print(f"  N_inf (FP)       = {N_inf_fp:.4f}")
    print(f"  N_inf (particles)= {N_inf_sde:.4f} +- {se_N:.4f}  (M = {M})")
    print(f"  tau_load (FP)    = {tau_fp * 1e3:.3f} ms  (fit down to residual {FP_FLOOR:g})")
    ci_lo = tau_sde * 1e3 - 1.96 * se_tau * 1e3
    ci_hi = tau_sde * 1e3 + 1.96 * se_tau * 1e3
    print(
        f"  tau_load (particles) = {tau_sde * 1e3:.3f} +- {se_tau * 1e3:.3f} ms  "
        f"(95% CI {ci_lo:.2f} to {ci_hi:.2f}; fit down to residual {floor_sde:.4f})"
    )
    z_tau = abs(tau_sde - tau_fp) / se_tau
    z_N = abs(N_inf_sde - N_inf_fp) / se_N
    print(f"  difference       = {z_tau:.1f} SE (tau),  {z_N:.1f} SE (N_inf)")
    print("  (standard errors: bootstrap over particles, sampling noise only)")

    assert z_N < K_SE, f"FP and particle N_inf differ by {z_N:.1f} SE"
    assert z_tau < K_SE, f"FP and particle tau_load differ by {z_tau:.1f} SE"

    plt = setup_figures()

    # Loaded fraction N(t) from both routes, with the grid fit whose time constant is quoted
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    every = max(1, len(t_sde) // 240)
    ax.plot(
        t_sde[::every] * 1e3,
        N_sde[::every],
        "o",
        color=C_SDE,
        ms=3.4,
        alpha=0.5,
        mew=0,
        label="Langevin ensemble",
    )
    ax.plot(t_fp * 1e3, N_fp, color=C_FP, label="Fokker–Planck")
    ax.plot(
        t_fp * 1e3,
        N_inf_fp - A_fp * np.exp(-t_fp / tau_fp),
        "--",
        color=C_EXACT,
        lw=1.3,
        label="single-exponential fit",
    )
    ax.axhline(N_inf_fp, color=BASELINE, lw=0.9, ls=(0, (1, 2.5)))
    ax.set_ylim(0, 1.03)
    ax.set_xlim(0, t_sde[-1] * 1e3)
    ax.set_xlabel(r"time  $t$  (ms)")
    ax.set_ylabel(r"loaded fraction  $N(t)$")
    ax.text(
        0.985,
        0.52,
        rf"$\tau_{{\mathrm{{load}}}} = {tau_fp * 1e3:.2f}$ ms (FP)"
        "\n"
        rf"$\tau_{{\mathrm{{load}}}} = {tau_sde * 1e3:.2f} \pm {se_tau * 1e3:.2f}$ ms "
        "(particles)",
        transform=ax.transAxes,
        ha="right",
        va="center",
        color=SECONDARY,
        fontsize=9.5,
        linespacing=1.4,
    )
    ax.legend(loc="lower right", handletextpad=0.6)
    save_fig(fig, "loading_curve_1d.png", readme=True)

    # Density profile relaxing from the uniform start onto the Boltzmann peak
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    x_um = trap.grids[0] * 1e6
    profiles = [(0.0, p_init / (p_init.sum() * dV))] + [(snap_steps[s], p) for s, p in snaps]
    shades = [SEQ[i] for i in np.linspace(1, len(SEQ) - 1, len(profiles)).astype(int)]
    for (ts, ps), color in zip(profiles, shades, strict=True):
        ax.plot(x_um, ps * 1e-6, color=color, lw=1.9, label=rf"$t = {ts * 1e3:.0f}$ ms")
    ax.plot(x_um, w_eq * 1e-6, "--", color=C_EXACT, lw=1.4, label="Boltzmann")
    for s in (-1.0, 1.0):
        ax.axvline(s * w0 * 1e6, color=BASELINE, lw=0.9, ls=(0, (1, 2.5)))
    ax.text(
        w0 * 1e6,
        ax.get_ylim()[1],
        r"  trap edge $|x|=w_0$",
        color=SECONDARY,
        fontsize=8.5,
        ha="left",
        va="top",
    )
    ax.set_xlim(x_um[0], x_um[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"position  $x$  ($\mu$m)")
    ax.set_ylabel(r"density  $p(x,t)$  ($\mu$m$^{-1}$)")
    ax.legend(loc="upper left", ncol=1, handlelength=1.4, labelspacing=0.35)
    save_fig(fig, "density_relaxation_1d.png")

    print(f"  runtime          = {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
