"""Loading in 3D.

Particles start uniformly distributed over the closed cylinder rho < L, |z| < Lz around
the focus of a Gaussian beam, with a constant axial stand-in force F_z = kB T / Lz on top
of the gradient force. The script measures how quickly the fraction inside the trap
region (the inside of the U_beam = -kB T equipotential) approaches its steady-state value.

The finite-volume route solves for the density per unit rho and z, q = 2 pi rho P, on
the (rho, z) half-plane, which is exact because the trap is symmetric about the beam
axis. The particle route integrates Cartesian 3D trajectories with the same force field
and the same wall positions.

Loading here has two stages (fast capture near the focus, slow filling from the far
parts of the cylinder), so a single exponential fits poorly. The integral relaxation
time tau_area = int (N_inf - N) dt / (N_inf - N(0)) is used instead. Each route uses its
own N(0) and its own N_inf. The particle numbers carry bootstrap standard errors.

Writes figures/loading_curve_beam.png and figures/density_beam_snapshots.png.
"""

import time

import numpy as np

from trapsim.fokker_planck import (
    boltzmann,
    chang_cooper_generator,
    reflecting_steady_state,
    restrict_generator,
    run_loading,
)
from trapsim.langevin import reflect_cylinder, simulate_loading
from trapsim.params import DEPTH_KT, D, L, Lz, T, beta, kB, tau_relax, w0
from trapsim.plotting import (
    BASELINE,
    C_BEAM,
    C_FP,
    C_SDE,
    SECONDARY,
    save_fig,
    seq_cmap,
    setup_figures,
)
from trapsim.stats import area_relaxation_time, resampled_curves, tail_mean
from trapsim.traps import TRAP_EDGE_KT, make_beam_case

MASS_TOL = 1e-8
TAIL_FRAC = 0.25  # particle steady state: mean of the last quarter of the run
N_BOOT = 300
K_SE = 3.0
# Largest allowed pointwise gap between the two loading curves, in binomial standard
# errors of the particle curve. The maximum of ~1000 correlated standard normal values
# rarely exceeds 4, so a gap above 5 points to a real disagreement.
K_CURVE = 5.0


def main():
    t_start = time.perf_counter()
    case = make_beam_case(DEPTH_KT)
    trap, mask = case.trap, case.mask
    dV = trap.dV
    rho_m, z_m = case.nodes[:, 0], case.nodes[:, 1]
    in_R = case.in_trap_region_grid()
    t_diff_z = Lz**2 / (2.0 * D)  # diffusion time along the long axis
    t_final = 6.0 * t_diff_z

    # Finite-volume route on the cylinder, zero-flux walls, Crank-Nicolson stepping
    dt = tau_relax / 10.0
    L_full, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
    L_cyl = restrict_generator(L_full, mask, "reflecting")
    p_ss = reflecting_steady_state(L_cyl, dV)
    w_boltz = boltzmann(trap.U_grid[mask], beta, dV)
    rel_l1_boltz = np.abs(p_ss - w_boltz).sum() / w_boltz.sum()
    N_inf_fp = p_ss[in_R].sum() * dV
    z_mean_fp = (z_m * p_ss).sum() * dV

    p_init = rho_m / (rho_m.sum() * dV)  # uniform in 3D volume means q ~ rho
    snap_times = (0.5e-3, 5e-3, 30e-3, 150e-3)
    snap_steps = {max(1, int(ts / dt)): ts for ts in snap_times}
    t_fp, N_fp, mass_err, snaps = run_loading(
        L_cyl, p_init, dt, int(t_final / dt), in_R, dV, snap_steps
    )
    assert mass_err < MASS_TOL, f"FP mass not conserved: max |sum(p) dV - 1| = {mass_err:.2e}"
    t_fp = np.concatenate([[0.0], t_fp])
    N_fp = np.concatenate([[p_init[in_R].sum() * dV], N_fp])
    tau_area_fp = area_relaxation_time(t_fp, N_fp, N_inf_fp)

    # Particle route: Cartesian 3D, uniform start in the same cylinder
    M = 10000
    dt_sde = tau_relax / 40.0
    n_steps_sde = int(t_final / dt_sde)
    R, Zw = case.rho_reflect, case.z_reflect
    rng = np.random.default_rng(42)
    r0 = R * np.sqrt(rng.uniform(0.0, 1.0, M))
    az0 = rng.uniform(0.0, 2.0 * np.pi, M)
    X0 = np.stack([r0 * np.cos(az0), r0 * np.sin(az0), rng.uniform(-Zw, Zw, M)], axis=1)
    t_sde, inside, X_end = simulate_loading(
        X0,
        trap.sde_drift,
        D,
        dt_sde,
        n_steps_sde,
        fold=lambda X: reflect_cylinder(X, R, Zw),
        in_region=case.in_trap_region,
        rng=rng,
        record_every=max(1, n_steps_sde // 1000),
    )
    N_sde = inside.mean(axis=1)

    def particle_stats(N):
        N_inf = tail_mean(N, TAIL_FRAC)
        return N_inf, area_relaxation_time(t_sde, N, N_inf)

    N_inf_sde, tau_area_sde = particle_stats(N_sde)
    boot = np.array(
        [particle_stats(Nb) for Nb in resampled_curves(inside, N_BOOT, np.random.default_rng(7))]
    )
    se_N, se_area = boot.std(axis=0, ddof=1)
    z_mean_sde = X_end[:, 2].mean()
    se_z = X_end[:, 2].std(ddof=1) / np.sqrt(M)

    sigma_curve = np.sqrt(np.maximum(N_sde * (1.0 - N_sde), 1e-12) / M)
    gap = np.abs(np.interp(t_sde, t_fp, N_fp) - N_sde)[1:] / sigma_curve[1:]

    z_N = abs(N_inf_sde - N_inf_fp) / se_N
    z_area = abs(tau_area_sde - tau_area_fp) / se_area
    z_z = abs(z_mean_sde - z_mean_fp) / se_z

    print("=== Loading into the 3D Gaussian-beam trap (constant axial stand-in force) ===")
    print(f"  depth            = {DEPTH_KT:.1f} kT")
    print(
        f"  w0               = {w0 * 1e9:.1f} nm,  zR = {case.zR * 1e9:.1f} nm "
        f"({case.zR / w0:.2f} w0)"
    )
    print(
        f"  F_z              = {case.F_z * 1e15:.2f} fN  "
        f"({case.F_z * Lz / (kB * T):.2f} kT of work over Lz)"
    )
    print(
        f"  walls (reflecting faces of the grid): rho = {R * 1e9:.1f} nm, "
        f"|z| = {Zw * 1e9:.1f} nm  (L = {L * 1e9:.0f}, Lz = {Lz * 1e9:.0f})"
    )
    print(f"  cylinder cells   = {mask.sum()} of {len(mask)} grid cells")
    print(f"  steady state vs Boltzmann, rel. L1 = {rel_l1_boltz:.1e}")
    print()
    print(f"  N_inf (FP)       = {N_inf_fp:.4f}")
    print(f"  N_inf (particles)= {N_inf_sde:.4f} +- {se_N:.4f}   ({z_N:.1f} SE)")
    print(f"  <z> (FP)         = {z_mean_fp * 1e9:.1f} nm")
    print(f"  <z> (particles)  = {z_mean_sde * 1e9:.1f} +- {se_z * 1e9:.1f} nm   ({z_z:.1f} SE)")
    print(f"  tau_area (FP)    = {tau_area_fp * 1e3:.2f} ms")
    print(
        f"  tau_area (particles) = {tau_area_sde * 1e3:.2f} +- {se_area * 1e3:.2f} ms  "
        f"(95% CI {(tau_area_sde - 1.96 * se_area) * 1e3:.1f} to "
        f"{(tau_area_sde + 1.96 * se_area) * 1e3:.1f};  {z_area:.1f} SE)"
    )
    print(
        f"  largest pointwise curve gap = {gap.max():.1f} binomial SE (median {np.median(gap):.1f})"
    )
    print("  (standard errors: bootstrap over particles, sampling noise only)")

    assert rel_l1_boltz < 1e-2, f"steady state and Boltzmann differ, rel. L1 = {rel_l1_boltz:.2e}"
    assert z_N < K_SE, f"FP and particle N_inf differ by {z_N:.1f} SE"
    assert z_z < K_SE, f"FP and particle <z> differ by {z_z:.1f} SE"
    assert z_area < K_SE, f"FP and particle tau_area differ by {z_area:.1f} SE"
    assert gap.max() < K_CURVE, f"loading curves differ by up to {gap.max():.1f} SE"

    plt = setup_figures()
    from matplotlib.colors import LogNorm

    # Loaded fraction N(t) from both routes
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    every = max(1, len(t_sde) // 240)
    ax.plot(
        t_sde[::every] * 1e3,
        N_sde[::every],
        "o",
        color=C_SDE,
        ms=3.2,
        alpha=0.5,
        mew=0,
        label="Langevin ensemble (3D)",
    )
    ax.plot(t_fp * 1e3, N_fp, color=C_FP, label="Fokker–Planck")
    ax.axhline(N_inf_fp, color=BASELINE, lw=0.9, ls=(0, (1, 2.5)))
    ax.text(
        0.985,
        0.96,
        rf"$\tau_{{\mathrm{{area}}}} = {tau_area_fp * 1e3:.1f}$ ms (FP)"
        "\n"
        rf"$\tau_{{\mathrm{{area}}}} = {tau_area_sde * 1e3:.1f} \pm {se_area * 1e3:.1f}$ ms "
        "(particles)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color=SECONDARY,
        fontsize=9.5,
        linespacing=1.4,
    )
    ax.set_ylim(0, 1.0)
    ax.set_xlim(0, t_sde[-1] * 1e3)
    ax.set_xlabel(r"time  $t$  (ms)")
    ax.set_ylabel(r"loaded fraction  $N(t)$")
    ax.legend(loc="lower right", handletextpad=0.6)
    save_fig(fig, "loading_curve_beam.png")

    # Density snapshots in the (rho, z) half-plane, blank outside the cylinder, with the
    # trap-region boundary on each panel
    Nrho = len(trap.grids[0])
    rho_c, z_c = trap.grids[0] * 1e6, trap.grids[1] * 1e6
    rho_edge = (trap.grids[0][-1] + 0.5 * trap.spacing[0]) * 1e6
    z_edge = (trap.grids[1][-1] + 0.5 * trap.spacing[1]) * 1e6
    well_grid = case.well_kT_grid().reshape(-1, Nrho)
    vals = np.concatenate([p for _, p in snaps])
    norm = LogNorm(vmin=np.percentile(vals[vals > 0], 2), vmax=vals.max())
    fig, axes = plt.subplots(
        1, len(snaps), figsize=(7.6, 4.7), sharey=True, constrained_layout=True
    )
    for ax, (step, p) in zip(axes, snaps, strict=True):
        full = np.full(len(mask), np.nan)
        full[mask] = p
        im = ax.imshow(
            full.reshape(-1, Nrho),
            origin="lower",
            cmap=seq_cmap(),
            norm=norm,
            extent=[0.0, rho_edge, -z_edge, z_edge],
            aspect="auto",
        )
        ax.contour(
            rho_c, z_c, well_grid, levels=[TRAP_EDGE_KT], colors=[C_BEAM], linewidths=1.1, alpha=0.9
        )
        ax.set_title(rf"$t = {snap_steps[step] * 1e3:g}$ ms", fontsize=10.5)
        ax.set_xlabel(r"$\rho$ ($\mu$m)")
        ax.set_xlim(0, rho_edge)
        ax.set_xticks([0, 1, 2])
        ax.grid(False)
    axes[0].set_ylabel(r"$z$ ($\mu$m, beam axis)")
    cb = fig.colorbar(
        im,
        ax=axes,
        shrink=0.9,
        pad=0.02,
        label=r"density per unit $\rho$ and $z$,  $q = 2\pi\rho P$  (m$^{-2}$)",
    )
    cb.outline.set_visible(False)
    save_fig(fig, "density_beam_snapshots.png")

    print(f"  runtime          = {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
