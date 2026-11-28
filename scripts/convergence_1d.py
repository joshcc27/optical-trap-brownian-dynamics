"""Grid and time-step refinement for the 1D trap.

1. Mean escape time from the finite-volume resolvent at five grid spacings, against the
   closed-form quadrature evaluated on a much finer grid (400 000 intervals).
2. Discrete reflecting steady state against the Boltzmann density at the same spacings.
3. Loaded fraction N(t = 5 ms) from Crank-Nicolson stepping at four time steps, against
   a run with a 16 times smaller step.

Each table reports the error and the observed order log2(e(h) / e(h/2)), which should be
near 2 for second-order schemes. Runs in under a second.
"""

import time

import numpy as np

from trapsim.fokker_planck import (
    boltzmann,
    chang_cooper_generator,
    mfpt_quadrature,
    reflecting_steady_state,
    resolvent_mfpt,
    run_loading,
)
from trapsim.params import DEPTH_KT, D, L, beta, tau_relax, w0
from trapsim.traps import gaussian_trap_1d


def orders(errors):
    """Observed orders between successive halvings."""
    e = np.asarray(errors)
    return np.log2(e[:-1] / e[1:])


def grid_study(intervals):
    ref = gaussian_trap_1d(Nx=400_001, depth_kT=DEPTH_KT)
    phi = np.exp(-beta * (ref.U_grid - ref.U_grid.min()))
    _, tau_ref = mfpt_quadrature(ref.grids[0], phi, D)
    err_tau, err_ss = [], []
    for n in intervals:
        trap = gaussian_trap_1d(Nx=n + 1, depth_kT=DEPTH_KT)
        p0 = boltzmann(trap.U_grid, beta, trap.dV)
        L_abs, interior = chang_cooper_generator(trap.grids, trap.v_funcs, D, "absorbing")
        err_tau.append(abs(resolvent_mfpt(L_abs, p0[interior], trap.dV) / tau_ref - 1.0))
        L_ref, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
        p_ss = reflecting_steady_state(L_ref, trap.dV)
        err_ss.append(np.abs(p_ss - p0).sum() / p0.sum())
    return tau_ref, err_tau, err_ss


def time_step_study(step_counts, t_eval=5e-3, ref_factor=16):
    trap = gaussian_trap_1d(Nx=1001, depth_kT=DEPTH_KT)
    in_R = np.abs(trap.nodes[:, 0]) < w0
    L_op, _ = chang_cooper_generator(trap.grids, trap.v_funcs, D, "reflecting")
    p_init = np.ones(len(trap.U_grid))

    def N_at(n):
        _, N, _, _ = run_loading(L_op, p_init, t_eval / n, n, in_R, trap.dV)
        return N[-1]

    N_ref = N_at(ref_factor * step_counts[-1])
    return N_ref, [abs(N_at(n) - N_ref) for n in step_counts]


def main():
    t_start = time.perf_counter()
    intervals = [125, 250, 500, 1000, 2000]
    tau_ref, err_tau, err_ss = grid_study(intervals)

    print("=== Grid refinement, 1D trap at 8 kT ===")
    print(f"  reference escape time (quadrature, 400 000 intervals) = {tau_ref * 1e3:.3f} ms")
    print("     dx (nm)   |tau/tau_ref - 1|  order   steady-state rel. L1  order")
    o_tau, o_ss = orders(err_tau), orders(err_ss)
    for k, n in enumerate(intervals):
        dx_nm = 2 * L / n * 1e9
        ot = f"{o_tau[k - 1]:5.2f}" if k else "     "
        os_ = f"{o_ss[k - 1]:5.2f}" if k else "     "
        print(f"  {dx_nm:9.2f}   {err_tau[k]:15.2e}  {ot}   {err_ss[k]:19.2e}  {os_}")

    steps = [50, 100, 200, 400]
    N_ref, err_N = time_step_study(steps)
    o_N = orders(err_N)
    print()
    print("=== Crank-Nicolson time-step refinement, N(t = 5 ms), dx = 5 nm ===")
    print(f"  reference N = {N_ref:.8f} (dt = 5 ms / {16 * steps[-1]})")
    print("     dt (us)   dt/tau_relax   |N - N_ref|   order")
    for k, n in enumerate(steps):
        dt = 5e-3 / n
        on = f"{o_N[k - 1]:5.2f}" if k else "     "
        print(f"  {dt * 1e6:9.2f}   {dt / tau_relax:12.2f}   {err_N[k]:11.2e}   {on}")

    assert np.all(np.abs(o_tau - 2.0) < 0.2), f"escape time not second order: {o_tau}"
    assert np.all(np.abs(o_ss - 2.0) < 0.2), f"steady state not second order: {o_ss}"
    assert np.all(np.abs(o_N - 2.0) < 0.3), f"Crank-Nicolson not second order: {o_N}"
    print(f"  runtime = {time.perf_counter() - t_start:.1f} s")


if __name__ == "__main__":
    main()
