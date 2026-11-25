# Brownian Motion in an Optical Tweezer

An optical tweezer holds a small particle near the focus of a laser beam. Two basic
questions for any trap design are how quickly it captures a particle that starts nearby,
and how long a captured particle stays before thermal motion knocks it out.

I computed both times for a Gaussian-beam trap. I started with a 1D version that has an
exact answer, then moved to 3D. Every result is worked out two independent ways, with a
finite-volume solver and with a particle simulation, so each one checks the other.

This was my University of Queensland Winter Research Project (July 2026), supervised by
Dr Alex Stilgoe. The submitted report is [report.pdf](report.pdf). I've since added error
bars and some further checks, and [Notes on the report](#notes-on-the-report) lists where
the numbers here differ from it.

## Results

Particle results are given as value ± one standard error. The grid values have no
sampling noise, and their discretisation error is covered in
[docs/methods.md](docs/methods.md#convergence).

| Quantity | Trap | Finite-volume grid | Particles | Other reference |
|---|---|---|---|---|
| Loading time, single-exponential fit | 1D, 8 kT | 6.94 ms | 6.83 ± 0.14 ms | |
| Steady-state loaded fraction | 1D, 8 kT | 0.9939 | 0.9937 ± 0.0004 | |
| Mean escape time | 1D, 8 kT | 3087.8 ms | 3097 ± 83 ms | 3087.5 ms (exact quadrature) |
| Loading time, integral measure | 3D, 8 kT | 12.04 ms | 13.2 ± 1.1 ms | |
| Steady-state loaded fraction | 3D, 8 kT | 0.4656 | 0.4666 ± 0.0033 | |
| Mean escape time | 3D, 4 kT | 3.474 ms | 3.508 ± 0.052 ms | |
| Mean escape time | 3D, 12 kT | 536.7 ms | | 660.1 ms (axial approximation, expected high) |

At a depth of 8 kT the 1D trap loads in about 7 ms and holds a particle for about 3 s, so
escape is roughly 450 times slower than loading. Every particle result is within 1.1
standard errors of the grid value.

![Loaded fraction against time in the 1D trap](docs/loading_curve_1d.png)

*1D loading: the fraction of particles inside the trap region |x| < w0, from the grid
solve (line) and from 10,000 simulated particles (points).*

![Survival probability against time for escape from the 3D trap](docs/survival_validation_beam.png)

*3D escape at 4 kT: the probability that a particle is still inside the cylinder, from the
grid solve and from 10,000 simulated 3D trajectories.*

## Model

In water, the particle's velocity settles far faster than its position changes, so its
motion is overdamped: dX = (F/γ) dt + √(2D) dW, with Stokes drag γ = 6πηa and D = kT/γ.
The density of many such particles follows the matching Fokker-Planck equation.

The force comes from a focused Gaussian beam with a 500 nm waist and a 1064 nm laser in
water (Rayleigh range zR = 982 nm):

U(ρ, z) = −U0 (w0/w(z))² exp(−2ρ²/w(z)²),  w(z)² = w0² (1 + z²/zR²).

- **1D trap.** The transverse profile U(x) = −U0 exp(−2x²/w0²) on the box [−L, L], with
  L = 5 w0. The trap region is |x| < w0.
- **3D trap.** The full beam potential on the cylinder ρ < L, |z| < 1.5 L. The trap region
  is everything inside the U = −kT surface, which is about twice as long along the beam as
  across it.

I set the well depth U0 directly, at 8 kT (or 4 and 12 kT where noted), rather than
deriving it from laser power and the particle's polarisability. For the 1 nm particle
radius used here, a real 8 kT well would need an unrealistically intense beam. Treating
depth as a parameter lets me study loading and escape at a depth where both can be
measured. The radius only sets D, and with it the overall time scale.

The 3D scripts also add a constant force along the beam, F_z = kT/Lz ≈ 1.1 fN. It stands
in for something like the push of the beam's scattering force, which in reality would be
a measured, position-dependent field. A constant force just tilts the well. The steady
state is then still a Boltzmann distribution, which the cross-checks depend on. A real
scattering force wouldn't allow that.

Loading starts from particles spread evenly through the box, with reflecting walls.
Escape starts from the steady state at the depth being studied, with absorbing walls. As
in the report, the 3D escape runs use 4 kT rather than 8 kT to keep the particle
simulation short.

Escape time rises steeply with depth. The 3D grid gives 3.5 ms at 4 kT, 22 ms at 8 kT and
537 ms at 12 kT, which is a factor of 6.4 and then 24 for each extra 4 kT. Very deep
wells follow the Kramers scaling exp(ΔU/kT), a factor of e⁴ ≈ 55 per 4 kT. At shallower
depths, escape is partly limited by how long it takes to diffuse to the walls.

## How it's computed

- **Grid.** The Fokker-Planck equation is solved with the Chang-Cooper finite-volume
  scheme, which is second-order accurate. In 3D the beam's rotational symmetry reduces the
  problem to a 2D grid in (ρ, z).
- **Particles.** Euler-Maruyama simulation of individual trajectories, in full 3D
  Cartesian coordinates for the 3D cases. A correction catches particles that cross an
  absorbing wall partway through a time step.
- **Uncertainties.** Bootstrap standard errors over particles. Each particle result uses
  only particle data, so it is a genuinely independent check on the grid.
- **Convergence.** `convergence_1d.py` shows second-order convergence in both grid
  spacing and time step.

[docs/methods.md](docs/methods.md) has the details: what each comparison tests, how the
loading fits work, the wall-crossing correction, and the convergence table.

## Running it

You'll need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python entry_problem_1d.py
uv run python exit_problem_1d.py
uv run python entry_problem_3d.py
uv run python exit_problem_3d.py
uv run python convergence_1d.py
uv run pytest
```

Run the scripts from the repository root. They write figures to `figures/`, and the two
README figures to `docs/`. Each script prints its comparison table and checks that the
two routes agree within the tolerances in [docs/methods.md](docs/methods.md#uncertainties).
If it finishes without an `AssertionError`, it reproduced its numbers.

Runtimes on a Windows laptop, one script at a time:

| Script | Runtime |
|---|---:|
| `entry_problem_1d.py` | 30 s |
| `exit_problem_1d.py` | 136 s |
| `entry_problem_3d.py` | 632 s |
| `exit_problem_3d.py` | 37 s |
| `convergence_1d.py` | 0.3 s |
| `pytest` (12 tests) | about 2 s |

## Layout

- `trapsim/` is the shared code: `params.py` (physical constants), `traps.py` (the 1D and
  3D traps and the cylinder's walls), `fokker_planck.py` (the grid solver),
  `langevin.py` (the particle simulations), `stats.py` (fits, escape-time estimates and
  the bootstrap) and `plotting.py` (figure style).
- `entry_problem_1d.py` and `exit_problem_1d.py` cover loading and escape in 1D.
- `entry_problem_3d.py` and `exit_problem_3d.py` cover loading and escape in 3D.
- `convergence_1d.py` refines the grid and time step in 1D.
- `tests/` has fast checks of the grid solver, the quadrature (against free diffusion,
  where the mean escape time from a uniform start on [−L, L] is L²/(3D)), the
  wall-crossing correction and the escape-time estimator.

## Limitations

- The well depth is set directly, not computed from laser power and particle properties.
- The axial force is a constant stand-in. A real, position-dependent scattering force
  isn't modelled.
- The particle error bars cover sampling noise only. I didn't measure the time-step error
  of the particle simulation. The wall-crossing correction handles the main time-step
  effect at absorbing walls, and the force within one step is ignored, which is fine here
  because the force near the walls is close to zero.
- Grid convergence is only checked in 1D. The 3D grid is used at a single 25 nm spacing.
- The 3D loading time depends on the size of the domain and on where the trap region is
  drawn, so it describes this set-up rather than the trap alone.

## Notes on the report

The report is kept as submitted. I added the statistical checks afterwards, and they
change a few of its statements:

- **Agreement of the 1D escape routes (abstract, Section 4.2, Table 3).** The report
  describes five independent routes agreeing to better than 0.1%. Three of them come from
  the same matrix, so their agreement is expected. The independent checks are the grid
  against the exact quadrature (agreeing to 9.6 × 10⁻⁵) and the particles against the
  grid. The report's particle value of 3085.3 ms came from 1,000 particles followed for
  1 s, with about 72% of the estimate extrapolated. Its standard error would have been
  about 9%, so the 0.1% match was closer than that run could resolve. The current run
  gives 3097 ± 83 ms.
- **3D escape (Section 4.2).** With 1,000 particles the standard error was about 3%, more
  than the 0.3% agreement quoted. The current run uses 10,000 particles and gives
  3.508 ± 0.052 ms, against 3.474 ms from the grid.
- **Loading curves (Section 4.1).** The report says the particle and grid curves agree
  within the uncertainty of the 10,000-particle ensemble, but that uncertainty wasn't
  computed at the time. The scripts now report standard errors for every particle result.
- **Particle loading times (Section 4.1).** The report's particle fits used the grid's
  steady-state level. With each route using its own: 1D 6.83 ± 0.14 ms (report 6.85 ms),
  3D 13.2 ± 1.1 ms (report 12.4 ms). The 3D error bar is large because τ_area adds up the
  gap from the particle steady state over the whole run.
- **Walls (Methods).** In the report the 3D particle walls sat slightly inside the grid's
  absorbing walls, and wall crossings were only checked at the end of each step. Both are
  now fixed. With the walls aligned, the 12 kT comparison gives 536.7 ms (grid) against
  660.1 ms (axial approximation), close to the report's 537 ms and 659 ms.
