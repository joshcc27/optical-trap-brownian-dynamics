# Methods

This expands on the summary in the [README](../README.md). It covers how each quantity
is computed and what each comparison tests.

## Finite-volume grid

The Fokker-Planck equation is discretised with the Chang-Cooper scheme, which weights the
probability flux through each cell face exponentially. Its steady state matches the
Boltzmann density to second order in the grid spacing. It isn't exact, because the scheme
evaluates the drift at the midpoint of each face. At the 5 nm spacing used in 1D, the
difference is 2.5 × 10⁻⁵ in relative L1 norm. Loading is time-stepped with Crank-Nicolson.

The 3D trap is symmetric about the beam axis, so the density depends only on ρ and z. The
grid solves for q = 2πρP, which is the density per unit ρ and z after integrating around
the axis. This q obeys a 2D equation with an extra outward drift of D/ρ, so a 2D grid of
105 × 315 cells (25 nm spacing) gives the 3D answer. The 3D particle simulation uses
ordinary Cartesian coordinates and doesn't rely on this reduction, which makes it a fair
check on it.

## Escape time from the grid

With absorbing walls, the mean escape time from a starting density p0 is
τ = −1ᵀL⁻¹p0 ΔV, where L is the generator matrix. The scripts also print two other
read-outs: the backward-equation solve Lᵀ T = −1 averaged over p0, and the slowest-mode
estimate c1/λ1.

All three come from the same matrix. The first two are equal by the identity
1ᵀL⁻¹p0 = (L⁻ᵀ1)ᵀp0. The third differs only by the weight of the faster modes
(c1 = 0.998). Agreement between them checks the linear algebra and the single-mode picture.
It says nothing about the discretisation. In 3D, the time-stepped survival curve,
integrated over time, plays the same role.

The independent comparisons are:

- the exact double quadrature of the 1D backward equation, which the grid matches to
  9.6 × 10⁻⁵ (its discretisation error)
- the particle simulation, in 1D and 3D
- in 3D at 12 kT, an approximation that integrates out the transverse plane and applies
  the 1D quadrature along the axis. The transverse partition function has a closed form
  in the exponential integral. The approximation assumes transverse motion settles
  instantly, so it should overestimate the escape time somewhat.

## Particle simulation

Particles are moved with Euler-Maruyama steps of τ_relax/40 for loading and τ_relax/20
for escape. Here τ_relax = 35.6 µs is the relaxation time at the bottom of the 8 kT well.
Reflecting walls fold a particle back inside.

Absorbing walls need more care. If you only check the position at the end of each step,
you miss paths that cross the wall and come back within the step. In effect this moves
the wall outwards by about 0.58 √(2D dt) = 16 nm and makes escape take longer, by 0.84%
in 1D judging by the quadrature with the shifted wall. The simulations correct
for this. When both ends of a step are inside, the particle is removed with the
probability that a Brownian path between them touched the wall, exp(−a b / (D dt)), where
a and b are the distances from the wall.

In 3D the particle walls sit exactly where the grid puts them. The reflecting wall is on
the last cell face. The absorbing wall is at the centre of the first cell outside the
cylinder, 12.5 nm beyond L radially and 25 nm beyond Lz axially.

## Uncertainties

Particles don't interact, so resampling them with replacement and repeating the whole
estimate gives its standard error. This also accounts for correlations along each
trajectory. Each particle route uses only its own data: its own steady-state level for
the loading fits, and its own escape times.

The scripts assert that each particle value is within 3 standard errors of the grid
value. They also assert that the two 3D loading curves never differ by more than 5
binomial standard errors at any recorded time.

## Loading times

In 1D the loaded fraction is close to a single exponential. Both routes fit
N(t) = N∞ − A exp(−t/τ) by least squares on log(N∞ − N), weighted by the residual. The
fit stops once the residual falls to 10⁻⁴ for the grid curve, or to 10 binomial standard
errors of N∞ (0.008) for the particle curve. Below that, the logarithm of a noisy residual
can't be trusted.

In 3D, loading happens in two stages: fast capture near the focus, then slow filling from
the far parts of the cylinder. A single exponential doesn't fit, so both routes report
the integral relaxation time τ_area = ∫(N∞ − N) dt / (N∞ − N(0)). It needs no fit, and
for a single exponential it equals the time constant.

## Sampling 1D escape

At 8 kT the mean escape time is about 3 s, which is 1.7 million time steps. The
simulation follows 2,000 particles for 4 s, and about 1,450 escape in that time. The rest
of the survival curve is extrapolated as an exponential, using the rate measured over the
last three quarters of the run. The extrapolated tail makes up 28% of the estimate and is
included in the bootstrap. In 3D at 4 kT every particle escapes within the run, so nothing
is extrapolated.

## Convergence

[`scripts/convergence_1d.py`](../scripts/convergence_1d.py) refines the 1D grid and the
Crank-Nicolson time step, and runs in under a second. Errors drop by a factor of 4 each
time the spacing halves, as expected for second-order methods.

| dx (nm) | escape time, relative error | order | steady state vs Boltzmann, rel. L1 | order |
|---:|---:|---:|---:|---:|
| 40 | 6.6 × 10⁻³ | | 1.6 × 10⁻³ | |
| 20 | 1.6 × 10⁻³ | 2.02 | 4.1 × 10⁻⁴ | 1.99 |
| 10 | 4.0 × 10⁻⁴ | 2.03 | 1.0 × 10⁻⁴ | 2.00 |
| 5 | 9.6 × 10⁻⁵ | 2.05 | 2.5 × 10⁻⁵ | 2.00 |
| 2.5 | 2.2 × 10⁻⁵ | 2.11 | 6.4 × 10⁻⁶ | 2.00 |

The reference escape time is the quadrature on 400,000 intervals. For the time step, the
loaded fraction at t = 5 ms converges with order 2.00 across dt = 100, 50, 25 and 12.5 µs.
At the production step of 0.71 µs, its time-step error is far below the particle noise.
