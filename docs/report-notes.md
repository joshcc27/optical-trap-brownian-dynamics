# Notes on the report

The [report](../report.pdf) is kept as submitted. I added the statistical checks afterwards,
and they change a few of its statements:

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
  3D 13.2 ± 1.1 ms (report 12.4 ms). The 3D error bar is large because τ_area, the
  integral relaxation time defined in [methods.md](methods.md#loading-times), adds up the
  gap from the particle steady state over the whole run.
- **Walls (Methods).** In the report the 3D particle walls sat slightly inside the grid's
  absorbing walls, and wall crossings were only checked at the end of each step. Both are
  now fixed. With the walls aligned, the 12 kT comparison gives 536.7 ms (grid) against
  660.1 ms (axial approximation), close to the report's 537 ms and 659 ms.
