"""The Gaussian-beam trap on uniform grids, in 1D and in axisymmetric 3D.

A Trap bundles two views of the same force field: the grid and drift functions that the
finite-volume generator needs, and a vectorised drift for the particle simulations.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .params import F_Z_STANDIN, D, L, Lz, T, gamma, kB, n_medium, w0, wavelength

# The trap region is the inside of the U_beam = -kB T equipotential, in both geometries.
TRAP_EDGE_KT = -1.0


@dataclass(frozen=True)
class Trap:
    """A trap sampled on a uniform grid.

    grids and v_funcs plug straight into fokker_planck.chang_cooper_generator. nodes,
    spacing and sde_drift describe the same trap to the particle integrators, which work
    on position arrays of shape (M, ndim). axis_mirror is True for (rho, z) grids, where
    the low-rho edge of the grid is the beam axis and must never be absorbing."""

    grids: tuple          # one coordinate array per dimension
    v_funcs: tuple        # matching drift components v = -grad(U)/gamma
    spacing: np.ndarray   # grid step along each dimension
    dV: float             # volume element (quadrature weight)
    nodes: np.ndarray     # flat-grid coordinates, shape (n_nodes, ndim)
    U_grid: np.ndarray    # (effective) potential sampled on the flat grid
    sde_drift: Callable   # drift for the particle integrator, (M, ndim) -> (M, ndim)
    axis_mirror: bool = False


def gaussian_well_1d(x, depth_kT):
    """The 1D well U(x) = -U0 exp(-2 x^2 / w0^2), with U0 = depth_kT kB T (J)."""
    return -depth_kT * kB * T * np.exp(-2.0 * x**2 / w0**2)


def gaussian_trap_1d(Nx, depth_kT, v_push=0.0, half_width=L):
    """The 1D trap on Nx uniformly spaced nodes spanning [-half_width, half_width].

    v_push is an optional constant drift velocity (m/s) added on top of the trap
    gradient. In 1D any such drift integrates into an effective potential, so U_grid
    becomes U - gamma*v_push*x and the Boltzmann-based diagnostics still apply."""
    x = np.linspace(-half_width, half_width, Nx)
    dx = x[1] - x[0]
    U0_J = depth_kT * kB * T

    def v(x):
        dUdx = (4.0 * U0_J * x / w0**2) * np.exp(-2.0 * x**2 / w0**2)
        return -dUdx / gamma + v_push

    return Trap(grids=(x,), v_funcs=(v,), spacing=np.array([dx]), dV=dx,
                nodes=x[:, None],
                U_grid=gaussian_well_1d(x, depth_kT) - gamma * v_push * x,
                sde_drift=v)   # v acts elementwise, so it maps (M, 1) to (M, 1)


def rayleigh_range():
    """Rayleigh range z_R = pi w0^2 n / lambda of the focused beam: the distance along
    the axis over which the beam width grows by sqrt(2)."""
    return np.pi * w0**2 * n_medium / wavelength


def beam_well_kT(rho, z, depth_kT, zR):
    """Gradient-force potential of the focused beam in units of kB T,

        U / kB T = -depth_kT (w0 / w(z))^2 exp(-2 rho^2 / w(z)^2),
        w(z)^2 = w0^2 (1 + z^2 / zR^2),

    without the entropic or stand-in-force terms. Used for the trap region and plots."""
    s = 1.0 / (1.0 + (z / zR) ** 2)
    return -depth_kT * s * np.exp(-2.0 * rho**2 * s / w0**2)


def gaussian_trap_beam(Nrho, Nz, depth_kT, zR=None, half_length=Lz, pad=0.05,
                       F_rho=0.0, F_z=0.0):
    """The focused Gaussian-beam trap in cylindrical coordinates (rho, z).

    The well (beam_well_kT) is about 2 (zR/w0)^2 stiffer across the beam than along it,
    so its equipotentials are elongated along z. Because it is rotationally symmetric
    about the beam axis, the 3D density P(rho, z) can be replaced by the density per unit
    rho and z, q = 2 pi rho P. q obeys a 2D Fokker-Planck equation with an extra
    outward drift D/rho (equivalently, an effective potential U - kB T ln rho), so a 2D
    grid solve gives the full 3D answer. Cells are centred at (i + 1/2) drho, so the
    axis rho = 0 is a cell face that acts as a mirror.

    (F_rho, F_z) is a constant force (N) added on top of the gradient force. The 3D
    scripts use F_rho = 0 and F_z = kB T / Lz. It stands in for an additional force on
    the particle, such as the axial push of the scattering force, whose real form would
    be a measured, position-dependent field. A constant force is conservative: it adds
    the linear term -F_rho rho - F_z z to the potential, tilts the well and shifts the
    equilibrium, but keeps the Boltzmann steady state that the cross-checks rely on.

    The tensor grid covers rho in (0, (1+pad) L] and |z| <= (1+pad) half_length; the
    cylinder domain is carved out of it with a mask (see make_beam_case)."""
    if zR is None:
        zR = rayleigh_range()
    drho = (1.0 + pad) * L / Nrho
    dz = 2.0 * (1.0 + pad) * half_length / Nz
    rho = (np.arange(Nrho) + 0.5) * drho
    z = -(1.0 + pad) * half_length + (np.arange(Nz) + 0.5) * dz
    U0_J = depth_kT * kB * T

    def s(z):
        return 1.0 / (1.0 + (z / zR) ** 2)          # (w0 / w(z))^2

    def core(rho, z):
        return s(z) * np.exp(-2.0 * rho**2 * s(z) / w0**2)  # -U / U0

    def dUdrho_over_rho(rho, z):
        # dU/drho = rho * [4 U0 s / w0^2 * core]; divided by rho it is finite on the axis
        return (4.0 * U0_J * s(z) / w0**2) * core(rho, z)

    def dUdz(rho, z):
        return (2.0 * U0_J * z / zR**2) * s(z) * core(rho, z) * (1.0 - 2.0 * rho**2 * s(z) / w0**2)

    def v_rho(rho, z):
        return -rho * dUdrho_over_rho(rho, z) / gamma + D / rho + F_rho / gamma

    def v_z(rho, z):
        return -dUdz(rho, z) / gamma + F_z / gamma

    Rg, Zg = np.meshgrid(rho, z)      # flat index k = i + Nrho*j, rho fastest

    def sde_drift(X):
        """Cartesian 3D drift from the same potential (no entropic term: that term only
        appears after integrating out the azimuth)."""
        rho_r = np.hypot(X[:, 0], X[:, 1])
        radial = -dUdrho_over_rho(rho_r, X[:, 2]) / gamma
        if F_rho != 0.0:
            radial = radial + np.divide(F_rho / gamma, rho_r,
                                        out=np.zeros_like(rho_r), where=rho_r > 0)
        vz = -dUdz(rho_r, X[:, 2]) / gamma + F_z / gamma
        return np.stack([radial * X[:, 0], radial * X[:, 1], vz], axis=1)

    U_eff = -U0_J * core(Rg, Zg) - kB * T * np.log(Rg) - F_rho * Rg - F_z * Zg
    return Trap(grids=(rho, z), v_funcs=(v_rho, v_z), spacing=np.array([drho, dz]),
                dV=drho * dz, nodes=np.stack([Rg.ravel(), Zg.ravel()], axis=1),
                U_grid=U_eff.ravel(), sde_drift=sde_drift, axis_mirror=True)


@dataclass(frozen=True)
class BeamCase:
    """The 3D trap together with its cylinder domain rho < L, |z| < Lz.

    The wall positions are read off the grid so that the particle simulations use the
    same walls as the finite-volume solve. A reflecting wall sits on the face between
    the last kept cell and the first dropped one. An absorbing wall sits at the centre of
    the first dropped cell, because that is where the restricted generator sets p = 0."""

    trap: Trap
    depth_kT: float
    zR: float
    F_rho: float
    F_z: float
    mask: np.ndarray
    rho_reflect: float
    z_reflect: float
    rho_absorb: float
    z_absorb: float

    @property
    def nodes(self):
        """(rho, z) of the cells inside the cylinder."""
        return self.trap.nodes[self.mask]

    def well_kT_grid(self):
        """Beam potential in units of kB T on the full tensor grid."""
        rho_n, z_n = self.trap.nodes[:, 0], self.trap.nodes[:, 1]
        return beam_well_kT(rho_n, z_n, self.depth_kT, self.zR)

    def tilted_well_kT_grid(self):
        """Beam potential plus the stand-in-force tilt, in units of kB T, full grid."""
        rho_n, z_n = self.trap.nodes[:, 0], self.trap.nodes[:, 1]
        return self.well_kT_grid() - (self.F_rho * rho_n + self.F_z * z_n) / (kB * T)

    def in_trap_region_grid(self):
        """Trap-region indicator on the cylinder cells."""
        return self.well_kT_grid()[self.mask] < TRAP_EDGE_KT

    def in_trap_region(self, X):
        """Trap-region indicator for Cartesian particle positions X, shape (M, 3)."""
        rho = np.hypot(X[:, 0], X[:, 1])
        return beam_well_kT(rho, X[:, 2], self.depth_kT, self.zR) < TRAP_EDGE_KT


def _walls(coords, kept):
    """Reflecting face and absorbing node beyond the last kept cell on the + side."""
    last_kept = coords[kept].max()
    first_dropped = coords[(~kept) & (coords > last_kept)].min()
    return 0.5 * (last_kept + first_dropped), first_dropped


def make_beam_case(depth_kT, Nrho=105, Nz=315, F_rho=0.0, F_z=F_Z_STANDIN):
    """Build the 3D trap on its cylinder. The cell-centre mask keeps rho < L and
    |z| < Lz with a quarter-cell tolerance, so the result does not depend on rounding
    of centres that fall exactly on the nominal wall."""
    zR = rayleigh_range()
    trap = gaussian_trap_beam(Nrho, Nz, depth_kT, zR=zR, F_rho=F_rho, F_z=F_z)
    drho, dz = trap.spacing
    rho, z = trap.grids
    keep_rho = rho < L + 0.25 * drho
    keep_z = np.abs(z) < Lz + 0.25 * dz
    rho_n, z_n = trap.nodes[:, 0], trap.nodes[:, 1]
    mask = (rho_n < L + 0.25 * drho) & (np.abs(z_n) < Lz + 0.25 * dz)
    rho_reflect, rho_absorb = _walls(rho, keep_rho)
    z_reflect, z_absorb = _walls(z, keep_z)
    return BeamCase(trap=trap, depth_kT=depth_kT, zR=zR, F_rho=F_rho, F_z=F_z, mask=mask,
                    rho_reflect=rho_reflect, z_reflect=z_reflect,
                    rho_absorb=rho_absorb, z_absorb=z_absorb)
