"""Physical constants and the default parameters of the study (SI units).

The well depth is imposed directly in units of kB T. It is not derived from a laser power
and a particle polarisability: for a 1 nm particle an 8 kB T gradient-force well would
need an unrealistically high intensity. The depth is treated as a model parameter so that
the loading and escape timescales can be studied at a depth where both are measurable.
"""

import numpy as np

kB = 1.380649e-23       # Boltzmann constant (J/K)
T = 300.0               # temperature (K)
a = 1e-9                # particle radius (m)
eta = 1e-3              # water viscosity (Pa s)
w0 = 0.5e-6             # beam waist (m)
L = 5.0 * w0            # transverse domain half-width (m)
Lz = 1.5 * L            # axial domain half-length for the 3D cylinder (m)
wavelength = 1.064e-6   # laser wavelength (m)
n_medium = 1.33         # refractive index of water

DEPTH_KT = 8.0          # default well depth, in units of kB T

gamma = 6.0 * np.pi * eta * a       # Stokes drag (kg/s)
D = kB * T / gamma                  # Einstein relation (m^2/s)
beta = 1.0 / (kB * T)               # inverse thermal energy (1/J)
t_diff = L**2 / (2.0 * D)           # free-diffusion time over the half-width L (s)


def trap_stiffness(depth_kT):
    """Harmonic curvature 4 U0 / w0^2 of the Gaussian well at the focus (N/m)."""
    return 4.0 * depth_kT * kB * T / w0**2


def relaxation_time(depth_kT):
    """Local relaxation time gamma / kappa of a particle near the bottom of the well (s)."""
    return gamma / trap_stiffness(depth_kT)


# Reference relaxation time at the default depth. Every time step in the study is set as
# a fraction of this one, including the 4 kB T escape run, where the true local
# relaxation time is twice as long and the steps are therefore relatively smaller.
tau_relax = relaxation_time(DEPTH_KT)

# Constant axial stand-in force used in the 3D scripts: it does 1 kB T of work over the
# axial half-length Lz. See traps.gaussian_trap_beam for what it represents.
F_Z_STANDIN = kB * T / Lz
