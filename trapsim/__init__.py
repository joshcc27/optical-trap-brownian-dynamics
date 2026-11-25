"""Shared code for the optical-trap loading and escape study.

    params         physical constants and the study's default parameters
    traps          the 1D and axisymmetric 3D Gaussian-beam traps on uniform grids
    fokker_planck  Chang-Cooper finite-volume generator and the solvers built on it
    langevin       Euler-Maruyama particle simulations (loading and escape)
    stats          curve fits, escape-time estimators and bootstrap standard errors
    plotting       shared figure style
"""
