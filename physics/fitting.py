"""Fit helpers for the Q-meter model (physics/qmeter.py): variable projection over the linear readout parameters.

Given the circuit (hardware + tune + reference delay tau), both outputs are linear in the rest:
    phase = a Re[v'] + b Im[v'] + o_p,   v' = v exp(-i 2 pi (f - F_REF) tau),   g_p = |a + i b|, phi0 = arg(a + i b)
    diode = g_d |v| + g_d2 |v|^2 + o_d
so they are solved exactly by linear least squares inside every nonlinear step. The optimizer only sees the
nonlinear circuit parameters, which makes multi-start fits much more robust.
"""
import numpy as np

from . import qmeter as Q


def phase_basis(f, v, tau, order=0):
    """Columns for the phase output. order > 0 adds the reference-phase dispersion of the phase shifter,
    phi(f) = phi0 + phi1 df + phi2 df^2 + ..., to first order in each phi_k: extra columns df^k Re v', df^k Im v'.
    The coefficient order is [Re, Im, 1, df Re, df Im, df^2 Re, df^2 Im, ...]."""
    df = np.asarray(f) - Q.F_REF
    vp = v * np.exp(-2j * np.pi * df * tau)
    cols = [vp.real, vp.imag, np.ones_like(vp.real)]
    for k in range(1, order + 1):
        cols += [df**k * vp.real, df**k * vp.imag]
    return np.stack(cols, axis=1)


def diode_basis(v, quadratic=True):
    a = np.abs(v)
    cols = [a, a**2, np.ones_like(a)] if quadratic else [a, np.ones_like(a)]
    return np.stack(cols, axis=1)


def solve_linear(B, y, w=None):
    """Least-squares coefficients of y ~ B c (optional weights w), and the fitted curve."""
    if w is None:
        c = np.linalg.lstsq(B, y, rcond=None)[0]
    else:
        c = np.linalg.lstsq(B * w[:, None], y * w, rcond=None)[0]
    return c, B @ c


def readout_from_coeffs(cp, cd, quadratic=True):
    """Readout parameters (READOUT names, tau excluded) from the linear coefficients."""
    out = dict(g_p=float(np.hypot(cp[0], cp[1])), phi0=float(np.degrees(np.arctan2(cp[1], cp[0]))),
               o_p=float(cp[2]), g_d=float(cd[0]))
    if quadratic:
        out.update(g_d2=float(cd[1]), o_d=float(cd[2]))
    else:
        out.update(g_d2=0.0, o_d=float(cd[1]))
    return out


class Packer:
    """Map between a dict of named parameters and the vector of the free ones, with bounds."""

    def __init__(self, free, fixed=None, bounds=None):
        self.free = list(free)
        self.fixed = dict(fixed or {})
        b = dict(Q.BOUNDS) | dict(bounds or {})
        self.lo = np.array([b[n][0] for n in self.free], float)
        self.hi = np.array([b[n][1] for n in self.free], float)

    def unpack(self, x):
        return self.fixed | dict(zip(self.free, map(float, x)))

    def pack(self, d):
        return np.clip(np.array([d[n] for n in self.free], float), self.lo, self.hi)

    def at_bound(self, x, rel=1e-3):
        span = self.hi - self.lo
        return [n for n, v, lo, hi, s in zip(self.free, x, self.lo, self.hi, span) if min(v - lo, hi - v) < rel * s]
