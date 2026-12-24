"""Deuteron (spin-1) powder lineshape for the d-butanol target: chi'' (Dulya) and chi' (Kramers-Kronig), one or two sites.

Sources (copied, then adapted; not imported):
  - Absorption: the Dulya single-orientation lineshape of the UVA polarized-target group code
    (PT-NMR-ML/data_creation/physics/lineshape.py; Dulya et al., NIM A 398 (1997) 109), as used on RGC.
  - Trapezoid phi weights, Gaussian (Voigt) broadening, horn oversampling x16 anchored on f0, chi' by Hilbert on a
    padded uniform grid, the amplitude convention A [r I+ + I-]: RGC analysis (qmeter_dulya_fit/model.py,
    label_dataset/model_variants.py).
  - Two sites (C-D and O-D in butanol): the method of UVA-spin/NMR-AI (github, tools/material_lineshapes.py):
    common P, centre and PHYSICAL Lorentzian width; own splitting and EFG asymmetry per site; site weight 1/splitting,
    so F is an area fraction.

    x = (f - f0) / wq,   S(x; eta, g) = r I+(x) + I-(x),   r = horn ratio,   P = (r^2 - 1) / (r^2 + r + 1)
    one site:  chi'' = A S(x; eta, g)
    two sites: chi'' = A [ (1 - F) S(x; eta, g) + (F / ratio) S(x / ratio; eta2, g / ratio) ],   wq2 = ratio * wq
    then convolved with a Gaussian sigma (MHz);  chi' = -Im Hilbert(chi'').
Grid: everything runs on one uniform grid OVERSAMPLE times finer than the sweep, anchored on f0 and padded by PAD_MHZ
on both sides. chi'' is computed exactly in the line core (the horns are narrower than the sweep step) and
interpolated from the coarse grid in the smooth tails. On the coarse grid alone, the Hilbert transform under-resolved
the horns (1.3 % of the peak in chi' at g = 0.03) and sampling biased the horn height (up to 3 %, RGC).
"""
import numpy as np
from scipy.signal import fftconvolve, hilbert

NPHI = 32
OVERSAMPLE = 16
PAD_MHZ = 3.0


def dulya(x, eps, eta, phi, g):
    """Single-orientation Dulya absorption branch (eps = +1: I+, eps = -1: I-). Maths verbatim from the group code."""
    Y = np.sqrt(3 - eta * np.cos(2 * phi))
    X2 = np.sqrt(g**2 + (1 - eps * x - eta * np.cos(2 * phi))**2)
    cosal = (1 - eps * x - eta * np.cos(2 * phi)) / X2
    ca2, sa2 = np.sqrt((1 + cosal) / 2), np.sqrt((1 - cosal) / 2)
    sX = np.sqrt(X2)
    t1 = np.pi / 2 + np.arctan((Y**2 - X2) / (2 * Y * sX * sa2))
    t2 = np.log((Y**2 + X2 + 2 * Y * sX * ca2) / (Y**2 + X2 - 2 * Y * sX * ca2))
    return (2 * ca2 * t1 + sa2 * t2) / (2 * np.pi * sX) / 10


def powder(x, eps, eta, g, nphi=NPHI):
    """phi-averaged branch, trapezoid rule over 0..pi/2 (upstream used equal weights: O(1/nphi) horn bias)."""
    x = np.asarray(x, float)
    phis = np.linspace(0, np.pi / 2, nphi + 1)
    q = np.ones(nphi + 1)
    q[[0, -1]] = 0.5
    w = q / q.sum() * np.sqrt(3 / (3 - eta * np.cos(2 * phis)))
    return (dulya(x.reshape(-1)[:, None], eps, eta, phis[None, :], g) @ w).reshape(x.shape)


def p_to_r(P):
    return (np.sqrt(4 - 3 * P**2) + P) / (2 - 2 * P)


def r_to_p(r):
    return (r**2 - 1) / (r**2 + r + 1)


def chi(f, A, P, f0, wq, eta, g, sigma=0.0, two_site=None):
    """Complex chi = chi' - i chi'' on the uniform sweep grid f (MHz). two_site: None or (ratio, eta2, F)."""
    f = np.asarray(f, float)
    r = p_to_r(P)
    sites = [(1.0, wq, eta, g)]
    if two_site is not None:
        ratio, eta2, F = two_site
        sites = [(1 - F, wq, eta, g), (F / ratio, ratio * wq, eta2, g / ratio)]   # same physical width g*wq

    def chi2_at(fr):
        out = np.zeros(fr.shape)
        for wgt, w, e, gs in sites:
            x = (fr - f0) / w
            out += wgt * (r * powder(x, 1, e, gs) + powder(x, -1, e, gs))
        return A * out

    df = float(np.median(np.diff(f)))
    dff = df / OVERSAMPLE
    k = np.arange(np.floor((f[0] - PAD_MHZ - f0) / dff), np.ceil((f[-1] + PAD_MHZ - f0) / dff) + 1)
    fine = f0 + dff * k                                               # anchored on f0 in whole steps
    coarse = np.arange(fine[0], fine[-1] + df, df)
    c2 = np.interp(fine, coarse, chi2_at(coarse))                     # smooth tails
    core = np.abs(fine - f0) < 2.2 * max(st[1] for st in sites) + 0.02 + 6 * max(sigma, 0.0)
    c2[core] = chi2_at(fine[core])                                    # the line itself, exact
    if sigma > 1e-5:
        kk = np.arange(-int(6 * sigma / dff) - 1, int(6 * sigma / dff) + 2) * dff
        ker = np.exp(-0.5 * (kk / sigma) ** 2)
        c2 = fftconvolve(c2, ker / ker.sum(), mode='same')
    c1 = -np.imag(hilbert(c2))
    return np.interp(f, fine, c1) - 1j * np.interp(f, fine, c2)
