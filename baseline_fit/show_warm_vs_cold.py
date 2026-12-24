"""Warm tank vs cold tank: two circuits that fit the baselines equally well, given the same deuteron signal.

Takes the best warm and best cold fit from results/topology_best.json (fit_topology.py), redraws their baseline
fits on the 5 T baseline mean, then adds one test chi (a Pake doublet, P = 0.3, horns 124 kHz apart at 31.756
MHz, chi' from the Hilbert transform on a padded grid) to the coil and shows what each circuit outputs.
The readout (gains, offsets, reference phase and its dispersion) is the one each fit found for the 5 T baseline
mean, which was taken at the production tune (diode_vout 0.886, phase_vout 0.580), so the signals are what pyNMR
would record. (The autotune-map readouts are not used: with the line masked, gain and offset are nearly degenerate
there, since |v| changes by only ~15 % across the window.)

The test lineshape is a simple eta = 0 Pake doublet with Lorentzian broadening, only to compare the circuits;
the real lineshape model (Dulya, Voigt) comes in step 3.

usage: python show_warm_vs_cold.py      (~5 s)
out:   plots/3_warm_vs_cold_signal.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fit_topology as T                       # noqa: E402  (load, PHASE_ORDER, F_LINE_5T)
from physics import qmeter as Q, fitting as F  # noqa: E402

PROD_VOUT = 0.580
F0, SPLIT, GAMMA, P_TEST = 31.756, 0.124, 0.004, 0.3   # MHz, MHz, MHz (Lorentz HWHM), polarization
CHI_PEAK = 2e-4                                          # peak of 4 pi eta chi'' (small-signal regime)
COLORS = {'warm': '#c0392b', 'cold': '#2471a3'}


def test_chi(f):
    """Effective 4 pi eta chi = chi' - i chi'' of an eta = 0 Pake doublet; transition intensities r and 1."""
    r = (P_TEST + np.sqrt(4 * P_TEST - 3 * P_TEST**2)) / (2 * (1 - P_TEST))   # inverse of P = (r^2-1)/(r^2+r+1)
    df = np.median(np.diff(f)) / 16
    g = np.arange(f[0] - 1.0, f[-1] + 1.0, df)                 # padded fine grid for the Hilbert transform
    c = np.linspace(0, 1, 4001)                                 # cos(theta), uniform for a powder
    lor = lambda x0: (GAMMA / np.pi) / ((g[:, None] - x0[None, :]) ** 2 + GAMMA**2)
    shift = (SPLIT / 2) * (3 * c**2 - 1)
    chi2 = (r * lor(F0 + shift) + lor(F0 - shift)).mean(1)    # '+' transition weighted by r
    chi2 *= CHI_PEAK / chi2.max()
    chi1 = np.imag(hilbert(chi2))                               # Kramers-Kronig partner
    return np.interp(f, g, chi1) - 1j * np.interp(f, g, chi2), r


def model_curves(p, f, sweeps, chi):
    """Baseline fit on the 5 T mean, and the signal (with chi - without) through the same readout."""
    p = dict(p, eta_fill=1 / (4 * np.pi))
    xx = f - T.F_LINE_5T
    v_tail = Q.tank_voltage(f, p, chi=(p['a1'] / xx + p['a2'] / xx**2) + 0j)
    v0 = Q.tank_voltage(f, p)
    vs = Q.tank_voltage(f, p, chi=chi)
    s, k = sweeps[0], sweeps[0]['keep']
    cp, _ = F.solve_linear(F.phase_basis(f, v_tail, p['tau'], T.PHASE_ORDER)[k], s['phase'][k])
    cd, _ = F.solve_linear(F.diode_basis(v_tail)[k], s['diode'][k])
    Bp = lambda v: F.phase_basis(f, v, p['tau'], T.PHASE_ORDER)
    return dict(base_phase=Bp(v_tail) @ cp, base_diode=F.diode_basis(v_tail) @ cd,
                sig_phase=Bp(vs) @ cp - Bp(v0) @ cp,
                sig_diode=F.diode_basis(vs) @ cd - F.diode_basis(v0) @ cd)


def main():
    f, sweeps = T.load()
    best = json.loads((HERE / 'results/topology_best.json').read_text())
    chi, r = test_chi(f)
    cur = {fam: model_curves({k: best[fam][k] for k in Q.HARDWARE_NAMES + ['C', 'tau', 'a1', 'a2']},
                             f, sweeps, chi) for fam in ('warm', 'cold')}

    b = sweeps[0]
    k = b['keep']
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    # top row: the two fits on the 5 T baseline mean
    for j, (key, lab) in enumerate([('phase', 'phase output'), ('diode', 'diode output')]):
        a = ax[0, j]
        a.plot(f[k], 1e3 * b[key][k], 'k.', ms=3, label='5 T baseline mean (157 sweeps)')
        for fam in ('warm', 'cold'):
            a.plot(f[k], 1e3 * cur[fam][f'base_{key}'][k], color=COLORS[fam], lw=1.3,
                   ls='-' if fam == 'warm' else '--', label=f"{fam} tank fit")
        a.set(title=f'Baseline fit, {lab}', xlabel='f (MHz)', ylabel='V (mV)')
        a.legend(fontsize=8)
    a = ax[0, 2]
    for j, key in enumerate(['phase', 'diode']):
        for fam in ('warm', 'cold'):
            res = 1e6 * (b[key] - cur[fam][f'base_{key}'])[k]
            a.plot(f[k], res + (0 if key == 'phase' else -60), color=COLORS[fam], lw=0.8, alpha=0.8,
                   label=f"{fam}, {key}: rms {np.sqrt(np.mean(res**2)):.1f} uV")
    a.axhline(0, c='gray', lw=0.5)
    a.axhline(-60, c='gray', lw=0.5)
    a.set(title=f"Residuals (diode shifted by -60 uV)\nchi2/dof: warm {best['warm']['chi2_dof']:.3f}, "
                f"cold {best['cold']['chi2_dof']:.3f}", xlabel='f (MHz)', ylabel='data - fit (uV)')
    a.legend(fontsize=7)

    # bottom row: the same chi through both circuits
    a = ax[1, 0]
    a.plot(f, 1e4 * (-chi.imag), 'k', label="chi''  (absorption)")
    a.plot(f, 1e4 * chi.real, color='gray', ls='--', label="chi'  (dispersion, Hilbert)")
    a.set(title=f'Same test signal in the coil\nPake doublet, P = {P_TEST}, r = {r:.2f}',
          xlabel='f (MHz)', ylabel='4 pi eta chi  (x 1e-4)')
    a.legend(fontsize=8)
    for j, key in enumerate(['phase', 'diode']):
        a = ax[1, j + 1]
        for fam in ('warm', 'cold'):
            y = cur[fam][f'sig_{key}']
            pk = np.abs(y[(f > 31.55) & (f < 31.95)]).max()
            a.plot(f, y / pk, color=COLORS[fam], lw=1.6, ls='-' if fam == 'warm' else '--',
                   label=f'{fam} tank (peak {1e6 * pk:.0f} uV)')
        a.axhline(0, c='gray', lw=0.5)
        a.set(title=f'Signal in the {key} output (with chi - without), normalized\nproduction readout '
                    f'(phase_vout {PROD_VOUT:.3f})', xlabel='f (MHz)', ylabel='signal / its own peak')
        a.legend(fontsize=8)
    for a in ax[1]:
        a.set_xlim(31.55, 31.95)
    w, c = best['warm'], best['cold']
    fig.suptitle(f"Two circuits that fit the baselines equally well give different signals for the same chi.  "
                 f"warm: coil cable {w['n_coil']:.2f} lambda/2, L0 {w['L0']:.0f} nH;   "
                 f"cold: supply {c['n_sup']:.2f}, signal {c['n_sig']:.2f} lambda/2, L0 {c['L0']:.0f} nH", fontsize=11)
    fig.tight_layout()
    out = HERE / 'plots/3_warm_vs_cold_signal.png'
    fig.savefig(out, dpi=130)
    for fam in ('warm', 'cold'):
        sp = cur[fam]['sig_phase']
        lo, hi = (f > 31.66) & (f < 31.73), (f > 31.78) & (f < 31.85)
        print(f"{fam}: phase-signal peak {1e6*np.abs(sp).max():.1f} uV, horn ratio "
              f"{sp[hi][np.argmax(np.abs(sp[hi]))] / sp[lo][np.argmax(np.abs(sp[lo]))]:+.2f}, "
              f"diode-signal peak {1e6*np.abs(cur[fam]['sig_diode']).max():.1f} uV")
    print('wrote', out)


if __name__ == '__main__':
    main()
