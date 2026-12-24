"""Which circuit model for the signal fits? Joint circuit + lineshape fits of a few polarize events, raw PSD (phase) output.

Circuits (physics/qmeter.py), each forced to be tuned (bare resonance 1/sqrt(L0 C) in 30.5-33 MHz; C follows from it and L0):
  liverpool - the RGC model as it was: ideal current source, coil through a cable of electrical length `trim`
              (free near lambda/2), constant reference phase
  warm      - QMeterSim circuit, coil cable exactly 1 lambda/2, reference phase phi(f) = phi0 + phi1 df + phi2 df^2
  cold      - QMeterSim circuit, capacitor at the coil, supply and signal cables exactly 1 lambda/2, same phi(f)
Lineshape (physics/lineshape.py): Dulya powder, Voigt (Lorentz g, Gaussian sigma), chi' by KK, NMR-AI normalization
(absorption integral = A P); one site (C-D) or two sites (C-D + O-D: own splitting ratio, eta2 and area fraction F;
common P, f0, physical Lorentz width, sigma).
Readout: phase = a Re[v e^{-i psi(f)}] + b Im[v e^{-i psi(f)}] + c (a, b, c solved linearly).

Per event and model: stage 1 fits the circuit to the wings (line masked) from random starts; stage 2 fits everything
from the best stage-1 circuits, with P started at +-0.3 and A estimated linearly from the signal response.

usage: python model_test.py      (~10 min on 14 cores; time one job first: ONE=1)
out:   results/model_test.csv, plots/model_test_<event>.png
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from physics import qmeter as Q, lineshape as LS   # noqa: E402

DATA = ROOT / 'raw_data/cooldown_data'
EDGE = 3
LINE = (31.60, 31.92)
N_WORKERS = max(1, (os.cpu_count() or 4) - 2)
N_STAGE1 = 10

CIRC = {  # name: (unit, start, lo, hi)
    'logL0': ('log10 nH', 2.4, 1.0, 3.3), 'r_coil': ('ohm', 1.0, 0.01, 20.0), 'c_stray': ('pF', 1.0, 0.0, 30.0),
    'alpha': ('1/m', 0.03, 0.001, 0.5), 'f_res': ('MHz', 31.75, 30.5, 33.0),
}
TRIM = ('rad', np.pi, 0.5 * np.pi, 1.5 * np.pi)
PSI = {'phi1': ('rad/MHz', 0.0, -3.0, 3.0), 'phi2': ('rad/MHz2', 0.0, -10.0, 10.0)}
SIG = {
    'A': ('', 1e-4, -10.0, 10.0), 'P': ('', 0.3, -0.95, 0.95), 'f0': ('MHz', 31.756, 31.70, 31.80),
    'wq': ('MHz', 0.062, 0.035, 0.09), 'eta': ('', 0.05, 0.0, 0.5), 'g': ('', 0.03, 0.001, 0.3),
    'sigma': ('MHz', 0.002, 0.0, 0.03),
}
SITE2 = {'ratio': ('', 1.5, 1.05, 2.5), 'eta2': ('', 0.15, 0.0, 0.5), 'F': ('', 0.1, 0.0, 0.4)}


def names(model, two_site, with_signal=True):
    n = list(CIRC) + (['trim'] if model == 'liverpool' else list(PSI))
    if with_signal:
        n += list(SIG) + (list(SITE2) if two_site else [])
    return n


def spec(n):
    return TRIM if n == 'trim' else {**CIRC, **PSI, **SIG, **SITE2}[n]


def circuit_dict(model, p):
    L0 = 10 ** p['logL0']
    C = 1e12 / ((2 * np.pi * p['f_res'] * 1e6) ** 2 * L0 * 1e-9)
    d = dict(L0=L0, r_coil=p['r_coil'], c_stray=p['c_stray'], alpha=p['alpha'], C=C)
    if model == 'liverpool':
        return d | dict(trim=p['trim'])
    cab = dict(n_coil=1.0, n_sup=0.0, n_sig=0.0) if model == 'warm' else dict(n_coil=0.0, n_sup=1.0, n_sig=1.0)
    return d | cab | dict(r_damp=2.0, eta_fill=1 / (4 * np.pi))


def voltage(model, f, p, chi=0.0):
    c = circuit_dict(model, p)
    v = Q.liverpool_voltage(f, c, chi) if model == 'liverpool' else Q.tank_voltage(f, c, chi)
    if model != 'liverpool':
        df = f - Q.F_REF
        v = v * np.exp(-1j * (p['phi1'] * df + p['phi2'] * df ** 2))
    return v


def basis(v):
    return np.stack([v.real, v.imag, np.ones_like(v.real)], 1)


def chi_of(f, p, two_site):
    ts = (p['ratio'], p['eta2'], p['F']) if two_site else None
    return LS.chi(f, p['A'], p['P'], p['f0'], p['wq'], p['eta'], p['g'], p['sigma'], ts)


def model_curve(model, two_site, f, y, w, p, keep):
    """Fitted curve, readout coefficients, and the chi = 0 baseline with the same readout."""
    v = voltage(model, f, p, chi_of(f, p, two_site))
    B = basis(v)
    c = np.linalg.lstsq(B[keep] * w, y[keep] * w, rcond=None)[0]
    return B @ c, c, basis(voltage(model, f, p)) @ c


def resid_factory(model, two_site, f, y, w, keep, nm, with_signal=True):
    def resid(x):
        p = dict(zip(nm, x))
        chi = chi_of(f, p, two_site) if with_signal else 0.0
        B = basis(voltage(model, f, p, chi))[keep]
        c = np.linalg.lstsq(B * w, y[keep] * w, rcond=None)[0]
        return (B @ c - y[keep]) * w
    return resid


def load_event(file, line):
    with open(DATA / file) as fh:
        for i, l in enumerate(fh):
            if i == line:
                e = json.loads(l)
                break
    f = np.asarray(e['freq_list'], float)
    y = np.asarray(e['phase'], float)
    keep = np.zeros(len(f), bool)
    keep[EDGE:-EDGE] = True
    s = np.median(np.abs(np.diff(y, 2))) / 0.6745 / np.sqrt(6)        # robust per-point noise
    return f, y, keep, s, e


def fit_job(job):
    model, two_site, ev, seed = job
    f, y, keep, s, _ = load_event(ev['file'], ev['line'])
    w = 1.0 / s
    rng = np.random.default_rng(seed)
    # stage 1: circuit on the wings
    wing = keep & ~((f > LINE[0]) & (f < LINE[1]))
    n1 = names(model, two_site, with_signal=False)
    lo1, hi1 = np.array([spec(n)[2] for n in n1]), np.array([spec(n)[3] for n in n1])
    r1 = resid_factory(model, two_site, f, y, w, wing, n1, with_signal=False)
    stage1 = []
    for _ in range(N_STAGE1):
        x0 = np.array([spec(n)[1] for n in n1], float)
        x0[n1.index('logL0')] = rng.uniform(1.5, 3.1)
        x0[n1.index('r_coil')] = 10 ** rng.uniform(-1, 1)
        x0[n1.index('alpha')] = 10 ** rng.uniform(-2.5, -1)
        x0[n1.index('c_stray')] = rng.uniform(0, 5)
        x0[n1.index('f_res')] = rng.uniform(31.4, 32.1)
        try:
            res = least_squares(r1, np.clip(x0, lo1, hi1), bounds=(lo1, hi1), x_scale='jac', max_nfev=400)
            stage1.append(res)
        except (ValueError, np.linalg.LinAlgError):
            pass
    stage1.sort(key=lambda r: r.cost)
    # stage 2: full fit from the best 3 circuits x P = +-0.3
    nm = names(model, two_site)
    lo, hi = np.array([spec(n)[2] for n in nm]), np.array([spec(n)[3] for n in nm])
    rf = resid_factory(model, two_site, f, y, w, keep, nm)
    best = None
    for r in stage1[:3]:
        for P0 in (0.3, -0.3):
            p = dict(zip(n1, r.x)) | {n: spec(n)[1] for n in nm if n not in n1} | {'P': P0}
            # A from the linear signal response
            p['A'] = 1e-4
            fit_bg = model_curve(model, two_site, f, y, w, p | {'A': 0.0}, wing)
            fit_s = model_curve(model, two_site, f, y, w, p, wing)
            resp, d = (fit_s[0] - fit_bg[0])[keep], (y - fit_bg[0])[keep]
            p['A'] = float(np.clip(1e-4 * (resp @ d) / (resp @ resp + 1e-300), -5.0, 5.0))
            x0 = np.clip(np.array([p[n] for n in nm], float), lo, hi)
            try:
                res = least_squares(rf, x0, bounds=(lo, hi), x_scale='jac', max_nfev=600)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if best is None or res.cost < best.cost:
                best = res
    p = dict(zip(nm, best.x))
    at = [n for n, v, l, h in zip(nm, best.x, lo, hi) if (v - l) < 1e-3 * (h - l) or (h - v) < 1e-3 * (h - l)]
    chi2 = 2 * best.cost
    return dict(event=ev['tag'], model=model, sites=2 if two_site else 1, chi2=chi2, ndof=int(keep.sum()) - len(nm) - 3,
                chi2_dof=chi2 / (keep.sum() - len(nm) - 3), noise_uV=1e6 * s, at_bound=','.join(at),
                stage1_chi2_dof=2 * stage1[0].cost / (wing.sum() - len(n1) - 3), **p)


def pick_events():
    """Main tune at 4.858 T: per window, the event with the largest line and one with about half of it."""
    ev = pd.read_csv(ROOT / 'baseline_fit/cache/events_tune.csv', parse_dates=['t'])
    ev = ev[(ev.label == 'Polarize') & ev.tune.isin([1533, 1534]) & ((ev.B_T - 4.8578).abs() < 1e-3)]
    out = []
    for fmin, tag in [(31.35, 'wide'), (31.55, 'narrow')]:
        sub = ev[np.isclose(ev.fmin, fmin)].iloc[::40]
        amp = []
        for _, r in sub.iterrows():
            f, y, keep, s, e = load_event(r.file, r.line)
            fs = np.asarray(e['fitsub'])
            amp.append(np.abs(fs[(f > 31.66) & (f < 31.86)]).max())
        sub = sub.assign(amp=amp).sort_values('amp')
        for q, name in [(1.0, 'high'), (0.5, 'mid')]:
            r = sub.iloc[min(int(q * (len(sub) - 1)), len(sub) - 1)]
            out.append(dict(file=r.file, line=int(r.line), t=str(r.t), tag=f"{tag}_{name}", amp_mV=1e3 * r.amp))
    return out


def plot_event(ev, rows):
    f, y, keep, s, _ = load_event(ev['file'], ev['line'])
    w = 1 / s
    col = {'liverpool': '#7d3c98', 'warm': '#c0392b', 'cold': '#2471a3'}
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.5))
    for i, ts in enumerate((False, True)):
        for _, r in rows[rows.sites == (2 if ts else 1)].iterrows():
            p = {n: r[n] for n in names(r.model, ts)}
            fit, c, bg = model_curve(r.model, ts, f, y, w, p, keep)
            lab = f"{r.model}: P = {r.P:+.3f}, chi2/dof {r.chi2_dof:.2f}"
            if r.model == 'liverpool':
                ax[i, 0].plot(f[keep], 1e3 * y[keep], 'k.', ms=2, label='raw PSD (phase)')
            ax[i, 0].plot(f[keep], 1e3 * fit[keep], color=col[r.model], lw=1, label=lab)
            ax[i, 1].plot(f[keep], 1e3 * (y - bg)[keep], '.', color=col[r.model], ms=1.5, alpha=0.5)
            ax[i, 1].plot(f[keep], 1e3 * (fit - bg)[keep], color=col[r.model], lw=1.4, label=r.model)
            ax[i, 2].plot(f[keep], 1e6 * (y - fit)[keep], color=col[r.model], lw=0.7, alpha=0.8,
                          label=f"{r.model}: rms {1e6 * np.std((y - fit)[keep]):.0f} uV")
        site = 'two sites (C-D + O-D)' if ts else 'one site'
        ax[i, 0].set(title=f'{ev["tag"]} {ev["t"][:19]}: raw PSD and fits, {site}', xlabel='f (MHz)', ylabel='mV')
        ax[i, 1].set(title='NMR signal = data - own fitted baseline (dots), model (lines)', xlabel='f (MHz)', ylabel='mV')
        ax[i, 2].set(title=f'Residual (noise {1e6 * s:.0f} uV per point)', xlabel='f (MHz)', ylabel='uV')
        for a in ax[i]:
            a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(HERE / f'plots/model_test_{ev["tag"]}.png', dpi=110)
    plt.close(fig)


def main():
    t0 = time.time()
    events = pick_events()
    for e in events:
        print(e)
    jobs = [(m, ts, e, 17 + i) for i, e in enumerate(events) for m in ('liverpool', 'warm', 'cold') for ts in (False, True)]
    if os.environ.get('ONE'):
        t1 = time.time(); r = fit_job(jobs[int(os.environ['ONE']) - 1]); print(r); print(f'one job: {time.time() - t1:.0f} s'); return
    with Pool(min(N_WORKERS, len(jobs))) as pool:
        df = pd.DataFrame(pool.map(fit_job, jobs))
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'plots').mkdir(exist_ok=True)
    df.to_csv(HERE / 'results/model_test.csv', index=False)
    pd.set_option('display.width', 250)
    cols = ['event', 'model', 'sites', 'chi2_dof', 'P', 'f0', 'wq', 'eta', 'g', 'sigma', 'ratio', 'eta2', 'F',
            'f_res', 'logL0', 'at_bound']
    print(df[[c for c in cols if c in df]].round(4).to_string(index=False))
    for e in events:
        plot_event(e, df[df.event == e['tag']])
    print(f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
