"""Warm vs cold tank with every cable matched to an exact multiple of lambda/2 at the Larmor frequency (31.75 MHz).

That is how the Liverpool Q-meter is set up (the cable is trimmed to n lambda/2), so the cable lengths are fixed
integers here, not fit parameters (fit_topology.py let them float; the best warm fit drifted to 1.10 lambda/2).
    warm: coil cable n_coil = 1, 2, 3 lambda/2; no supply or signal cable
    cold: capacitor at the coil (n_coil = 0); supply and signal cables n_sup, n_sig = 1 or 2 lambda/2
Same data, readout and free circuit parameters as fit_topology.py (L0, r_coil, c_stray, alpha, C, tau, chi' tail).
Each configuration is fitted from 2 x N_STARTS random starts (split over two workers). Then the same test chi
(show_warm_vs_cold.py) goes through every fitted circuit, read out at the production setting.

usage: python fit_matched.py     (~8 min on 14 cores; time one job first: ONE=1)
out:   results/matched_scan.csv, results/matched_best.json, plots/4_matched_signal.png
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fit_topology as T                        # noqa: E402
import show_warm_vs_cold as S                   # noqa: E402
from physics import qmeter as Q, fitting as F   # noqa: E402

N_STARTS = int(os.environ.get('N_STARTS', 6))   # per job; two jobs (seeds) per configuration
CONFIGS = [('warm', dict(n_coil=n, n_sup=0.0, n_sig=0.0)) for n in (1.0, 2.0, 3.0)] + \
          [('cold', dict(n_coil=0.0, n_sup=a, n_sig=b)) for a in (1.0, 2.0) for b in (1.0, 2.0)]
FREE = ['L0', 'r_coil', 'c_stray', 'alpha', 'C', 'tau', 'a1', 'a2']


def label(fam, cab):
    return f"warm, coil {cab['n_coil']:.0f}" if fam == 'warm' else f"cold, sup {cab['n_sup']:.0f} sig {cab['n_sig']:.0f}"


def fit(job):
    ci, seed, f, sweeps = job
    fam, cab = CONFIGS[ci]
    pk = F.Packer(FREE, dict(r_damp=2.0, **cab), bounds=T.TAIL_BOUNDS)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(N_STARTS):
        try:
            res = least_squares(T.residuals, T.random_start(rng, pk), bounds=(pk.lo, pk.hi), x_scale='jac',
                                max_nfev=1500, args=(pk, f, sweeps))
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(res.cost) and (best is None or res.cost < best.cost):
            best = res
    r, p, fits = T.residuals(best.x, pk, f, sweeps, full=True)
    return dict(config=label(fam, cab), family=fam, chi2=float(r @ r), n_res=len(r),
                n_par=len(FREE) + (6 + 2 * T.PHASE_ORDER) * len(sweeps),
                rms_base_ph_uV=1e6 * fits[0]['rms_phase'], rms_base_di_uV=1e6 * fits[0]['rms_diode'],
                rms_map_ph_uV=1e6 * np.median([s['rms_phase'] for s in fits[1:]]),
                at_bound=','.join(pk.at_bound(best.x)), f_res=Q.resonance_mhz(p),
                **{k: p[k] for k in Q.HARDWARE_NAMES + ['C', 'tau', 'a1', 'a2']})


def horn_ratio(f, y):
    lo, hi = (f > 31.66) & (f < 31.73), (f > 31.78) & (f < 31.85)
    return y[hi][np.argmax(np.abs(y[hi]))] / y[lo][np.argmax(np.abs(y[lo]))]


def main():
    t0 = time.time()
    f, sweeps = T.load()
    jobs = [(ci, 100 * ci + s, f, sweeps) for ci in range(len(CONFIGS)) for s in range(2)]
    if os.environ.get('ONE'):
        t1 = time.time(); print(fit(jobs[0])); print(f'one job: {time.time() - t1:.0f} s'); return
    with Pool(min(T.N_WORKERS, len(jobs))) as pool:
        df = pd.DataFrame(pool.map(fit, jobs))
    df = df.sort_values('chi2').groupby('config', sort=False).head(1).copy()   # best seed per configuration
    df['chi2_dof'] = df.chi2 / (df.n_res - df.n_par)

    # the same test chi through every fitted circuit
    chi, r = S.test_chi(f)
    curves = {}
    for _, row in df.iterrows():
        c = S.model_curves({k: row[k] for k in Q.HARDWARE_NAMES + ['C', 'tau', 'a1', 'a2']}, f, sweeps, chi)
        curves[row.config] = c
        df.loc[_, 'sig_phase_peak_uV'] = 1e6 * np.abs(c['sig_phase']).max()
        df.loc[_, 'horn_ratio_phase'] = horn_ratio(f, c['sig_phase'])
        df.loc[_, 'sig_diode_peak_uV'] = 1e6 * np.abs(c['sig_diode']).max()
    df = df.sort_values(['family', 'config'], ascending=[False, True])
    (HERE / 'results').mkdir(exist_ok=True)
    df.to_csv(HERE / 'results/matched_scan.csv', index=False)
    best = {fam: df[df.family == fam].sort_values('chi2').iloc[0].to_dict() for fam in ('warm', 'cold')}
    (HERE / 'results/matched_best.json').write_text(json.dumps(best, indent=1, default=str))
    pd.set_option('display.width', 250)
    print(df[['config', 'chi2_dof', 'rms_base_ph_uV', 'rms_base_di_uV', 'rms_map_ph_uV', 'L0', 'r_coil', 'C',
              'alpha', 'tau', 'f_res', 'at_bound', 'sig_phase_peak_uV', 'horn_ratio_phase',
              'sig_diode_peak_uV']].round(3).to_string(index=False))
    print(f'true horn ratio of the test chi: r = {r:.2f}')

    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
    sty = {'warm': ('#c0392b', ['-', '--', ':']), 'cold': ('#2471a3', ['-', '--', ':', '-.'])}
    seen = {'warm': 0, 'cold': 0}
    m = (f > 31.55) & (f < 31.95)
    for _, row in df.iterrows():
        col, ls = sty[row.family]
        st = ls[seen[row.family]]; seen[row.family] += 1
        c = curves[row.config]
        lab = f"{row.config}: chi2/dof {row.chi2_dof:.3f}"
        ax[0].plot(f[sweeps[0]['keep']], 1e6 * (sweeps[0]['phase'] - c['base_phase'])[sweeps[0]['keep']]
                   + 40 * (len(curves) - list(curves).index(row.config)), color=col, ls='-', lw=0.6)
        for j, key in enumerate(['phase', 'diode']):
            y = c[f'sig_{key}']
            ax[j + 1].plot(f, y / np.abs(y[m]).max(), color=col, ls=st, lw=1.5,
                           label=f"{row.config} ({1e6 * np.abs(y[m]).max():.0f} uV"
                                 + (f", ratio {row.horn_ratio_phase:+.2f})" if key == 'phase' else ")"))
        ax[0].text(32.16, 40 * (len(curves) - list(curves).index(row.config)), lab, fontsize=7, va='center')
    ax[0].set(title='Phase residuals on the 5 T baseline mean (offset 40 uV each)', xlabel='f (MHz)',
              ylabel='data - fit (uV)', xlim=(31.35, 32.6))
    for j, key in enumerate(['phase', 'diode']):
        a = ax[j + 1]
        a.axhline(0, c='gray', lw=0.5)
        a.set(title=f'Same test chi (P = {S.P_TEST}, r = {r:.2f}), {key} output\n'
                    f'normalized to each peak; production readout', xlabel='f (MHz)', xlim=(31.55, 31.95),
              ylabel='signal / its own peak')
        a.legend(fontsize=7)
    fig.suptitle('Every cable matched to n lambda/2 at 31.75 MHz: warm (red) vs cold (blue)', fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / 'plots/4_matched_signal.png', dpi=130)
    print(f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
