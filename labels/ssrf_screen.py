"""Find SSRF-manipulated sweeps (a horn partly burned by semi-saturating RF to raise the tensor polarization).

The SSRF EPICS log (raw_data/cooldown_data/ssrf/) is empty for this cooldown and no event field records SSRF, so the
burned sweeps are found from the line itself. Test, independent of P: an unburned (Boltzmann) line is
    chi = A [r I+ + I-]      for any P,
and the circuit mixes absorption and dispersion, so the online-subtracted signal (fitsub) of any unburned sweep is a
linear combination of Re/Im of I+ and I- (two-site Dulya shapes with the model-test lineshape parameters) plus a
quadratic (wing-subtraction leftovers). A burned horn is a local hole that this basis cannot follow. Metric:
excess residual in the line region, in units of the per-point noise; a high-P reference shows what's normal.

usage: python ssrf_screen.py          (~1-2 min on 14 cores; every Polarize event of the main tune)
out:   results/ssrf_screen.csv, plots/ssrf_screen.png
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from physics import lineshape as LS   # noqa: E402

DATA = ROOT / 'raw_data/cooldown_data'
EDGE = 3
LINE = (31.62, 31.89)
BAND = (31.700, 31.730)     # next to the small horn, where the SSRF burn shows up (12-10 19:12:49)
# median two-site warm fits of the model test (labels/results/model_test.csv, without narrow_high)
LSP = dict(f0=31.7555, wq=0.0651, eta=0.0845, g=0.001, sigma=0.0016, two_site=(1.32, 0.075, 0.07))
SMOOTH, ON, OFF, PRE = 9, 0.04, 0.015, 3   # events; band/peak thresholds; events flagged before an onset
HOLD = pd.Timedelta('5min')               # kept flagged after the band is back
WEAK_FRAC = 0.25                          # lines below 25 % of the window's largest are not used for fits
N_WORKERS = max(1, (os.cpu_count() or 4) - 2)
_BASIS = {}


def basis(f):
    key = (round(f[0], 5), round(f[-1], 5), len(f))
    if key not in _BASIS:
        P1, P2 = 0.2, 0.6
        r1, r2 = LS.p_to_r(P1), LS.p_to_r(P2)
        c1 = LS.chi(f, 1.0, P1, LSP['f0'], LSP['wq'], LSP['eta'], LSP['g'], LSP['sigma'], LSP['two_site'])
        c2 = LS.chi(f, 1.0, P2, LSP['f0'], LSP['wq'], LSP['eta'], LSP['g'], LSP['sigma'], LSP['two_site'])
        ip = (c1 - c2) / (r1 - r2)
        im = c1 - r1 * ip
        df = f - f.mean()
        B = np.stack([ip.real, ip.imag, im.real, im.imag, np.ones_like(f), df, df ** 2], 1)
        _BASIS[key] = B / np.abs(B).max(0)
    return _BASIS[key]


def scan_file(args):
    file, rows = args
    want = {r['line']: r for r in rows}
    out = []
    with open(DATA / file) as fh:
        for i, l in enumerate(fh):
            if i not in want:
                continue
            e = json.loads(l)
            f = np.asarray(e['freq_list'], float)
            y = np.asarray(e['fitsub'], float)
            ph = np.asarray(e['phase'], float)
            k = np.zeros(len(f), bool); k[EDGE:-EDGE] = True
            s = np.median(np.abs(np.diff(ph, 2))) / 0.6745 / np.sqrt(6)
            B = basis(f)
            c = np.linalg.lstsq(B[k], y[k], rcond=None)[0]
            fit = B @ c
            res = y - fit
            line = k & (f > LINE[0]) & (f < LINE[1])
            line_part = B[:, :4] @ c[:4]
            sig = np.abs(line_part[line]).max()
            sgn = -np.sign(line_part[line][np.argmax(np.abs(line_part[line]))])   # +1 when the horns point down
            band = k & (f > BAND[0]) & (f < BAND[1])
            out.append(dict(want[i], area=float(e['area']), peak_mV=1e3 * sig, noise_uV=1e6 * s,
                            chi_line=float(np.sqrt(np.mean((res[line] / s) ** 2))),
                            chi_wing=float(np.sqrt(np.mean((res[k & ~line] / s) ** 2))),
                            res_frac=float(np.sqrt(np.mean(res[line] ** 2)) / sig),
                            band=float(sgn * res[band].mean() / sig),                 # signed, + = against the line
                            band_raw=float(sgn * y[band].mean() / sig)))
    return out


def main():
    ev = pd.read_csv(ROOT / 'baseline_fit/cache/events_tune.csv', parse_dates=['t'])
    ev = ev[(ev.label == 'Polarize') & ev.tune.isin([1533, 1534]) & ((ev.B_T - 4.8578).abs() < 1e-3)]
    jobs = [(f, g[['file', 'line', 't', 'fmin']].to_dict('records')) for f, g in ev.groupby('file')]
    with Pool(N_WORKERS) as pool:
        df = pd.DataFrame([r for part in pool.map(scan_file, jobs) for r in part]).sort_values('t')
    # SSRF flag: the small-horn band residual (signed, + = against the line), smoothed over SMOOTH events, above
    # ON; an episode is extended until the smoothed value is back below OFF for HOLD; plus unstable stretches
    # (event-to-event scatter of the band far above normal) and weak lines
    df['excess'] = np.sqrt(np.clip(df.chi_line ** 2 - df.chi_wing ** 2, 0, None)) * df.noise_uV * 1e-3 / df.peak_mV
    parts = []
    for fmin, d in df.groupby('fmin'):
        d = d.sort_values('t').copy()
        base = d.band.median()
        sm = (d.band - base).rolling(SMOOTH, center=True, min_periods=1).median()
        dev = (d.band - base - sm).abs() * d.peak_mV * 1e3 / d.noise_uV    # in units of the per-point noise
        jit = 1.4826 * dev.rolling(SMOOTH * 6, center=True, min_periods=5).median()   # robust: single spikes don't count
        jit0 = 1.4826 * dev.median()
        d['band_sm'] = sm
        d['unstable'] = jit > 3 * jit0
        d['outlier'] = dev > 8 * jit0                     # single odd sweep: dropped alone, no episode
        d['weak'] = d.peak_mV < WEAK_FRAC * d.peak_mV.quantile(0.99)
        on = (sm > ON).values | d.unstable.values
        t = d.t.values
        flag = np.zeros(len(d), bool)
        i = 0
        while i < len(d):
            if on[i]:
                j = i
                while j < len(d) and (sm.values[j] > OFF or on[j]):
                    j += 1
                t_end = t[min(j, len(d) - 1)] + np.timedelta64(int(HOLD.total_seconds()), 's')
                while j < len(d) and t[j] <= t_end:
                    j += 1
                flag[max(0, i - PRE):j] = True
                i = j
            else:
                i += 1
        d['ssrf'] = flag
        d['outlier'] = d.outlier & ~flag
        parts.append(d)
    df = pd.concat(parts).sort_values('t')
    df['use'] = ~df.ssrf & ~df.weak & ~df.outlier
    (HERE / 'results').mkdir(exist_ok=True)
    df.to_csv(HERE / 'results/ssrf_screen.csv', index=False)
    print(f'{len(df)} events; SSRF/unstable {int(df.ssrf.sum())}, single outliers {int(df.outlier.sum())}, '
          f'weak {int(df.weak.sum())}, usable {int(df.use.sum())}')
    g = (df.ssrf != df.ssrf.shift()).cumsum()
    ep = df[df.ssrf].groupby(g[df.ssrf]).agg(t0=('t', 'min'), t1=('t', 'max'), n=('t', 'size'), fmin=('fmin', 'first'),
                                              band_max=('band_sm', 'max'), peak_max=('peak_mV', 'max'),
                                              unstable=('unstable', 'mean'))
    ep['minutes'] = (ep.t1 - ep.t0).dt.total_seconds() / 60
    print('flagged episodes:'); print(ep.round(3).to_string(index=False))
    ep.to_csv(HERE / 'results/ssrf_episodes.csv', index=False)

    fig, ax = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    for fmin, c in ((31.35, '#c0392b'), (31.55, '#2471a3')):
        d = df[np.isclose(df.fmin, fmin)]
        lab = 'wide' if fmin < 31.4 else 'narrow'
        ax[0].plot(d.t, d.band, '.', ms=1.2, color=c, label=f'{lab} window')
        ax[0].plot(d.t[d.ssrf], d.band[d.ssrf], 'k.', ms=1.5)
        ax[1].plot(d.t, d.peak_mV, '.', ms=1.2, color=c, label=lab)
        ax[1].plot(d.t[d.ssrf], d.peak_mV[d.ssrf], 'k.', ms=1.5)
    ax[0].plot([], [], 'k.', label='flagged: SSRF episode or unstable')
    ax[0].set(ylim=(-0.15, 0.4), ylabel='small-horn band residual / peak',
              title='SSRF screen: non-Boltzmann residual next to the small horn (31.70-31.73 MHz), + = against the line')
    ax[1].set(ylabel='line peak (mV)', xlabel='time (UTC)')
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=8, markerscale=6)
    fig.tight_layout(); fig.savefig(HERE / 'plots/ssrf_screen.png', dpi=110)


if __name__ == '__main__':
    main()
