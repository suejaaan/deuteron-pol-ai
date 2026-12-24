"""Joint fit of the main tune (1533/1534: diode_vout 0.886, phase_vout 0.580, 4.858 T), warm circuit, two sites.

Same scheme as the RGC segment-joint fit (RGC_Pol_Analysis/label_dataset/segment_fit.py), adapted:
  shared by all events:  circuit  logL0, r_coil, c_stray, alpha, f_res      (one tune = one circuit)
                         phase-shifter dispersion  phi1, phi2                (one phase_vout setting)
                         lineshape  wq, eta, sigma, O-D site ratio, eta2, F  (material constants)
  per event:             A, P, f0, g                                          (signal)
                         readout a, b, c by linear least squares              (gain / phase / offset drift)
Both sweep windows (31.35-32.15 and 31.55-31.95 MHz) are fitted together, so the wide window's long wings pin
the circuit that the narrow window then uses.

Procedure (RGC criteria):
  1. events: main tune, 4.858 T, Polarize, usable in ssrf_screen.py (no SSRF-burned or unstable sweeps, no weak
     lines), not within 20 min after a burn; picks spread over 6 time blocks, two with both windows (continuity)
  2. starts: the warm circuits of the model test (labels/model_test.py), never the online P; screened with the
     shared part fixed on 3 events; P started at +-0.3 per event (sign from the fit, not from online)
  3. joint fit (sparse Jacobian) from the best 3 starts -> circuit systematic; stuck events rescued from
     their neighbours
  4. drift test: each time block refitted on its own (shared part free per block) from the best solution
  5. P stability: each event refitted with the best shared part fixed from P = 0.12 and 0.5
  6. cc-free check: P / online area (area is the cc-free sum of fitsub; cc never used)

usage: python joint_fit.py          (TIME=1: time one model evaluation and one Jacobian, then stop)
out:   results/joint/{picks.csv, solutions.json, events.csv}, plots/joint_*.png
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
from scipy.sparse import lil_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import model_test as MT   # noqa: E402  (warm circuit, lineshape, readout basis, event loader)

OUT = HERE / 'results' / 'joint'
MODEL = 'warm'
N_WORKERS = max(1, (os.cpu_count() or 4) - 2)
SHARED = ['logL0', 'r_coil', 'c_stray', 'alpha', 'f_res', 'phi1', 'phi2', 'wq', 'eta', 'sigma', 'ratio', 'eta2', 'F']
OWN = ['A', 'P', 'f0', 'g']
NS, NO = len(SHARED), len(OWN)
SH_LO = np.array([MT.spec(n)[2] for n in SHARED]); SH_HI = np.array([MT.spec(n)[3] for n in SHARED])
OW_LO = np.array([MT.spec(n)[2] for n in OWN]); OW_HI = np.array([MT.spec(n)[3] for n in OWN])
G0, F00 = 0.003, 31.7555
BLOCKS = [  # (name, start, stop) UTC; two contain both windows
    ('B1 wide 12-09 18-22', '2026-12-09 18:00', '2026-12-09 22:00'),
    ('B2 both 12-09 22-24', '2026-12-09 22:00', '2026-12-10 00:00'),
    ('B3 narrow 12-10 00-04', '2026-12-10 00:00', '2026-12-10 04:00'),
    ('B4 both 12-10 04-06', '2026-12-10 04:00', '2026-12-10 06:00'),
    ('B5 narrow 12-10 12-18', '2026-12-10 12:00', '2026-12-10 18:00'),
    ('B6 narrow 12-10 18-24', '2026-12-10 18:00', '2026-12-11 00:00'),
]
PER_BLOCK = 5
POST_BURN = pd.Timedelta('20min')   # margin after a clear SSRF burn (band residual > 0.05 of the peak)
N_SCREEN, N_JOINT = 3, 3
RESCUE = 2.0


# ------------------------------------------------------------------------------------------------ events
class Event:
    def __init__(self, row):
        self.f, self.y, self.keep, self.s, e = MT.load_event(row['file'], int(row['line']))
        self.w = 1.0 / self.s
        self.meta = dict(row)
        self._chi = {}

    def chi(self, sh, own):
        key = tuple(np.round(np.r_[sh[7:], own], 14))
        c = self._chi.get(key)
        if c is None:
            p = dict(zip(SHARED, sh)) | dict(zip(OWN, own))
            c = MT.chi_of(self.f, p, True)
            if len(self._chi) > 3:
                self._chi.pop(next(iter(self._chi)))
            self._chi[key] = c
        return c

    def curves(self, sh, own, mask=None):
        """fit, chi=0 baseline (same readout), readout coefficients."""
        mask = self.keep if mask is None else mask
        p = dict(zip(SHARED, sh))
        B = MT.basis(MT.voltage(MODEL, self.f, p, self.chi(sh, own)))
        c = np.linalg.lstsq(B[mask] * self.w, self.y[mask] * self.w, rcond=None)[0]
        B0 = MT.basis(MT.voltage(MODEL, self.f, p))
        return B @ c, B0 @ c, c

    def resid(self, sh, own):
        p = dict(zip(SHARED, sh))
        B = MT.basis(MT.voltage(MODEL, self.f, p, self.chi(sh, own)))[self.keep]
        c = np.linalg.lstsq(B * self.w, self.y[self.keep] * self.w, rcond=None)[0]
        return (B @ c - self.y[self.keep]) * self.w

    def own_start(self, sh, P0):
        """A from the linear signal response through this circuit (readout from the wings)."""
        wing = self.keep & ~((self.f > MT.LINE[0]) & (self.f < MT.LINE[1]))
        own = np.array([1e-3, P0, F00, G0])
        fit, bg, _ = self.curves(sh, own, wing)
        bg0 = self.curves(sh, np.array([0.0, P0, F00, G0]), wing)[0]
        resp, d = (fit - bg0)[self.keep], (self.y - bg0)[self.keep]
        own[0] = np.clip(1e-3 * (resp @ d) / (resp @ resp + 1e-300), 0.8 * OW_LO[0], 0.8 * OW_HI[0])
        return own


def fit_own(ev, sh, own0, max_nfev=300):
    r = least_squares(lambda o: ev.resid(sh, o), np.clip(own0, OW_LO + 1e-9, OW_HI - 1e-9),
                      bounds=(OW_LO, OW_HI), x_scale='jac', max_nfev=max_nfev)
    return r.x, r.cost


def best_own(ev, sh, P0s=(0.3, -0.3), max_nfev=300):
    best = None
    for P0 in P0s:
        try:
            o, c = fit_own(ev, sh, ev.own_start(sh, P0), max_nfev)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or c < best[1]:
            best = (o, c)
    return best


def joint_fit(evs, sh0, owns0, max_nfev=150):
    n = len(evs)
    nb = [int(e.keep.sum()) for e in evs]
    lo = np.concatenate([SH_LO] + [OW_LO] * n); hi = np.concatenate([SH_HI] + [OW_HI] * n)
    x0 = np.clip(np.concatenate([sh0] + list(owns0)), lo + 1e-9, hi - 1e-9)
    sp = lil_matrix((sum(nb), len(x0)), dtype=int)
    sp[:, :NS] = 1
    r0 = 0
    for i in range(n):
        sp[r0:r0 + nb[i], NS + NO * i:NS + NO * (i + 1)] = 1
        r0 += nb[i]

    def resid(x):
        return np.concatenate([e.resid(x[:NS], x[NS + NO * i:NS + NO * (i + 1)]) for i, e in enumerate(evs)])

    r = least_squares(resid, x0, bounds=(lo, hi), x_scale='jac', jac_sparsity=sp, max_nfev=max_nfev)
    return r.x[:NS], [r.x[NS + NO * i:NS + NO * (i + 1)] for i in range(n)], r.cost, r.nfev


def chi2_dof(ev, sh, own):
    return float(np.sum(ev.resid(sh, own) ** 2) / (ev.keep.sum() - NO - 3))


# ------------------------------------------------------------------------------------------------ selection
def select_events():
    """Usable events from ssrf_screen.py (no SSRF episode, no unstable stretch, no single outlier, not weak), not
    within POST_BURN after a clear burn; PER_BLOCK picks spread in time per block and window."""
    sc = pd.read_csv(HERE / 'results/ssrf_screen.csv', parse_dates=['t'])
    ep = pd.read_csv(HERE / 'results/ssrf_episodes.csv', parse_dates=['t0', 't1'])
    good = sc[sc.use].copy()
    for _, e in ep[ep.band_max > 0.05].iterrows():
        good = good[~((good.t > e.t1) & (good.t < e.t1 + POST_BURN))]
    picks = []
    for name, t0, t1 in BLOCKS:
        b = good[(good.t >= pd.Timestamp(t0, tz='UTC')) & (good.t < pd.Timestamp(t1, tz='UTC'))]
        wins = sorted(b.fmin.unique())
        for fmin in wins:
            bw = b[np.isclose(b.fmin, fmin)]
            k = PER_BLOCK if len(wins) == 1 else max(3, PER_BLOCK // len(wins) + 1)
            idx = np.linspace(0, len(bw) - 1, min(k, len(bw))).round().astype(int)
            picks += [dict(r, block=name) for r in bw.iloc[idx].to_dict('records')]
    return sc, pd.DataFrame(picks).sort_values('t').reset_index(drop=True)


ROOT_EV = MT.ROOT / 'baseline_fit/cache/events_tune.csv'


# ------------------------------------------------------------------------------------------------ jobs
def load_events(picks):
    return [Event(r) for r in picks.to_dict('records')]


def start_list():
    mt = pd.read_csv(HERE / 'results/model_test.csv')
    mt = mt[(mt.model == MODEL) & (mt.event != 'narrow_high')]
    shared_sig = mt[mt.sites == 2][['wq', 'eta', 'sigma', 'ratio', 'eta2', 'F']].median()
    starts = []
    for _, r in mt.iterrows():
        sh = np.array([r[n] if n in r and not (isinstance(r[n], float) and np.isnan(r[n])) else shared_sig[n]
                       for n in SHARED], float)
        sh[7:] = shared_sig.values               # common lineshape start
        starts.append((f"{r.event} {r.sites}site", np.clip(sh, SH_LO + 1e-9, SH_HI - 1e-9)))
    return starts


def screen(args):
    label, sh, picks = args
    evs = load_events(picks)
    cost = sum(best_own(e, sh, max_nfev=200)[1] for e in evs)
    return label, float(cost)


def joint_job(args):
    label, sh, picks, owns0 = args
    t0 = time.time()
    evs = load_events(picks)
    owns = owns0 if owns0 is not None else [best_own(e, sh)[0] for e in evs]
    sh, owns, cost, nfev = joint_fit(evs, sh, owns)
    chi = np.array([chi2_dof(e, sh, o) for e, o in zip(evs, owns)])
    bad = np.flatnonzero(chi > RESCUE * np.median(chi))
    for i in bad:
        cands = [fit_own(evs[i], sh, owns[j]) for j in (i - 1, i + 1) if 0 <= j < len(evs) and j not in bad]
        cands.append(best_own(evs[i], sh))
        o, c = min(cands, key=lambda t: t[1])
        owns[i] = o
    if len(bad):
        sh, owns, cost, n2 = joint_fit(evs, sh, owns, max_nfev=60)
        nfev += n2
    return dict(label=label, cost=float(cost), nfev=int(nfev), rescued=int(len(bad)), seconds=round(time.time() - t0),
                shared=dict(zip(SHARED, map(float, sh))),
                own=[dict(zip(OWN, map(float, o))) for o in owns],
                chi2_dof=[chi2_dof(e, sh, o) for e, o in zip(evs, owns)])


def stability_job(args):
    row, sh = args
    e = Event(row)
    out = {}
    for P0 in (0.12, 0.5):
        o, c = fit_own(e, sh, e.own_start(sh, P0))
        out[f'P_from_{P0}'.replace('.', '_')] = float(o[1])
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (HERE / 'plots').mkdir(exist_ok=True)
    t0 = time.time()
    sc, picks = select_events()
    picks.to_csv(OUT / 'picks.csv', index=False)
    print(f'screen: {len(sc)} events, usable {int(sc.use.sum())}; {len(picks)} picks  [{time.time() - t0:.0f} s]', flush=True)
    print(picks.groupby(['block', 'fmin']).size().to_string(), flush=True)

    starts = start_list()
    if os.environ.get('TIME'):
        evs = load_events(picks)
        sh = starts[0][1]
        t1 = time.time(); owns = [best_own(e, sh, max_nfev=50)[0] for e in evs]
        print(f'own starts (2 x 50 nfev x {len(evs)} events): {time.time() - t1:.1f} s')
        x = np.concatenate([sh] + owns)
        t1 = time.time(); [e.resid(x[:NS], o) for e, o in zip(evs, owns)]
        tf = time.time() - t1
        print(f'one full evaluation ({len(evs)} events): {tf:.2f} s; Jacobian ~{(NS + NO + 1) * tf:.0f} s '
              f'(fewer with the chi cache); 150 nfev ~{150 * (NS + NO + 2) * tf / 60:.0f} min upper bound')
        return

    if not os.environ.get('POST'):
        scr_ev = picks.iloc[np.linspace(0, len(picks) - 1, N_SCREEN).round().astype(int)]
        with Pool(N_WORKERS) as pool:
            scr = sorted(pool.map(screen, [(lab, sh, scr_ev) for lab, sh in starts]), key=lambda t: t[1])
            print('screen of starts:', [(l, round(c, 1)) for l, c in scr], f'[{time.time() - t0:.0f} s]', flush=True)
            best = [s for s in starts if s[0] in {l for l, _ in scr[:N_JOINT]}]
            jobs = [(f'global | {lab}', sh, picks, None) for lab, sh in best]
            top = dict(starts)[scr[0][0]]
            for name, _, _ in BLOCKS:
                jobs.append((f'block | {name}', top, picks[picks.block == name].reset_index(drop=True), None))
            sols = pool.map(joint_job, jobs, chunksize=1)
            print(f'joint fits done [{time.time() - t0:.0f} s]', flush=True)
        (OUT / 'solutions.json').write_text(json.dumps(sols, indent=1, default=str))
    sols = json.loads((OUT / 'solutions.json').read_text())
    glob = sorted([s for s in sols if s['label'].startswith('global')], key=lambda s: s['cost'])
    shb = np.array([glob[0]['shared'][n] for n in SHARED])
    with Pool(N_WORKERS) as pool:
        stab = pool.map(stability_job, [(r, shb) for r in picks.to_dict('records')])

    # per-event table
    df = picks.copy()
    for k, s in enumerate(glob):
        df[f'P_g{k}'] = [o['P'] for o in s['own']]
        df[f'chi2dof_g{k}'] = s['chi2_dof']
    for c in ('A', 'f0', 'g'):
        df[c] = [o[c] for o in glob[0]['own']]
    df['P_block'] = np.nan
    for s in sols:
        if s['label'].startswith('block'):
            name = s['label'].split(' | ')[1]
            df.loc[df.block == name, 'P_block'] = [o['P'] for o in s['own']]
    df = pd.concat([df, pd.DataFrame(stab)], axis=1)
    df['P'] = df.P_g0
    df['dP_circuit'] = df[[f'P_g{k}' for k in range(len(glob))]].max(1) - df[[f'P_g{k}' for k in range(len(glob))]].min(1)
    df['dP_block'] = df.P_block - df.P
    df['dP_start'] = np.maximum((df.P_from_0_12 - df.P).abs(), (df.P_from_0_5 - df.P).abs())
    df['P_over_area'] = df.P / df.area
    df.to_csv(OUT / 'events.csv', index=False)

    pd.set_option('display.width', 250)
    for s in sols:
        print(f"{s['label']:40s} cost {s['cost']:9.1f} nfev {s['nfev']:4d} rescued {s['rescued']} {s['seconds']:5d} s  "
              f"chi2/dof med {np.median(s['chi2_dof']):.2f}  " +
              ' '.join(f"{n} {s['shared'][n]:.4g}" for n in SHARED))
    print(df[['t', 'block', 'fmin', 'area', 'P', 'dP_circuit', 'P_block', 'dP_start', 'chi2dof_g0', 'g', 'P_over_area']]
          .round(4).to_string(index=False))
    plots(df, glob, sols, picks)
    print(f'{time.time() - t0:.0f} s')


def plots(df, glob, sols, picks):
    col = {31.35: '#c0392b', 31.55: '#2471a3'}
    fig, ax = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
    for fmin, g in df.groupby('fmin'):
        lab = 'wide 31.35-32.15' if fmin < 31.4 else 'narrow 31.55-31.95'
        t = g.t
        ax[0].plot(t, g.P, 'o', color=col[fmin], label=f'{lab}: joint fit (best start)')
        for k in range(1, len(glob)):
            ax[0].plot(t, g[f'P_g{k}'], 'x', color=col[fmin], ms=5, alpha=0.6)
        ax[0].plot(t, g.P_block, 's', mfc='none', color=col[fmin], ms=8, label=f'{lab}: own-block circuit')
        ax[1].plot(t, g.P_over_area, 'o', color=col[fmin], label=lab)
        ax[2].plot(t, g.chi2dof_g0, 'o', color=col[fmin], label=lab)
    ax[0].set(ylabel='P (lineshape)', title='Main tune, warm circuit, two sites: one shared circuit for all events '
              '(x: other starts, squares: circuit refitted per time block)')
    ax[1].set(ylabel='P / online area (cc-free)', title='Consistency: P / area should be flat within a tune')
    ax[2].set(ylabel='chi2 / dof', xlabel='time (UTC)')
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / 'plots/joint_P_vs_time.png', dpi=110); plt.close(fig)

    # fits and residuals of the best solution, per window
    sh = np.array([glob[0]['shared'][n] for n in SHARED])
    evs = load_events(picks)
    fig, ax = plt.subplots(2, 2, figsize=(16, 9))
    for j, fmin in enumerate((31.35, 31.55)):
        ii = [i for i, e in enumerate(evs) if np.isclose(e.meta['fmin'], fmin)]
        for i in ii:
            e, o = evs[i], np.array([glob[0]['own'][i][n] for n in OWN])
            fit, bg, _ = e.curves(sh, o)
            k = e.keep
            ax[0, j].plot(e.f[k], 1e3 * (e.y - bg)[k], '.', ms=1.2, alpha=0.4)
            ax[0, j].plot(e.f[k], 1e3 * (fit - bg)[k], lw=0.9, color=ax[0, j].lines[-1].get_color())
            ax[1, j].plot(e.f[k], 1e3 * (e.y - fit)[k] / np.abs(fit - bg).max(), lw=0.6, alpha=0.6)
        ax[0, j].set(title=f'{"wide" if j == 0 else "narrow"} window: signal = data - fitted baseline (dots), fit (lines)',
                     xlabel='f (MHz)', ylabel='mV')
        ax[1, j].set(title='residual / peak of each signal', xlabel='f (MHz)', ylabel='per mille of peak')
        for a in ax[:, j]:
            a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(HERE / 'plots/joint_fits.png', dpi=110); plt.close(fig)


if __name__ == '__main__':
    main()
