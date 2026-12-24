"""Which Q-meter topology fits the data? Profile scan of the coil-cable length, main tune (diode_vout 0.886).

Data, fitted jointly with one shared circuit:
  - mean of the 157 clean wide-window baselines at 5 T (12-09 19:08-19:39), phase + diode
  - the phase-shifter map of the autotune at 12-09 17:45 (same tune and window): sweeps at 37 reference phases,
    phase + diode. Several reference phases measure the complex response v(f), not one projection of it.
    The map was taken at 4.858 T, so the deuteron line (31.60-31.92 MHz) is masked in these sweeps.
Every sweep has its own linear readout (phase: a Re v' + b Im v' + c; diode: g |v| + g2 |v|^2 + o), solved exactly
(physics/fitting.py). Shared: hardware, tank C, reference delay tau, and the chi' tail of the line at 32.68 MHz
(5 T) in the baseline sweeps: chi = a1/x + a2/x^2, x = f - 32.68 MHz.

Families (physics/qmeter.py):
  warm  - capacitor in the Q-meter, coil at the end of n_coil lambda/2 of cable (profiled 0 .. 2.5)
  cold  - capacitor at the coil (n_coil = 0), supply and signal cables of free length

usage: python fit_topology.py      (~25 min on 14 cores; time one point first: ONE=1)
out:   results/topology_scan.csv, results/topology_best.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one BLAS thread per worker (else workers fight for cores)
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from physics import qmeter as Q, fitting as F  # noqa: E402

N_WORKERS = max(1, (os.cpu_count() or 4) - 2)
EDGE = 3                       # sweep-edge bins excluded
F_LINE_5T = 6.53590 * 5.0      # MHz, the deuteron line during the 5 T baselines
LINE_MASK = (31.60, 31.92)     # MHz, masked in the sweeps taken at 4.858 T
MAP_FILE = 'autotune_2026-12-09_17-45-08.json'
TAIL_BOUNDS = {'a1': (-1e-2, 1e-2), 'a2': (-1e-2, 1e-2)}
N_COIL_GRID = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 2.0]
PHASE_ORDER = int(os.environ.get('PHASE_ORDER', 2))   # per-sweep phase-shifter dispersion (physics/fitting.py)
N_STARTS = int(os.environ.get('N_STARTS', 12))


def noise(y):
    return np.median(np.std(np.diff(np.atleast_2d(y), 2, axis=1), axis=1)) / np.sqrt(6)


def load():
    """List of sweeps: dict(f, phase, diode, w_phase, w_diode, tail) on one shared frequency grid."""
    m = pd.read_csv(HERE / 'cache/baselines_meta.csv', parse_dates=['t'])
    z = np.load(HERE / 'cache/baselines.npz')
    sel = m[(m.source == 'baseline_event') & (m.fmin == 31.35) & (m.B_T > 4.99) & (m.tune == 1533)].idx.values
    f = z['freq'][sel[0]]
    ph, di = z['phase'][sel], z['diode'][sel]
    keep = np.zeros(len(f), bool)
    keep[EDGE:-EDGE] = True
    sweeps = [dict(name='baselines_5T_mean', phase=ph.mean(0), diode=di.mean(0), keep=keep.copy(), tail=True,
                   s_phase=noise(ph) / np.sqrt(len(sel)), s_diode=noise(di) / np.sqrt(len(sel)))]
    d = json.loads((HERE.parent / 'raw_data/cooldown_data/quad_cal' / MAP_FILE).read_text())
    assert np.allclose(d['freq_list'], f, atol=1e-6), 'map grid differs from the baseline grid'
    steps = [s for p in d['passes'] for s in p['steps']]
    s_ph, s_di = noise([s['phase'] for s in steps]), noise([s['diode'] for s in steps])
    mask = keep & ~((f > LINE_MASK[0]) & (f < LINE_MASK[1]))
    for s in steps:
        sweeps.append(dict(name=f"map_{s['order']}_{s['vout']:.5f}", phase=np.asarray(s['phase']),
                           diode=np.asarray(s['diode']), keep=mask, tail=False, s_phase=s_ph, s_diode=s_di))
    return f, sweeps


def residuals(x, pk, f, sweeps, full=False):
    p = pk.unpack(x)
    p['eta_fill'] = 1 / (4 * np.pi)                 # chi below is the effective 4 pi eta chi
    xx = f - F_LINE_5T
    v_tail = Q.tank_voltage(f, p, chi=(p['a1'] / xx + p['a2'] / xx**2) + 0j)
    v_none = Q.tank_voltage(f, p)
    Bd = {True: F.diode_basis(v_tail), False: F.diode_basis(v_none)}
    Bp = {True: F.phase_basis(f, v_tail, p['tau'], PHASE_ORDER), False: F.phase_basis(f, v_none, p['tau'], PHASE_ORDER)}
    out, fits = [], []
    for s in sweeps:
        k = s['keep']
        cp, fp = F.solve_linear(Bp[s['tail']][k], s['phase'][k])
        cd, fd = F.solve_linear(Bd[s['tail']][k], s['diode'][k])
        out += [(fp - s['phase'][k]) / s['s_phase'], (fd - s['diode'][k]) / s['s_diode']]
        if full:
            fits.append(dict(name=s['name'], rms_phase=np.sqrt(np.mean((fp - s['phase'][k]) ** 2)),
                             rms_diode=np.sqrt(np.mean((fd - s['diode'][k]) ** 2)), **F.readout_from_coeffs(cp[:3], cd)))
    r = np.concatenate(out)
    return (r, p, fits) if full else r


def random_start(rng, pk):
    d = dict(Q.DEFAULTS)
    d.update(L0=10 ** rng.uniform(1.5, 3.2), r_coil=10 ** rng.uniform(-1, 1.2), c_stray=rng.uniform(0, 5),
             alpha=10 ** rng.uniform(-2.3, -1), tau=rng.uniform(-0.3, 0.3),
             n_sup=rng.uniform(0, 2), n_sig=rng.uniform(0, 2), a1=0.0, a2=0.0)
    d['C'] = 1e12 / ((2 * np.pi * 31.7e6) ** 2 * d['L0'] * 1e-9) * rng.uniform(0.7, 1.4)
    return pk.pack(d | pk.fixed)


def fit(job):
    family, n_coil, f, sweeps, seed = job
    free = ['L0', 'r_coil', 'c_stray', 'alpha', 'C', 'tau', 'a1', 'a2']
    fixed = dict(r_damp=2.0, n_coil=n_coil)
    if family == 'cold':
        free += ['n_sup', 'n_sig']
    else:
        fixed |= dict(n_sup=0.0, n_sig=0.0)
    pk = F.Packer(free, fixed, bounds=TAIL_BOUNDS)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(N_STARTS):
        try:
            res = least_squares(residuals, random_start(rng, pk), bounds=(pk.lo, pk.hi), x_scale='jac',
                                max_nfev=1500, args=(pk, f, sweeps))
        except (ValueError, np.linalg.LinAlgError):
            continue
        if np.isfinite(res.cost) and (best is None or res.cost < best.cost):
            best = res
    r, p, fits = residuals(best.x, pk, f, sweeps, full=True)
    fb, fm = fits[0], fits[1:]
    return dict(family=family, chi2=float(r @ r), n_res=len(r), n_par=len(free) + (6 + 2 * PHASE_ORDER) * len(sweeps),
                rms_base_ph_uV=1e6 * fb['rms_phase'], rms_base_di_uV=1e6 * fb['rms_diode'],
                rms_map_ph_uV=1e6 * np.median([s['rms_phase'] for s in fm]),
                rms_map_di_uV=1e6 * np.median([s['rms_diode'] for s in fm]),
                at_bound=','.join(pk.at_bound(best.x)), f_res=Q.resonance_mhz(p),
                **{k: p[k] for k in Q.HARDWARE_NAMES + ['C', 'tau', 'a1', 'a2']})


def main():
    t0 = time.time()
    f, sweeps = load()
    print(f'{len(sweeps)} sweeps (1 baseline mean + {len(sweeps) - 1} map sweeps); noise: baseline mean phase '
          f"{sweeps[0]['s_phase']*1e6:.1f} uV, diode {sweeps[0]['s_diode']*1e6:.1f} uV; map sweep phase "
          f"{sweeps[1]['s_phase']*1e6:.1f} uV, diode {sweeps[1]['s_diode']*1e6:.1f} uV")
    jobs = [('warm', nc, f, sweeps, 1000 + i) for i, nc in enumerate(N_COIL_GRID)] + \
           [('cold', 0.0, f, sweeps, 7 + i) for i in range(5)]
    if os.environ.get('ONE'):
        t1 = time.time(); print(fit(jobs[0])); print(f'one point: {time.time() - t1:.0f} s'); return
    with Pool(N_WORKERS) as pool:
        df = pd.DataFrame(pool.map(fit, jobs))
    df['chi2_dof'] = df.chi2 / (df.n_res - df.n_par)
    (HERE / 'results').mkdir(exist_ok=True)
    df.to_csv(HERE / 'results/topology_scan.csv', index=False)
    pd.set_option('display.width', 260)
    cols = ['family', 'n_coil', 'chi2_dof', 'rms_base_ph_uV', 'rms_base_di_uV', 'rms_map_ph_uV', 'rms_map_di_uV',
            'L0', 'r_coil', 'c_stray', 'C', 'alpha', 'n_sup', 'n_sig', 'tau', 'a1', 'a2', 'f_res', 'at_bound']
    print(df.sort_values('chi2')[cols].head(12).round(4).to_string())
    print(df[df.family == 'warm'][['n_coil', 'chi2_dof', 'rms_base_ph_uV', 'rms_map_ph_uV', 'at_bound']].round(2).to_string())
    best = {fam: df[df.family == fam].sort_values('chi2').iloc[0].to_dict() for fam in ('warm', 'cold')}
    (HERE / 'results/topology_best.json').write_text(json.dumps(best, indent=1, default=float))
    print(f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
