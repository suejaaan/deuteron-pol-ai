"""Field check: is the deuteron line where the magnet says it should be?

Two independent measures for every event:
  1. magnet log -> B -> predicted Larmor frequency f_D = gamma_D * B  (gamma_D/2pi = 6.53590 MHz/T)
  2. the signal itself -> midpoint of the two Pake horns in `fitsub` (to first order the
     quadrupole doublet is symmetric about the Larmor frequency)

usage: python field_check.py <raw_data/cooldown_data> <results dir>
out:   results/field_check.csv, results/field_check.png
"""
import glob, json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

GAMMA_D = 6.53590  # MHz/T
D, OUT = sys.argv[1], sys.argv[2]


def horns(f, s):
    """Midpoint and splitting of the two largest |signal| peaks at least 60 kHz apart (smoothed)."""
    s = np.convolve(np.abs(s), np.ones(5) / 5, mode='same')
    i1 = np.argmax(s[3:-3]) + 3
    far = np.abs(f - f[i1]) > 0.06
    far[:3] = far[-3:] = False
    if not far.any():
        return np.nan, np.nan, np.nan
    i2 = np.where(far)[0][np.argmax(s[far])]
    snr = s[i2] / (np.median(np.abs(np.diff(s))) + 1e-12)
    a, b = sorted([f[i1], f[i2]])
    return (a + b) / 2, b - a, snr


def scan(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except Exception:
                continue
            if not isinstance(d, dict) or not d.get('fitsub'):
                continue
            f = np.asarray(d['freq_list'], float)
            mid, split, snr = horns(f, np.asarray(d['fitsub'], float))
            rows.append(dict(t=d.get('stop_time'), label=d.get('label'), fmin=f[0], fmax=f[-1],
                             mid=mid, split=split, snr=snr))
    return rows


if __name__ == '__main__':
    files = sorted(glob.glob(f'{D}/*__*.txt'))
    with Pool(14) as p:
        ev = pd.DataFrame([r for rs in p.map(scan, files) for r in rs])
    ev['t'] = pd.to_datetime(ev.t, utc=True, format='mixed')
    ev = ev.sort_values('t')

    m = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(f'{D}/magnet/*.csv'))])
    m.columns = [c.split(':')[-1] for c in m.columns]
    m['t'] = pd.to_datetime(m.timestamp_utc, utc=True, format='mixed')
    m = m.dropna(subset=['FIELD']).sort_values('t')[['t', 'FIELD']]
    ev = pd.merge_asof(ev, m, on='t', direction='backward', tolerance=pd.Timedelta('2min'))
    ev['f_pred'] = ev.FIELD * GAMMA_D
    ev['B_from_signal'] = ev.mid / GAMMA_D
    ev.to_csv(f'{OUT}/field_check.csv', index=False)

    pol = ev[ev.label.eq('Polarize') & ev.t.ge('2026-12-09')]
    good = pol[pol.snr > 20]
    print(f'{len(pol)} polarize events, {len(good)} with clear horns (snr > 20)')
    print(good.groupby([good.t.dt.floor('6h'), good.fmin.round(2)]).agg(
        n=('mid', 'size'), mid_MHz=('mid', 'median'), mid_sd_kHz=('mid', lambda x: 1e3 * x.std()),
        split_kHz=('split', lambda x: 1e3 * x.median()), B_signal=('B_from_signal', 'median'),
        B_log=('FIELD', 'median')).round(4).to_string())

    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax[0].plot(good.t, good.mid, '.', ms=1, label='horn midpoint (signal)')
    ax[0].plot(pol.t, pol.f_pred, '-', lw=1, c='k', label='γ_D · B (magnet log)')
    ax[0].set_ylim(31.6, 31.9); ax[0].set_ylabel('MHz'); ax[0].legend(markerscale=8)
    ax[0].set_title('Deuteron Larmor frequency: magnet log vs signal (polarize events)')
    ax[1].plot(good.t, 1e3 * good.split, '.', ms=1); ax[1].set_ylabel('horn splitting (kHz)')
    plt.tight_layout(); plt.savefig(f'{OUT}/field_check.png', dpi=110)
