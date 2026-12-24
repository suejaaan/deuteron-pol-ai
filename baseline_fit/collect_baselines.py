"""Collect every no-signal sweep and assign every event to a tune state.

A tune state is a run of consecutive events with the same Q-meter settings
(window, diode_vout = varactor bias, phase_vout = phase-shifter bias, RF power).

Baseline sweeps come from two places:
  - Baseline-labelled events (raw phase AND diode, both channels);
  - the stored baselines that the online analysis subtracted (`basesweep`, phase only),
    identified by (base_file, base_stamp).

Each baseline gets the magnet field at its time: baselines at 5 T have the deuteron line at
32.68 MHz, outside the window, but its chi' tail still reaches in (see fit_baselines.py).

usage: python collect_baselines.py [raw_data/cooldown_data]
out:   cache/baselines.npz        freq, phase, diode (NaN if absent) per baseline
       cache/baselines_meta.csv   one row per baseline: time, tune, window, field, sweeps, source
       cache/events_tune.csv      one row per event: file, line, time, label, tune, base_key, field
"""
import glob
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'raw_data' / 'cooldown_data'
CACHE = HERE / 'cache'
N_WORKERS = max(1, (os.cpu_count() or 4) - 2)
GAMMA_D = 6.53590  # MHz/T


def scan(path):
    """One row per event, plus the arrays of every baseline sweep in this file."""
    rows, base = [], {}
    with open(path) as fh:
        for i, line in enumerate(fh):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if not isinstance(d, dict) or 'freq_list' not in d:
                continue
            ch = d.get('channel') if isinstance(d.get('channel'), dict) else {}
            f = np.asarray(d['freq_list'], float)
            key = f"{os.path.basename(str(d.get('base_file')))}@{d.get('base_stamp')}"
            rows.append(dict(file=os.path.basename(path), line=i, t=d.get('stop_time'), label=d.get('label'),
                             fmin=round(f[0], 4), fmax=round(f[-1], 4), n=len(f), sweeps=d.get('sweeps'),
                             diode_vout=d.get('diode_vout'), phase_vout=d.get('phase_vout'),
                             power=ch.get('power'), cent=ch.get('cent_freq'), base_key=key, cc=d.get('cc')))
            if d.get('label') == 'Baseline':
                base[f"event:{os.path.basename(path)}:{i}"] = dict(
                    t=d.get('stop_time'), source='baseline_event', freq=f, sweeps=d.get('sweeps'),
                    phase=np.asarray(d['phase'], float), diode=np.asarray(d['diode'], float),
                    diode_vout=d.get('diode_vout'), phase_vout=d.get('phase_vout'), power=ch.get('power'))
            bs = d.get('basesweep')
            if bs and any(bs) and key not in base:
                base[key] = dict(t=d.get('base_time'), source='stored', freq=f, sweeps=None,
                                 phase=np.asarray(bs, float), diode=np.full(len(f), np.nan),
                                 diode_vout=d.get('diode_vout'), phase_vout=d.get('phase_vout'), power=ch.get('power'))
    return rows, base


def magnet_field():
    m = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(f'{RAW}/magnet/*.csv'))])
    m.columns = [c.split(':')[-1] for c in m.columns]
    m['t'] = pd.to_datetime(m.timestamp_utc, utc=True, format='mixed')
    return m.dropna(subset=['FIELD']).sort_values('t')[['t', 'FIELD']]


def add_field(df, mag):
    df = df.sort_values('t')
    out = pd.merge_asof(df, mag, on='t', direction='backward', tolerance=pd.Timedelta('2min'))
    return out.rename(columns={'FIELD': 'B_T'})


def main():
    CACHE.mkdir(exist_ok=True)
    files = sorted(glob.glob(f'{RAW}/*__*.txt')) + sorted(glob.glob(f'{RAW}/pynmr/*.txt'))
    with Pool(N_WORKERS) as pool:
        out = pool.map(scan, files)
    ev = pd.DataFrame([r for rows, _ in out for r in rows])
    base = {}
    for _, b in out:
        for k, v in b.items():
            base.setdefault(k, v)

    ev['t'] = pd.to_datetime(ev.t, utc=True, format='mixed')
    ev = ev.sort_values('t').reset_index(drop=True)
    # tune state: consecutive events with identical Q-meter settings and window
    cols = ['fmin', 'fmax', 'diode_vout', 'phase_vout', 'power']
    sig = ev[cols].astype(str).agg('|'.join, axis=1)
    ev['state'] = (sig != sig.shift()).cumsum()
    # tune: the hardware settings only (window excluded), consecutive in time
    hw = ev[['diode_vout', 'phase_vout', 'power']].astype(str).agg('|'.join, axis=1)
    ev['tune'] = (hw != hw.shift()).cumsum()
    mag = magnet_field()
    ev = add_field(ev, mag)
    ev['f_larmor'] = ev.B_T * GAMMA_D
    ev.to_csv(CACHE / 'events_tune.csv', index=False)

    keys = sorted(base, key=lambda k: str(base[k]['t']))
    meta = pd.DataFrame([dict(key=k, **{c: base[k][c] for c in ('t', 'source', 'sweeps', 'diode_vout', 'phase_vout', 'power')},
                              fmin=base[k]['freq'][0], fmax=base[k]['freq'][-1], n=len(base[k]['freq'])) for k in keys])
    meta['t'] = pd.to_datetime(meta.t, utc=True, format='mixed')
    meta['idx'] = np.arange(len(meta))
    meta = add_field(meta, mag).sort_values('idx')
    meta['f_larmor'] = meta.B_T * GAMMA_D
    used = ev.groupby('base_key').agg(n_events=('t', 'size'), first_use=('t', 'min'), last_use=('t', 'max'))
    meta = meta.merge(used, left_on='key', right_index=True, how='left')
    # tune of a baseline event = tune of that event; of a stored baseline = tune of the events that used it
    ev_key = 'event:' + ev.file + ':' + ev.line.astype(str)
    tune_of = dict(zip(ev_key, ev.tune)) | ev.groupby('base_key').tune.agg(lambda s: s.mode().iloc[0]).to_dict()
    meta['tune'] = meta.key.map(tune_of)
    meta.to_csv(CACHE / 'baselines_meta.csv', index=False)

    nmax = max(len(base[k]['freq']) for k in keys)
    pad = lambda a: np.pad(a, (0, nmax - len(a)), constant_values=np.nan)
    np.savez_compressed(CACHE / 'baselines.npz', key=np.array(keys),
                        freq=np.stack([pad(base[k]['freq']) for k in keys]),
                        phase=np.stack([pad(base[k]['phase']) for k in keys]),
                        diode=np.stack([pad(base[k]['diode']) for k in keys]))

    print(f'{len(ev)} events, {ev.tune.nunique()} tunes, {ev.state.nunique()} tune+window states')
    print(f'{len(meta)} baselines:', meta.source.value_counts().to_dict())
    pd.set_option('display.width', 250)
    print(meta.groupby(['tune', 'source', 'fmin', 'fmax', meta.B_T.round(3)], dropna=False).agg(
        n=('key', 'size'), t0=('t', 'min'), t1=('t', 'max'), sweeps=('sweeps', 'median'),
        events_using=('n_events', 'sum')).to_string())


if __name__ == '__main__':
    main()
