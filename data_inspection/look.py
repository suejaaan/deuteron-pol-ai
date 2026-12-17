import json, sys, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S, D = sys.argv[1], sys.argv[2]
ev = pd.read_csv(S+'/events.csv', parse_dates=['t'])
est = {k: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{D}/cooldown_data/cooldown_data_AI/{k}_*.csv'))]) for k in ['aipeak','v451peak']}
fig, ax = plt.subplots(3, 1, figsize=(12, 11))
m = ev.label.eq('Polarize') & ev.t.ge('2026-12-09')
for cc, g in ev[m].groupby('cc'):
    ax[0].plot(g.t, g.pol, '.', ms=1, label=f'online pol, cc={cc}')
for k, e in est.items():
    e = e[e.ok == True]; t = pd.to_datetime(e.t_recv_unix, unit='s', utc=True)
    ax[0].plot(t, e.P_pct/100, '.', ms=1, alpha=.4, label=k)
ax[0].set_ylim(-0.3, 1.0); ax[0].legend(markerscale=8, fontsize=8); ax[0].set_ylabel('P'); ax[0].set_title('online pyNMR pol vs live estimators (aipeak, v451peak)')
# example sweeps over time
pol = ev[m & ev.sweeps.eq(64) & ev.fmin.eq(31.55)]
pick = pol.iloc[np.linspace(0, len(pol)-1, 8).astype(int)]
for _, r in pick.iterrows():
    for line in open(f'{D}/cooldown_data/{r.file}'):
        d = json.loads(line)
        if isinstance(d, dict) and str(pd.to_datetime(d['stop_time'])) == str(r.t):
            f = np.array(d['freq_list']); 
            ax[1].plot(f, np.array(d['basesub']) - np.median(d['basesub']), lw=.8, label=f"{r.t:%m-%d %H:%M} pol {r.pol:.2f}")
            ax[2].plot(f, d['fitsub'], lw=.8); break
ax[1].set_title('basesub (raw - baseline), median removed'); ax[1].legend(fontsize=7)
ax[2].set_title('fitsub (online, poly-wing subtracted)'); ax[2].set_xlabel('MHz')
plt.tight_layout(); plt.savefig(S+'/overview.png', dpi=110)
for k, e in est.items(): print(k, e.version.unique(), e.material.unique(), 'ok frac', e.ok.mean().round(2), 'P% median', e.P_pct.median().round(1))
