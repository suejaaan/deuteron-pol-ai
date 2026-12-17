import json, glob, sys, os
from multiprocessing import Pool
import pandas as pd
D = sys.argv[1]
def scan(f):
    rows = []
    with open(f) as fh:
        for line in fh:
            try: d = json.loads(line)
            except Exception: continue
            if not isinstance(d, dict): continue
            chd = d.get('channel') if isinstance(d.get('channel'), dict) else {'name': d.get('channel')}
            fl = d.get('freq_list') or [0]
            rows.append(dict(file=os.path.basename(f), t=d.get('stop_time'), label=d.get('label'), ch=chd.get('name'),
                cent=chd.get('cent_freq'), power=chd.get('power'), fmin=fl[0], fmax=fl[-1], n=len(fl),
                sweeps=d.get('sweeps'), cc=d.get('cc'), pol=d.get('pol'), area=d.get('area'), base_file=d.get('base_file'),
                base_stamp=d.get('base_stamp'), diode=d.get('diode_vout'), phase=d.get('phase_vout'), uw=d.get('uwave_freq'),
                has_base=any(d.get('baseline') or [0])))
    return rows
if __name__ == '__main__':
  files = sorted(glob.glob(D+'/*.txt')) + glob.glob(D+'/pynmr/*.txt')
  with Pool(14) as p: out = p.map(scan, files)
  df = pd.DataFrame([r for rs in out for r in rs])
  df['t'] = pd.to_datetime(df.t, utc=True, format='mixed')
  df = df.sort_values('t')
  df.to_csv(sys.argv[2], index=False)
  print(len(df), 'events', df.t.min(), '->', df.t.max())
  for c in ['label','ch','cent','power','n','sweeps','cc','fmin','fmax','diode','phase','has_base','base_file']:
      print('--', c); print(df[c].value_counts(dropna=False).head(12).to_string())
  print(df.groupby(df.t.dt.floor('6h')).agg(n=('pol','size'), pol_med=('pol','median'), pol_min=('pol','min'), pol_max=('pol','max'), labels=('label', lambda s: ','.join(sorted(set(map(str,s)))))).to_string())
