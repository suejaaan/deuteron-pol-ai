# data_inspection

**Step 1.** First look at `raw_data/`: what is in it, and is it usable for the pipeline?

**What we did:** indexed every event, counted labels, sweep windows, settings, cc changes and baselines,
and plotted online `pol` against the live estimators together with example sweeps. Findings are summarized in `../CLAUDE.md` ("Data: first inspection").

| File | What it does |
|---|---|
| `survey.py` | Scans all event files in parallel (14 cores) → one row per event (time, label, window, settings, cc, pol, area, baseline). Prints value counts and a 6-hour P summary. |
| `look.py` | Plots online pol vs `aipeak` / `v451peak`, plus 8 example `basesub` and `fitsub` sweeps → `results/overview.png`. |
| `results/events_index.csv` | Event index from `survey.py` (git-ignored). |
| `results/overview.png` | The overview figure. |

```bash
PY=~/miniforge3/envs/torch_env/bin/python
$PY survey.py ../raw_data/cooldown_data results/events_index.csv
$PY look.py results ../raw_data      # note: look.py reads results/events.csv
```

**Status:** done.
