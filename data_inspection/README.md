# data_inspection

**Step 1.** First look at `raw_data/`: what is in it, and is it usable for the pipeline?

**What we did:** indexed every event, counted labels, sweep windows, settings, cc changes and baselines,
and plotted online `pol` against the live estimators together with example sweeps. Findings are summarized in `../CLAUDE.md` ("Data: first inspection").

| File | What it does |
|---|---|
| `survey.py` | Scans all event files in parallel (14 cores) → one row per event (time, label, window, settings, cc, pol, area, baseline). Prints value counts and a 6-hour P summary. |
| `look.py` | Plots online pol vs `aipeak` / `v451peak`, plus 8 example `basesub` and `fitsub` sweeps → `results/overview.png`. |
| `field_check.py` | Matches each event to the magnet field (EPICS log) and compares γ_D·B with the horn midpoint measured in `fitsub`. → `results/field_check.csv`, `.png` |
| `results/events_index.csv` | Event index from `survey.py` (git-ignored). |
| `results/overview.png` | The overview figure. |

```bash
PY=~/miniforge3/envs/torch_env/bin/python
$PY survey.py ../raw_data/cooldown_data results/events_index.csv
$PY look.py results ../raw_data      # note: look.py reads results/events.csv
$PY field_check.py ../raw_data/cooldown_data results   # ~5 s
```

**Field check (`field_check.py`):** the magnet was run at **4.8578 T**, not 5 T, so f_D = 31.750 MHz.
- **Polarize events:** 37.2k taken at 4.8578 T; 684 during ramps (12-10 05:30–06:45 and 13:00–13:30); 320 at **zero field** (cent 32.50, 12-09 13–15 h; no signal); 2.4k after the magnet log ends (12-11).
- **Baselines:** taken by ramping to 5.0 T, which moves the line to 32.68 MHz, out of the window.
- **Signal vs log:** the horn midpoint is 31.755–31.758 MHz, 5–8 kHz above γ_D·B, and steps by ~3 kHz after the 12-10 re-ramp.
- **Microwaves:** 136.13–136.16 GHz, which is the EPR line (g ≈ 2.0023) at 4.858 T.

**Status:** done.
