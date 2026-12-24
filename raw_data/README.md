# raw_data

**Step 1 input.** The collaborators' files, copied as received. **Not in git; never commit data.** Only this README is tracked.

`cooldown_data/`:
- `<start>__<stop>.txt`: pyNMR event files, one JSON event per line (freq_list, phase, diode, basesub, fitsub, baseline, area, pol, cc, label, settings, stop_time UTC). 46,947 events.
- `current_*.txt`, `recent_baselines.txt`: baseline sweeps saved by pyNMR.
- `pynmr/`: one extra event file.
- `cooldown_data_AI/`: per-day CSVs from the live estimators `aipeak_*` and `v451peak_*` (`aipeak`: the collaborators' deployed AI P predictor; `v451peak`: the pyNMR online fitter), plus `raw/` jsonl streams.
- `cryo/`, `magnet/`, `microwave/`, `ssrf/`: 1 Hz EPICS logs (`UNH:GEN:*`).
- `quad_cal/`: `autotune_*.json` quadrature-phase autotunes.
- `archive_gui.log`, `test*.txt`: DAQ log and test files.

Online `pol` is **not calibrated** (cc changed by hand). Use it only as an area proxy.
