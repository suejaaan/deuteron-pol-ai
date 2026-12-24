# baseline_fit

**Step 2.** Fit the Q-meter circuit to the no-signal (baseline) sweeps, and find the Q-meter topology.

**Why:** `basesub` curvature drifts, so the stored baseline and the poly-wing subtraction are not reliable. We need a physical circuit model.

**What the data contains** (`collect_baselines.py`):
- **One tune:** nearly all polarize data (12-09 17:46 → 12-11 00:33, 37.9k events) is at one tune: `diode_vout` 0.886 (varactor), `phase_vout` 0.580 (reference phase). It's seen in two windows: 31.35–32.15 and 31.55–31.95 MHz. The tune changes on 12-11 00:44 (`diode_vout` 0.314), where events alternate 0°/90° reference phase (quadrature pairs).
- **Clean baselines:** 157 Baseline events at 5 T (12-09 19:08–19:39, 640 sweeps, wide window). The line is out of the window at 32.68 MHz, but its χ′ tail is modelled.
- **Mislabelled:** the 15 "Baseline" events at 4.858 T (18:38–19:04) contain the signal. Not used.
- **Event-to-event drift:** the level drifts by tens of mV from event to event, which is larger than the signal. The stored baseline can't simply be subtracted.
- **Phase maps:** `quad_cal/autotune_*.json` hold sweeps at many reference phases (37 for the main tune at 12-09 17:45; 62 for `diode_vout` 0.074). Together they measure the complex response v(f).
- **Unexplained:** the 12-08 sweeps 10 MHz wide show no resonance; diode flat. Ask the collaborators.

**Results so far** (`fit_topology.py`: the baseline mean plus the 45 map sweeps, joint, phase + diode):
- **Phase shifter:** it has a frequency-dependent phase that depends on its setting (as the Maxwell paper warns). With a shared phase slope, chi²/dof = 34. Per-sweep φ1, φ2 terms give chi²/dof 2.3, with baseline rms 9.7 µV (noise 7.6) and map rms 140 µV (noise 106).
- **Q-curve:** broad, Q ≈ 15, so the window sees only the bottom of it.
- **Topology not identifiable from baselines:** cold tank and warm tank with a 0, 1 or 2·λ/2 coil cable all fit equally (chi²/dof 2.33). L0 ranges 108–760 nH across them; the individual parameters are degenerate.
- **The signal response is not fixed by the baseline:** equally good fits map the same test doublet into very different output shapes (absorption-like, dispersion-like, sign-flipped; horn ratio −9.7 to +2.2). See `plots/2_topology_signal_response.png`. Warm vs cold, side by side: `plots/3_warm_vs_cold_signal.png`.
- **Caveat (2026-12-20): these fits are not tuned circuits.** In every fit, free or with matched λ/2 cables (`fit_matched.py`), the bare resonance lies outside the window (12–180 MHz). |V| is nearly flat in phase across the sweep, and the Q-curve curvature comes from the readout terms (quadratic diode, per-sweep phase dispersion), so the fits act as polynomials. Next: require resonance near 31.75 MHz, drop or bound the quadratic diode term, and use one dispersion per phase setting. Both have chi²/dof 2.33. For the same χ, the cold tank's phase signal is 60× larger, with a sign flip and an absorption/dispersion mix: the phase-output horn ratio reads +1.95 (warm) and −0.35 (cold) against a true r = 0.90.
  → The coupling of χ into the output must be determined from the **signal itself** in step 3: fit circuit + signal jointly on large-signal events, use the 12-11 quadrature pairs, and take any remaining topology spread as a systematic.

| File | What it does |
|---|---|
| `collect_baselines.py` | Scans all events (about 4 s). Writes `cache/events_tune.csv` (tune, window, field for every event), `cache/baselines.npz` (every baseline sweep: phase, diode) and `cache/baselines_meta.csv`. |
| `fit_topology.py` | Joint fit of the main-tune baselines and phase map. Profiles the coil-cable length (warm) against the cold tank. Readout is solved linearly. About 15 min on 14 cores; `ONE=1` times one point. → `results/topology_scan.csv`, `topology_best.json`, `topology_scan.log`. |
| `plots/0_*.png` | Raw baselines, wide sweeps, phase maps. |
| `plots/1_topology_residuals.png` | Residuals with a shared phase slope, showing the phase-shifter dispersion. |
| `plots/2_topology_signal_response.png` | The same test doublet through equally good circuits. |
| `show_warm_vs_cold.py` | Best warm-tank and best cold-tank fit: both baseline fits, and the same test χ through each (production readout). About 2 s. → `plots/3_warm_vs_cold_signal.png`. |
| `fit_matched.py` | Warm vs cold with every cable fixed at n·λ/2 at 31.75 MHz (warm n = 1, 2, 3; cold supply/signal 1–2), then the same test χ through each. About 3 min. → `results/matched_scan.csv`, `matched_best.json`, `plots/4_matched_signal.png`. |

```bash
PY=~/miniforge3/envs/torch_env/bin/python
$PY collect_baselines.py && $PY fit_topology.py && $PY show_warm_vs_cold.py
```

**Next:** per-event drift model (shared circuit plus a few drift parameters per event), fitted to all baselines and to the off-line regions of polarize events.
