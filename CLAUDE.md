# deuteron-pol-ai — context for Claude

## Project
- Real-time AI polarization monitoring of **deuteron** NMR in a **deuterated butanol** polarized target, for the **Genesis Mission** project.
- Collaborators run the experiment; our UVA lab is not running now. We do the AI part:
  fit the real data → physics labels → physics Monte Carlo → network → real-time P monitor.
- Owner: Sujan (GitHub suejaaan). **The user commits and pushes; Claude only prepares and explains.**
- `raw_data/` holds the collaborators' files and is git-ignored. Never commit data.
- Every folder has a very short `README.md`: which step it is, its purpose, what we do there, a file → what-it-does table, inputs → outputs, and status. Update it whenever code is added or changed. The root `README.md` holds the folder map.
- Machine: M4 Max (16 cores, MPS). Parallelize long fits and MC (multiprocessing pool, leave ~2 cores free); train on `mps`. Python: `~/miniforge3/envs/torch_env/bin/python` (system python has no numpy/pandas). State expected run time before long jobs.

## Prior work to reuse: RGC ND3 analysis (user's own code)
Source: `/Users/suejaan/Desktop/PT-NMR-ML/RGC_Pol_Analysis/` (all written by the user, free to copy and adapt). Copy what is needed into this repo and adapt it. Don't import across repos.
- `qmeter_dulya_fit/model.py`: Liverpool Q-meter circuit + χ in the coil: L = L0(1+4π η_fill χ), χ = χ′ − iχ″; χ″ = A[r I₊ + I₋]; χ′ = Hilbert (KK) of χ″ on a padded grid; P = (r²−1)/(r²+r+1). Trapezoid φ weights in the powder average.
- `label_dataset/model_variants.py`: `chi_gauss`, the Voigt (Lorentz g + Gaussian σ), with horn oversampling ×16 anchored at f0 (the coarse sweep grid under-samples horns at small g by up to 3 % of peak).
- `baseline_refit/`: bounded physical circuit fits to baseline / no-signal sweeps (the upstream 21-parameter unbounded fits were unphysical).
- `label_dataset/stage0–3`: inventory → plateaus → segment-joint fits (circuit shared per tune/segment) → checks. Labels are cc-free (horn-ratio / lineshape P), not area × CC.
- `mc_generation/stage4_*`, `stage5_generate.py`: library of fitted circuit+signal seeds per tune (hardware sampled once per tune) → MC sweeps with a noise library.
- `ml/`: `train.py`, `models.py`, `data.py`, `ensemble.py`, `eval_real.py`, `paired_replay.py`, `identifiability*.py`, `blind_sweeps.py`.
- Lineshape physics: `/Users/suejaan/Desktop/PT-NMR-ML/data_creation/physics/lineshape.py` (Dulya 1997), plus `baseline.py` (Q-meter). This is group code, developed together by the lab, including the advisor and Devin Seay, and kept on the lab's GitHub. It is free to bring in as needed: copy it, note the source in a header comment, and credit the group in the README. Remember that upstream `PowderLineshape` uses equal φ weights; use our trapezoid version from `model.py`.
- Papers: `/Users/suejaan/Desktop/PT-NMR-ML/RGC_Pol_Analysis/papers/`. These include Dulya 1997; McClellan & Long EPJA 61:176 (2025), whose printed Eq. 15 for f′ has a typo (the corrected form matches their Fig. 3 and our Hilbert transform); Maxwell et al. NIM A 1087 171417 (2026), the JLab cold-tank Q-meter; and the advisor's guide `AI_Polarization_Analysis.pdf`.

## Lessons learned on RGC (apply from day 1)
1. **Do not reuse ND3 constants.** RGC hardcodes F_RES 32.68 MHz, η_fill 0.0104, and the bounds f0 32.60–32.77, wq 0.05–0.15, η ≤ 0.4. D-butanol is a glass with C–D and O–D sites. Fit wq, η and broadening freely first (on TE / high-P sweeps), and test a second site. Check the field and frequency in the data.
2. **Find the Q-meter topology first** (Liverpool λ/2 cable, warm tank, or JLab cold tank). On RGC, the effective λ/2 model fit the cold-tank data but is a topology systematic. QMeterSim (github jdmax/QMeterSim, `web/qmeter.py`) has the 4-line cold-tank model.
3. No ξ (false asymmetry): put χ′ in the circuit instead (McClellan: ξ biases P).
4. Numerics: trapezoid φ (nphi 32), horn oversampling ×16, Hilbert on a padded uniform grid.
5. If TE (thermal equilibrium) sweeps exist, use them for the calibration constant and the lineshape check. RGC had no deuteron TE.
6. MC: seed from real fits; never use fit-P as truth for the same event; no seeds stuck at a fit bound; joint seeds, not independent draws (advisor guide).
7. Noise: on RGC, the real-residual noise library (option A) beat baseline-only noise (B/C) and white Gaussian (G) on real data. The real misfit under the line (~1.4 % of peak) was a fixed, deterministic pattern, not random noise. Test noise models again here.
8. Training: on MPS use `non_blocking=False` (non_blocking on MPS garbled batches). Split train/val/test **by tune/configuration**, not by event. Use seed ensembles: single seeds gave per-tune offsets.
9. Validation, per the advisor guide Sec. 8/13: identifiability profile, paired replay (MC twins of real labelled events), real blind sweeps, near-zero |P| reported separately.
10. Real-time monitor: identical preprocessing to training; outputs P ± σ plus an out-of-distribution flag (retune, baseline change, covariate shift) so it never silently reports a wrong P.

## Plan
1. Inspect `raw_data/`: format, sweep grid and frequency, Q-meter settings, baselines, TE, run log, P history from the collaborators' online analysis.
2. Baseline circuit fits → 3. lineshape fits and labels → 4. MC library + generator → 5. training + real validation → 6. `online/` real-time monitor.

## Data: first inspection (2026-12-17; scripts and figure in `data_inspection/`)
- Source: a UNH target lab cooldown (EPICS prefix `UNH:GEN:*`), 2026-12-04 → 12-11, material **d-butanol**. Lab test: no beam, no dose.
- DAQ: JLab **pyNMR** (Maxwell), FPGA. Channel `Deuteron5T` at 5 T, centre 31.75 MHz, 200 kHz modulation, 512 points, 64 sweeps per event.
- Event files `raw_data/cooldown_data/<start>__<stop>.txt`: one JSON per line, with `freq_list`, raw `phase`, `diode`, `basesub`, `fitsub` (online poly-wing subtracted, wings [0.01, 0.25, 0.75, 0.99]), `baseline`, `area`, `pol`, `cc`, `label`, `diode_vout`, `phase_vout`, `stop_time` (UTC), plus the full settings. pyNMR's own Dulya start values are wQ 0.025, eta 0.09, xi −0.1.
- 46,947 events, of which 40,667 are labelled "Polarize", 902 Baseline and 2,092 Junk. There are **no TE events**.
- Sweep windows for Polarize events:
  - 31.55–31.95 MHz: 33,090 events, 12-09 23:20 → 12-11 02:25
  - 31.35–32.15 MHz: 7,257 events, 12-09 18:19 → 12-10 13:50
  - a few at 32.2–32.8 MHz
- Baselines: `current_*.txt` and `recent_baselines.txt` files, plus Baseline-labelled events (mostly 12-09 00:12–00:48 at the 31.55 window, and 12-09 19:04 at the 31.35 window).
- **Online `pol` is NOT calibrated.** The cc changed by hand (−0.5, −0.3999, 1.0, 16.2 …), and P > 1 occurs. Use it only as an area proxy.
- **Live estimators already exist** in `cooldown_data_AI/`:
  - `aipeak` (v2.0.x, "AI") and `v451peak` (v4.5.1-peak, with fit columns delta_mhz, split_scale, g, phase_rad, tilt_*, chi2_dof). Per-event CSVs; the raw stream is in `raw/pynmr_sweeps_*.jsonl` (raw + baseline_sub + basesub + fitsub).
  - They disagree strongly. Around 12-10 00:00–06:00: online ~0.65 (cc −0.5), v451peak ~0.45, aipeak ~0.10.
  - Fraction of events they accept: aipeak 0.63, v451peak 0.54. Who wrote them, and how, is still unknown (ask the user).
- Lineshape: a clear d-butanol Pake doublet. Horns at ~31.694 and ~31.818 MHz, **splitting ~124 kHz**, so the wq scale is much larger than for ND3. The line spans ~31.62–31.89 MHz, which leaves short wings in the 400 kHz window, so the poly-wing subtraction is risky. Horn asymmetry is clearly visible, so a horn-ratio (cc-free) P is feasible.
- The baseline (basesub) has large curvature that changes between periods (retunes), so a circuit model is needed.
- Also logged: cryo, magnet, microwave and ssrf CSVs (1 Hz EPICS), and `quad_cal/autotune_*.json` (quadrature phase autotune with phase_vout hand tunes at 0/90/180/270°, so the Q-meter has a reference phase shifter).
