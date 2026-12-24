# labels

**Step 3.** Fit the deuteron lineshape to the polarize sweeps and produce P labels.

**What we do:**
- Fit wq, η and broadening freely, first on high-P sweeps. Test a second site (C–D and O–D in d-butanol).
- Run segment-joint fits: circuit shared per tune/segment, signal per event.
- Labels are **cc-free**: P from the horn ratio and lineshape, not area × cc (there are no TE events).
- Checks: residual patterns, parameters at bounds, comparison with online pol, `aipeak` and `v451peak`.

**In → out:** `raw_data/` + `baseline_fit/results/` → `results/` (per-event P, fit parameters, quality flags).

| File | What it does |
|---|---|
| `ssrf_screen.py` | Finds SSRF-burned sweeps from the line itself, because the SSRF EPICS log is empty. An unburned line is a linear combination of the Dulya transition shapes I₊, I₋ (absorption and dispersion) for any P. The burn leaves a residual next to the small horn (31.70–31.73 MHz). Flags episodes (smoothed band residual > 4 % of the peak, extended until back below 1.5 % plus 5 min), unstable stretches (band jitter > 3× normal, in noise units), single outliers and weak lines (< 25 % of the largest). About 10 s on 14 cores. → `results/ssrf_screen.csv` (per event, `use` column), `results/ssrf_episodes.csv`, `plots/ssrf_screen.png`. |
| `joint_fit.py` | Joint fit of the main tune: one warm circuit, phase-shifter dispersion and two-site lineshape (wq, η, σ, O–D site) shared by all events of both windows. A, P, f0, g and the linear readout are per event. Follows the RGC segment-joint fit: starts from the model-test circuits, screened on 3 events; best 3 starts give the circuit systematic; stuck events rescued; per-block refits give the drift; refits from P = 0.12 and 0.5; P / online area. 32 events (usable, ≥ 20 min after a burn) in 6 time blocks. About 45–60 min on 14 cores; `TIME=1` times it. → `results/joint/`, `plots/joint_*.png`. |
| `model_test.py` | Model choice on a few events (2 wide-window, 2 narrow-window; strongest line and about half of it). Joint circuit + lineshape fits of the raw PSD (phase) sweep for 3 circuits (RGC Liverpool, warm λ/2, cold with λ/2 supply and signal cables), each forced to be tuned, with one or two sites. About 40 min on 14 cores. → `results/model_test.csv`, `plots/model_test_<event>.png`. |

**Model test results (2026-12-20):**
- **Wide window (31.35–32.15):** all three circuits give the same P.
  - Spread 0.009 at P ≈ 0.44 and 0.005 at P ≈ 0.31.
  - chi²/dof is equal within ~0.1.
  - The circuit choice is a ~0.01 systematic here.
- **Narrow window (31.55–31.95):** with short wings the circuit is less constrained, and P spreads by 0.39–0.47 across models (narrow_mid). Next: share the circuit across events (segment-joint fits).
- **Two sites:** a consistent improvement (chi²/dof 3.35 → 2.5, 2.64 → 2.21, 5.7 → 4.9). P moves by ≤ 0.006 in the wide window. The O–D parameters agree across events: ratio 1.29–1.34, F 0.066–0.075, η₂ 0.07–0.08. g drops to its lower bound and σ (~1.6 kHz) carries the broadening.
- **Residual:** derivative-like spikes (≤ 1.3 mV, against an 18 mV peak) at the horns and shoulders. A deterministic misfit, as on RGC.
- **narrow_high (12-10 19:13) is an SSRF-manipulated sweep** (per the user): the small horn is burned to raise the tensor polarization, so it is not a Boltzmann line and can't be fitted for P. Excluded by `ssrf_screen.py`.
- Circuit parameters (bare f_res, r_coil, alpha) often sit at bounds: still degenerate, but irrelevant to P in the wide window.

**SSRF screen (2026-12-22):** 37,247 main-tune events. 5,324 flagged as SSRF or unstable, 78 single outliers and 1,085 weak, leaving **31,550 usable**.
- Clear burns, each relaxing back to a Boltzmann line within minutes: 12-10 14:14–14:32, 15:45–15:54, 18:57–19:02, 19:12–19:22 and 19:44–20:05 (at 19:12:49 the line near 31.71 MHz flips sign and the large horn grows).
- The 12-10 13:19–13:50 build-up from zero is also flagged.
- The other flagged stretches are short and have small band residuals: conservative cuts, not burns.

**Joint fit, first run (2026-12-22; 32 events, 64 min):**
- **Well determined:** the 3 starts land on the same shared solution (ΔP ≤ 0.0005), and the refits from P = 0.12 and 0.5 return the same P. The narrow-window circuit ambiguity of the model test (0.39–0.47) is gone.
- **Drift:** a circuit refitted per time block shifts P by +0.003 … +0.019 (largest in B5, 12-10 12–18 h).
- **Fit quality is worse than single-event fits:** chi²/dof median 6.6 against 2.2–4.9. The wide events need g ≈ 0.025 and η 0.085; the narrow events need g ≈ 0.003 and η 0.056. A shared lineshape has to compromise.
- **Cause: the wide window has coarser resolution.** Horn minima give an apparent splitting of 118.6 kHz (wide) vs 122.9 kHz (narrow), but the Pake outer edges agree within ~2 kHz (31.627 / 31.882–31.884), so the frequency axes agree. The wide horns are smeared: minima pulled inward, outer flanks pushed out. Wide and narrow P 10 s apart differ by 0.019. Next: a per-window resolution kernel (bin width + sweep lag) applied after the physical line.
- **P / online area is not flat** (wide −0.48 … −0.69, narrow −0.13 … −0.51). The online area (fitsub with poly wings) is unreliable as on RGC, so the check needs our own fitted area.
- **The SSRF screen misses some manipulations:** at 12-10 05:20–05:36 the line centre changes event to event while the small-horn band stays normal. Late B6 events after the 19:44 burn have chi²/dof 14–24.
