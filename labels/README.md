# labels

**Step 3.** Fit the deuteron lineshape to the polarize sweeps and produce P labels.

**What we do:**
- Fit wq, η and broadening freely, first on high-P sweeps. Test a second site (C–D and O–D in d-butanol).
- Run segment-joint fits: circuit shared per tune/segment, signal per event.
- Labels are **cc-free**: P from the horn ratio and lineshape, not area × cc (there are no TE events).
- Checks: residual patterns, parameters at bounds, comparison with online pol, `aipeak` and `v451peak`.

**In → out:** `raw_data/` + `baseline_fit/results/` → `results/` (per-event P, fit parameters, quality flags).

**Files:** none yet.
