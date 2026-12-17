# mc_generation

**Step 4.** Generate Monte Carlo training sweeps from the physics model.

**What we do:**
- Build a seed library from the real fits: joint circuit + signal seeds per tune, with the hardware sampled once per tune. No seeds stuck at a fit bound.
- Draw P independently of the fit-P (never use fit-P as truth for the same event).
- Add noise from a noise library, and compare noise models again: real residuals vs baseline-only vs white Gaussian.

**In → out:** `baseline_fit/` + `labels/` results → MC sweeps in `mc_data/` (git-ignored).

**Files:** none yet.
