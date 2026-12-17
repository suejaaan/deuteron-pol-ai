# online

**Step 6.** Real-time polarization monitor.

**What it does:** reads each new pyNMR event and applies **exactly** the training preprocessing. It reports
P ± σ from the ensemble plus an out-of-distribution flag (retune, baseline change, covariate shift),
so it never silently reports a wrong P. It is replayed on the recorded cooldown before any live use.

**In → out:** live pyNMR events (or a replay of `raw_data/`) + `ml/` models → P ± σ, OOD flag, log.

**Files:** none yet.
