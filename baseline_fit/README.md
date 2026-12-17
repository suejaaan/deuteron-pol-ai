# baseline_fit

**Step 2.** Fit the Q-meter circuit to the no-signal (baseline) sweeps.

**Why:** `basesub` has large curvature that changes between retunes, so the poly-wing subtraction is not reliable.
We need a physical circuit model per tune.

**What we do:**
- Find the Q-meter topology first (pyNMR / JLab FPGA; compare λ/2 cable with the cold-tank model).
- Collect the unique baselines (Baseline-labelled events, `current_*`, `recent_baselines.txt`) and map each event to its baseline and tune.
- Bounded physical fits with many random starts, in parallel. Flag fits that end at a bound.

**In → out:** `raw_data/` → `results/` (circuit parameters per baseline/tune, fit quality, plots).

**Files:** none yet.
