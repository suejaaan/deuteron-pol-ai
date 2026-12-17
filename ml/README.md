# ml

**Step 5.** Train the network on MC and validate it on real data.

**What we do:**
- Train on `mps` with `non_blocking=False`. Split train/val/test **by tune**, not by event.
- Use seed ensembles, so P comes with ± σ and no per-seed offsets.
- Validation (advisor guide Sec. 8/13): identifiability profile, paired replay (MC twins of real labelled events),
  real blind sweeps, and near-zero |P| reported separately.

**In → out:** `mc_data/` + real labelled events → trained models (git-ignored) and validation plots in `results/`.

**Files:** none yet.
