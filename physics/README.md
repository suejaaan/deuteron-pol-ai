# physics

**Shared model code** imported by `baseline_fit/`, `labels/`, `mc_generation/` and `online/`. One copy, so every step uses the same physics.

**Plan:** copy and adapt from RGC (`qmeter_dulya_fit/model.py`, `label_dataset/model_variants.py`) and the group's `lineshape.py` / `baseline.py`, with a source note in each file header.
- Q-meter circuit with χ in the coil: L = L0(1 + 4π η_fill χ), χ = χ′ − iχ″. Topology (Liverpool λ/2, warm tank, or JLab cold tank) still to be determined.
- Deuteron powder lineshape (Dulya 1997), trapezoid φ weights (nphi 32), Voigt broadening, horn oversampling ×16.
- χ′ = Hilbert (Kramers–Kronig) of χ″ on a padded uniform grid. No ξ.
- P = (r² − 1)/(r² + r + 1).
- **No ND3 constants:** f0, wq, η and η_fill are free until they are fitted on this data.

**Files:** none yet.
