# physics

**Shared model code** imported by `baseline_fit/`, `labels/`, `mc_generation/` and `online/`. One copy, so every step uses the same physics.

**Plan / sources:** copy and adapt from RGC (`qmeter_dulya_fit/model.py`, `label_dataset/model_variants.py`) and the group's `lineshape.py` / `baseline.py`, with a source note in each file header.
- Q-meter circuit with χ in the coil: L = L0(1 + 4π η_fill χ), χ = χ′ − iχ″. Topology (Liverpool λ/2, warm tank, or JLab cold tank) still to be determined.
- Deuteron powder lineshape (Dulya 1997), trapezoid φ weights (nphi 32), Voigt broadening, horn oversampling ×16.
- χ′ = Hilbert (Kramers–Kronig) of χ″ on a padded uniform grid, run on the ×16 fine grid (on the coarse grid it under-resolved the horns by 1.3 % of the peak). No ξ.
- d-butanol: optional second site (C–D + O–D), following the UVA-spin/NMR-AI method: common P, f0 and physical Lorentz width; own splitting ratio, η₂ and area fraction F.
- P = (r² − 1)/(r² + r + 1).
- **No ND3 constants:** f0, wq, η and η_fill are free until they are fitted on this data.

| File | What it does |
|---|---|
| `qmeter.py` | Series-tank Q-meter with four cables (supply, signal, reference delay, coil λ/2), adapted from QMeterSim (J. Maxwell, MIT). Covers both topologies: warm tank + λ/2 cable, and cold tank. `tank_voltage` gives the complex RF response v(f); `outputs` gives the phase and diode voltages. `liverpool_voltage` is the RGC Liverpool circuit exactly as in RGC `model.py` (its own constants). Parameter names, units and bounds are listed at the top. |
| `lineshape.py` | `chi(f, A, P, f0, wq, eta, g, sigma, two_site)` → χ′ − iχ″. Our Dulya absorption (group code), trapezoid φ, Gaussian σ, ×16 horn oversampling, Hilbert on a fine padded grid. Checked against the analytic complex Dulya form: χ″ to ≤ 2×10⁻⁴ of the peak, χ′ to ~1×10⁻³ (pad truncation, a smooth offset). |
| `fitting.py` | Fit helpers. **Variable projection:** the readout (gains, offsets, reference phase φ0, phase-shifter dispersion φ1, φ2) is linear and is solved exactly at each step, so the optimizer only sees circuit parameters. `Packer` maps named parameters to bounded vectors. |

