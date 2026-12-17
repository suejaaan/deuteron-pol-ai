# deuteron-pol-ai

Real-time AI monitoring of **deuteron** polarization in a **deuterated-butanol** polarized target (Genesis Mission).
The data was taken by the collaborators (UNH target lab, 2026-12-04 → 12-11, 5 T, 31.75 MHz). We do the AI analysis.

**Pipeline:** real NMR sweeps → physical Q-meter + lineshape fits → cc-free P labels → physics Monte Carlo → neural network → real-time P ± σ monitor.

| Folder | Step | What it is | Status |
|---|---|---|---|
| `raw_data/` | 1 | Collaborators' files (not in git) | received |
| `data_inspection/` | 1 | Survey of format, events, baselines, live estimators | done |
| `physics/` | — | Shared model code: Q-meter circuit, deuteron χ lineshape | planned |
| `baseline_fit/` | 2 | Bounded circuit fits to baseline sweeps; find the Q-meter topology | next |
| `labels/` | 3 | Lineshape fits to polarize sweeps → P labels | planned |
| `mc_generation/` | 4 | Seed library from real fits → MC sweeps with a noise library | planned |
| `ml/` | 5 | Training, seed ensembles, validation on real data | planned |
| `online/` | 6 | Real-time monitor: P ± σ plus an out-of-distribution flag | planned |

Every folder has a short `README.md`: purpose, method, what each file does, inputs → outputs.

**Credits:** builds on the author's RG-C (JLab, ND3) analysis. The lineshape and Q-meter physics is adapted from the
UVA polarized-target group's code (PT-NMR-ML, `data_creation/physics/`), developed by the lab with the advisor and Devin Seay.
