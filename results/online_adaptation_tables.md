# Rey & Finn's Apothecary — 4-Season Online Adaptation Race

NumPy 2.5.5, scikit-learn 1.10.0, PyTorch 2.16.0. Seeds: [0, 1, 2, 3, 4] (4 seasons x 336 ticks = 1344 ticks, starting gold 100g, 6-SKU cap).

## Online Preference Discovery & Retail Performance (95% t CI)

| Policy | Ending Gold (95% t CI) | Mean L1 (ml) | Purist L1 | Flex L1 | Discovery % | TTD (ticks) | GMROI | Brier | ECE | Invariants |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static_heuristic | 4,840g (3,692g to 5,988g) | 51.7 | 50.8 | 52.5 | 12.5% | 294 | 4.16x | 0.250 | 0.061 | 100% |
| analytics_heuristic | 156,067g (145,491g to 166,643g) | 49.8 | 49.0 | 50.6 | 21.7% | 274 | 65.60x | 0.062 | 0.058 | 100% |
| classical_glm_ts | 220,843g (202,380g to 239,306g) | 41.2 | 45.2 | 37.2 | 40.8% | 224 | 89.63x | 0.101 | 0.123 | 100% |
| classical_gbdt_ucb | 176,447g (163,292g to 189,602g) | 46.1 | 47.5 | 44.6 | 22.5% | 267 | 72.08x | 0.150 | 0.073 | 100% |
| neural_naive | 163,983g (154,773g to 173,193g) | 54.8 | 58.9 | 50.8 | 31.7% | 247 | 68.58x | 0.157 | 0.128 | 100% |
| neural_plastic | 191,009g (170,476g to 211,542g) | 47.9 | 52.3 | 43.6 | 47.5% | 218 | 77.37x | 0.166 | 0.150 | 100% |
| seasonal_oracle | 420,830g (413,071g to 428,590g) | 0.0 | 0.0 | 0.0 | 100.0% | 0 | 150.92x | 0.090 | 0.217 | 100% |

## Neural Plasticity Ablation (Seasons 2-4 After Regime Shifts)

- `neural_plastic` S2-S4 mean L1: **51.63 ml** vs. `neural_naive`: **59.16 ml** (improvement: **+7.53 ml**, ending gold delta: **+27,026.2g**).
