# Rey & Finn's Apothecary — Held-Out Season 4 Benchmark Tables

NumPy 2.5.5, scikit-learn 1.10.0, PyTorch 2.16.0. Seeds: [0, 1, 2, 3, 4] (Train Seasons 1-2, Validate Season 3, Test Held-Out Season 4, avg 10,795 train obs, 5,450 test obs per seed).

## Offline Conversion & Calibration (Held-Out Season 4, Standard Regime)

| Model | ROC-AUC (95% t CI) | LogLoss | Brier | ECE | Revenue RMSE (g) |
| --- | --- | --- | --- | --- | --- |
| prior_baseline | 0.500 (0.500 to 0.500) | 0.110 | 0.022 | 0.011 | 31.59 |
| linear_logistic | 0.834 (0.818 to 0.851) | 0.087 | 0.020 | 0.004 | 30.61 |
| classic_gbdt | 0.857 (0.840 to 0.875) | 0.085 | 0.020 | 0.003 | 30.82 |
| pytorch_mlp | 0.864 (0.848 to 0.880) | 0.083 | 0.020 | 0.003 | 30.67 |

## Offline Distribution-Shift Stress Test (Unseen Season 4 Dragon Siege)

| Model | ROC-AUC (95% t CI) | LogLoss | Brier | ECE |
| --- | --- | --- | --- | --- |
| prior_baseline | 0.500 (0.500 to 0.500) | 0.138 | 0.030 | 0.003 |
| linear_logistic | 0.839 (0.792 to 0.886) | 0.110 | 0.026 | 0.007 |
| classic_gbdt | 0.875 (0.848 to 0.903) | 0.104 | 0.026 | 0.007 |
| pytorch_mlp | 0.852 (0.810 to 0.895) | 0.106 | 0.026 | 0.006 |

## Closed-Loop Season 4 Gold Arena (Unseen Worlds, Double-Entry Ledger Verified)

| Policy | Ending Gold (95% t CI) | Total Revenue | Fill Rate | Mean Reputation | Invariants |
| --- | --- | --- | --- | --- | --- |
| heuristic | 97,977g (95,429g to 100,524g) | 358,968g | 98.7% | 1.000 | 100% |
| linear_logistic | 151,154g (136,305g to 166,003g) | 358,304g | 98.6% | 1.000 | 100% |
| classic_gbdt | 126,913g (105,269g to 148,557g) | 321,198g | 98.8% | 1.000 | 100% |
| pytorch_mlp | 163,769g (118,227g to 209,311g) | 371,987g | 99.2% | 1.000 | 100% |

## Closed-Loop Dragon Siege Shock Arena

| Policy | Ending Gold (95% t CI) | Total Revenue | Fill Rate |
| --- | --- | --- | --- |
| heuristic | 113,301g (111,514g to 115,087g) | 381,040g | 99.1% |
| linear_logistic | 227,638g (207,044g to 248,233g) | 451,844g | 98.9% |
| classic_gbdt | 219,508g (210,651g to 228,365g) | 436,610g | 99.4% |
| pytorch_mlp | 237,567g (207,576g to 267,559g) | 462,594g | 99.4% |
