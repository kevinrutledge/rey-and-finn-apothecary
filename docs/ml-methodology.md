# ML Methodology: Online Preference Discovery and Season 4 Benchmarks

Rey & Finn's Apothecary evaluates machine learning in two regimes:

- **Online adaptation:** A preference discovery race across four seasons under working capital and catalog limits.
- **Stationary pricing:** An offline and closed-loop pricing benchmark on held-out Season 4 and unseen Dragon Siege shocks.

## 1. Simplex Preference Discovery Under Seasonal Drift

Each potion recipe sits on the integer 100 ml simplex across four liquid channels (`red + green + blue + dark = 100`, 5 ml grid). Across Seasons 1 to 4 (`336` ticks per season, `1,344` ticks total), every adventurer class shifts its ideal recipe by `40 ml` to `120 ml` in $`L_1`$ distance:

- **Purists (`Wizard`, `Cleric`, `Warlock`):** Reject any recipe with $`L_1 > 40\text{ ml}`$ from their seasonal target regardless of discount (`buy_probability = 0.0`), while paying a precision premium inside the tolerance cliff.
- **Flexibles (`Fighter`, `Ranger`, `Rogue`):** Trade off $`L_1`$ mismatch against price smoothly, choosing among stocked SKUs and a walkout option via Multinomial Logit (MNL) utility.
- **Starting constraints:** Every online policy starts blind from six neutral simplex SKUs (`100R`, `100G`, `100B`, `100D`, `50R/50G`, `25/25/25/25`), `100g` in starting cash, and a cap of six active SKUs. Rotating a slot retires the outgoing immutable SKU, writes off leftover bottles to GAAP COGS, and registers a new SKU ID.

## 2. Shared Inventory Control and Policy Architectures

To isolate preference discovery, calibration, and pricing from inventory plumbing, all learned policies and the oracle share `SharedInventoryController`:

- **Bottling:** Newsvendor `(s, S)` targets sized to trailing velocity over eight ticks.
- **Procurement:** Bill of materials barrel orders across the four liquid channels.
- **CapEx:** Storage expansion only when demand targets exceed `85%` of shelf capacity.
- **Clearance:** Markdowns to `24g` (with brewing halted until `<= 2` bottles remain) before SKU retirement.

Seven policies compete across seeds `0..4`. Every adaptive learner filters stockout censoring (`in_stock == False`) and includes MNL walkout negatives:

1. **`static_heuristic` (lower bound):** Keeps prices fixed at `62g`, never rotates SKUs, and restocks all four channels evenly.
2. **`analytics_heuristic` (Operations Research baseline):** Uses pure data analytics with no ML libraries, combining `+/-4g` hill climbing on gross profit per visit, fast and slow exponentially weighted moving averages for drift tracking, clearance markdowns, slot protection for top sellers, and three simplex search modes (barycenter weighted by sales, `+/-15 ml` coordinate steps, and a barycentric lattice probe of 27 points).
3. **`classical_glm_ts`:** Fits a discounted Laplace logistic bandit per class over 15 barycentric $`L_1`$-RBF simplex anchors (four vertices, six edge midpoints, four face centroids, and one center, $`\sigma = 55\text{ ml}`$). Projects price weights to stay nonpositive, samples weights via Thompson Sampling, retires the slot with the smallest marginal contribution, and resets class posteriors on Page-Hinkley drift alarms.
4. **`classical_gbdt_ucb`:** Trains a `HistGradientBoostingClassifier` with recency weights and `monotonic_cst = -1` on price to prevent pricing distortion at flat tree leaves, purges class buffers on ADWIN drift alarms, and explores the simplex via UCB weighted by inverse sample density.
5. **`neural_naive` (plasticity ablation):** Trains `ContinualEntityEnsembleNet` (`LayerNorm`, `GELU`, class entity embeddings, five bootstrapped heads) online with `AdamW` over a uniform FIFO replay buffer and no plasticity controls.
6. **`neural_plastic`:** Extends `neural_naive` with L2-Init regenerative regularization ($`\lambda \lVert \theta - \theta_0 \rVert_2^2`$), replay weighted by recency, Shrink and Perturb ($`\theta \leftarrow 0.80\,\theta + 0.20\,\theta_{\text{fresh}}`$) with AdamW moment resets on Page-Hinkley drift alarms, and differentiable gradient ascent over $`100 \cdot \mathrm{softmax}(z)`$ through the frozen network.
7. **`seasonal_oracle` (upper bound):** Stocks the true seasonal target recipes directly and optimizes margins for the active world event.

### Continual Plasticity Equations (`neural_plastic`)

$$
\begin{aligned}
\mathcal{L}_{\text{reg}}(\theta) &= \mathcal{L}_{\text{BCE}}(\theta) + \lambda \lVert \theta - \theta_0 \rVert_2^2 \\
\theta &\leftarrow 0.80\,\theta + 0.20\,\theta_{\text{fresh}} \\
r(z) &= 100 \cdot \mathrm{softmax}(z)
\end{aligned}
$$

## 3. Online Adaptation Results (5 Seeds, 95% t CI)

From [online_adaptation_summary.json](../results/online_adaptation_summary.json):

| Policy | Ending Gold (95% t CI) | Mean $`L_1`$ (ml) | Purist $`L_1`$ | Flex $`L_1`$ | Discovery % | TTD (ticks) | GMROI | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `static_heuristic` | 4,840g (3,692g to 5,988g) | 51.7 | 50.8 | 52.5 | 12.5% | 294 | 4.16x | 0.250 | 0.061 |
| `analytics_heuristic` | 156,067g (145,491g to 166,643g) | 49.8 | 49.0 | 50.6 | 21.7% | 274 | 65.60x | 0.062 | 0.058 |
| `neural_naive` | 163,983g (154,773g to 173,193g) | 54.8 | 58.9 | 50.8 | 31.7% | 247 | 68.58x | 0.157 | 0.128 |
| `classical_gbdt_ucb` | 176,447g (163,292g to 189,602g) | 46.1 | 47.5 | 44.6 | 22.5% | 267 | 72.08x | 0.150 | 0.073 |
| `neural_plastic` | 191,009g (170,476g to 211,542g) | 47.9 | 52.3 | 43.6 | 47.5% | 218 | 77.37x | 0.166 | 0.150 |
| `classical_glm_ts` | 220,843g (202,380g to 239,306g) | 41.2 | 45.2 | 37.2 | 40.8% | 224 | 89.63x | 0.101 | 0.123 |
| `seasonal_oracle` | 420,830g (413,071g to 428,590g) | 0.0 | 0.0 | 0.0 | 100.0% | 0 | 150.92x | 0.090 | 0.217 |

### Plasticity Ablation and Simplex Geometry

- **Continual plasticity recovery:** Across Seasons 2 to 4 after regime shifts, `neural_naive` degrades to `59.16 ml` mean $`L_1`$. Adding L2-Init, Shrink and Perturb, AdamW moment resets, and differentiable simplex ascent (`neural_plastic`) cuts Seasons 2 to 4 $`L_1`$ error by `7.53 ml` (to `51.63 ml`), adds `27,026g`, and discovers `47.5%` of class recipes in a mean `218` ticks.
- **Simplex basis advantage:** `classical_glm_ts` achieves the highest nonoracle gold (`220,843g`), lowest overall $`L_1`$ (`41.2 ml`), and highest GMROI (`89.63x`). Pure linear functions on a simplex peak only at vertices, whereas 15 barycentric $`L_1`$-RBF anchors let a Laplace bandit over 15 basis features locate interior blends (`(0, 10, 75, 15)`) with low sample variance.

## 4. Drift Monitoring, Model Registry, and Shadow Mode

- **Drift monitors ([drift.py](../src/apothecary/ml/drift.py)):** Tracks per-class Page-Hinkley residuals, ADWIN error jumps over sliding windows, price Population Stability Index (`PSI`), and rolling Expected Calibration Error (`ECE`).
- **Model registry keyed by content hash ([registry.py](../src/apothecary/ml/registry.py)):** Stores `ModelManifest` records addressed by content hash and verifies `feature_schema_hash` before loading.
- **Shadow comparison and promotion gate:** `ShadowComparisonTracker` scores identical live `PolicyContext` instances on a Challenger beside the active Champion without touching ledger state. `POST /api/ml/promote` enforces the Brier and ECE promotion gate (`HTTP 409 Conflict` unless overridden with `force=true`).

## 5. Held-Out Season 4 Stationary Pricing Benchmark

[models.py](../src/apothecary/ml/models.py) evaluates `linear_logistic`, `classic_gbdt`, and `pytorch_mlp` (entity embeddings plus an asymmetric Newsvendor pinball head with $`\tau = 0.70`$) trained offline on Seasons 1 and 2, stopped early on Season 3, and evaluated on held-out Season 4 and unseen Dragon Siege shocks ([benchmark_summary.json](../results/benchmark_summary.json)):

| Model / Policy | Std ROC-AUC | Std ECE | Shock ROC-AUC | Std Arena Gold (95% t CI) | Dragon Siege Gold (95% t CI) |
| --- | --- | --- | --- | --- | --- |
| `heuristic` / `prior` | 0.500 | 0.011 | 0.500 | 97,977g (95,429g to 100,524g) | 113,301g (111,514g to 115,087g) |
| `linear_logistic` | 0.834 | 0.004 | 0.839 | 151,154g (136,305g to 166,003g) | 227,638g (207,044g to 248,233g) |
| `classic_gbdt` | 0.857 | 0.003 | 0.875 | 126,913g (105,269g to 148,557g) | 219,508g (210,651g to 228,365g) |
| `pytorch_mlp` | 0.864 | 0.003 | 0.852 | 163,769g (118,227g to 209,311g) | 237,567g (207,576g to 267,559g) |

In the stationary benchmark, unregularized tree splits in `classic_gbdt` create flat response plateaus that push the margin optimizer to the upper edge of each leaf, so `linear_logistic` earns more closed-loop gold despite lower offline AUC. Enforcing `monotonic_cst = -1` on price in `classical_gbdt_ucb` eliminates that step pricing failure in the online race.

## 6. Reproducibility

```bash
uv run apothecary online-benchmark --results-dir results --seeds 5
uv run apothecary benchmark --results-dir results --seeds 5 --epochs 28
```
