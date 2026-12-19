# ML Methodology: Online Preference Discovery and Season 4 Benchmarks

Rey & Finn's Apothecary evaluates machine learning in two regimes: an online preference discovery race across four shifting seasons under strict working capital and catalog limits, and an offline and closed-loop pricing benchmark on held-out Season 4.

## 1. Simplex Preference Discovery Under Seasonal Drift

Each potion recipe sits on the integer 100 ml simplex over four liquid channels (`red + green + blue + dark = 100`, 5 ml grid). Across Seasons 1 to 4 (`336` ticks per four-week season, `1,344` ticks total), every adventurer class shifts its ideal recipe by `40 ml` to `120 ml` in $L_1$ distance:

- **Purists (`Wizard`, `Cleric`, `Warlock`)** reject any recipe with $L_1 > 40\text{ ml}$ from their seasonal target regardless of discount (`buy_probability = 0.0`), while paying a precision premium inside the tolerance cliff.
- **Flexibles (`Fighter`, `Ranger`, `Rogue`)** trade off $L_1$ mismatch against price smoothly, choosing among stocked active SKUs and an outside option to walk away via Multinomial Logit (MNL) utility.

Every online policy starts blind from the same six neutral simplex SKUs (`100R`, `100G`, `100B`, `100D`, `50R/50G`, `25/25/25/25`), `100g` in starting cash, and a cap of six active SKUs. Because `potion_recipes` rows are immutable once bottled, rotating a slot retires the outgoing SKU, writes off any leftover bottles to GAAP COGS, and registers a new SKU ID.

## 2. Shared Inventory Control and Policy Architectures

To isolate preference discovery, calibration, and pricing from inventory plumbing, all learned policies and the oracle share `SharedInventoryController`. That controller handles four tasks: Newsvendor `(s, S)` bottling sized to trailing velocity over eight ticks, BOM MRP barrel orders, CapEx expansion only when demand targets exceed `85%` of shelf capacity, and clearance markdowns before SKU retirement (`24g`, with brewing halted until `<= 2` bottles remain).

Seven policies compete across seeds `0..4`:

1. **`static_heuristic` (lower bound).** Keeps prices fixed at `62g`, never rotates SKUs, and restocks all four channels evenly.
2. **`analytics_heuristic` (Operations Research baseline).** Runs pure data analytics with no ML libraries, combining `+/-4g` hill climbing on gross profit per visit (GP/V), fast and slow EWMA drift tracking, clearance markdowns, slot protection for top sellers, and three simplex search modes (barycenter weighted by sales, `+/-15 ml` coordinate steps, and a barycentric lattice probe of 27 points).
3. **`classical_glm_ts`.** Fits a discounted Laplace logistic bandit for each class over 15 barycentric $L_1$-RBF simplex anchors (four vertices, six edge midpoints, four face centroids, and one center, $\sigma = 55\text{ ml}$). It projects price weights to stay nonpositive, draws weights by Thompson Sampling, retires the slot with the smallest submodular marginal contribution, and resets class posteriors on Page-Hinkley drift alarms.
4. **`classical_gbdt_ucb`.** Trains a `HistGradientBoostingClassifier` with recency weights and `monotonic_cst = -1` on price to prevent pricing distortion at constant tree leaves, purges class buffers on ADWIN drift detections, and explores the simplex with UCB weighted by inverse sample density.
5. **`neural_naive` (plasticity ablation).** Trains the PyTorch `ContinualEntityEnsembleNet` (`LayerNorm`, `GELU`, class entity embeddings, and five bootstrapped heads) online with `AdamW` over a uniform FIFO replay buffer and no plasticity controls.
6. **`neural_plastic`.** Adds L2-Init regenerative regularization ($\lambda \|\theta - \theta_0\|_2^2$), replay weighted by recency, Shrink and Perturb ($\theta \leftarrow 0.80\theta + 0.20\theta_{\text{fresh}}$) with AdamW moment resets triggered by Page-Hinkley drift alarms, and differentiable gradient ascent over `100 * softmax(z)` through the frozen network.
7. **`seasonal_oracle` (upper bound).** Stocks the true seasonal target recipes directly and optimizes price margins for the active world event.

All adaptive learners filter stockout censoring (`in_stock == False` never updates conversion models or drift detectors) and include MNL walkout negatives across every stocked shelf recipe.

## 3. Online Adaptation Results (5 Seeds, 95% t CI)

From `results/online_adaptation_summary.json`:

| Policy | Ending Gold (95% t CI) | Mean L1 (ml) | Purist L1 | Flex L1 | Discovery % | TTD (ticks) | GMROI | Brier | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `static_heuristic` | 4,840g (3,692g to 5,988g) | 51.7 | 50.8 | 52.5 | 12.5% | 294 | 4.16x | 0.250 | 0.061 |
| `analytics_heuristic` | 156,067g (145,491g to 166,643g) | 49.8 | 49.0 | 50.6 | 21.7% | 274 | 65.60x | 0.062 | 0.058 |
| `neural_naive` | 163,983g (154,773g to 173,193g) | 54.8 | 58.9 | 50.8 | 31.7% | 247 | 68.58x | 0.157 | 0.128 |
| `classical_gbdt_ucb` | 176,447g (163,292g to 189,602g) | 46.1 | 47.5 | 44.6 | 22.5% | 267 | 72.08x | 0.150 | 0.073 |
| `neural_plastic` | 191,009g (170,476g to 211,542g) | 47.9 | 52.3 | 43.6 | 47.5% | 218 | 77.37x | 0.166 | 0.150 |
| `classical_glm_ts` | 220,843g (202,380g to 239,306g) | 41.2 | 45.2 | 37.2 | 40.8% | 224 | 89.63x | 0.101 | 0.123 |
| `seasonal_oracle` | 420,830g (413,071g to 428,590g) | 0.0 | 0.0 | 0.0 | 100.0% | 0 | 150.92x | 0.090 | 0.217 |

### Plasticity Ablation and Simplex Geometry

In Seasons 2 to 4 after seasonal shifts, `neural_naive` loses plasticity (`59.16 ml` mean $L_1$, finishing barely ahead of `analytics_heuristic` in gold). Adding L2-Init, Shrink and Perturb, AdamW moment resets, and differentiable simplex ascent (`neural_plastic`) cuts Seasons 2 to 4 $L_1$ error by `7.53 ml` to `51.63 ml`, adds `27,026g` in ending gold, and discovers `47.5%` of seasonal class recipes in a mean `218` ticks, faster than any other nonoracle policy.

`classical_glm_ts` reaches the highest nonoracle ending gold (`220,843g`), lowest overall $L_1$ (`41.2 ml`), and highest GMROI (`89.63x`). Pure linear models on a simplex always peak at vertices, whereas a basis of 15 barycentric $L_1$-RBF anchors lets a low-dimensional Laplace bandit locate interior blends (`(0, 10, 75, 15)`) with low sample variance.

## 4. Drift Monitoring, Model Registry, and Shadow Mode

`src/apothecary/ml/drift.py` tracks Page-Hinkley residuals for each class, ADWIN error jumps over sliding windows, price Population Stability Index (`PSI`), and rolling Expected Calibration Error (`ECE`). `src/apothecary/ml/registry.py` stores `ModelManifest` records addressed by content hash, verifies `feature_schema_hash` on load, and runs `ShadowComparisonTracker` so a Challenger policy scores identical live `PolicyContext`s beside the active Champion without touching ledger state. `POST /api/ml/promote` enforces the Brier and ECE promotion gate (`HTTP 409 Conflict` when unmet unless explicitly overridden with `force=true`) and records promoted manifests in `ModelRegistry`.

## 5. Held-Out Season 4 Stationary Pricing Benchmark

`src/apothecary/ml/models.py` also evaluates `linear_logistic`, `classic_gbdt`, and `pytorch_mlp` (entity embeddings plus an asymmetric Newsvendor pinball head with $\tau = 0.70$) trained offline on Seasons 1 and 2, stopped early on Season 3, and tested on held-out Season 4 and unseen Season 4 Dragon Siege shocks (`results/benchmark_summary.json`):

| Model / Policy | Std ROC-AUC | Std ECE | Shock ROC-AUC | Std Arena Gold (95% t CI) | Dragon Siege Gold (95% t CI) |
| --- | --- | --- | --- | --- | --- |
| `heuristic` / `prior` | 0.500 | 0.011 | 0.500 | 97,977g (95,429g to 100,524g) | 113,301g (111,514g to 115,087g) |
| `linear_logistic` | 0.834 | 0.004 | 0.839 | 151,154g (136,305g to 166,003g) | 227,638g (207,044g to 248,233g) |
| `classic_gbdt` | 0.857 | 0.003 | 0.875 | 126,913g (105,269g to 148,557g) | 219,508g (210,651g to 228,365g) |
| `pytorch_mlp` | 0.864 | 0.003 | 0.852 | 163,769g (118,227g to 209,311g) | 237,567g (207,576g to 267,559g) |

In the stationary pricing benchmark, unregularized tree splits in `classic_gbdt` produce flat response regions that push the margin optimizer to the upper edge of each leaf, so `linear_logistic` outperforms `classic_gbdt` in closed-loop gold despite lower offline AUC. Adding `monotonic_cst = -1` on price in `classical_gbdt_ucb` eliminates that step pricing failure in the online benchmark.

## 6. Reproducibility

```bash
uv run apothecary online-benchmark --results-dir results --seeds 5
uv run apothecary benchmark --results-dir results --seeds 5 --epochs 28
```
