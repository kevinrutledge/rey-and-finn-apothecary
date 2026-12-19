# Rey & Finn's Apothecary

Rey & Finn's Apothecary simulates a local fantasy potion shop that combines SQLite WAL concurrency, GAAP perpetual inventory accounting, a Medallion analytics pipeline inside SQLite, online ML policies that adapt across shifting seasons, a guarded local MCP server, and a React 19 storefront with two miniature dachshunds on their doggy beds.

![Rey & Finn's Apothecary dispensary floor](frontend/public/art/shop-floor.png)

Rey (a compact smooth black and tan dapple miniature dachshund) watches the doorway crates from her left bed while Finn (a longer classic smooth red miniature dachshund) keeps watch by the hearth beside the counter. Every barrel purchase, brew batch, storage expansion, SKU write-off, and adventurer checkout commits in D&D 5e integer copper minor units (`1 gp = 100 cp`) to an immutable SQLite WAL ledger under `BEGIN IMMEDIATE`, posting balanced debit and credit entries that sum to zero and verifying idempotency keys against a SHA-256 hash of each request payload.

## System Overview

| Discipline | Implemented Mechanism | Verified Result | Primary Modules |
| --- | --- | --- | --- |
| **Database & Concurrency** | SQLite WAL, `BEGIN IMMEDIATE` writers, `BEGIN DEFERRED` MVCC read snapshots, jittered busy retries, and `request_hash` idempotency modeled on Stripe (`HTTP 409` on mismatch) | 0 oversells, 0 overdrafts, and 0 torn reads across five `threading.Barrier` storms (`BEGIN DEFERRED` control reproduces `SQLITE_BUSY_SNAPSHOT`) | [schema.sql](src/apothecary/schema.sql), [ledger.py](src/apothecary/ledger.py), [stress.py](src/apothecary/stress.py) |
| **GAAP & Retail Finance** | Perpetual inventory MWAC in integer copper (`1 gp = 100 cp`), immutability triggers that reject updates and deletes, and pure SQL Trial Balance, P&L, Balance Sheet, and Direct and Indirect Cash Flow statements | 100% exact reconciliation across the GL, subledgers, balance sheet, and cash flow statements to the copper, plus exact `TWAI`, `DIO`, `CCC`, `GMROI`, and Lost GP computed from event timestamps | [ledger.py](src/apothecary/ledger.py), [analytics.py](src/apothecary/analytics.py) |
| **Data Engineering** | Local SQLite Medallion (`Bronze -> Silver -> Gold`), Pydantic v2 row contracts, quarantine routing for malformed rows in `silver_quarantine`, and watermarked snapshot reads | Deterministic SHA-256 checksums across repeated rebuilds (`gold_sha256`) and 100% P&L reconciliation between Gold marts and the GL | [medallion.py](src/apothecary/medallion.py) |
| **Data Science & ML Engineering** | 100 ml simplex preference drift across four seasons (Purists vs. Flexibles), Analytics OR baseline, Laplace GLM-TS (15 RBF anchors and Page-Hinkley resets), Monotonic HistGBDT-UCB (ADWIN), Continual PyTorch Ensemble, Model Registry, and Shadow Mode | `classical_glm_ts` reaches `220,843g` (`41.2 ml` L1, `89.63x` GMROI), and `neural_plastic` gains `+27,026g` and `7.53 ml` lower L1 error across Seasons 2 to 4 over `neural_naive` | [policies.py](src/apothecary/policies.py), [drift.py](src/apothecary/ml/drift.py), [online_models.py](src/apothecary/ml/online_models.py), [registry.py](src/apothecary/ml/registry.py) |
| **AI Engineering (MCP & Evals)** | Local JSON-RPC 2.0 stdio MCP server exposing six read tools by default and one opt-in guarded write tool audited in SQLite `catalog_write_audit` | 100% pass across offline invariant evals (bounds rejection, write denial in default mode, 35% price step guard, and idempotent replay across restarts) | [mcp_server.py](src/apothecary/mcp_server.py), [scenarios.json](evals/scenarios.json) |

## Architecture

```
React 19, TypeScript, and Vite (Illuminated Ledger Across Six Tabs and Animated 480x270 Canvas)
        │  REST / JSON (Vite dev proxy or FastAPI static mount)
        ▼
FastAPI API (`api.py`), CLI (`cli.py`), and Local stdio MCP Server (`mcp_server.py`)
        ├── ApothecaryLedger (`ledger.py`, `schema.sql`, `stress.py`, `analytics.py`)
        │     GAAP perpetual inventory MWAC in integer copper (1 gp = 100 cp),
        │     immutability triggers (inserts only), O(1) balance projections,
        │     threading.Barrier WAL concurrency harness across five scenarios,
        │     pure SQL financial statements, TWAI, DIO, CCC, GMROI, and Lost GP
        ├── Local Medallion Pipeline (`medallion.py`)
        │     Bronze (immutable journal, visit, and demand events) ->
        │     Silver (Pydantic v2 row contracts and silver_quarantine for bad rows) ->
        │     Gold (daily P&L, SKU velocity, class telemetry, watermarked SHA-256 rebuilds)
        └── World, Dogs, and Online ML (`world.py`, `dogs.py`, `policies.py`, `ml/*`)
              100 ml preference drift across four seasons (Purists vs. Flexibles, MNL choice),
              Analytics OR baseline, Discounted Laplace GLM-TS (15 RBF anchors and Page-Hinkley),
              Monotonic HistGBDT-UCB (ADWIN), Continual PyTorch Ensemble,
              Model Registry keyed by content hash, and gated Shadow Mode
```

- [docs/architecture.md](docs/architecture.md) covers the GAAP copper schema, MVCC snapshot isolation, request payload hashing for idempotency, the WAL stress harness, Medallion contracts, MCP guardrails, and architectural trade-offs.
- [docs/ml-methodology.md](docs/ml-methodology.md) covers the discovery benchmark across four shifting seasons, the neural plasticity ablation, Season 4 calibration, and shadow promotion gates.

## Online Preference Discovery Across Four Seasons (5 Seeds, 95% t CI)

All adaptive learners and baselines start blind from the same neutral catalog of six simplex SKUs with `100g` in starting cash and a cap of six active SKUs. `seasonal_oracle` establishes the upper bound using the true seasonal targets, while `static_heuristic` establishes the lower bound with fixed `62g` prices and brewing that fills all available shelf capacity. Every adaptive policy (`analytics_heuristic`, `classical_glm_ts`, `classical_gbdt_ucb`, `neural_naive`, `neural_plastic`) runs Newsvendor `(s, S)` inventory control driven by recent demand and applies clearance markdowns before retiring a SKU. Results come from `uv run apothecary online-benchmark` ([online_adaptation_summary.json](results/online_adaptation_summary.json), NumPy `2.5.5`, scikit-learn `1.10.0`, PyTorch `2.16.0`, seeds `0..4`, `1,344` ticks across four seasons).

| Policy | Ending Gold (95% t CI) | Mean L1 (ml) | Purist L1 | Flex L1 | Discovery % | TTD (ticks) | GMROI | Brier | ECE | Invariants |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `static_heuristic` | 4,840g (3,692g to 5,988g) | 51.7 | 50.8 | 52.5 | 12.5% | 294 | 4.16x | 0.250 | 0.061 | 100% |
| `analytics_heuristic` | 156,067g (145,491g to 166,643g) | 49.8 | 49.0 | 50.6 | 21.7% | 274 | 65.60x | 0.062 | 0.058 | 100% |
| `neural_naive` | 163,983g (154,773g to 173,193g) | 54.8 | 58.9 | 50.8 | 31.7% | 247 | 68.58x | 0.157 | 0.128 | 100% |
| `classical_gbdt_ucb` | 176,447g (163,292g to 189,602g) | 46.1 | 47.5 | 44.6 | 22.5% | 267 | 72.08x | 0.150 | 0.073 | 100% |
| `neural_plastic` | 191,009g (170,476g to 211,542g) | 47.9 | 52.3 | 43.6 | 47.5% | 218 | 77.37x | 0.166 | 0.150 | 100% |
| `classical_glm_ts` | 220,843g (202,380g to 239,306g) | 41.2 | 45.2 | 37.2 | 40.8% | 224 | 89.63x | 0.101 | 0.123 | 100% |
| `seasonal_oracle` | 420,830g (413,071g to 428,590g) | 0.0 | 0.0 | 0.0 | 100.0% | 0 | 150.92x | 0.090 | 0.217 | 100% |

Five seeds of the online benchmark yield three main results:

1. **Structured classical ML earns the most cumulative profit when samples per season are scarce.** `classical_glm_ts` places 15 barycentric $L_1$-RBF anchors on the simplex, updates a discounted Laplace logistic posterior, and resets on Page-Hinkley alarms to reach `220,843g`, `41.2 ml` mean $L_1$ error, and `89.63x` GMROI without excessive exploration.
2. **Plasticity regularization restores online neural adaptation after seasonal shifts.** Without plasticity controls, `neural_naive` degrades to `59.16 ml` mean $L_1$ across Seasons 2 to 4 and finishes near the Operations Research baseline (`analytics_heuristic`). Adding L2-Init regenerative regularization, Shrink and Perturb with AdamW moment resets on drift, and gradient ascent over a softmax simplex parameterization (`neural_plastic`) cuts Seasons 2 to 4 $L_1$ error by `7.53 ml`, adds `27,026g` in ending gold, and reaches the fastest discovery time among nonoracle policies (`218` ticks, `47.5%` discovery).
3. **Newsvendor inventory control driven by recent demand beats filling shelf capacity.** Replacing brewing that fills every open shelf slot with `(s, S)` reorder targets sized to recent sales velocity and clearance markdowns before SKU retirement lifts `analytics_heuristic` from `4,840g` (`static_heuristic`) to `156,067g` while keeping GAAP obsolete inventory write-offs low.

## Held-Out Season 4 Stationary Benchmark (5 Seeds)

From `uv run apothecary benchmark --results-dir results --seeds 5 --epochs 28` ([benchmark_summary.json](results/benchmark_summary.json)):

| Model / Policy | Std ROC-AUC (95% t CI) | Std ECE | Shock ROC-AUC | Std Arena Gold (95% t CI) | Dragon Siege Gold (95% t CI) |
| --- | --- | --- | --- | --- | --- |
| `heuristic` / `prior` | 0.500 (0.500 to 0.500) | 0.011 | 0.500 | 97,977g (95,429g to 100,524g) | 113,301g (111,514g to 115,087g) |
| `classic_gbdt` | 0.857 (0.840 to 0.875) | 0.003 | 0.875 | 126,913g (105,269g to 148,557g) | 219,508g (210,651g to 228,365g) |
| `linear_logistic` | 0.834 (0.818 to 0.851) | 0.004 | 0.839 | 151,154g (136,305g to 166,003g) | 227,638g (207,044g to 248,233g) |
| `pytorch_mlp` | 0.864 (0.848 to 0.880) | 0.003 | 0.852 | 163,769g (118,227g to 209,311g) | 237,567g (207,576g to 267,559g) |

## Verify Everything Locally (~20s)

```bash
uv sync
uv run ruff check
uv run mypy
uv run python -m pytest -q
uv run apothecary stress-test --workers 16
cd frontend && npm ci && npm run typecheck && npm run lint && npm test && npm run build
```

## Quick Start

```bash
# Start FastAPI (serves built frontend/dist automatically after npm run build)
uv run apothecary serve --host 127.0.0.1 --port 8000

# Or run the Vite dev server with hot reload alongside FastAPI
cd frontend && npm run dev

# Rebuild Bronze -> Silver -> Gold Medallion tables or start local stdio MCP server
uv run apothecary analytics rebuild --db-path apothecary.db
uv run apothecary mcp --db-path apothecary.db
```

## License

MIT License. See [LICENSE](LICENSE).
