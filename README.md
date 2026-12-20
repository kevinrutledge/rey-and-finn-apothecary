# Rey & Finn's Apothecary

A local fantasy potion shop workbench combining SQLite WAL concurrency, GAAP perpetual inventory accounting, an embedded Medallion analytics pipeline, online ML adaptation across shifting seasons, a guarded stdio MCP server, and a React 19 storefront featuring two miniature dachshunds.

<p align="center">
  <img src="frontend/public/art/shop-floor.png" alt="Rey and Finn's Apothecary dispensary floor with two miniature dachshunds on doggy beds" width="760" />
  <br />
  <em>Fig. 1. Pixel art dispensary floor with Rey watching the doorway crates on the left and Finn guarding the hearth beside the counter.</em>
</p>

Rey (a compact smooth black and tan dapple miniature dachshund) watches the doorway crates from her left bed while Finn (a longer classic smooth red miniature dachshund) keeps watch by the hearth beside the counter.

Every barrel purchase, brew batch, storage expansion, SKU write-off, and checkout commits in integer D&D 5e copper (`1 gp = 100 cp`) to an immutable SQLite WAL ledger with balanced debit and credit entries and SHA-256 request payload hashing for idempotency.

## Engineering Highlights

- **Database and concurrency:** Uses SQLite WAL with `BEGIN IMMEDIATE` writers, `BEGIN DEFERRED` MVCC read snapshots, jittered retries, and `request_hash` idempotency (`HTTP 409` on payload mismatch). Passes five `threading.Barrier` storms with 0 oversells, 0 overdrafts, and 0 torn reads while reproducing `SQLITE_BUSY_SNAPSHOT` on the `BEGIN DEFERRED` control.
- **GAAP and retail finance:** Tracks perpetual inventory moving weighted average cost in integer copper (`1 gp = 100 cp`) behind immutability triggers. Computes exact Trial Balance, Income Statement, Balance Sheet, Direct and Indirect Cash Flow, time-weighted average inventory, days inventory outstanding, cash conversion cycle, gross margin return on inventory (GMROI), and lost gross profit directly in SQL.
- **Data engineering:** Runs a local SQLite Medallion pipeline (`Bronze -> Silver -> Gold`) with Pydantic v2 row contracts, `silver_quarantine` routing for malformed records, watermarked snapshot reads, and deterministic `gold_sha256` checksums reconciled to the copper against the General Ledger.
- **Data science and ML engineering:** Benchmarks seven policies across four shifting seasons on the 100 ml potion simplex (`classical_glm_ts` reaches `220,843g` and `89.63x` GMROI, while `neural_plastic` cuts Seasons 2 to 4 $`L_1`$ error by `7.53 ml` and adds `27,026g` over `neural_naive`), backed by a Model Registry keyed by content hash and gated shadow mode.
- **AI engineering (MCP and evals):** Ships a local JSON-RPC 2.0 stdio MCP server with six read tools by default and one opt-in `--allow-writes` price tool audited in `catalog_write_audit`, verified offline by deterministic invariant evals.

## Architecture

```mermaid
flowchart TD
    UI["React 19 + TypeScript UI (6 Tabs + 480x270 Canvas)"]
    API["FastAPI (api.py) / CLI (cli.py) / stdio MCP (mcp_server.py)"]
    LEDGER["GAAP Ledger & WAL Stress (ledger.py, schema.sql, stress.py, analytics.py)"]
    MEDALLION["SQLite Medallion Pipeline (medallion.py)"]
    ML["World, Dogs & Online ML (world.py, dogs.py, policies.py, ml/)"]

    UI -->|REST / JSON| API
    API --> LEDGER
    API --> MEDALLION
    API --> ML
    LEDGER -->|Bronze events| MEDALLION
    ML -->|Locked transactions| LEDGER
```

### Repository Layout

```text
rey-and-finn-apothecary/
├── src/apothecary/
│   ├── schema.sql               # Integer copper GAAP schema, triggers, and indexes
│   ├── ledger.py                # SQLite WAL transactions, MWAC, and idempotency hashing
│   ├── stress.py                # threading.Barrier concurrency harness (5 scenarios)
│   ├── analytics.py             # Pure SQL financial statements, TWAI, DIO, CCC, GMROI
│   ├── medallion.py             # Local Bronze -> Silver -> Gold pipeline and watermarks
│   ├── world.py                 # Seasonal simplex demand and Purist/Flexible MNL choice
│   ├── dogs.py                  # Rey & Finn state machine and room animations
│   ├── policies.py              # Shared (s, S) controller, baselines, and policy loop
│   ├── simulator.py             # Tick engine bridging world demand and GAAP ledger
│   ├── api.py                   # FastAPI app factory (uvicorn --factory) and RLock runtime
│   ├── cli.py                   # CLI for serve, stress-test, analytics, benchmarks, MCP
│   ├── mcp_server.py            # Local stdio MCP server (read-only default, audited writes)
│   └── ml/
│       ├── drift.py             # Page-Hinkley, ADWIN, PSI, and rolling ECE monitors
│       ├── online_models.py     # Discounted Laplace GLM-TS, Monotonic HistGBDT, PyTorch
│       ├── models.py            # Offline Season 4 pricing models and pinball loss
│       ├── dataset.py           # Temporal Season 1 to 4 feature generation
│       ├── registry.py          # ModelManifest store keyed by content hash and shadow mode
│       └── benchmark.py         # Online and stationary benchmark runner across seeds
├── frontend/
│   └── src/
│       ├── App.tsx              # Illuminated Ledger layout across six tabs
│       ├── api.ts               # Typed REST client
│       └── components/          # ShopScene, Orders, Ledger, BusinessData, Arena, Stress
├── evals/
│   └── scenarios.json           # Offline MCP guardrail and invariant eval suite
├── results/
│   ├── online_adaptation_summary.json  # Committed online benchmark metrics (5 seeds)
│   └── benchmark_summary.json          # Committed Season 4 stationary benchmark metrics
├── scripts/
│   └── build_shop_art.py        # Deterministic lossless PNG-8 asset pipeline
├── docs/
│   ├── architecture.md          # Ledger, WAL isolation, Medallion, and MCP design spec
│   └── ml-methodology.md        # Online adaptation, plasticity ablation, and calibration
└── tests/                       # Pytest suites (ledger, WAL, Medallion, ML, MCP, docs)
```

- See [docs/architecture.md](docs/architecture.md) for the GAAP copper schema, MVCC isolation, request hashing, WAL harness, Medallion contracts, and trade-offs.
- See [docs/ml-methodology.md](docs/ml-methodology.md) for the discovery benchmark across four seasons, plasticity ablation, calibration, and shadow promotion gates.

## Online Preference Discovery (5 Seeds, 95% t CI)

All adaptive policies start blind from the same six neutral simplex SKUs, `100g` in starting cash, and a cap of six active SKUs.

- **Bounds:** `static_heuristic` fixes prices at `62g` and fills shelf capacity as the lower bound, while `seasonal_oracle` knows each season's true class targets as the upper bound.
- **Shared inventory control:** Every adaptive learner uses Newsvendor `(s, S)` bottling sized to trailing demand and applies clearance markdowns before SKU retirement.
- **Reproducibility:** Generated via `uv run apothecary online-benchmark` ([online_adaptation_summary.json](results/online_adaptation_summary.json), NumPy `2.5.5`, scikit-learn `1.10.0`, PyTorch `2.16.0`, seeds `0..4`, `1,344` ticks across four seasons).

| Policy | Ending Gold (95% t CI) | Mean $`L_1`$ (ml) | Purist $`L_1`$ | Flex $`L_1`$ | Discovery % | TTD (ticks) | GMROI | Brier | ECE | Invariants |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `static_heuristic` | 4,840g (3,692g to 5,988g) | 51.7 | 50.8 | 52.5 | 12.5% | 294 | 4.16x | 0.250 | 0.061 | 100% |
| `analytics_heuristic` | 156,067g (145,491g to 166,643g) | 49.8 | 49.0 | 50.6 | 21.7% | 274 | 65.60x | 0.062 | 0.058 | 100% |
| `neural_naive` | 163,983g (154,773g to 173,193g) | 54.8 | 58.9 | 50.8 | 31.7% | 247 | 68.58x | 0.157 | 0.128 | 100% |
| `classical_gbdt_ucb` | 176,447g (163,292g to 189,602g) | 46.1 | 47.5 | 44.6 | 22.5% | 267 | 72.08x | 0.150 | 0.073 | 100% |
| `neural_plastic` | 191,009g (170,476g to 211,542g) | 47.9 | 52.3 | 43.6 | 47.5% | 218 | 77.37x | 0.166 | 0.150 | 100% |
| `classical_glm_ts` | 220,843g (202,380g to 239,306g) | 41.2 | 45.2 | 37.2 | 40.8% | 224 | 89.63x | 0.101 | 0.123 | 100% |
| `seasonal_oracle` | 420,830g (413,071g to 428,590g) | 0.0 | 0.0 | 0.0 | 100.0% | 0 | 150.92x | 0.090 | 0.217 | 100% |

Key findings across the five seeds:

1. **Structured classical ML wins cumulative profit when samples per season are scarce.** `classical_glm_ts` places 15 barycentric $`L_1`$-RBF anchors on the simplex, updates a discounted Laplace logistic posterior, and resets on Page-Hinkley alarms to reach `220,843g`, `41.2 ml` mean $`L_1`$ error, and `89.63x` GMROI.
2. **Plasticity regularization restores online neural adaptation after regime shifts.** Adding L2-Init, Shrink and Perturb with AdamW moment resets on drift, and softmax simplex gradient ascent (`neural_plastic`) cuts Seasons 2 to 4 $`L_1`$ error by `7.53 ml`, adds `27,026g`, and reaches the fastest nonoracle discovery (`218` ticks, `47.5%`).
3. **Newsvendor `(s, S)` inventory control outperforms filling shelf capacity.** Sizing brew batches to trailing sales velocity and marking down retiring SKUs lifts `analytics_heuristic` from `4,840g` to `156,067g` while keeping GAAP write-offs low.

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
