# Architecture and Systems Specification

Rey & Finn's Apothecary isolates accounting state, concurrency verification, local Medallion analytics, online ML policies, guarded MCP tooling, and web delivery into explicit layers so no UI action, agent tool call, or simulation tick can violate cash, liquid, or bottle invariants.

## 1. GAAP Perpetual Inventory Ledger in SQLite WAL

The schema lives in `src/apothecary/schema.sql` and is enforced by `src/apothecary/ledger.py`.

### Integer Copper Minor Units (1 gp = 100 cp)

All monetary columns store integer D&D 5e copper minor units (`amount_copper`, `balance_copper`, `delta_cost_copper`, `total_cost_copper`, `cogs_copper`) so moving weighted average cost (MWAC) splits across blends drawn from all four liquid channels (`25R/25G/30B/20D`) never accumulate rounding drift from floats. `allocate_mwac()` assigns exact integer copper on partial drains and clears the full residual cost on complete drains.

### Chart of Accounts, Idempotency Hashing, and Immutability

Every financial event inserts an immutable `journal_entries` row (`SEED`, `BARREL_BUY`, `BREW`, `CHECKOUT`, `CAPACITY_BUY`, `WRITEOFF`, `REVERSAL`) linked to `gold_postings` legs that sum to zero:

| Account Code | Type | Role |
| --- | --- | --- |
| `shop_cash` | `asset` | Shop treasury cash balance |
| `raw_liquid_inventory` | `asset` | Capitalized bulk liquid barrels at MWAC |
| `finished_goods_inventory` | `asset` | Capitalized bottled potions at MWAC |
| `storage_equipment` | `asset` | Capitalized bottle rack and tank capacity upgrades (`1,000g` per unit) |
| `owner_equity` | `equity` | Initial capital seed (`100g`) |
| `sales_revenue` | `revenue` | Adventurer checkout proceeds |
| `cogs` | `expense` | Cost of goods sold on checkout and obsolete SKU retirement write-offs |

Every mutating operation stores both `idempotency_key` and a canonical SHA-256 `request_hash` covering `entry_type` and the exact business parameters. Replaying the same key with matching parameters returns the original result (`replayed=True`). Reusing a key with different parameters or a different operation raises `IdempotencyConflictError` (`HTTP 409 Conflict` in FastAPI and `isError: true` in MCP).

Database triggers enforce three invariants below the application layer:

1. **Immutable journal tables.** `BEFORE UPDATE` and `BEFORE DELETE` triggers on `journal_entries`, `gold_postings`, `liquid_ledger`, `potion_ledger`, `capacity_ledger`, `order_line_items`, `demand_events`, and `visit_events` abort mutations with `RAISE(ABORT, 'append_only_ledger')`.
2. **O(1) materialized projections.** `AFTER INSERT` triggers update `account_balances`, `liquid_balances`, `potion_balances`, and `capacity_balances` inside the same write transaction.
3. **Nonnegativity guards.** `AFTER INSERT` and `AFTER UPDATE` triggers and `CHECK (>= 0)` constraints prevent negative cash, liquid, or bottle balances.

`verify_invariants()` runs inside one WAL MVCC `BEGIN DEFERRED` read snapshot. It recomputes every balance from the raw journal and subledger rows, verifies that every journal entry sums to zero and that `Assets = Liabilities + Equity`, reconciles subledger inventory cost against `raw_liquid_inventory` and `finished_goods_inventory`, checks that Direct and Indirect Operating Cash Flow match, and flags any projection drift.

## 2. WAL Concurrency and Isolation Stress Harness

`src/apothecary/ledger.py` keeps one SQLite WAL connection per thread (`PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=5000`, `PRAGMA wal_autocheckpoint=1000`, `PRAGMA journal_size_limit=67108864`), acquires explicit `BEGIN IMMEDIATE` write locks with truncated exponential backoff and full jitter on transient lock errors, and uses `BEGIN DEFERRED` snapshots for reads spanning multiple statements.

`src/apothecary/stress.py` synchronizes worker threads with `threading.Barrier` (bounded by a 10 s timeout) across five scenarios:

1. **Oversell Race.** `W` workers (`4..24`) attempt to buy from `initial_stock = min(10, max(2, W - 2))` bottles simultaneously. Exactly `initial_stock` succeed, `W - initial_stock` receive `InsufficientInventoryError`, final stock equals `0`, and `SQLITE_BUSY` equals `0`.
2. **Overdraft Race.** `max(8, W)` workers attempt to buy `95g` barrels from a `500g` balance. Exactly `5` succeed, final cash equals `25g`, and `SQLITE_BUSY` equals `0`.
3. **Idempotency Retry Storm.** `W` workers collide across `unique_keys = min(4, max(1, W // 3))` shared checkout keys simultaneously. Exactly `unique_keys` commit fresh (`replayed=False`) and `W - unique_keys` replay cleanly (`replayed=True`).
4. **Mixed WAL Readers and Writers.** Concurrent readers verify `balance_sheet()`, `cash_flow_statement()`, and `verify_invariants()` during active writes with `0` torn reads, `0` projection drift, and `0` `SQLITE_BUSY_SNAPSHOT` errors.
5. **Negative Control (`BEGIN IMMEDIATE` vs. `BEGIN DEFERRED`).** Reproduces `SQLITE_BUSY_SNAPSHOT` when concurrent `BEGIN DEFERRED` transactions attempt to upgrade a read lock to a write lock, while `BEGIN IMMEDIATE` serializes writers without snapshot conflicts.

The suite also benchmarks `PRAGMA synchronous = FULL` against `NORMAL` and executes `PRAGMA wal_checkpoint(PASSIVE)` to report flushed WAL frames.

## 3. Retail Finance Analytics and Local Medallion Pipeline

`src/apothecary/analytics.py` integrates exact Time-Weighted Average Inventory (`TWAI`) over event timestamps (`virtual_ts_ms`, `7,200,000 ms` per 2-hour tick), along with Gross Margin %, Inventory Turnover, decomposed `DIO` (`DIO_raw`, `DIO_fg`, `DIO_total`), Cash Conversion Cycle (`CCC`), shop and SKU `GMROI`, Unit and Order Fill Rates, and Lost Gross Profit from unmet `demand_events`.

`src/apothecary/medallion.py` builds a `Bronze -> Silver -> Gold` Medallion pipeline from immutable operational events directly inside SQLite WAL:

- **Bronze.** Stores immutable `journal_entries`, `gold_postings`, `visit_events`, and `demand_events`.
- **Silver.** Pydantic v2 row contracts (`SilverVisitContract`) validate every Bronze visit and route malformed rows into `silver_quarantine` instead of failing the pipeline.
- **Gold and Watermarks.** `rebuild_analytics()` rebuilds `gold_daily_pnl`, `gold_sku_velocity`, `gold_class_telemetry`, and `medallion_watermarks` atomically inside one `BEGIN IMMEDIATE` transaction, emits a deterministic SHA-256 checksum (`gold_sha256`), and verifies exact reconciliation against the General Ledger to the copper. `read_medallion_summary()` serves persisted Gold marts under a read snapshot whenever Bronze max IDs match `medallion_watermarks`, so `GET /api/medallion` avoids write locks.

## 4. Local MCP Server and Offline Invariant Evals

`src/apothecary/mcp_server.py` exposes a local Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio (`uv run apothecary mcp`):

- **Default read mode (six tools).** Exposes `get_shop_state`, `get_financial_pnl`, `get_sku_gmroi`, `search_orders`, `get_drift_and_shadow_report`, and `simulate_price_what_if`.
- **Guarded write mode (`--allow-writes`).** Registers `apply_catalog_price_update` to run `ledger.apply_guarded_price_update()` inside one `BEGIN IMMEDIATE` transaction backed by persistent SQLite `catalog_write_audit` rows. The handler enforces Pydantic price bounds (`[20, 250]`), caps each price swing at `35%`, verifies `idempotency_key` and `request_hash` across restarts, and runs `ledger.verify_invariants()` after every write.

`evals/scenarios.json` and `tests/test_mcp_evals.py` run offline without API keys to verify schema rejection, write denial in default mode, price step guardrails, idempotent replay across restarts, payload conflict rejection, and multistep Dragon Siege diagnostics.

## 5. FastAPI Surface and Illuminated Ledger Frontend

`src/apothecary/api.py` (`create_app()` served via `uvicorn --factory`) guards shared `ShopRuntime` state in memory with `threading.RLock` and exposes three groups of endpoints:

- **Health and storefront.** `GET /api/health`, `GET /api/state`, `POST /api/sim/tick`, `POST /api/sim/reset`, `POST /api/shop/barrels/buy`, `POST /api/shop/brew`, `PUT /api/shop/catalog/{sku}`, `POST /api/shop/catalog`, `POST /api/shop/capacity`, `POST /api/shop/dogs/{dog}/interact`
- **Accounting and orders.** `GET /api/orders/search`, `GET /api/ledger`, `GET /api/finance`, `POST /api/ledger/stress-test`
- **Data and ML operations.** `GET /api/medallion`, `POST /api/medallion/rebuild`, `GET /api/adaptation`, `POST /api/ml/shadow`, `POST /api/ml/promote` (enforces shadow Brier/ECE gate unless `force=true`), `GET /api/benchmarks`

The React 19 and TypeScript frontend (`frontend/`) renders a parchment ledger with six tabs in one row (`Shop & Brewing`, `Order Search`, `GAAP Ledger`, `Business & Data`, `ML Adaptation`, and `Concurrency Lab`). `Shop & Brewing` opens directly on Rey and Finn's animated `480x270` lossless indexed PNG-8 shop floor (`frontend/public/art/shop-floor.png`, generated deterministically by `scripts/build_shop_art.py` and checked by `tests/test_art_asset.py`), while the five engineering tabs place GAAP statements, Medallion rebuilds, live ML adaptation, and WAL concurrency directly above the fold.

## 6. Architectural Trade-Offs and Deliberate Non-Goals

- **SQLite WAL on one host vs. distributed Raft or PostgreSQL.** SQLite WAL provides local ACID durability without network hops and strict writer serializability under `BEGIN IMMEDIATE` without external services. Scaling beyond one host would swap `ApothecaryLedger` to PostgreSQL (`SERIALIZABLE` or `SELECT ... FOR UPDATE`) while keeping the same ledger schema and idempotency contract.
- **Embedded monotone log vs. Kafka or Debezium.** `journal_entries.id`, `visit_events.id`, and `demand_events.id` serve as a local outbox inside the same ACID database as operational state, eliminating drift between OLTP commits and an external broker.
- **Journal balance checks in the application layer.** SQLite lacks PostgreSQL's `DEFERRABLE INITIALLY DEFERRED` constraint triggers across inserts spanning multiple rows, so `post_balanced_copper()` verifies that debit and credit legs sum to zero inside `BEGIN IMMEDIATE` and `verify_invariants()` audits every journal entry continuously.
- **Colocated SQLite Medallion vs. DuckDB or Spark.** Keeping Bronze, Silver, and Gold in one SQLite WAL database guarantees exact reconciliation against the General Ledger to the copper inside one transaction without extra pipeline infrastructure.
- **One FastAPI worker process (`--workers 1`).** `ShopRuntime` keeps live ML bandit posteriors, drift detectors, and dog state in process memory guarded by `threading.RLock`, while external CLI and MCP processes coordinate strictly through SQLite WAL.
- **Locked cart prices.** `set_cart_item()` snapshots each item's catalog unit price when it enters the cart so later catalog edits never change the total of an open checkout.
