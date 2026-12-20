# Architecture and Systems Specification

Rey & Finn's Apothecary separates accounting state, concurrency verification, local Medallion analytics, online ML policies, guarded MCP tooling, and web delivery into explicit layers. No UI action, agent tool call, or simulation tick can violate cash, liquid, or bottle invariants.

## 1. GAAP Perpetual Inventory Ledger in SQLite WAL

The schema lives in [schema.sql](../src/apothecary/schema.sql) and is enforced by [ledger.py](../src/apothecary/ledger.py).

### Integer Copper Minor Units (`1 gp = 100 cp`)

- **Exact minor units:** Monetary columns (`amount_copper`, `balance_copper`, `delta_cost_copper`, `total_cost_copper`, `cogs_copper`) store integers rather than floats, eliminating rounding drift on potion blends across four channels (`25R/25G/30B/20D`).
- **Residual clearance:** `allocate_mwac()` assigns exact integer copper on partial drains and clears the full residual cost on complete drains.

### Chart of Accounts and Immutability

Every financial event inserts an immutable `journal_entries` row (`SEED`, `BARREL_BUY`, `BREW`, `CHECKOUT`, `CAPACITY_BUY`, `WRITEOFF`, `REVERSAL`) linked to balanced `gold_postings` legs that sum to zero:

| Account Code | Type | Role |
| --- | --- | --- |
| `shop_cash` | `asset` | Shop treasury cash balance |
| `raw_liquid_inventory` | `asset` | Capitalized bulk liquid barrels at MWAC |
| `finished_goods_inventory` | `asset` | Capitalized bottled potions at MWAC |
| `storage_equipment` | `asset` | Capitalized bottle rack and tank capacity (`1,000g` per unit) |
| `owner_equity` | `equity` | Initial capital seed (`100g`) |
| `sales_revenue` | `revenue` | Adventurer checkout proceeds |
| `cogs` | `expense` | Checkout COGS and obsolete SKU retirement write-offs |

### Idempotency Hashing and Database Triggers

- **Payload conflict detection:** Every mutating operation stores `idempotency_key` alongside a canonical SHA-256 `request_hash`. Matching replays return `replayed=True`, while mismatched payloads raise `IdempotencyConflictError` (`HTTP 409 Conflict` in FastAPI and `isError: true` in MCP).
- **Immutable journal tables:** `BEFORE UPDATE` and `BEFORE DELETE` triggers on `journal_entries`, `gold_postings`, `liquid_ledger`, `potion_ledger`, `capacity_ledger`, `order_line_items`, `demand_events`, and `visit_events` abort mutations with `RAISE(ABORT, 'append_only_ledger')`.
- **O(1) materialized projections:** `AFTER INSERT` triggers maintain `account_balances`, `liquid_balances`, `potion_balances`, and `capacity_balances` inside the same write transaction.
- **Nonnegativity guards:** `AFTER INSERT` and `AFTER UPDATE` triggers plus `CHECK (>= 0)` constraints prevent negative cash, liquid, or bottle balances.
- **Snapshot verification:** `verify_invariants()` runs inside one WAL MVCC `BEGIN DEFERRED` snapshot to recompute balances from raw rows, verify `Assets = Liabilities + Equity`, reconcile subledgers against the GL, and check Direct vs. Indirect Operating Cash Flow.

## 2. WAL Concurrency and Isolation Stress Harness

[ledger.py](../src/apothecary/ledger.py) manages one SQLite WAL connection per thread (`journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout=5000`, `wal_autocheckpoint=1000`, `journal_size_limit=67108864`). Writes acquire `BEGIN IMMEDIATE` with truncated exponential backoff and full jitter, while multistatement reads use `BEGIN DEFERRED` snapshots.

[stress.py](../src/apothecary/stress.py) synchronizes worker threads via `threading.Barrier` (bounded by a 10 s timeout) across five scenarios:

1. **Oversell Race:** `W` workers (`4..24`) compete for `initial_stock = min(10, max(2, W - 2))` bottles. Exactly `initial_stock` succeed, the rest raise `InsufficientInventoryError`, final stock is `0`, and `SQLITE_BUSY` is `0`.
2. **Overdraft Race:** `max(8, W)` workers buy `95g` barrels from a `500g` balance. Exactly `5` succeed, final cash is `25g`, and `SQLITE_BUSY` is `0`.
3. **Idempotency Retry Storm:** `W` workers collide across `unique_keys = min(4, max(1, W // 3))` checkout keys. Exactly `unique_keys` commit fresh and `W - unique_keys` replay cleanly.
4. **Mixed WAL Readers and Writers:** Concurrent readers verify `balance_sheet()`, `cash_flow_statement()`, and `verify_invariants()` during active writes with `0` torn reads, `0` projection drift, and `0` `SQLITE_BUSY_SNAPSHOT` errors.
5. **Negative Control (`BEGIN IMMEDIATE` vs. `BEGIN DEFERRED`):** Reproduces `SQLITE_BUSY_SNAPSHOT` when `BEGIN DEFERRED` transactions attempt lock upgrades from read to write, while `BEGIN IMMEDIATE` serializes writers cleanly.

The suite also compares `PRAGMA synchronous = FULL` against `NORMAL` and reports flushed frames from `PRAGMA wal_checkpoint(PASSIVE)`.

## 3. Retail Finance Analytics and Local Medallion Pipeline

- **Retail metrics weighted by time ([analytics.py](../src/apothecary/analytics.py)):** Integrates exact time-weighted average inventory over event timestamps (`virtual_ts_ms`, `7,200,000 ms` per two-hour tick), plus gross margin percentage and inventory turnover. Computes raw, finished goods, and total days inventory outstanding, cash conversion cycle, shop and SKU gross margin return on inventory (GMROI), fill rates, and lost gross profit.
- **Bronze ([medallion.py](../src/apothecary/medallion.py)):** Stores immutable `journal_entries`, `gold_postings`, `visit_events`, and `demand_events`.
- **Silver:** Validates every Bronze visit against Pydantic v2 row contracts (`SilverVisitContract`) and routes malformed records into `silver_quarantine` without halting the pipeline.
- **Gold and watermarks:** `rebuild_analytics()` refreshes `gold_daily_pnl`, `gold_sku_velocity`, `gold_class_telemetry`, and `medallion_watermarks` atomically inside one `BEGIN IMMEDIATE` transaction, emits `gold_sha256`, and reconciles against the General Ledger to the copper.
- **Read-only serving:** `read_medallion_summary()` serves persisted Gold marts under a read snapshot whenever Bronze max IDs match `medallion_watermarks`, keeping `GET /api/medallion` free of write locks.

## 4. Local MCP Server and Offline Invariant Evals

[mcp_server.py](../src/apothecary/mcp_server.py) exposes a local JSON-RPC 2.0 MCP server over stdio (`uv run apothecary mcp`):

- **Default read mode (six tools):** Exposes `get_shop_state`, `get_financial_pnl`, `get_sku_gmroi`, `search_orders`, `get_drift_and_shadow_report`, and `simulate_price_what_if`.
- **Guarded write mode (`--allow-writes`):** Registers `apply_catalog_price_update`, which executes `ledger.apply_guarded_price_update()` inside one `BEGIN IMMEDIATE` transaction backed by `catalog_write_audit`.
- **Write guardrails:** Enforces Pydantic price bounds (`[20, 250]`), caps each step at `35%`, checks `idempotency_key` and `request_hash` across restarts, and runs `ledger.verify_invariants()` after every mutation.
- **Offline evals:** [scenarios.json](../evals/scenarios.json) and [test_mcp_evals.py](../tests/test_mcp_evals.py) verify schema rejection, default write denial, price step caps, idempotent replay across restarts, payload conflicts, and Dragon Siege diagnostics without API keys.

## 5. FastAPI Surface and Illuminated Ledger Frontend

[api.py](../src/apothecary/api.py) (`create_app()` via `uvicorn --factory`) guards shared `ShopRuntime` state with `threading.RLock` across three route groups:

- **Health and storefront:** `GET /api/health`, `GET /api/state`, `POST /api/sim/tick`, `POST /api/sim/reset`, `POST /api/shop/barrels/buy`, `POST /api/shop/brew`, `PUT /api/shop/catalog/{sku}`, `POST /api/shop/catalog`, `POST /api/shop/capacity`, `POST /api/shop/dogs/{dog}/interact`
- **Accounting and orders:** `GET /api/orders/search`, `GET /api/ledger`, `GET /api/finance`, `POST /api/ledger/stress-test`
- **Data and ML operations:** `GET /api/medallion`, `POST /api/medallion/rebuild`, `GET /api/adaptation`, `POST /api/ml/shadow`, `POST /api/ml/promote` (`HTTP 409` unless shadow gate passes or `force=true`), `GET /api/benchmarks`

The React 19 frontend (`frontend/`) renders six tabs in one navigation row:

- **Shop & Brewing:** Opens on Rey and Finn's animated `480x270` lossless indexed PNG-8 shop floor (`frontend/public/art/shop-floor.png`, built by [build_shop_art.py](../scripts/build_shop_art.py) and verified by [test_art_asset.py](../tests/test_art_asset.py)).
- **Engineering tabs:** `Order Search`, `GAAP Ledger`, `Business & Data`, `ML Adaptation`, and `Concurrency Lab` place financial statements, Medallion rebuilds, live adaptation curves, and WAL storms directly above the fold.

## 6. Architectural Trade-Offs and Non-Goals

- **SQLite WAL vs. PostgreSQL:** SQLite WAL provides local ACID durability and strict writer serializability under `BEGIN IMMEDIATE` with zero external services. Scaling across hosts swaps `ApothecaryLedger` to PostgreSQL (`SERIALIZABLE` or `SELECT ... FOR UPDATE`) while keeping the same schema and idempotency contract.
- **Embedded monotone log vs. Kafka:** `journal_entries.id`, `visit_events.id`, and `demand_events.id` act as a local outbox inside the same ACID database, avoiding broker drift.
- **Journal balance verification in Python:** SQLite lacks `DEFERRABLE INITIALLY DEFERRED` constraint triggers across inserts spanning multiple rows, so `post_balanced_copper()` checks zero-sum legs inside `BEGIN IMMEDIATE` and `verify_invariants()` audits every entry.
- **Colocated SQLite Medallion vs. DuckDB or Spark:** Keeping Bronze, Silver, and Gold inside one WAL database guarantees exact copper reconciliation against the General Ledger inside one transaction.
- **Single FastAPI worker (`--workers 1`):** `ShopRuntime` keeps live bandit posteriors, drift monitors, and dog state in process memory guarded by `threading.RLock`, while external CLI and MCP processes coordinate through SQLite WAL.
- **Locked cart prices:** `set_cart_item()` snapshots catalog prices when items enter a cart so concurrent catalog edits never alter an open checkout.
