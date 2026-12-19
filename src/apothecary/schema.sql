-- Rey & Finn's Apothecary: GAAP perpetual-inventory SQLite WAL append-only ledger schema.
-- Monetary columns store D&D 5e integer copper minor units (1 gp = 100 cp) for exact MWAC costing.

CREATE TABLE IF NOT EXISTS accounts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL UNIQUE,
    account_type TEXT NOT NULL CHECK (account_type IN ('asset', 'liability', 'equity', 'revenue', 'expense'))
);

CREATE TABLE IF NOT EXISTS journal_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,
    entry_type TEXT NOT NULL CHECK (
        entry_type IN ('SEED', 'BARREL_BUY', 'BREW', 'CHECKOUT', 'CAPACITY_BUY', 'WRITEOFF', 'REVERSAL')
    ),
    request_hash TEXT NOT NULL DEFAULT '',
    tick INTEGER NOT NULL CHECK (tick >= 0),
    virtual_ts_ms INTEGER NOT NULL DEFAULT 0 CHECK (virtual_ts_ms >= 0),
    description TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_journal_entries_ts ON journal_entries(virtual_ts_ms);

CREATE TABLE IF NOT EXISTS catalog_write_audit (
    idempotency_key TEXT PRIMARY KEY,
    request_hash TEXT NOT NULL,
    sku TEXT NOT NULL,
    old_price_gold INTEGER NOT NULL,
    new_price_gold INTEGER NOT NULL,
    reason TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (sku) REFERENCES potion_recipes(sku) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS gold_postings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    journal_entry_id INTEGER NOT NULL,
    account_id INTEGER NOT NULL,
    amount_copper INTEGER NOT NULL,
    FOREIGN KEY (journal_entry_id) REFERENCES journal_entries(id) ON DELETE RESTRICT,
    FOREIGN KEY (account_id) REFERENCES accounts(id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_gold_postings_entry ON gold_postings(journal_entry_id);
CREATE INDEX IF NOT EXISTS idx_gold_postings_account ON gold_postings(account_id);

CREATE TABLE IF NOT EXISTS liquid_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    journal_entry_id INTEGER NOT NULL,
    channel TEXT NOT NULL CHECK (channel IN ('red', 'green', 'blue', 'dark')),
    delta_ml INTEGER NOT NULL,
    delta_cost_copper INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (journal_entry_id) REFERENCES journal_entries(id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_liquid_ledger_channel ON liquid_ledger(channel);

CREATE TABLE IF NOT EXISTS potion_recipes (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    red INTEGER NOT NULL CHECK (red >= 0 AND red <= 100),
    green INTEGER NOT NULL CHECK (green >= 0 AND green <= 100),
    blue INTEGER NOT NULL CHECK (blue >= 0 AND blue <= 100),
    dark INTEGER NOT NULL CHECK (dark >= 0 AND dark <= 100),
    price_gold INTEGER NOT NULL CHECK (price_gold >= 1 AND price_gold <= 500),
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    CHECK (red + green + blue + dark = 100)
);

CREATE TABLE IF NOT EXISTS potion_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    journal_entry_id INTEGER NOT NULL,
    sku TEXT NOT NULL,
    delta_qty INTEGER NOT NULL,
    delta_cost_copper INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (journal_entry_id) REFERENCES journal_entries(id) ON DELETE RESTRICT,
    FOREIGN KEY (sku) REFERENCES potion_recipes(sku) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_potion_ledger_sku ON potion_ledger(sku);

CREATE TABLE IF NOT EXISTS capacity_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    journal_entry_id INTEGER NOT NULL,
    potion_cap_delta INTEGER NOT NULL DEFAULT 0,
    ml_cap_delta INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (journal_entry_id) REFERENCES journal_entries(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS carts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_name TEXT NOT NULL,
    character_class TEXT NOT NULL,
    level INTEGER NOT NULL CHECK (level >= 1),
    tick INTEGER NOT NULL CHECK (tick >= 0),
    checked_out INTEGER NOT NULL DEFAULT 0 CHECK (checked_out IN (0, 1)),
    checkout_journal_entry_id INTEGER,
    payment TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (checkout_journal_entry_id) REFERENCES journal_entries(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS cart_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cart_id INTEGER NOT NULL,
    sku TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_gold INTEGER NOT NULL CHECK (unit_price_gold >= 1),
    UNIQUE (cart_id, sku),
    FOREIGN KEY (cart_id) REFERENCES carts(id) ON DELETE CASCADE,
    FOREIGN KEY (sku) REFERENCES potion_recipes(sku) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS order_line_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    journal_entry_id INTEGER NOT NULL,
    cart_id INTEGER NOT NULL,
    customer_name TEXT NOT NULL,
    character_class TEXT NOT NULL,
    sku TEXT NOT NULL,
    potion_name TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    line_item_total INTEGER NOT NULL CHECK (line_item_total > 0),
    cogs_copper INTEGER NOT NULL DEFAULT 0 CHECK (cogs_copper >= 0),
    tick INTEGER NOT NULL CHECK (tick >= 0),
    virtual_ts_ms INTEGER NOT NULL DEFAULT 0 CHECK (virtual_ts_ms >= 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    FOREIGN KEY (journal_entry_id) REFERENCES journal_entries(id) ON DELETE RESTRICT,
    FOREIGN KEY (cart_id) REFERENCES carts(id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_order_lines_created ON order_line_items(created_at);
CREATE INDEX IF NOT EXISTS idx_order_lines_customer ON order_line_items(customer_name);
CREATE INDEX IF NOT EXISTS idx_order_lines_sku ON order_line_items(sku);

-- Bronze append-only operational telemetry for Medallion analytics, fill rate, lost GP, and drift monitoring.

CREATE TABLE IF NOT EXISTS demand_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    virtual_ts_ms INTEGER NOT NULL CHECK (virtual_ts_ms >= 0),
    tick INTEGER NOT NULL CHECK (tick >= 0),
    sku TEXT NOT NULL,
    character_class TEXT NOT NULL,
    qty_demanded INTEGER NOT NULL CHECK (qty_demanded > 0),
    qty_fulfilled INTEGER NOT NULL CHECK (qty_fulfilled >= 0 AND qty_fulfilled <= qty_demanded),
    unit_price_gold INTEGER NOT NULL CHECK (unit_price_gold >= 0),
    est_unit_cost_copper INTEGER NOT NULL DEFAULT 0 CHECK (est_unit_cost_copper >= 0)
);

CREATE INDEX IF NOT EXISTS idx_demand_events_tick ON demand_events(tick);
CREATE INDEX IF NOT EXISTS idx_demand_events_sku ON demand_events(sku);

CREATE TABLE IF NOT EXISTS visit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    virtual_ts_ms INTEGER NOT NULL DEFAULT 0,
    tick INTEGER NOT NULL,
    season INTEGER NOT NULL,
    week INTEGER NOT NULL,
    day_index INTEGER NOT NULL,
    hour INTEGER NOT NULL,
    event TEXT NOT NULL,
    character_class TEXT NOT NULL,
    level INTEGER NOT NULL,
    sku TEXT NOT NULL,
    red INTEGER NOT NULL,
    green INTEGER NOT NULL,
    blue INTEGER NOT NULL,
    dark INTEGER NOT NULL,
    price_gold INTEGER NOT NULL,
    class_reputation REAL NOT NULL,
    trailing_class_visits REAL NOT NULL,
    in_stock INTEGER NOT NULL,
    purchased INTEGER NOT NULL,
    gold_paid INTEGER NOT NULL,
    predicted_buy_prob REAL NOT NULL DEFAULT 0.5,
    active_policy_id TEXT NOT NULL DEFAULT 'heuristic'
);

CREATE INDEX IF NOT EXISTS idx_visit_events_tick ON visit_events(tick);
CREATE INDEX IF NOT EXISTS idx_visit_events_class ON visit_events(character_class);

-- Materialized O(1) balance projections maintained atomically inside write transactions.
-- Append-only ledger tables above remain the source of truth and are reconciled in verify_invariants().

CREATE TABLE IF NOT EXISTS account_balances (
    account_id INTEGER PRIMARY KEY,
    balance_copper INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (account_id) REFERENCES accounts(id) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS liquid_balances (
    channel TEXT PRIMARY KEY CHECK (channel IN ('red', 'green', 'blue', 'dark')),
    total_ml INTEGER NOT NULL DEFAULT 0 CHECK (total_ml >= 0),
    total_cost_copper INTEGER NOT NULL DEFAULT 0 CHECK (total_cost_copper >= 0)
);

CREATE TABLE IF NOT EXISTS potion_balances (
    sku TEXT PRIMARY KEY,
    total_qty INTEGER NOT NULL DEFAULT 0 CHECK (total_qty >= 0),
    total_cost_copper INTEGER NOT NULL DEFAULT 0 CHECK (total_cost_copper >= 0),
    FOREIGN KEY (sku) REFERENCES potion_recipes(sku) ON DELETE RESTRICT
);

CREATE TABLE IF NOT EXISTS capacity_balances (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    potion_cap INTEGER NOT NULL DEFAULT 0 CHECK (potion_cap >= 0),
    ml_cap INTEGER NOT NULL DEFAULT 0 CHECK (ml_cap >= 0)
);

-- DB-level non-negative asset balance guards (AFTER triggers see post-upsert balance cleanly).
CREATE TRIGGER IF NOT EXISTS trg_account_balances_nonneg_ins
AFTER INSERT ON account_balances
WHEN NEW.balance_copper < 0 AND EXISTS (
    SELECT 1 FROM accounts WHERE id = NEW.account_id AND account_type = 'asset'
)
BEGIN
    SELECT RAISE(ABORT, 'negative_asset_balance');
END;

CREATE TRIGGER IF NOT EXISTS trg_account_balances_nonneg_upd
AFTER UPDATE ON account_balances
WHEN NEW.balance_copper < 0 AND EXISTS (
    SELECT 1 FROM accounts WHERE id = NEW.account_id AND account_type = 'asset'
)
BEGIN
    SELECT RAISE(ABORT, 'negative_asset_balance');
END;

-- Projection update triggers (INSERT OR IGNORE zero row then UPDATE so CHECK & non-neg triggers see true post-delta balance).
CREATE TRIGGER IF NOT EXISTS trg_gold_postings_balance
AFTER INSERT ON gold_postings
BEGIN
    INSERT OR IGNORE INTO account_balances (account_id, balance_copper)
    VALUES (NEW.account_id, 0);
    UPDATE account_balances
    SET balance_copper = balance_copper + NEW.amount_copper
    WHERE account_id = NEW.account_id;
END;

CREATE TRIGGER IF NOT EXISTS trg_liquid_ledger_balance
AFTER INSERT ON liquid_ledger
BEGIN
    INSERT OR IGNORE INTO liquid_balances (channel, total_ml, total_cost_copper)
    VALUES (NEW.channel, 0, 0);
    UPDATE liquid_balances
    SET total_ml = total_ml + NEW.delta_ml,
        total_cost_copper = total_cost_copper + NEW.delta_cost_copper
    WHERE channel = NEW.channel;
END;

CREATE TRIGGER IF NOT EXISTS trg_potion_ledger_balance
AFTER INSERT ON potion_ledger
BEGIN
    INSERT OR IGNORE INTO potion_balances (sku, total_qty, total_cost_copper)
    VALUES (NEW.sku, 0, 0);
    UPDATE potion_balances
    SET total_qty = total_qty + NEW.delta_qty,
        total_cost_copper = total_cost_copper + NEW.delta_cost_copper
    WHERE sku = NEW.sku;
END;

CREATE TRIGGER IF NOT EXISTS trg_capacity_ledger_balance
AFTER INSERT ON capacity_ledger
BEGIN
    INSERT OR IGNORE INTO capacity_balances (singleton, potion_cap, ml_cap)
    VALUES (1, 0, 0);
    UPDATE capacity_balances
    SET potion_cap = potion_cap + NEW.potion_cap_delta,
        ml_cap = ml_cap + NEW.ml_cap_delta
    WHERE singleton = 1;
END;

-- DB-level append-only immutability triggers forbidding UPDATE or DELETE on financial logs.
CREATE TRIGGER IF NOT EXISTS trg_journal_entries_no_upd BEFORE UPDATE ON journal_entries
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;
CREATE TRIGGER IF NOT EXISTS trg_journal_entries_no_del BEFORE DELETE ON journal_entries
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;

CREATE TRIGGER IF NOT EXISTS trg_gold_postings_no_upd BEFORE UPDATE ON gold_postings
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;
CREATE TRIGGER IF NOT EXISTS trg_gold_postings_no_del BEFORE DELETE ON gold_postings
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;

CREATE TRIGGER IF NOT EXISTS trg_liquid_ledger_no_upd BEFORE UPDATE ON liquid_ledger
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;
CREATE TRIGGER IF NOT EXISTS trg_liquid_ledger_no_del BEFORE DELETE ON liquid_ledger
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;

CREATE TRIGGER IF NOT EXISTS trg_potion_ledger_no_upd BEFORE UPDATE ON potion_ledger
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;
CREATE TRIGGER IF NOT EXISTS trg_potion_ledger_no_del BEFORE DELETE ON potion_ledger
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;

CREATE TRIGGER IF NOT EXISTS trg_capacity_ledger_no_upd BEFORE UPDATE ON capacity_ledger
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;
CREATE TRIGGER IF NOT EXISTS trg_capacity_ledger_no_del BEFORE DELETE ON capacity_ledger
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;

CREATE TRIGGER IF NOT EXISTS trg_order_lines_no_upd BEFORE UPDATE ON order_line_items
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;
CREATE TRIGGER IF NOT EXISTS trg_order_lines_no_del BEFORE DELETE ON order_line_items
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;

CREATE TRIGGER IF NOT EXISTS trg_demand_events_no_upd BEFORE UPDATE ON demand_events
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;
CREATE TRIGGER IF NOT EXISTS trg_demand_events_no_del BEFORE DELETE ON demand_events
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;

CREATE TRIGGER IF NOT EXISTS trg_visit_events_no_upd BEFORE UPDATE ON visit_events
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;
CREATE TRIGGER IF NOT EXISTS trg_visit_events_no_del BEFORE DELETE ON visit_events
BEGIN SELECT RAISE(ABORT, 'append_only_ledger'); END;

-- Foreign-key and range indexes supporting O(log N) idempotent replays, TWAI, and GAAP queries.
CREATE INDEX IF NOT EXISTS idx_order_lines_entry ON order_line_items(journal_entry_id);
CREATE INDEX IF NOT EXISTS idx_order_lines_sku_ts ON order_line_items(sku, virtual_ts_ms);
CREATE INDEX IF NOT EXISTS idx_demand_events_ts ON demand_events(virtual_ts_ms);
CREATE INDEX IF NOT EXISTS idx_demand_events_sku_ts ON demand_events(sku, virtual_ts_ms);
CREATE INDEX IF NOT EXISTS idx_potion_ledger_sku_entry ON potion_ledger(sku, journal_entry_id);
CREATE INDEX IF NOT EXISTS idx_potion_ledger_entry ON potion_ledger(journal_entry_id);
CREATE INDEX IF NOT EXISTS idx_liquid_ledger_entry ON liquid_ledger(journal_entry_id);
CREATE INDEX IF NOT EXISTS idx_capacity_ledger_entry ON capacity_ledger(journal_entry_id);
CREATE INDEX IF NOT EXISTS idx_gold_postings_acct_entry_amt ON gold_postings(account_id, journal_entry_id, amount_copper);
