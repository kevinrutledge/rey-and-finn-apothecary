export type Channel = "red" | "green" | "blue" | "dark";
export type PolicyName =
  | "manual"
  | "heuristic"
  | "analytics_heuristic"
  | "classical_glm_ts"
  | "classical_gbdt_ucb"
  | "neural_plastic";
export type DogName = "rey" | "finn";
export type DogAction = "pet" | "give_treat" | "command_stay" | "check_crates";

export interface PotionMix {
  red: number;
  green: number;
  blue: number;
  dark: number;
}

export interface RecipeView {
  sku: string;
  name: string;
  mix: PotionMix;
  price_gold: number;
  active: boolean;
  in_stock: number;
}

export interface BarrelOffer {
  sku: string;
  channel: Channel;
  ml_per_barrel: number;
  price_gold: number;
  quantity_available: number;
}

export interface LedgerSnapshot {
  gold: number;
  liquid_ml: Record<Channel, number>;
  potion_inventory: Record<string, number>;
  potion_capacity: number;
  ml_capacity: number;
  total_ml: number;
  total_potions: number;
  cash_copper?: number;
  raw_liquid_cost_copper?: number;
  finished_goods_cost_copper?: number;
}

export interface InvariantReport {
  ok: boolean;
  unbalanced_journal_entries: number;
  negative_gold: boolean;
  negative_liquid_channels: string[];
  negative_potion_skus: string[];
  ml_over_capacity: boolean;
  potions_over_capacity: boolean;
  projection_drift?: boolean;
  balance_sheet_balanced?: boolean;
  subledger_gl_reconciled?: boolean;
  cash_flow_reconciled?: boolean;
}

export interface DogStatus {
  name: DogName;
  display_name: string;
  coat: string;
  build: string;
  mood: string;
  status_line: string;
  pets_received: number;
  treats_received: number;
  mischief_count: number;
}

export interface ShopState {
  tick: number;
  policy: PolicyName;
  shadow_policy?: PolicyName | null;
  drift_status?: string;
  calendar: {
    tick: number;
    season: number;
    week: number;
    day_index: number;
    weekday: string;
    hour: number;
  };
  event: string;
  snapshot: LedgerSnapshot;
  invariants: InvariantReport;
  recipes: RecipeView[];
  barrel_offers: BarrelOffer[];
  reputation: Record<string, number>;
  totals: {
    visits: number;
    potions_sold: number;
    revenue_gold: number;
    stockouts: number;
    rotations?: number;
    writeoff_bottles?: number;
  };
  dogs: {
    rey: DogStatus;
    finn: DogStatus;
    recent_events: string[];
  };
}

export interface OrderLineItem {
  line_item_id: number;
  sku: string;
  item_sku: string;
  potion_name: string;
  customer_name: string;
  character_class: string;
  quantity: number;
  line_item_total: number;
  tick: number;
  timestamp: string;
}

export interface OrderSearchPage {
  previous: string;
  next: string;
  total_count: number;
  results: OrderLineItem[];
}

export interface JournalEntrySummary {
  id: number;
  idempotency_key: string;
  entry_type: string;
  tick: number;
  description: string;
  cash_delta_gold: number;
  created_at: string;
}

export interface LedgerResponse {
  invariants: InvariantReport;
  snapshot: LedgerSnapshot;
  entries: JournalEntrySummary[];
}

export interface MetricInterval {
  mean: number;
  sd: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface BenchmarkSummary {
  versions: Record<string, string>;
  config: {
    seeds: number[];
    season_ticks: number;
    split_protocol: string;
    avg_train_observations: number;
    avg_test_observations: number;
  };
  offline_standard: Record<string, Record<string, MetricInterval>>;
  offline_dragon_siege_shock: Record<string, Record<string, MetricInterval>>;
  closed_loop_arena: Record<string, Record<string, MetricInterval>>;
  closed_loop_dragon_siege_shock: Record<string, Record<string, MetricInterval>>;
}

export interface SkuBusinessMetric {
  sku: string;
  potion_name: string;
  units_sold: number;
  revenue_gold: number;
  cogs_gold: number;
  gross_profit_gold: number;
  twai_gold: number;
  gmroi: number;
  unit_fill_rate: number;
  stockout_units: number;
  lost_gross_profit_gold: number;
}

export interface FinanceResponse {
  copper_per_gold: number;
  income_statement: {
    revenue_copper: number;
    cogs_copper: number;
    gross_profit_copper: number;
    opex_copper: number;
    net_income_copper: number;
  };
  balance_sheet: {
    cash_copper: number;
    raw_liquid_inventory_copper: number;
    finished_goods_inventory_copper: number;
    storage_equipment_copper: number;
    total_assets_copper: number;
    total_liabilities_copper: number;
    paid_in_capital_copper: number;
    retained_earnings_copper: number;
    total_equity_copper: number;
  };
  cash_flow: {
    operating_cash_flow_direct_copper: number;
    operating_cash_flow_indirect_copper: number;
    investing_cash_flow_copper: number;
    financing_cash_flow_copper: number;
    net_cash_change_copper: number;
    reconciled: boolean;
  };
  trial_balance: {
    code: string;
    account_type: string;
    debit_copper: number;
    credit_copper: number;
    net_copper: number;
  }[];
  metrics: {
    revenue_gold: number;
    cogs_gold: number;
    gross_profit_gold: number;
    gross_margin_pct: number;
    twai_raw_gold: number;
    twai_fg_gold: number;
    twai_total_gold: number;
    inventory_turnover: number;
    dio_raw_days: number;
    dio_fg_days: number;
    dio_total_days: number;
    ccc_days: number;
    gmroi: number;
    unit_fill_rate: number;
    order_fill_rate: number;
    lost_revenue_gold: number;
    lost_gross_profit_gold: number;
    net_working_capital_gold: number;
    sku_metrics: SkuBusinessMetric[];
  };
}

export interface MedallionReport {
  bronze_journal_rows: number;
  bronze_visit_rows: number;
  bronze_demand_rows: number;
  silver_visit_rows: number;
  silver_ledger_rows: number;
  quarantined_rows: number;
  pnl_reconciles_with_gl: boolean;
  gold_sha256: string;
  daily_pnl: {
    day_num: number;
    revenue_gold: number;
    cogs_gold: number;
    gross_profit_gold: number;
    capex_gold: number;
    net_cash_flow_gold: number;
  }[];
  sku_velocity: {
    sku: string;
    potion_name: string;
    units_sold: number;
    revenue_gold: number;
    cogs_gold: number;
    gross_profit_gold: number;
    gmroi: number;
    unit_fill_rate: number;
    stockout_units: number;
    lost_gross_profit_gold: number;
  }[];
  class_telemetry: {
    character_class: string;
    visits: number;
    purchases: number;
    conversion_rate: number;
    avg_price_gold: number;
    mean_brier: number;
  }[];
}

export interface MedallionResponse {
  last_rebuild: MedallionReport | null;
  summary: MedallionReport;
}

export interface ShadowReport {
  champion_name: string;
  challenger_name: string;
  feature_schema_hash: string;
  ticks_compared: number;
  mean_price_divergence_gold: number;
  rotation_divergence_rate: number;
  promotion_gate: {
    can_promote: boolean;
    observations: number;
    champion_brier: number;
    challenger_brier: number;
    brier_gain: number;
    champion_ece: number;
    challenger_ece: number;
    reasons: string[];
  };
  drift: {
    status: string;
    total_observations: number;
    rolling_brier: number;
    rolling_ece: number;
    price_psi: number;
    ph_statistics: Record<string, number>;
    total_drift_events: number;
    recent_events: {
      detector: string;
      character_class: string;
      tick: number;
      statistic: number;
    }[];
  };
}

export interface OnlineAdaptationSummary {
  versions: Record<string, string>;
  config: {
    seeds: number[];
    season_ticks: number;
    n_seasons: number;
    total_ticks: number;
    discovery_l1_threshold_ml: number;
    starting_gold: number;
    max_active_skus: number;
    protocol: string;
  };
  policies: Record<string, Record<string, MetricInterval>>;
  weekly_l1_curves: Record<string, number[]>;
  plasticity_ablation: {
    neural_plastic_s2_s4_l1_ml: number;
    neural_naive_s2_s4_l1_ml: number;
    l1_improvement_ml: number;
    gold_gain: number;
  };
}

export interface LiveClassMatch {
  character_class: string;
  archetype: "purist" | "flexible";
  closest_sku: string;
  closest_name: string;
  closest_mix: PotionMix;
  l1_distance_ml: number;
  discovered: boolean;
  in_stock: number;
  reputation: number;
}

export interface AdaptationResponse {
  feature_schema_hash: string;
  season?: number;
  active_policy: PolicyName;
  shadow_policy: PolicyName | null;
  shadow_report: ShadowReport | null;
  live_class_matches?: LiveClassMatch[];
  online_benchmark: OnlineAdaptationSummary | null;
}

export interface LatencyStats {
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  max_ms: number;
  writes_per_sec: number;
}

export interface ConcurrencySuiteReport {
  oversell: {
    workers: number;
    initial_stock: number;
    succeeded: number;
    rejected: number;
    final_stock: number;
    sqlite_busy_errors: number;
    invariants_ok: boolean;
    latency: LatencyStats;
  };
  overdraft: {
    workers: number;
    starting_cash_gold: number;
    barrel_price_gold: number;
    succeeded: number;
    rejected: number;
    final_cash_gold: number;
    sqlite_busy_errors: number;
    invariants_ok: boolean;
    latency: LatencyStats;
  };
  idempotency_storm: {
    workers: number;
    unique_keys: number;
    fresh_commits: number;
    replayed_commits: number;
    final_stock: number;
    sqlite_busy_errors: number;
    invariants_ok: boolean;
    latency: LatencyStats;
  };
  mixed_rw: {
    writer_threads: number;
    reader_threads: number;
    writes_committed: number;
    reads_completed: number;
    torn_reads: number;
    sqlite_busy_snapshot_errors: number;
    invariants_ok: boolean;
    writer_p95_ms: number;
    reader_p95_ms: number;
  };
  deferred_control: {
    workers: number;
    immediate_busy_snapshot_errors: number;
    deferred_busy_snapshot_errors: number;
  };
  sync_comparison: {
    writes_per_mode: number;
    full_p50_ms: number;
    full_p95_ms: number;
    full_writes_per_sec: number;
    normal_p50_ms: number;
    normal_p95_ms: number;
    normal_writes_per_sec: number;
    wal_frames_before_checkpoint: number;
    wal_frames_checkpointed: number;
  } | null;
}
