import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { App } from "./App";
import { apothecaryApi } from "./api";
import type {
  AdaptationResponse,
  BenchmarkSummary,
  ConcurrencySuiteReport,
  FinanceResponse,
  LedgerResponse,
  MedallionResponse,
  OrderSearchPage,
  ShopState,
} from "./types";

const MOCK_STATE: ShopState = {
  tick: 4,
  policy: "analytics_heuristic",
  shadow_policy: "classical_glm_ts",
  drift_status: "stable",
  calendar: {
    tick: 4,
    season: 1,
    week: 1,
    day_index: 0,
    weekday: "Edgeday",
    hour: 8,
  },
  event: "calm",
  snapshot: {
    gold: 245,
    liquid_ml: { red: 300, green: 200, blue: 100, dark: 50 },
    potion_inventory: { CRIMSON_VIGOR: 4 },
    potion_capacity: 50,
    ml_capacity: 10000,
    total_ml: 650,
    total_potions: 4,
  },
  invariants: {
    ok: true,
    unbalanced_journal_entries: 0,
    negative_gold: false,
    negative_liquid_channels: [],
    negative_potion_skus: [],
    ml_over_capacity: false,
    potions_over_capacity: false,
  },
  recipes: [
    {
      sku: "CRIMSON_VIGOR",
      name: "Crimson Vigor",
      mix: { red: 100, green: 0, blue: 0, dark: 0 },
      price_gold: 65,
      active: true,
      in_stock: 4,
    },
  ],
  barrel_offers: [
    {
      sku: "SMALL_RED_BARREL",
      channel: "red",
      ml_per_barrel: 500,
      price_gold: 90,
      quantity_available: 4,
    },
  ],
  reputation: { Fighter: 0.6 },
  totals: { visits: 12, potions_sold: 6, revenue_gold: 390, stockouts: 0 },
  dogs: {
    rey: {
      name: "rey",
      display_name: "Rey",
      coat: "Smooth-haired black-and-tan dapple",
      build: "Very short mini dachshund with short ears and a small snout",
      mood: "cozy_on_bed",
      status_line: "Curled on her doorway bed.",
      pets_received: 1,
      treats_received: 0,
      mischief_count: 0,
    },
    finn: {
      name: "finn",
      display_name: "Finn",
      coat: "Classic smooth-haired red",
      build: "Longer-bodied elder mini dachshund",
      mood: "cozy_on_bed",
      status_line: "Watching loyally from his hearthside bed.",
      pets_received: 2,
      treats_received: 1,
      mischief_count: 0,
    },
    recent_events: ["Lyra greeted Rey and Finn on their doggy beds."],
  },
};

const MOCK_ORDERS: OrderSearchPage = {
  previous: "",
  next: "",
  total_count: 1,
  results: [
    {
      line_item_id: 1,
      sku: "CRIMSON_VIGOR",
      item_sku: "1 Crimson Vigor",
      potion_name: "Crimson Vigor",
      customer_name: "Lyra Ironshield",
      character_class: "Fighter",
      quantity: 1,
      line_item_total: 65,
      tick: 3,
      timestamp: "2026-12-19T00:00:00Z",
    },
  ],
};

const MOCK_LEDGER: LedgerResponse = {
  invariants: MOCK_STATE.invariants,
  snapshot: MOCK_STATE.snapshot,
  entries: [
    {
      id: 1,
      idempotency_key: "seed:initial",
      entry_type: "SEED",
      tick: 0,
      description: "Initial shop capital",
      cash_delta_gold: 100,
      created_at: "2026-12-19T00:00:00Z",
    },
  ],
};

const MOCK_BENCHMARKS: BenchmarkSummary = {
  versions: { numpy: "2.5.5", scikit_learn: "1.10.0", torch: "2.16.0" },
  config: {
    seeds: [0, 1, 2, 3, 4],
    season_ticks: 1008,
    split_protocol: "Train Seasons 1-2, Validate Season 3, Test Held-Out Season 4",
    avg_train_observations: 6000,
    avg_test_observations: 3000,
  },
  offline_standard: {
    classic_gbdt: {
      roc_auc: { mean: 0.85, sd: 0.01, ci_low: 0.84, ci_high: 0.86, n: 5 },
      brier: { mean: 0.14, sd: 0.01, ci_low: 0.13, ci_high: 0.15, n: 5 },
      ece: { mean: 0.02, sd: 0.005, ci_low: 0.015, ci_high: 0.025, n: 5 },
    },
  },
  offline_dragon_siege_shock: {
    classic_gbdt: {
      roc_auc: { mean: 0.82, sd: 0.01, ci_low: 0.81, ci_high: 0.83, n: 5 },
    },
  },
  closed_loop_arena: {
    heuristic: {
      ending_gold: { mean: 9500, sd: 400, ci_low: 9000, ci_high: 10000, n: 5 },
      fill_rate: { mean: 0.91, sd: 0.02, ci_low: 0.89, ci_high: 0.93, n: 5 },
    },
  },
  closed_loop_dragon_siege_shock: {
    classic_gbdt: {
      ending_gold: { mean: 14100, sd: 400, ci_low: 13600, ci_high: 14600, n: 5 },
    },
  },
};

const MOCK_FINANCE: FinanceResponse = {
  copper_per_gold: 100,
  income_statement: {
    revenue_copper: 39000,
    cogs_copper: 10800,
    gross_profit_copper: 28200,
    opex_copper: 0,
    net_income_copper: 28200,
  },
  balance_sheet: {
    cash_copper: 24500,
    raw_liquid_inventory_copper: 6500,
    finished_goods_inventory_copper: 7200,
    storage_equipment_copper: 0,
    total_assets_copper: 38200,
    total_liabilities_copper: 0,
    paid_in_capital_copper: 10000,
    retained_earnings_copper: 28200,
    total_equity_copper: 38200,
  },
  cash_flow: {
    operating_cash_flow_direct_copper: 14500,
    operating_cash_flow_indirect_copper: 14500,
    investing_cash_flow_copper: 0,
    financing_cash_flow_copper: 10000,
    net_cash_change_copper: 24500,
    reconciled: true,
  },
  trial_balance: [],
  metrics: {
    revenue_gold: 390,
    cogs_gold: 108,
    gross_profit_gold: 282,
    gross_margin_pct: 72.3,
    twai_raw_gold: 65,
    twai_fg_gold: 72,
    twai_total_gold: 137,
    inventory_turnover: 3.1,
    dio_raw_days: 1.1,
    dio_fg_days: 1.2,
    dio_total_days: 2.3,
    ccc_days: 2.3,
    gmroi: 8.2,
    unit_fill_rate: 0.96,
    order_fill_rate: 0.95,
    lost_revenue_gold: 65,
    lost_gross_profit_gold: 47,
    net_working_capital_gold: 382,
    sku_metrics: [],
  },
};

const MOCK_MEDALLION: MedallionResponse = {
  last_rebuild: null,
  summary: {
    bronze_journal_rows: 10,
    bronze_visit_rows: 12,
    bronze_demand_rows: 6,
    silver_visit_rows: 12,
    silver_ledger_rows: 10,
    quarantined_rows: 0,
    pnl_reconciles_with_gl: true,
    gold_sha256: "abcdef0123456789abcdef0123456789",
    daily_pnl: [],
    sku_velocity: [],
    class_telemetry: [],
  },
};

const MOCK_ADAPTATION: AdaptationResponse = {
  feature_schema_hash: "schema1234567890",
  active_policy: "analytics_heuristic",
  shadow_policy: "classical_glm_ts",
  shadow_report: {
    champion_name: "analytics_heuristic",
    challenger_name: "classical_glm_ts",
    feature_schema_hash: "schema1234567890",
    ticks_compared: 12,
    mean_price_divergence_gold: 4.5,
    rotation_divergence_rate: 0.08,
    promotion_gate: {
      can_promote: false,
      observations: 48,
      champion_brier: 0.08,
      challenger_brier: 0.07,
      brier_gain: 0.01,
      champion_ece: 0.05,
      challenger_ece: 0.06,
      reasons: ["Need 80 shadow visits (have 48)"],
    },
    drift: {
      status: "stable",
      total_observations: 48,
      rolling_brier: 0.08,
      rolling_ece: 0.05,
      price_psi: 0.03,
      ph_statistics: { Wizard: 0.1 },
      total_drift_events: 0,
      recent_events: [],
    },
  },
  online_benchmark: null,
};

const MOCK_STRESS: ConcurrencySuiteReport = {
  oversell: {
    workers: 12,
    initial_stock: 1,
    succeeded: 1,
    rejected: 11,
    final_stock: 0,
    sqlite_busy_errors: 0,
    invariants_ok: true,
    latency: { p50_ms: 1.2, p95_ms: 2.5, p99_ms: 3.1, max_ms: 3.5, writes_per_sec: 450 },
  },
  overdraft: {
    workers: 12,
    starting_cash_gold: 100,
    barrel_price_gold: 95,
    succeeded: 1,
    rejected: 11,
    final_cash_gold: 5,
    sqlite_busy_errors: 0,
    invariants_ok: true,
    latency: { p50_ms: 1.1, p95_ms: 2.1, p99_ms: 2.8, max_ms: 3.0, writes_per_sec: 480 },
  },
  idempotency_storm: {
    workers: 12,
    unique_keys: 1,
    fresh_commits: 1,
    replayed_commits: 11,
    final_stock: 9,
    sqlite_busy_errors: 0,
    invariants_ok: true,
    latency: { p50_ms: 0.9, p95_ms: 1.9, p99_ms: 2.4, max_ms: 2.7, writes_per_sec: 520 },
  },
  mixed_rw: {
    writer_threads: 4,
    reader_threads: 8,
    writes_committed: 20,
    reads_completed: 60,
    torn_reads: 0,
    sqlite_busy_snapshot_errors: 0,
    invariants_ok: true,
    writer_p95_ms: 2.2,
    reader_p95_ms: 0.6,
  },
  deferred_control: {
    workers: 8,
    immediate_busy_snapshot_errors: 0,
    deferred_busy_snapshot_errors: 5,
  },
  sync_comparison: null,
};

describe("Rey & Finn's Apothecary storefront", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(apothecaryApi, "getState").mockResolvedValue(MOCK_STATE);
    vi.spyOn(apothecaryApi, "getBenchmarks").mockResolvedValue(MOCK_BENCHMARKS);
    vi.spyOn(apothecaryApi, "searchOrders").mockResolvedValue(MOCK_ORDERS);
    vi.spyOn(apothecaryApi, "getLedger").mockResolvedValue(MOCK_LEDGER);
    vi.spyOn(apothecaryApi, "getFinance").mockResolvedValue(MOCK_FINANCE);
    vi.spyOn(apothecaryApi, "getMedallion").mockResolvedValue(MOCK_MEDALLION);
    vi.spyOn(apothecaryApi, "rebuildMedallion").mockResolvedValue(MOCK_MEDALLION);
    vi.spyOn(apothecaryApi, "getAdaptation").mockResolvedValue(MOCK_ADAPTATION);
    vi.spyOn(apothecaryApi, "runStressTest").mockResolvedValue(MOCK_STRESS);
    vi.spyOn(apothecaryApi, "interactDog").mockResolvedValue({
      dogs: {
        ...MOCK_STATE.dogs,
        finn: { ...MOCK_STATE.dogs.finn, treats_received: 2 },
      },
    });
  });

  it("renders Rey and Finn on their doggy beds and supports interactive treats", async () => {
    render(<App />);

    expect(await screen.findByText("Rey · Doorway Bed")).toBeInTheDocument();
    expect(screen.getByText("Rey & Finn's Apothecary")).toBeInTheDocument();
    expect(screen.getByText("Finn · Hearthside Bed")).toBeInTheDocument();
    expect(screen.getByText("Balanced & Verified")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Lyra greeted Rey and Finn");

    fireEvent.click(screen.getByRole("button", { name: "Hand Treat via Owner" }));
    await waitFor(() => {
      expect(apothecaryApi.interactDog).toHaveBeenCalledWith("finn", "give_treat", true);
    });
  });

  it("supports direct in-scene dog hotspots and WCAG 2.2 Pause Scene toggle", async () => {
    const { container } = render(<App />);
    await screen.findByText("Rey · Doorway Bed");

    const reyHotspot = screen.getByRole("button", { name: /Pet Rey on her doorway bed/i });
    fireEvent.click(reyHotspot);
    await waitFor(() => {
      expect(apothecaryApi.interactDog).toHaveBeenCalledWith("rey", "pet", true);
    });

    const canvas = container.querySelector("canvas");
    expect(canvas).not.toBeNull();
    expect(canvas?.getAttribute("data-active-reaction")).toBe("rey:pet");
    expect(canvas?.getAttribute("data-paused")).toBe("false");

    const pauseBtn = screen.getByRole("button", { name: "Pause Scene" });
    expect(pauseBtn).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(pauseBtn);

    const resumeBtn = screen.getByRole("button", { name: "Resume Scene" });
    expect(resumeBtn).toHaveAttribute("aria-pressed", "true");
    expect(canvas?.getAttribute("data-paused")).toBe("true");
  });

  it("switches cleanly across all six folio tabs and runs live Medallion and WAL lab actions", async () => {
    render(<App />);
    await screen.findByText("Rey · Doorway Bed");

    fireEvent.click(screen.getByRole("button", { name: "Order Search" }));
    expect(await screen.findByText("Lyra Ironshield")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "GAAP Ledger" }));
    expect(
      await screen.findByText("Balance and Capacity Invariants Verified"),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Business & Data" }));
    expect(await screen.findByText("Income Statement (GAAP)")).toBeInTheDocument();
    expect(screen.getByText("GM 72.3%")).toBeInTheDocument();
    expect(await screen.findByText("Reconciled to the Copper")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "ML Adaptation" }));
    expect(await screen.findByText("Live Shadow Mode & Concept Drift Monitor")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Concurrency Lab" }));
    fireEvent.click(screen.getByRole("button", { name: "Run Stress Suite (5 Scenarios)" }));
    expect(await screen.findByText("1. Oversell Race")).toBeInTheDocument();
    expect(screen.getByText(/BEGIN DEFERRED:/i)).toBeInTheDocument();
  });
});
