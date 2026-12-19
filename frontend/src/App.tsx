import { useCallback, useEffect, useState } from "react";

import { apothecaryApi } from "./api";
import { ArenaTab } from "./components/ArenaTab";
import { BusinessDataTab } from "./components/BusinessDataTab";
import { ConcurrencyTab } from "./components/ConcurrencyTab";
import {
  ApothecaryCrest,
  FolioCornerFlourish,
  GoldCoinIcon,
  TabGlyph,
  WaxSealBadge,
} from "./components/LedgerArt";
import { LedgerTab } from "./components/LedgerTab";
import { OrdersTab } from "./components/OrdersTab";
import { ShopControls } from "./components/ShopControls";
import { ShopScene } from "./components/ShopScene";
import type { DogReactionPulse } from "./components/shopSprites";
import type {
  AdaptationResponse,
  BarrelOffer,
  BenchmarkSummary,
  ConcurrencySuiteReport,
  DogAction,
  DogName,
  FinanceResponse,
  LedgerResponse,
  MedallionResponse,
  OrderSearchPage,
  PolicyName,
  ShopState,
} from "./types";

type ActiveTab = "shop" | "orders" | "ledger" | "business" | "arena" | "concurrency";

export function App() {
  const [state, setState] = useState<ShopState | null>(null);
  const [tab, setTab] = useState<ActiveTab>("shop");
  const [policy, setPolicy] = useState<PolicyName>("analytics_heuristic");
  const [shadowPolicy, setShadowPolicy] = useState<PolicyName | "none">("classical_glm_ts");
  const [orders, setOrders] = useState<OrderSearchPage | null>(null);
  const [ledger, setLedger] = useState<LedgerResponse | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkSummary | null>(null);
  const [finance, setFinance] = useState<FinanceResponse | null>(null);
  const [medallion, setMedallion] = useState<MedallionResponse | null>(null);
  const [adaptation, setAdaptation] = useState<AdaptationResponse | null>(null);
  const [stressReport, setStressReport] = useState<ConcurrencySuiteReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [rebuilding, setRebuilding] = useState(false);
  const [promoting, setPromoting] = useState(false);
  const [stressRunning, setStressRunning] = useState(false);
  const [activePulse, setActivePulse] = useState<DogReactionPulse | null>(null);

  const [customerFilter, setCustomerFilter] = useState("");
  const [skuFilter, setSkuFilter] = useState("");
  const [sortCol, setSortCol] = useState("timestamp");
  const [sortOrder, setSortOrder] = useState("desc");
  const [orderPage, setOrderPage] = useState(1);

  const loadOrders = useCallback(async () => {
    try {
      const data = await apothecaryApi.searchOrders({
        customerName: customerFilter,
        potionSku: skuFilter,
        page: orderPage,
        sortCol,
        sortOrder,
      });
      setOrders(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load orders");
    }
  }, [customerFilter, skuFilter, orderPage, sortCol, sortOrder]);

  const loadBusinessAndAdaptation = useCallback(async () => {
    const [finData, medData, adaptData] = await Promise.all([
      apothecaryApi.getFinance().catch(() => null),
      apothecaryApi.getMedallion().catch(() => null),
      apothecaryApi.getAdaptation().catch(() => null),
    ]);
    if (finData) setFinance(finData);
    if (medData) setMedallion(medData);
    if (adaptData) setAdaptation(adaptData);
  }, []);

  const refreshAuxiliary = useCallback(async () => {
    try {
      const [ledgerData] = await Promise.all([
        apothecaryApi.getLedger(),
        loadOrders(),
        loadBusinessAndAdaptation(),
      ]);
      setLedger(ledgerData);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to refresh ledger");
    }
  }, [loadOrders, loadBusinessAndAdaptation]);

  useEffect(() => {
    let active = true;
    async function boot() {
      try {
        const [initialState, benchData, adaptData] = await Promise.all([
          apothecaryApi.getState(),
          apothecaryApi.getBenchmarks().catch(() => null),
          apothecaryApi.getAdaptation().catch(() => null),
        ]);
        if (!active) return;
        setState(initialState);
        setPolicy(initialState.policy);
        setShadowPolicy(initialState.shadow_policy ?? "none");
        setBenchmarks(benchData);
        setAdaptation(adaptData);
      } catch (err) {
        if (active) {
          setError(err instanceof Error ? err.message : "Unable to reach FastAPI backend");
        }
      }
    }
    void boot();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (tab === "orders") {
      void loadOrders();
    } else if (tab === "ledger") {
      void apothecaryApi.getLedger().then(setLedger).catch(() => {});
    } else if (tab === "business") {
      void Promise.all([
        apothecaryApi.getFinance().then(setFinance).catch(() => {}),
        apothecaryApi.getMedallion().then(setMedallion).catch(() => {}),
      ]);
    } else if (tab === "arena") {
      void apothecaryApi.getAdaptation().then(setAdaptation).catch(() => {});
    }
  }, [tab, loadOrders]);

  async function runAction(work: () => Promise<void>) {
    setBusy(true);
    setError(null);
    try {
      await work();
      await refreshAuxiliary();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Action failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleAdvance(ticks: number) {
    await runAction(async () => {
      const next = await apothecaryApi.advanceTicks(
        ticks,
        policy,
        shadowPolicy === "none" ? null : shadowPolicy,
      );
      setState(next);
    });
  }

  async function handleShadowChange(nextShadow: PolicyName | "none") {
    setShadowPolicy(nextShadow);
    try {
      await apothecaryApi.configureShadow(nextShadow === "none" ? null : nextShadow);
      const adaptData = await apothecaryApi.getAdaptation().catch(() => null);
      if (adaptData) setAdaptation(adaptData);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to update shadow challenger");
    }
  }

  async function handlePromoteChallenger(force: boolean) {
    setPromoting(true);
    setError(null);
    try {
      const res = await apothecaryApi.promoteChallenger(force);
      setState(res.state);
      setPolicy(res.state.policy);
      setShadowPolicy(res.state.shadow_policy ?? "none");
      await loadBusinessAndAdaptation();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to promote challenger");
    } finally {
      setPromoting(false);
    }
  }

  async function handleRebuildMedallion() {
    setRebuilding(true);
    setError(null);
    try {
      const next = await apothecaryApi.rebuildMedallion();
      setMedallion(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Medallion rebuild failed");
    } finally {
      setRebuilding(false);
    }
  }

  async function handleRunStressTest(workers: number) {
    setStressRunning(true);
    setError(null);
    try {
      const next = await apothecaryApi.runStressTest(workers);
      setStressReport(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Concurrency stress test failed");
    } finally {
      setStressRunning(false);
    }
  }

  async function handleReset() {
    await runAction(async () => {
      const next = await apothecaryApi.resetShop();
      setState(next);
    });
  }

  async function handleBuyBarrel(offer: BarrelOffer) {
    await runAction(async () => {
      const { state: next } = await apothecaryApi.buyBarrel(offer, 1);
      setState(next);
    });
  }

  async function handleBrew(sku: string, quantity: number) {
    await runAction(async () => {
      const { state: next } = await apothecaryApi.brewPotion(sku, quantity);
      setState(next);
    });
  }

  async function handleUpdatePrice(sku: string, priceGold: number) {
    await runAction(async () => {
      await apothecaryApi.updatePrice(sku, priceGold);
      const next = await apothecaryApi.getState();
      setState(next);
    });
  }

  async function handleUpgradeCapacity(potionUnits: number, mlUnits: number) {
    await runAction(async () => {
      const { state: next } = await apothecaryApi.upgradeCapacity(potionUnits, mlUnits);
      setState(next);
    });
  }

  async function handleInteractDog(
    dog: DogName,
    action: DogAction,
    ownerProvidedTreat = true,
  ) {
    setError(null);
    setActivePulse((prev) => ({
      id: (prev?.id ?? 0) + 1,
      dog,
      action,
      startedAt: performance.now(),
    }));
    try {
      const { dogs } = await apothecaryApi.interactDog(dog, action, ownerProvidedTreat);
      setState((prev) => (prev ? { ...prev, dogs } : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Interaction failed");
    }
  }

  if (!state) {
    return (
      <main className="mx-auto max-w-6xl px-4 py-12 text-center">
        <div className="ledger-sheet mx-auto max-w-xl p-8">
          <h1 className="font-display text-2xl font-bold uppercase tracking-wider text-[#241911]">
            Rey &amp; Finn&apos;s Apothecary
          </h1>
          <p className="mt-2 font-ledger text-xs text-[#584433]">
            {error ?? "Connecting to local FastAPI apothecary ledger..."}
          </p>
        </div>
      </main>
    );
  }

  return (
    <main className="mx-auto max-w-6xl px-4 py-7">
      <div className="ledger-sheet space-y-5 p-6 sm:p-8">
        <FolioCornerFlourish position="tl" />
        <FolioCornerFlourish position="tr" />
        <FolioCornerFlourish position="bl" />
        <FolioCornerFlourish position="br" />

        {/* Folio Masthead & Wax Seal */}
        <header className="relative flex flex-wrap items-center justify-between gap-4 border-b-2 border-[#3b2618] pb-4">
          <div className="flex items-center gap-3.5">
            <ApothecaryCrest className="h-12 w-12 shrink-0" />
            <div>
              <h1 className="font-display text-2xl font-bold uppercase tracking-wider text-[#241911] sm:text-3xl">
                Rey &amp; Finn&apos;s Apothecary
              </h1>
              <p className="font-ledger text-xs text-[#584433]">
                LEDGER &amp; DISPENSARY · Season {state.calendar.season} · Week{" "}
                {state.calendar.week} · {state.calendar.weekday}{" "}
                {String(state.calendar.hour).padStart(2, "0")}:00 · Tick #{state.tick}
                {state.drift_status === "drift_alert" && (
                  <span className="ml-2 border border-[#9a241b] bg-[#f8e4e0] px-1.5 py-0.5 text-[10px] font-bold uppercase text-[#6d140d]">
                    Drift Alert
                  </span>
                )}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-2.5 border border-[#7a561c] bg-[#efe3c8] px-4 py-2 shadow-inner">
              <GoldCoinIcon className="h-6 w-6 shrink-0" />
              <div className="text-right">
                <div className="font-display text-[10px] font-bold uppercase tracking-wider text-[#584433]">
                  Treasury Cash
                </div>
                <div className="font-ledger text-xl font-semibold leading-tight text-[#241911]">
                  {state.snapshot.gold.toLocaleString()}g
                </div>
              </div>
            </div>
            <WaxSealBadge ok={state.invariants.ok} />
          </div>
        </header>

        {/* Tick Controls & Compact Accounting Bar (clean 2-zone alignment) */}
        <section className="relative space-y-2.5 border-b border-[#c2ab89] pb-4">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#3b2618]">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span>
                Sold:{" "}
                <strong className="font-ledger text-[#241911]">
                  {state.totals.potions_sold.toLocaleString()}
                </strong>
              </span>
              <span>
                Revenue:{" "}
                <strong className="font-ledger text-[#241911]">
                  {state.totals.revenue_gold.toLocaleString()}g
                </strong>
              </span>
              <span>
                Stockouts:{" "}
                <strong className="font-ledger text-[#241911]">
                  {state.totals.stockouts.toLocaleString()}
                </strong>
              </span>
              <span>
                Vats:{" "}
                <span className="font-ledger">
                  <strong className="text-[#a93226]">{state.snapshot.liquid_ml.red}</strong>/
                  <strong className="text-[#2f6e40]">{state.snapshot.liquid_ml.green}</strong>/
                  <strong className="text-[#29598a]">{state.snapshot.liquid_ml.blue}</strong>/
                  <strong className="text-[#4f3968]">{state.snapshot.liquid_ml.dark}</strong> ml
                </span>
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleAdvance(1)}
                className="btn-ink px-2.5 py-1 font-display text-xs font-bold uppercase tracking-wide disabled:opacity-40"
              >
                +1 Tick
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleAdvance(12)}
                className="btn-brass px-2.5 py-1 font-display text-xs font-bold uppercase tracking-wide disabled:opacity-40"
              >
                +1 Day (12)
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleAdvance(84)}
                className="btn-parchment px-2.5 py-1 font-display text-xs font-semibold uppercase tracking-wide disabled:opacity-40"
              >
                +1 Week (84)
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleReset()}
                className="btn-parchment px-2 py-1 font-display text-xs font-semibold text-[#584433] disabled:opacity-40"
              >
                Reset
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#e0d2b8] pt-2">
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Autonomous policy"
                value={policy}
                onChange={(e) => setPolicy(e.target.value as PolicyName)}
                className="ledger-select border border-[#584433] bg-[#faf4e6] px-2.5 py-1 font-display text-xs font-semibold text-[#241911]"
              >
                <option value="analytics_heuristic">Champion: Analytics OR</option>
                <option value="classical_glm_ts">Champion: Classical GLM-TS</option>
                <option value="classical_gbdt_ucb">Champion: Classical GBDT-UCB</option>
                <option value="neural_plastic">Champion: Neural Plastic</option>
                <option value="heuristic">Champion: Static Heuristic</option>
                <option value="manual">Champion: Manual</option>
              </select>
              <select
                aria-label="Shadow challenger policy"
                value={shadowPolicy}
                onChange={(e) => void handleShadowChange(e.target.value as PolicyName | "none")}
                className="ledger-select border border-[#8f7758] bg-[#f4ecd8] px-2.5 py-1 font-display text-xs font-semibold text-[#584433]"
              >
                <option value="classical_glm_ts">Shadow: GLM-TS</option>
                <option value="neural_plastic">Shadow: Neural Plastic</option>
                <option value="classical_gbdt_ucb">Shadow: GBDT-UCB</option>
                <option value="analytics_heuristic">Shadow: Analytics OR</option>
                <option value="none">Shadow: Off</option>
              </select>
            </div>
            {tab !== "shop" && (
              <div className="font-ledger text-[11px] text-[#584433]">
                Floor: <strong>Rey</strong> ({state.dogs.rey.mood.replaceAll("_", " ")}) ·{" "}
                <strong>Finn</strong> ({state.dogs.finn.mood.replaceAll("_", " ")})
              </div>
            )}
          </div>
        </section>

        {error && (
          <div
            role="alert"
            className="border border-[#9a241b] bg-[#f8e4e0] px-4 py-2.5 font-ledger text-xs text-[#6d140d]"
          >
            {error}
          </div>
        )}

        {/* Contiguous Six-Tab Folio Navigation + Active Sheet */}
        <div className="relative">
          <nav className="flex flex-wrap gap-1 border-b-2 border-[#3b2618]">
            {(
              [
                ["shop", "Shop & Brewing"],
                ["orders", "Order Search"],
                ["ledger", "GAAP Ledger"],
                ["business", "Business & Data"],
                ["arena", "ML Adaptation"],
                ["concurrency", "Concurrency Lab"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`inline-flex items-center gap-1.5 border-x border-t px-3 py-2 font-display text-[11px] font-bold uppercase tracking-wider transition ${
                  tab === id
                    ? "relative z-10 -mb-[2px] border-[#3b2618] bg-[#faf4e6] text-[#241911]"
                    : "border-[#b8a282] bg-[#e9dcc2] text-[#584433] hover:bg-[#e1d1b2]"
                }`}
              >
                <TabGlyph tab={id} />
                {label}
              </button>
            ))}
          </nav>

          <div className="border-x border-b border-[#3b2618] bg-[#faf4e6] p-5 shadow-inner">
            {tab === "shop" && (
              <div className="space-y-5">
                <ShopScene
                  recipes={state.recipes}
                  dogs={state.dogs}
                  event={state.event}
                  activePulse={activePulse}
                  onInteractDog={(dog, action, ownerProvided) =>
                    void handleInteractDog(dog, action, ownerProvided)
                  }
                />
                <ShopControls
                  state={state}
                  onBuyBarrel={(offer) => void handleBuyBarrel(offer)}
                  onBrew={(sku, qty) => void handleBrew(sku, qty)}
                  onUpdatePrice={(sku, price) => void handleUpdatePrice(sku, price)}
                  onUpgradeCapacity={(p, m) => void handleUpgradeCapacity(p, m)}
                />
              </div>
            )}
            {tab === "orders" && (
              <OrdersTab
                pageData={orders}
                customerFilter={customerFilter}
                skuFilter={skuFilter}
                sortCol={sortCol}
                sortOrder={sortOrder}
                onCustomerFilterChange={(val) => {
                  setOrderPage(1);
                  setCustomerFilter(val);
                }}
                onSkuFilterChange={(val) => {
                  setOrderPage(1);
                  setSkuFilter(val);
                }}
                onSortColChange={setSortCol}
                onSortOrderChange={setSortOrder}
                onPageChange={setOrderPage}
              />
            )}
            {tab === "ledger" && <LedgerTab ledger={ledger} />}
            {tab === "business" && (
              <BusinessDataTab
                finance={finance}
                medallion={medallion}
                rebuilding={rebuilding}
                onRebuildMedallion={() => void handleRebuildMedallion()}
              />
            )}
            {tab === "arena" && (
              <ArenaTab
                benchmarks={benchmarks}
                adaptation={adaptation}
                promoting={promoting}
                onPromoteChallenger={(force) => void handlePromoteChallenger(force)}
              />
            )}
            {tab === "concurrency" && (
              <ConcurrencyTab
                report={stressReport}
                running={stressRunning}
                onRunStressTest={(workers) => void handleRunStressTest(workers)}
              />
            )}
          </div>
        </div>
      </div>
    </main>
  );
}
