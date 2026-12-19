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

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { detail?: string };
    throw new Error(body.detail ?? `Request failed with status ${response.status}`);
  }
  return (await response.json()) as T;
}

export const apothecaryApi = {
  getState: (): Promise<ShopState> => requestJson<ShopState>("/api/state"),

  advanceTicks: (
    ticks: number,
    policy: PolicyName,
    shadowPolicy?: PolicyName | null,
  ): Promise<ShopState> =>
    requestJson<ShopState>("/api/sim/tick", {
      method: "POST",
      body: JSON.stringify({
        ticks,
        policy,
        ...(shadowPolicy !== undefined ? { shadow_policy: shadowPolicy } : {}),
      }),
    }),

  resetShop: (): Promise<ShopState> =>
    requestJson<ShopState>("/api/sim/reset", { method: "POST" }),

  buyBarrel: (offer: BarrelOffer, quantity: number): Promise<{ state: ShopState }> =>
    requestJson<{ state: ShopState }>("/api/shop/barrels/buy", {
      method: "POST",
      body: JSON.stringify({
        channel: offer.channel,
        ml_per_barrel: offer.ml_per_barrel,
        price_gold: offer.price_gold,
        quantity,
      }),
    }),

  brewPotion: (sku: string, quantity: number): Promise<{ state: ShopState }> =>
    requestJson<{ state: ShopState }>("/api/shop/brew", {
      method: "POST",
      body: JSON.stringify({ sku, quantity }),
    }),

  updatePrice: (sku: string, priceGold: number): Promise<void> =>
    requestJson<void>(`/api/shop/catalog/${sku}`, {
      method: "PUT",
      body: JSON.stringify({ price_gold: priceGold }),
    }),

  upgradeCapacity: (potionUnits: number, mlUnits: number): Promise<{ state: ShopState }> =>
    requestJson<{ state: ShopState }>("/api/shop/capacity", {
      method: "POST",
      body: JSON.stringify({
        potion_capacity_units: potionUnits,
        ml_capacity_units: mlUnits,
      }),
    }),

  interactDog: (
    dog: DogName,
    action: DogAction,
    ownerProvidedTreat = true,
  ): Promise<{ dogs: ShopState["dogs"] }> =>
    requestJson<{ dogs: ShopState["dogs"] }>(`/api/shop/dogs/${dog}/interact`, {
      method: "POST",
      body: JSON.stringify({
        action,
        owner_provided_treat: ownerProvidedTreat,
      }),
    }),

  searchOrders: (params: {
    customerName: string;
    potionSku: string;
    page: number;
    sortCol: string;
    sortOrder: string;
  }): Promise<OrderSearchPage> => {
    const query = new URLSearchParams({
      customer_name: params.customerName,
      potion_sku: params.potionSku,
      page: String(params.page),
      page_size: "10",
      sort_col: params.sortCol,
      sort_order: params.sortOrder,
    });
    return requestJson<OrderSearchPage>(`/api/orders/search?${query.toString()}`);
  },

  getLedger: (): Promise<LedgerResponse> => requestJson<LedgerResponse>("/api/ledger?limit=40"),

  getBenchmarks: (): Promise<BenchmarkSummary> =>
    requestJson<BenchmarkSummary>("/api/benchmarks"),

  getFinance: (): Promise<FinanceResponse> => requestJson<FinanceResponse>("/api/finance"),

  getMedallion: (): Promise<MedallionResponse> => requestJson<MedallionResponse>("/api/medallion"),

  rebuildMedallion: (): Promise<MedallionResponse> =>
    requestJson<MedallionResponse>("/api/medallion/rebuild", { method: "POST" }),

  getAdaptation: (): Promise<AdaptationResponse> =>
    requestJson<AdaptationResponse>("/api/adaptation"),

  configureShadow: (shadowPolicy: PolicyName | null): Promise<void> =>
    requestJson<void>("/api/ml/shadow", {
      method: "POST",
      body: JSON.stringify({ shadow_policy: shadowPolicy }),
    }),

  promoteChallenger: (force = false): Promise<{ promoted: PolicyName; state: ShopState }> =>
    requestJson<{ promoted: PolicyName; state: ShopState }>("/api/ml/promote", {
      method: "POST",
      body: JSON.stringify({ force }),
    }),

  runStressTest: (workers: number): Promise<ConcurrencySuiteReport> =>
    requestJson<ConcurrencySuiteReport>("/api/ledger/stress-test", {
      method: "POST",
      body: JSON.stringify({ workers }),
    }),
};
