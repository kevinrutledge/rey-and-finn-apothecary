import { useState } from "react";

import type { BarrelOffer, Channel, ShopState } from "../types";
import { OakBarrelIcon, PotionFlaskIcon } from "./LedgerArt";

interface ShopControlsProps {
  state: ShopState;
  onBuyBarrel: (offer: BarrelOffer) => void;
  onBrew: (sku: string, quantity: number) => void;
  onUpdatePrice: (sku: string, price: number) => void;
  onUpgradeCapacity: (potionUnits: number, mlUnits: number) => void;
}

const VAT_CHANNELS: { key: Channel; label: string; liquidClass: string }[] = [
  { key: "red", label: "Red Vat", liquidClass: "sight-liquid-red" },
  { key: "green", label: "Green Vat", liquidClass: "sight-liquid-green" },
  { key: "blue", label: "Blue Vat", liquidClass: "sight-liquid-blue" },
  { key: "dark", label: "Dark Vat", liquidClass: "sight-liquid-dark" },
];

export function ShopControls({
  state,
  onBuyBarrel,
  onBrew,
  onUpdatePrice,
  onUpgradeCapacity,
}: ShopControlsProps) {
  const [priceDrafts, setPriceDrafts] = useState<Record<string, string>>({});
  const mlCap = Math.max(state.snapshot.ml_capacity, 1);
  const activeRecipes = state.recipes.filter((recipe) => recipe.active);
  const retiredCount = state.recipes.length - activeRecipes.length;

  return (
    <div className="grid gap-5 lg:grid-cols-12">
      {/* Left Column: Graduated Sight-Tube Liquid Vats, Oak Barrels, & Storage */}
      <div className="space-y-5 lg:col-span-5">
        <section className="ledger-card p-4">
          <div className="mb-3 flex items-baseline justify-between border-b border-[#c2ab89] pb-2">
            <h3 className="font-display text-sm font-bold uppercase tracking-wider text-[#241911]">
              Liquid Vats
            </h3>
            <span className="font-ledger text-xs text-[#584433]">
              {state.snapshot.total_ml.toLocaleString()} /{" "}
              {state.snapshot.ml_capacity.toLocaleString()} ml
            </span>
          </div>

          <div className="space-y-3">
            {VAT_CHANNELS.map(({ key, label, liquidClass }) => {
              const ml = state.snapshot.liquid_ml[key] ?? 0;
              const pct = Math.min(100, (ml / mlCap) * 100);
              return (
                <div key={key} className="grid grid-cols-[74px_1fr_88px] items-center gap-3">
                  <span className="text-xs font-semibold text-[#3b2618]">{label}</span>
                  <div
                    className="sight-tube h-4 w-full overflow-hidden"
                    role="progressbar"
                    aria-label={`${label} fill`}
                    aria-valuenow={ml}
                    aria-valuemin={0}
                    aria-valuemax={mlCap}
                  >
                    <div className={`h-full ${liquidClass}`} style={{ width: `${pct}%` }} />
                  </div>
                  <span className="font-ledger text-right text-xs text-[#241911]">
                    {ml.toLocaleString()} ml
                  </span>
                </div>
              );
            })}
          </div>
        </section>

        <section className="ledger-card p-4">
          <div className="mb-3 flex items-baseline justify-between border-b border-[#c2ab89] pb-2">
            <h3 className="font-display text-sm font-bold uppercase tracking-wider text-[#241911]">
              Wholesale Barrels
            </h3>
            <span className="font-ledger text-xs text-[#584433]">
              Cash: {state.snapshot.gold.toLocaleString()}g
            </span>
          </div>

          <div className="max-h-60 divide-y divide-[#d4c2a3] overflow-y-auto pr-1">
            {state.barrel_offers.map((offer) => (
              <div
                key={offer.sku}
                className="flex items-center justify-between gap-2 py-2 text-xs"
              >
                <div className="flex items-center gap-2.5">
                  <OakBarrelIcon channel={offer.channel} className="h-7 w-7 shrink-0" />
                  <div>
                    <div className="font-ledger font-semibold text-[#241911]">{offer.sku}</div>
                    <div className="font-ledger text-[11px] text-[#584433]">
                      {offer.ml_per_barrel.toLocaleString()} ml · {offer.price_gold}g
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  disabled={state.snapshot.gold < offer.price_gold}
                  onClick={() => onBuyBarrel(offer)}
                  className="btn-brass px-3 py-1 font-display text-xs font-bold uppercase tracking-wide disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Buy
                </button>
              </div>
            ))}
          </div>
        </section>

        <section className="ledger-card p-4">
          <div className="mb-2 border-b border-[#c2ab89] pb-2">
            <h3 className="font-display text-sm font-bold uppercase tracking-wider text-[#241911]">
              Storage Expansion <span className="font-ledger text-xs normal-case">(1,000g)</span>
            </h3>
          </div>
          <p className="text-xs text-[#584433]">
            Add shelf slots or barrel tankage once treasury cash clears 1,000 gold.
          </p>
          <div className="mt-3 grid grid-cols-2 gap-2">
            <button
              type="button"
              disabled={state.snapshot.gold < 1000}
              onClick={() => onUpgradeCapacity(1, 0)}
              className="btn-parchment px-3 py-2 font-display text-xs font-bold uppercase tracking-wide disabled:opacity-40"
            >
              +50 Potion Slots
            </button>
            <button
              type="button"
              disabled={state.snapshot.gold < 1000}
              onClick={() => onUpgradeCapacity(0, 1)}
              className="btn-parchment px-3 py-2 font-display text-xs font-bold uppercase tracking-wide disabled:opacity-40"
            >
              +10,000 ml Tank
            </button>
          </div>
        </section>
      </div>

      {/* Right Column: Active 6-SKU Dispensary Catalog with Bespoke Corked Flask Art */}
      <section className="ledger-card p-4 lg:col-span-7">
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2 border-b border-[#c2ab89] pb-2">
          <h3 className="font-display text-sm font-bold uppercase tracking-wider text-[#241911]">
            Active Catalog (6 SKUs) &amp; Bottling
          </h3>
          <span className="font-ledger text-xs text-[#584433]">
            Stocked Bottles: {state.snapshot.total_potions} / {state.snapshot.potion_capacity}
            {retiredCount > 0 && ` · Retired SKUs: ${retiredCount}`}
          </span>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          {activeRecipes.map((recipe) => {
            const draft = priceDrafts[recipe.sku] ?? String(recipe.price_gold);
            return (
              <div
                key={recipe.sku}
                className="border border-[#9c8463] bg-[#faf4e6] p-3.5 shadow-xs"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <PotionFlaskIcon
                      sku={recipe.sku}
                      mix={recipe.mix}
                      empty={recipe.in_stock === 0}
                      className="h-8 w-6 shrink-0"
                    />
                    <div className="min-w-0">
                      <div className="truncate font-display text-sm font-bold text-[#241911]">
                        {recipe.name}
                      </div>
                      <p className="font-ledger text-[10px] text-[#584433]">
                        {recipe.mix.red}/{recipe.mix.green}/{recipe.mix.blue}/{recipe.mix.dark} ml
                      </p>
                    </div>
                  </div>
                  <span className="shrink-0 border border-[#8f7758] bg-[#efe3c8] px-1.5 py-0.5 font-ledger text-[10px] font-semibold text-[#241911]">
                    {recipe.in_stock} in stock
                  </span>
                </div>

                <div className="mt-3 grid grid-cols-[42px_1.25fr_1fr_1fr] items-center gap-1">
                  <input
                    aria-label={`Price for ${recipe.name}`}
                    type="number"
                    min={1}
                    max={500}
                    value={draft}
                    onChange={(e) =>
                      setPriceDrafts((prev) => ({ ...prev, [recipe.sku]: e.target.value }))
                    }
                    className="w-full border border-[#584433] bg-[#f6eedc] px-1.5 py-1 font-ledger text-xs text-[#241911]"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      const parsed = Number.parseInt(draft, 10);
                      if (!Number.isNaN(parsed) && parsed >= 1 && parsed <= 500) {
                        onUpdatePrice(recipe.sku, parsed);
                      }
                    }}
                    className="btn-parchment truncate px-1 py-1 text-center font-display text-[10px] font-semibold uppercase tracking-tight"
                  >
                    Set Price
                  </button>
                  <button
                    type="button"
                    onClick={() => onBrew(recipe.sku, 1)}
                    className="btn-brass truncate px-1 py-1 text-center font-display text-[10px] font-bold uppercase tracking-tight"
                  >
                    Brew +1
                  </button>
                  <button
                    type="button"
                    onClick={() => onBrew(recipe.sku, 5)}
                    className="btn-ink truncate px-1 py-1 text-center font-display text-[10px] font-bold uppercase tracking-tight"
                  >
                    Brew +5
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
