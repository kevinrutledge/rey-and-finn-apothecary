import { useEffect, useLayoutEffect, useRef, useState } from "react";

import type { DogAction, DogName, DogStatus, RecipeView } from "../types";
import {
  DogMedallion,
  FolioCornerFlourish,
  PotionFlaskIcon,
  QuillIcon,
} from "./LedgerArt";
import { ShopCanvas } from "./ShopCanvas";
import {
  DOG_HOTSPOTS,
  NATIVE_HEIGHT,
  NATIVE_WIDTH,
  type DogReactionPulse,
} from "./shopSprites";

interface ShopSceneProps {
  recipes: RecipeView[];
  dogs: {
    rey: DogStatus;
    finn: DogStatus;
    recent_events: string[];
  };
  event: string;
  activePulse: DogReactionPulse | null;
  onInteractDog: (dog: DogName, action: DogAction, ownerProvided?: boolean) => void;
}

const EVENT_STYLES: Record<string, { label: string; badgeClass: string; vignetteStyle: string }> = {
  calm: {
    label: "Clear Skies",
    badgeClass: "border-[#7a561c] bg-[#efe3c8] text-[#241911]",
    vignetteStyle: "radial-gradient(ellipse at center, transparent 62%, rgba(28, 17, 10, 0.24) 100%)",
  },
  arcane_faire: {
    label: "Arcane Faire",
    badgeClass: "border-[#8f5818] bg-[#f4e2b8] text-[#593409]",
    vignetteStyle:
      "radial-gradient(ellipse at center, rgba(217, 152, 48, 0.06) 45%, rgba(164, 92, 20, 0.26) 100%)",
  },
  goblin_raid: {
    label: "Goblin Raid",
    badgeClass: "border-[#365470] bg-[#e2e8ec] text-[#1e354a]",
    vignetteStyle:
      "radial-gradient(ellipse at 18% 35%, rgba(130, 175, 220, 0.14) 0%, rgba(24, 34, 48, 0.30) 100%)",
  },
  dragon_siege: {
    label: "Dragon Siege!",
    badgeClass: "border-[#8a2118] bg-[#f4dbd6] text-[#6d140d]",
    vignetteStyle:
      "radial-gradient(ellipse at 82% 60%, rgba(220, 86, 36, 0.14) 0%, rgba(112, 22, 14, 0.34) 100%)",
  },
  frost_moon: {
    label: "Frost Moon",
    badgeClass: "border-[#54366b] bg-[#eae2ef] text-[#351f45]",
    vignetteStyle:
      "radial-gradient(ellipse at 20% 25%, rgba(140, 56, 120, 0.14) 0%, rgba(46, 20, 56, 0.34) 100%)",
  },
};

function computeIntegerPlateSize(containerWidth: number): { width: number; height: number } | null {
  if (containerWidth <= 0) {
    return null;
  }
  const dpr =
    typeof window !== "undefined" && window.devicePixelRatio > 0 ? window.devicePixelRatio : 1;
  // Lock physical hardware pixels to exact integer multiples of 480x270 (zero shimmer on 1x, 1.5x, 2x Retina, 3x mobile).
  const physScale = Math.max(1, Math.floor((containerWidth * dpr) / NATIVE_WIDTH));
  const width = (NATIVE_WIDTH * physScale) / dpr;
  const height = (NATIVE_HEIGHT * physScale) / dpr;
  return { width, height };
}

function hotspotPercentStyle(dog: DogName) {
  const rect = DOG_HOTSPOTS[dog];
  return {
    left: `${(rect.x / NATIVE_WIDTH) * 100}%`,
    top: `${(rect.y / NATIVE_HEIGHT) * 100}%`,
    width: `${(rect.w / NATIVE_WIDTH) * 100}%`,
    height: `${(rect.h / NATIVE_HEIGHT) * 100}%`,
  };
}

export function ShopScene({
  recipes,
  dogs,
  event,
  activePulse,
  onInteractDog,
}: ShopSceneProps) {
  const eventStyle = EVENT_STYLES[event] ?? EVENT_STYLES.calm;
  const activeStock = recipes.filter((r) => r.active).slice(0, 6);
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [plateSize, setPlateSize] = useState<{ width: number; height: number } | null>(null);
  const [paused, setPaused] = useState(false);
  const [inView, setInView] = useState(true);
  const [hoveredDog, setHoveredDog] = useState<DogName | null>(null);
  const [focusedDog, setFocusedDog] = useState<DogName | null>(null);

  // Measure before first paint (zero CLS) and re-measure on resize or cross-monitor DPR changes.
  useLayoutEffect(() => {
    const el = frameRef.current;
    if (!el) return;

    const update = () => {
      const avail = Math.max(0, el.clientWidth - 16);
      setPlateSize(computeIntegerPlateSize(avail));
    };
    update();

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      observer = new ResizeObserver(update);
      observer.observe(el);
    }
    window.addEventListener("resize", update);

    let dprCleanup: (() => void) | null = null;
    const watchDpr = () => {
      if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
      const mq = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
      const onDprChange = () => {
        update();
        watchDpr();
      };
      mq.addEventListener("change", onDprChange, { once: true });
      dprCleanup = () => mq.removeEventListener("change", onDprChange);
    };
    watchDpr();

    return () => {
      observer?.disconnect();
      window.removeEventListener("resize", update);
      dprCleanup?.();
    };
  }, []);

  // Automatically pause ambient animation when scrolled out of view while reading ledger/ML tables.
  useEffect(() => {
    const el = frameRef.current;
    if (!el || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      (entries) => {
        const entry = entries[0];
        if (entry) setInView(entry.isIntersecting);
      },
      { threshold: 0.05 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);

  const reyPrimaryAction: DogAction =
    dogs.rey.mood === "scrounging_crates" ? "check_crates" : "pet";
  const reyMoodText = dogs.rey.mood.replaceAll("_", " ");
  const finnMoodText = dogs.finn.mood.replaceAll("_", " ");

  return (
    <section className="ledger-panel p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[#c2ab89] pb-2">
        <div>
          <h2 className="font-display text-base font-bold uppercase tracking-wider text-[#241911]">
            Dispensary Floor &amp; Shop Greeters
          </h2>
          <p className="text-xs text-[#584433]">
            Click Rey on her doorway bed or Finn by the hearth, or use the care controls below.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            aria-pressed={paused}
            onClick={() => setPaused((prev) => !prev)}
            className="btn-parchment px-2.5 py-0.5 font-display text-[11px] font-semibold uppercase tracking-wide text-[#3b2618]"
          >
            {paused ? "Resume Scene" : "Pause Scene"}
          </button>
          <span
            className={`border px-2.5 py-0.5 font-display text-xs font-bold uppercase tracking-wider ${eventStyle.badgeClass}`}
          >
            {eventStyle.label}
          </span>
        </div>
      </div>

      {/* Recessed Walnut & Burnished-Brass Museum Plate Frame — ZERO occluding plaques over artwork */}
      <div ref={frameRef} className="plate-frame relative px-2 py-2.5">
        <FolioCornerFlourish position="tl" tone="brass" />
        <FolioCornerFlourish position="tr" tone="brass" />
        <FolioCornerFlourish position="bl" tone="brass" />
        <FolioCornerFlourish position="br" tone="brass" />

        {/* Stable 16:9 walnut mat well prevents vertical CLS when integer scaling adjusts */}
        <div className="relative mx-auto flex min-h-[180px] items-center justify-center">
          <div
            className="relative overflow-hidden border border-[#b68938]/75 shadow-inner"
            style={
              plateSize
                ? { width: `${plateSize.width}px`, height: `${plateSize.height}px` }
                : { width: "100%", maxWidth: "960px", aspectRatio: "16 / 9" }
            }
          >
            <ShopCanvas
              rey={dogs.rey}
              finn={dogs.finn}
              hoveredDog={hoveredDog}
              focusedDog={focusedDog}
              activePulse={activePulse}
              paused={paused}
              inView={inView}
            />
            <div
              className="pointer-events-none absolute inset-0 transition-opacity duration-300"
              style={{ background: eventStyle.vignetteStyle }}
            />

            {/* Accessible direct-manipulation dog hotspots (native buttons, >= 44x44 CSS px) */}
            <button
              type="button"
              style={hotspotPercentStyle("rey")}
              aria-label={
                reyPrimaryAction === "check_crates"
                  ? `Guide Rey away from crates back to her bed. Current mood: ${reyMoodText}.`
                  : `Pet Rey on her doorway bed. Current mood: ${reyMoodText}.`
              }
              onClick={() => onInteractDog("rey", reyPrimaryAction)}
              onMouseEnter={() => setHoveredDog("rey")}
              onMouseLeave={() => setHoveredDog((prev) => (prev === "rey" ? null : prev))}
              onFocus={() => setFocusedDog("rey")}
              onBlur={() => setFocusedDog((prev) => (prev === "rey" ? null : prev))}
              className="absolute cursor-pointer bg-transparent focus-visible:outline-none"
            />
            <button
              type="button"
              style={hotspotPercentStyle("finn")}
              aria-label={`Pet Finn on his hearthside bed. Current mood: ${finnMoodText}.`}
              onClick={() => onInteractDog("finn", "pet")}
              onMouseEnter={() => setHoveredDog("finn")}
              onMouseLeave={() => setHoveredDog((prev) => (prev === "finn" ? null : prev))}
              onFocus={() => setFocusedDog("finn")}
              onBlur={() => setFocusedDog((prev) => (prev === "finn" ? null : prev))}
              className="absolute cursor-pointer bg-transparent focus-visible:outline-none"
            />
          </div>
        </div>

        {/* Docked Walnut-and-Parchment Apothecary Shelf Strip strictly BELOW the illustration */}
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3 border-t border-[#b68938]/40 bg-[#f6eedc] px-3 py-2">
          <div className="flex items-center gap-2 text-xs">
            <span className="font-display font-bold uppercase tracking-wider text-[#241911]">
              Rey
            </span>
            <span className="font-ledger text-[11px] text-[#584433]">
              {reyMoodText} · Mischief {dogs.rey.mischief_count}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <span className="font-display text-[11px] font-bold uppercase tracking-wider text-[#584433]">
              Dispensary Shelf:
            </span>
            {activeStock.map((recipe) => (
              <span
                key={recipe.sku}
                title={`${recipe.name}: ${recipe.in_stock} bottles at ${recipe.price_gold}g`}
                className="inline-flex items-center gap-1"
              >
                <PotionFlaskIcon
                  sku={recipe.sku}
                  mix={recipe.mix}
                  empty={recipe.in_stock === 0}
                  className="h-5 w-4"
                />
                <span className="font-ledger text-[11px] font-semibold text-[#241911]">
                  {recipe.in_stock}
                </span>
              </span>
            ))}
          </div>

          <div className="flex items-center gap-2 text-xs">
            <span className="font-display font-bold uppercase tracking-wider text-[#241911]">
              Finn
            </span>
            <span className="font-ledger text-[11px] text-[#584433]">
              {finnMoodText} · Treats {dogs.finn.treats_received}
            </span>
          </div>
        </div>
      </div>

      {/* Interactive Rey & Finn Ledger Cards with Bidirectional Scene Hover Coupling */}
      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div
          onMouseEnter={() => setHoveredDog("rey")}
          onMouseLeave={() => setHoveredDog((prev) => (prev === "rey" ? null : prev))}
          className={`ledger-card p-4 transition-colors ${
            hoveredDog === "rey" || focusedDog === "rey" ? "border-[#b68938]" : ""
          }`}
        >
          <div className="flex items-start justify-between gap-3 border-b border-[#d4c2a3] pb-2">
            <div className="flex items-center gap-2.5">
              <DogMedallion dog="rey" className="h-9 w-9 shrink-0" />
              <div>
                <h3 className="font-display text-base font-bold leading-tight text-[#241911]">
                  Rey · Doorway Bed
                </h3>
                <p className="text-[11px] text-[#584433]">
                  {dogs.rey.coat} · {dogs.rey.build}
                </p>
              </div>
            </div>
            <span className="shrink-0 font-ledger text-[11px] text-[#584433]">
              Pets {dogs.rey.pets_received} · Mischief {dogs.rey.mischief_count}
            </span>
          </div>
          <p className="mt-2.5 text-xs italic text-[#3b2618]">{dogs.rey.status_line}</p>
          <div className="mt-3 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onInteractDog("rey", "pet")}
              className="btn-brass px-3 py-1 font-display text-xs font-bold uppercase tracking-wide"
            >
              Pet Rey
            </button>
            <button
              type="button"
              onClick={() => onInteractDog("rey", "give_treat")}
              className="btn-brass px-3 py-1 font-display text-xs font-bold uppercase tracking-wide"
            >
              Give Biscuit
            </button>
            <button
              type="button"
              onClick={() => onInteractDog("rey", "command_stay")}
              className="btn-parchment px-2.5 py-1 font-display text-xs font-semibold uppercase tracking-wide"
            >
              Ask to Stay
            </button>
            <button
              type="button"
              onClick={() => onInteractDog("rey", "check_crates")}
              className="btn-parchment px-2.5 py-1 font-display text-xs font-semibold uppercase tracking-wide"
            >
              Check Crates
            </button>
          </div>
        </div>

        <div
          onMouseEnter={() => setHoveredDog("finn")}
          onMouseLeave={() => setHoveredDog((prev) => (prev === "finn" ? null : prev))}
          className={`ledger-card p-4 transition-colors ${
            hoveredDog === "finn" || focusedDog === "finn" ? "border-[#b68938]" : ""
          }`}
        >
          <div className="flex items-start justify-between gap-3 border-b border-[#d4c2a3] pb-2">
            <div className="flex items-center gap-2.5">
              <DogMedallion dog="finn" className="h-9 w-9 shrink-0" />
              <div>
                <h3 className="font-display text-base font-bold leading-tight text-[#241911]">
                  Finn · Hearthside Bed
                </h3>
                <p className="text-[11px] text-[#584433]">
                  {dogs.finn.coat} · {dogs.finn.build}
                </p>
              </div>
            </div>
            <span className="shrink-0 font-ledger text-[11px] text-[#584433]">
              Pets {dogs.finn.pets_received} · Treats {dogs.finn.treats_received}
            </span>
          </div>
          <p className="mt-2.5 text-xs italic text-[#3b2618]">{dogs.finn.status_line}</p>
          <div className="mt-3 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onInteractDog("finn", "pet")}
              className="btn-brass px-3 py-1 font-display text-xs font-bold uppercase tracking-wide"
            >
              Pet Finn
            </button>
            <button
              type="button"
              onClick={() => onInteractDog("finn", "give_treat", true)}
              className="btn-brass px-3 py-1 font-display text-xs font-bold uppercase tracking-wide"
            >
              Hand Treat via Owner
            </button>
            <button
              type="button"
              onClick={() => onInteractDog("finn", "command_stay")}
              className="btn-parchment px-2.5 py-1 font-display text-xs font-semibold uppercase tracking-wide"
            >
              Command Stay
            </button>
          </div>
        </div>
      </div>

      {/* Recessed Quill Marginalia Floor Log with Accessible Live Announcement */}
      <div
        role="status"
        aria-live="polite"
        aria-atomic="true"
        className="mt-3.5 flex min-h-[34px] items-center gap-2 border border-[#cbb696] bg-[#f1e6cf] px-3 py-2 text-xs text-[#3b2618]"
      >
        <QuillIcon className="h-4 w-4 shrink-0" />
        <span className="font-display font-bold uppercase tracking-wider text-[#241911]">
          Floor Log:
        </span>
        <span className="italic">{dogs.recent_events[0]}</span>
      </div>
    </section>
  );
}
