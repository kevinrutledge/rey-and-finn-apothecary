import type { Channel, PotionMix } from "../types";

export interface LiquidPalette {
  highlight: string;
  core: string;
  shadow: string;
}

const CHANNEL_RGB: Record<Channel, [number, number, number]> = {
  red: [196, 52, 42],
  green: [54, 134, 74],
  blue: [48, 108, 168],
  dark: [104, 68, 142],
};

function clampByte(val: number): number {
  return Math.max(0, Math.min(255, Math.round(val)));
}

/** Compute jewel-toned highlight/core/shadow stops matching the shelf bottles in shop-floor.png. */
export function mixToLiquidPalette(mix: PotionMix): LiquidPalette {
  const total = Math.max(1, mix.red + mix.green + mix.blue + mix.dark);
  const wRed = mix.red / total;
  const wGreen = mix.green / total;
  const wBlue = mix.blue / total;
  const wDark = mix.dark / total;

  const r =
    wRed * CHANNEL_RGB.red[0] +
    wGreen * CHANNEL_RGB.green[0] +
    wBlue * CHANNEL_RGB.blue[0] +
    wDark * CHANNEL_RGB.dark[0];
  const g =
    wRed * CHANNEL_RGB.red[1] +
    wGreen * CHANNEL_RGB.green[1] +
    wBlue * CHANNEL_RGB.blue[1] +
    wDark * CHANNEL_RGB.dark[1];
  const b =
    wRed * CHANNEL_RGB.red[2] +
    wGreen * CHANNEL_RGB.green[2] +
    wBlue * CHANNEL_RGB.blue[2] +
    wDark * CHANNEL_RGB.dark[2];

  return {
    highlight: `rgb(${clampByte(r + 48)}, ${clampByte(g + 46)}, ${clampByte(b + 42)})`,
    core: `rgb(${clampByte(r)}, ${clampByte(g)}, ${clampByte(b)})`,
    shadow: `rgb(${clampByte(r * 0.62)}, ${clampByte(g * 0.6)}, ${clampByte(b * 0.65)})`,
  };
}

/** Engraved burnished-brass balance crest echoing the counter scale and dried herbs in shop-floor.png. */
export function ApothecaryCrest({ className = "h-12 w-12" }: { className?: string }) {
  return (
    <svg viewBox="0 0 56 56" className={className} aria-hidden="true">
      <defs>
        <linearGradient id="brassCrestGrad" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor="#e4c275" />
          <stop offset="50%" stopColor="#b88936" />
          <stop offset="100%" stopColor="#724f18" />
        </linearGradient>
      </defs>
      {/* Subtle botanical sprigs framing the balance */}
      <path
        d="M9 40 C6 31 7 21 13 13 M10 30 L5 26 M11 23 L7 19 M12 36 L16 33"
        fill="none"
        stroke="#6b5539"
        strokeWidth="1.2"
        strokeLinecap="round"
      />
      <path
        d="M47 40 C50 31 49 21 43 13 M46 30 L51 26 M45 23 L49 19 M44 36 L40 33"
        fill="none"
        stroke="#6b5539"
        strokeWidth="1.2"
        strokeLinecap="round"
      />
      {/* Stepped pedestal base & turned central pillar */}
      <rect x="17" y="46" width="22" height="3.5" rx="1" fill="url(#brassCrestGrad)" stroke="#241911" strokeWidth="1.3" />
      <rect x="21" y="42.5" width="14" height="3.5" rx="0.8" fill="url(#brassCrestGrad)" stroke="#241911" strokeWidth="1.2" />
      <path
        d="M26 42.5 L26.7 15 L29.3 15 L30 42.5 Z"
        fill="url(#brassCrestGrad)"
        stroke="#241911"
        strokeWidth="1.2"
      />
      {/* Top finial */}
      <circle cx="28" cy="10.5" r="2.6" fill="url(#brassCrestGrad)" stroke="#241911" strokeWidth="1.2" />
      <path d="M28 5.5 L28 8" stroke="#241911" strokeWidth="1.4" strokeLinecap="round" />
      {/* Dead-level scrolled balance beam (zero-sum equilibrium) */}
      <path
        d="M12 17 C16 14.5 22 15.5 28 15.5 C34 15.5 40 14.5 44 17"
        fill="none"
        stroke="#241911"
        strokeWidth="3.2"
        strokeLinecap="round"
      />
      <path
        d="M12 17 C16 14.5 22 15.5 28 15.5 C34 15.5 40 14.5 44 17"
        fill="none"
        stroke="url(#brassCrestGrad)"
        strokeWidth="1.7"
        strokeLinecap="round"
      />
      <circle cx="28" cy="15.5" r="2" fill="#e4c275" stroke="#241911" strokeWidth="1.1" />
      {/* Symmetrical hanging chains */}
      <path d="M13 17.5 L8.5 31 M13 17.5 L17.5 31 M13 17.5 L13 31" stroke="#4a3520" strokeWidth="0.95" />
      <path d="M43 17.5 L38.5 31 M43 17.5 L47.5 31 M43 17.5 L43 31" stroke="#4a3520" strokeWidth="0.95" />
      {/* Cupped brass weighing pans at identical level */}
      <path d="M7 31 Q13 36.5 19 31 Z" fill="url(#brassCrestGrad)" stroke="#241911" strokeWidth="1.2" />
      <path d="M37 31 Q43 36.5 49 31 Z" fill="url(#brassCrestGrad)" stroke="#241911" strokeWidth="1.2" />
    </svg>
  );
}

/** Organic melted vermilion wax seal with 3D radial highlight, pressed die rim, and debossed scales. */
export function WaxSealBadge({ ok }: { ok: boolean }) {
  const gradId = ok ? "waxGradOk" : "waxGradWarn";
  const innerGradId = ok ? "waxInnerOk" : "waxInnerWarn";

  return (
    <div
      className="flex items-center gap-2.5"
      title={
        ok
          ? "All debit and credit gold postings sum to zero and reconcile against materialized balances."
          : "Ledger invariant check requires attention."
      }
    >
      <svg viewBox="0 0 72 72" className="h-14 w-14 shrink-0" aria-hidden="true">
        <defs>
          <radialGradient id={gradId} cx="34%" cy="28%" r="68%">
            <stop offset="0%" stopColor={ok ? "#d44b3c" : "#d9922c"} />
            <stop offset="48%" stopColor={ok ? "#9e231a" : "#9c5c12"} />
            <stop offset="100%" stopColor={ok ? "#540e09" : "#593207"} />
          </radialGradient>
          <radialGradient id={innerGradId} cx="62%" cy="66%" r="65%">
            <stop offset="0%" stopColor={ok ? "#b82e23" : "#b8711c"} />
            <stop offset="100%" stopColor={ok ? "#6b130d" : "#6e3e0a"} />
          </radialGradient>
        </defs>
        {/* Soft parchment contact shadow */}
        <ellipse cx="37" cy="39" rx="28" ry="26" fill="rgba(36, 25, 17, 0.24)" />
        {/* Notched archival ribbon tails behind seal */}
        <path
          d="M24 54 L19 69 L25 65 L30 69 L32 55 Z M40 55 L42 69 L47 65 L53 69 L48 54 Z"
          fill={ok ? "#6d1b15" : "#6e4210"}
          stroke="#241911"
          strokeWidth="1"
        />
        {/* Organic poured-wax outer pool */}
        <path
          d="M36 5 C45 5 52 7 58 13 C64 19 67 27 66 36 C65 45 63 54 55 59 C48 64 41 66 33 65 C24 64 15 62 10 54 C5 46 5 36 7 27 C9 18 15 11 23 8 C28 6 32 5 36 5 Z"
          fill={`url(#${gradId})`}
          stroke={ok ? "#450b07" : "#4a2a06"}
          strokeWidth="1.5"
        />
        {/* Specular melted rim catchlight */}
        <path
          d="M15 24 C17 15 26 9 37 9 C44 9 50 11 54 15"
          fill="none"
          stroke="rgba(255, 222, 205, 0.35)"
          strokeWidth="2.2"
          strokeLinecap="round"
        />
        {/* Recessed circular die impression */}
        <circle
          cx="36"
          cy="35"
          r="21"
          fill={`url(#${innerGradId})`}
          stroke={ok ? "#450b07" : "#4a2a06"}
          strokeWidth="1.3"
        />
        <circle
          cx="36"
          cy="35"
          r="18.2"
          fill="none"
          stroke="rgba(255, 224, 206, 0.45)"
          strokeWidth="0.9"
          strokeDasharray="2 2"
        />
        {/* Debossed balance scales (shadow + warm highlight offset) */}
        <g transform="translate(0.7, 0.8)" opacity="0.55">
          <line x1="36" y1="22" x2="36" y2="45" stroke="#2d0604" strokeWidth="2.2" strokeLinecap="round" />
          <line x1="29" y1="45" x2="43" y2="45" stroke="#2d0604" strokeWidth="2.2" strokeLinecap="round" />
          <line x1="23" y1="27" x2="49" y2="27" stroke="#2d0604" strokeWidth="2" strokeLinecap="round" />
          <path d="M23 27 L19.5 36 L26.5 36 Z M49 27 L45.5 36 L52.5 36 Z" fill="none" stroke="#2d0604" strokeWidth="1.4" />
        </g>
        <g>
          <line x1="36" y1="22" x2="36" y2="45" stroke="#f5d7c4" strokeWidth="2" strokeLinecap="round" />
          <line x1="29" y1="45" x2="43" y2="45" stroke="#f5d7c4" strokeWidth="2" strokeLinecap="round" />
          <line x1="23" y1="27" x2="49" y2="27" stroke="#f5d7c4" strokeWidth="1.8" strokeLinecap="round" />
          <path d="M23 27 L19.5 36 L26.5 36 Z M49 27 L45.5 36 L52.5 36 Z" fill="none" stroke="#f5d7c4" strokeWidth="1.3" />
          <circle cx="36" cy="27" r="1.6" fill="#f5d7c4" />
        </g>
      </svg>
      <div className="leading-tight">
        <div
          className={`font-display text-xs font-bold uppercase tracking-wider ${
            ok ? "text-[#8a1f18]" : "text-[#8a4d0e]"
          }`}
        >
          {ok ? "Balanced & Verified" : "Check Needed"}
        </div>
        <div className="font-ledger text-[10px] text-[#584433]">SQLite WAL Ledger</div>
      </div>
    </div>
  );
}

/** Engraved brass-and-ink corner bracket flourish for folio sheets and gallery plates. */
export function FolioCornerFlourish({
  position,
  tone = "ink",
}: {
  position: "tl" | "tr" | "bl" | "br";
  tone?: "ink" | "brass";
}) {
  const posClass: Record<typeof position, string> = {
    tl: "left-1.5 top-1.5",
    tr: "right-1.5 top-1.5 -scale-x-100",
    bl: "left-1.5 bottom-1.5 -scale-y-100",
    br: "right-1.5 bottom-1.5 -scale-x-100 -scale-y-100",
  };
  const stroke = tone === "brass" ? "#d7b060" : "#7a561c";
  const accent = tone === "brass" ? "#f0d696" : "#b68938";

  return (
    <svg
      viewBox="0 0 24 24"
      className={`pointer-events-none absolute h-5 w-5 ${posClass[position]}`}
      aria-hidden="true"
    >
      <path d="M2 20 L2 2 L20 2" fill="none" stroke={stroke} strokeWidth="1.5" />
      <path d="M5.5 15 L5.5 5.5 L15 5.5" fill="none" stroke={accent} strokeWidth="0.95" />
      <path d="M5.5 5.5 L9.5 9.5" stroke={stroke} strokeWidth="1" />
      <circle cx="9.8" cy="9.8" r="1.3" fill={accent} stroke={stroke} strokeWidth="0.8" />
    </svg>
  );
}

/** Engraved antique gold coin for Treasury Cash plaque. */
export function GoldCoinIcon({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden="true">
      <defs>
        <radialGradient id="coinGrad" cx="35%" cy="30%" r="70%">
          <stop offset="0%" stopColor="#f3d685" />
          <stop offset="60%" stopColor="#c99535" />
          <stop offset="100%" stopColor="#7c5416" />
        </radialGradient>
      </defs>
      <circle cx="12" cy="12" r="9.5" fill="url(#coinGrad)" stroke="#241911" strokeWidth="1.4" />
      <circle cx="12" cy="12" r="6.8" fill="none" stroke="#f7e2a8" strokeWidth="0.9" opacity="0.85" />
      <path d="M12 7.5 L14.8 12 L12 16.5 L9.2 12 Z" fill="none" stroke="#52350b" strokeWidth="1.2" />
    </svg>
  );
}

/** Bespoke corked apothecary glass flask icon matching the shelf silhouettes in shop-floor.png. */
export function PotionFlaskIcon({
  sku,
  mix,
  empty = false,
  className = "h-7 w-6",
}: {
  sku: string;
  mix: PotionMix;
  empty?: boolean;
  className?: string;
}) {
  // Deterministically select one of 4 classic glass silhouettes from the SKU string.
  let hash = 0;
  for (let i = 0; i < sku.length; i += 1) {
    hash = (hash * 31 + sku.charCodeAt(i)) >>> 0;
  }
  const shape = hash % 4;
  const pal = mixToLiquidPalette(mix);
  const gradId = `flask-${sku.replace(/[^A-Za-z0-9]/g, "")}-${shape}`;

  return (
    <svg viewBox="0 0 24 28" className={className} aria-hidden="true">
      <defs>
        <linearGradient id={gradId} x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stopColor={pal.highlight} />
          <stop offset="52%" stopColor={pal.core} />
          <stop offset="100%" stopColor={pal.shadow} />
        </linearGradient>
      </defs>
      {/* Cork stopper */}
      <path d="M9.5 2.5 L14.5 2.5 L14 6.5 L10 6.5 Z" fill="#b78852" stroke="#241911" strokeWidth="1.2" />
      {/* Glass neck lip */}
      <rect x="8.8" y="6.2" width="6.4" height="2" rx="0.7" fill="#e6dcc8" stroke="#241911" strokeWidth="1.1" />

      {shape === 0 && (
        <>
          {/* Round Florentine flask */}
          <path
            d="M10 8.2 L10 11.2 C6.2 12.6 4.5 15.8 4.5 19.2 C4.5 23.2 7.8 25.8 12 25.8 C16.2 25.8 19.5 23.2 19.5 19.2 C19.5 15.8 17.8 12.6 14 11.2 L14 8.2 Z"
            fill={empty ? "rgba(232, 224, 206, 0.45)" : `url(#${gradId})`}
            stroke="#241911"
            strokeWidth="1.35"
          />
          {!empty && <path d="M6.4 16.5 Q12 18.2 17.6 16.5 L17.6 14.5 Q12 13 6.4 14.5 Z" fill="#f6eedc" opacity="0.58" />}
          <path d="M7.6 16.5 C6.8 18.5 7.2 21.4 9.1 22.8" fill="none" stroke="rgba(255,250,240,0.68)" strokeWidth="1.5" strokeLinecap="round" />
        </>
      )}

      {shape === 1 && (
        <>
          {/* Tapered Erlenmeyer flask */}
          <path
            d="M10 8.2 L10 12.2 L4.4 23.2 C3.9 24.4 4.8 25.8 6.2 25.8 L17.8 25.8 C19.2 25.8 20.1 24.4 19.6 23.2 L14 12.2 L14 8.2 Z"
            fill={empty ? "rgba(232, 224, 206, 0.45)" : `url(#${gradId})`}
            stroke="#241911"
            strokeWidth="1.35"
          />
          {!empty && <path d="M8.5 15.5 L15.5 15.5 L14 12.2 L10 12.2 Z" fill="#f6eedc" opacity="0.55" />}
          <path d="M8.8 17.5 L6.7 22.8" fill="none" stroke="rgba(255,250,240,0.65)" strokeWidth="1.5" strokeLinecap="round" />
        </>
      )}

      {shape === 2 && (
        <>
          {/* Shouldered apothecary bottle */}
          <path
            d="M10 8.2 L10 11 L6.2 13.6 C5.6 14 5.4 14.6 5.4 15.4 L5.4 24 C5.4 25 6.2 25.8 7.2 25.8 L16.8 25.8 C17.8 25.8 18.6 25 18.6 24 L18.6 15.4 C18.6 14.6 18.4 14 17.8 13.6 L14 11 L14 8.2 Z"
            fill={empty ? "rgba(232, 224, 206, 0.45)" : `url(#${gradId})`}
            stroke="#241911"
            strokeWidth="1.35"
          />
          {!empty && <rect x="6.2" y="13.2" width="11.6" height="2.4" fill="#f6eedc" opacity="0.52" />}
          <path d="M7.8 16.5 L7.8 23" fill="none" stroke="rgba(255,250,240,0.62)" strokeWidth="1.5" strokeLinecap="round" />
        </>
      )}

      {shape === 3 && (
        <>
          {/* Teardrop elixir phial */}
          <path
            d="M10 8.2 L10 10.6 C8.4 13.2 5 16.6 5 20.2 C5 23.6 8 25.8 12 25.8 C16 25.8 19 23.6 19 20.2 C19 16.6 15.6 13.2 14 10.6 L14 8.2 Z"
            fill={empty ? "rgba(232, 224, 206, 0.45)" : `url(#${gradId})`}
            stroke="#241911"
            strokeWidth="1.35"
          />
          {!empty && <path d="M8.4 13.5 L15.6 13.5 L14 10.6 L10 10.6 Z" fill="#f6eedc" opacity="0.55" />}
          <path d="M8 17.8 C7.3 19.6 7.8 21.8 9.4 23" fill="none" stroke="rgba(255,250,240,0.65)" strokeWidth="1.5" strokeLinecap="round" />
        </>
      )}
    </svg>
  );
}

/** Staved oak wholesale barrel with iron hoops and alchemical channel wax band. */
export function OakBarrelIcon({
  channel,
  className = "h-7 w-7",
}: {
  channel: Channel;
  className?: string;
}) {
  const bandColor: Record<Channel, string> = {
    red: "#a93226",
    green: "#2f6e40",
    blue: "#29598a",
    dark: "#4f3968",
  };
  return (
    <svg viewBox="0 0 28 28" className={className} aria-hidden="true">
      {/* Curved oak body */}
      <path
        d="M8 4.5 C5 9.5 5 18.5 8 23.5 L20 23.5 C23 18.5 23 9.5 20 4.5 Z"
        fill="#a87444"
        stroke="#241911"
        strokeWidth="1.4"
      />
      {/* Vertical stave lines */}
      <path d="M11 4.8 C9.5 10 9.5 18 11 23.2 M17 4.8 C18.5 10 18.5 18 17 23.2 M14 4.5 L14 23.5" stroke="#5e3b1e" strokeWidth="0.95" />
      {/* Iron hoops */}
      <path d="M6.4 8.5 L21.6 8.5 M6.4 19.5 L21.6 19.5" stroke="#3b322b" strokeWidth="2.1" />
      {/* Alchemical channel wax band */}
      <rect x="6" y="12.2" width="16" height="3.6" fill={bandColor[channel]} stroke="#241911" strokeWidth="0.9" />
    </svg>
  );
}

/** Engraved medallion badges linking the interactive Rey & Finn cards to their shop spots. */
export function DogMedallion({ dog, className = "h-8 w-8" }: { dog: "rey" | "finn"; className?: string }) {
  if (dog === "rey") {
    return (
      <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
        <circle cx="16" cy="16" r="14" fill="#e6dcc6" stroke="#3b2618" strokeWidth="1.4" />
        <circle cx="16" cy="16" r="11.2" fill="none" stroke="#8f7758" strokeWidth="0.8" />
        {/* Compact paw + dapple spots motif */}
        <circle cx="11.2" cy="13.2" r="2" fill="#3a3b40" />
        <circle cx="15.8" cy="10.8" r="2" fill="#241911" />
        <circle cx="20.6" cy="13.2" r="2" fill="#6b7078" />
        <path d="M11.5 19.8 C11.5 16.5 20.5 16.5 20.5 19.8 C20.5 22 18.4 22.8 16 22.2 C13.6 22.8 11.5 22 11.5 19.8 Z" fill="#b97742" stroke="#241911" strokeWidth="1" />
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <circle cx="16" cy="16" r="14" fill="#efe0c2" stroke="#7a3e16" strokeWidth="1.4" />
      <circle cx="16" cy="16" r="11.2" fill="none" stroke="#b68938" strokeWidth="0.8" />
      {/* Warm hearth flame + loyal shield motif */}
      <path
        d="M16 7.5 C19.5 11.5 21.5 14.8 21.5 18.2 C21.5 21.6 19 24 16 24 C13 24 10.5 21.6 10.5 18.2 C10.5 14.8 12.5 11.5 16 7.5 Z"
        fill="#c26522"
        stroke="#241911"
        strokeWidth="1.1"
      />
      <path
        d="M16 13 C17.8 15.2 18.6 16.8 18.6 18.6 C18.6 20.4 17.5 21.6 16 21.6 C14.5 21.6 13.4 20.4 13.4 18.6 C13.4 16.8 14.2 15.2 16 13 Z"
        fill="#f0c265"
      />
    </svg>
  );
}

/** Small engraved quill icon for the marginalia Floor Log. */
export function QuillIcon({ className = "h-4 w-4" }: { className?: string }) {
  return (
    <svg viewBox="0 0 20 20" className={className} aria-hidden="true">
      <path
        d="M16.5 3.5 C11.5 3.8 7.4 7.4 5.5 12.8 L3.5 16.5 L7.2 14.5 C12.4 12.7 16 8.6 16.5 3.5 Z"
        fill="#e6d6b5"
        stroke="#3b2618"
        strokeWidth="1.2"
        strokeLinejoin="round"
      />
      <path d="M4.5 15.5 L13.8 6.2" stroke="#3b2618" strokeWidth="1" />
    </svg>
  );
}

/** Compact engraved glyphs for the six folio index tabs. */
export function TabGlyph({
  tab,
  className = "h-3.5 w-3.5",
}: {
  tab: "shop" | "orders" | "ledger" | "business" | "arena" | "concurrency";
  className?: string;
}) {
  if (tab === "shop") {
    return (
      <svg viewBox="0 0 16 16" className={className} aria-hidden="true">
        <path d="M6.5 2.5 H9.5 V5.2 L12.8 12.2 C13.1 12.9 12.6 13.8 11.8 13.8 H4.2 C3.4 13.8 2.9 12.9 3.2 12.2 L6.5 5.2 Z" fill="none" stroke="currentColor" strokeWidth="1.3" />
        <line x1="5.2" y1="9.6" x2="10.8" y2="9.6" stroke="currentColor" strokeWidth="1.1" />
      </svg>
    );
  }
  if (tab === "orders") {
    return (
      <svg viewBox="0 0 16 16" className={className} aria-hidden="true">
        <rect x="3" y="2" width="10" height="12" fill="none" stroke="currentColor" strokeWidth="1.3" />
        <line x1="5.5" y1="5.5" x2="10.5" y2="5.5" stroke="currentColor" strokeWidth="1.2" />
        <line x1="5.5" y1="8.2" x2="10.5" y2="8.2" stroke="currentColor" strokeWidth="1.2" />
        <line x1="5.5" y1="10.9" x2="8.8" y2="10.9" stroke="currentColor" strokeWidth="1.2" />
      </svg>
    );
  }
  if (tab === "ledger") {
    return (
      <svg viewBox="0 0 16 16" className={className} aria-hidden="true">
        <line x1="8" y1="2.5" x2="8" y2="13.5" stroke="currentColor" strokeWidth="1.3" />
        <line x1="4.5" y1="13.5" x2="11.5" y2="13.5" stroke="currentColor" strokeWidth="1.3" />
        <line x1="2.5" y1="5" x2="13.5" y2="5" stroke="currentColor" strokeWidth="1.3" />
        <path d="M2.5 5 L1.3 9.5 H3.7 Z M13.5 5 L12.3 9.5 H14.7 Z" fill="none" stroke="currentColor" strokeWidth="1.1" />
      </svg>
    );
  }
  if (tab === "business") {
    return (
      <svg viewBox="0 0 16 16" className={className} aria-hidden="true">
        <ellipse cx="8" cy="4" rx="5" ry="1.8" fill="none" stroke="currentColor" strokeWidth="1.2" />
        <path d="M3 4 V12 C3 13 5.2 13.8 8 13.8 C10.8 13.8 13 13 13 12 V4" fill="none" stroke="currentColor" strokeWidth="1.2" />
        <path d="M3 8 C3 9 5.2 9.8 8 9.8 C10.8 9.8 13 9 13 8" fill="none" stroke="currentColor" strokeWidth="1.1" />
      </svg>
    );
  }
  if (tab === "concurrency") {
    return (
      <svg viewBox="0 0 16 16" className={className} aria-hidden="true">
        <path d="M9 1.8 L4 8.5 H8 L7 14.2 L12 7.5 H8 Z" fill="none" stroke="currentColor" strokeWidth="1.25" strokeLinejoin="round" />
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 16 16" className={className} aria-hidden="true">
      <line x1="2.5" y1="13" x2="13.5" y2="13" stroke="currentColor" strokeWidth="1.3" />
      <rect x="3.5" y="8.5" width="2.2" height="4.5" fill="currentColor" />
      <rect x="7" y="5.5" width="2.2" height="7.5" fill="currentColor" />
      <rect x="10.5" y="3" width="2.2" height="10" fill="currentColor" />
    </svg>
  );
}
