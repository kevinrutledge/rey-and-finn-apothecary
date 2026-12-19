import type { DogAction, DogName } from "../types";

export const NATIVE_WIDTH = 480;
export const NATIVE_HEIGHT = 270;

export interface PixelRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** Exact 480x270 hotspot rectangles matching Rey's doorway bed and Finn's hearthside bed. */
export const DOG_HOTSPOTS: Record<DogName, PixelRect> = {
  rey: { x: 44, y: 198, w: 92, h: 66 },
  finn: { x: 278, y: 194, w: 98, h: 62 },
};

/** Exact colors sampled from shop-floor.png's 64-color Oklab palette so zero foreign colors appear. */
export const PALETTE = {
  ink: "#1e1510",
  inkSoft: "#38261a",
  parchment: "#f1efe5",
  parchmentShade: "#dfd2b8",
  creamBed: "#d5be9a",
  creamBedShade: "#b89c74",
  reyDark: "#2a2320",
  reyGray: "#585657",
  finnRed: "#a85226",
  finnRedLight: "#c86d34",
  finnLid: "#6b3216",
  flameCore: "#f1efe5",
  flameGold: "#fcd675",
  flameAmber: "#ea9f54",
  flameOrange: "#c86324",
  hearthDark: "#301d15",
  crimson: "#a93226",
  crimsonLight: "#d95645",
  brass: "#d9b466",
  brassDark: "#8f6522",
  biscuit: "#d9a962",
  biscuitShade: "#9e6b32",
} as const;

export type EmoteKind = "heart" | "biscuit" | "star" | "mischief" | "alert" | "sleep";

/** Compact integer-grid pixel art icons (1px = 1 native 480x270 pixel) drawn inside emote bubbles. */
const EMOTE_BITMAPS: Record<EmoteKind, readonly string[]> = {
  heart: [
    ".rr.rr.",
    "rRrrrRr",
    "rRrrrrr",
    ".rrrrr.",
    "..rrr..",
    "...r...",
  ],
  biscuit: [
    "b.....b",
    "bBbbbBb",
    ".bBBBbb",
    "bBbbbBb",
    "b.....b",
  ],
  star: [
    "...g...",
    "...G...",
    "ggGGGgg",
    "..GGG..",
    ".gG.Gg.",
    "g.....g",
  ],
  mischief: [
    ".kkkkk.",
    "k....kk",
    "....kk.",
    "...kk..",
    ".......",
    "...kk..",
  ],
  alert: [
    "..rr...",
    "..rR...",
    "..rr...",
    "..rr...",
    ".......",
    "..rr...",
  ],
  sleep: [
    "kkkkk..",
    "...k...",
    "..k....",
    ".k.....",
    "kkkkk..",
  ],
};

const BITMAP_COLOR_MAP: Record<string, string> = {
  r: PALETTE.crimson,
  R: PALETTE.crimsonLight,
  b: PALETTE.biscuitShade,
  B: PALETTE.biscuit,
  g: PALETTE.brassDark,
  G: PALETTE.brass,
  k: PALETTE.ink,
};

export interface DogReactionPulse {
  id: number;
  dog: DogName;
  action: DogAction;
  startedAt: number;
}

/** Irregular 4-frame hearth fire hold durations (ms) so the flame feels organic, never strobe-like. */
export const HEARTH_FRAME_DURATIONS_MS: readonly number[] = [220, 180, 260, 200];

/** Draw an exact 1px-locked pixel rectangle at integer native coordinates. */
export function px(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  color: string,
): void {
  ctx.fillStyle = color;
  ctx.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h));
}

/** Draw crisp 1-native-pixel burnished-brass corner brackets around a hovered/focused dog bed. */
export function drawCornerReticle(
  ctx: CanvasRenderingContext2D,
  rect: PixelRect,
  color: string = PALETTE.brass,
): void {
  const arm = 6;
  const x0 = rect.x;
  const y0 = rect.y;
  const x1 = rect.x + rect.w - 1;
  const y1 = rect.y + rect.h - 1;

  // 1px dark-ink backing shadow for >= 3:1 legibility over floorboards and stone.
  px(ctx, x0 + 1, y0 + 1, arm, 1, PALETTE.ink);
  px(ctx, x0 + 1, y0 + 1, 1, arm, PALETTE.ink);
  px(ctx, x1 - arm + 2, y0 + 1, arm, 1, PALETTE.ink);
  px(ctx, x1 + 1, y0 + 1, 1, arm, PALETTE.ink);
  px(ctx, x0 + 1, y1 + 1, arm, 1, PALETTE.ink);
  px(ctx, x0 + 1, y1 - arm + 2, 1, arm, PALETTE.ink);
  px(ctx, x1 - arm + 2, y1 + 1, arm, 1, PALETTE.ink);
  px(ctx, x1 + 1, y1 - arm + 2, 1, arm, PALETTE.ink);

  // Burnished-brass corner L-brackets.
  px(ctx, x0, y0, arm, 1, color);
  px(ctx, x0, y0, 1, arm, color);
  px(ctx, x1 - arm + 1, y0, arm, 1, color);
  px(ctx, x1, y0, 1, arm, color);
  px(ctx, x0, y1, arm, 1, color);
  px(ctx, x0, y1 - arm + 1, 1, arm, color);
  px(ctx, x1 - arm + 1, y1, arm, 1, color);
  px(ctx, x1, y1 - arm + 1, 1, arm, color);
}

/** Draw a 4-frame hearth flame tip flicker & rising 1px ember strictly inside the firebox (x=402..424, y=164..195). */
export function drawHearthFlicker(ctx: CanvasRenderingContext2D, frame: number): void {
  const f = frame % 4;
  // Subtle organic tongue tips anchored strictly above the burning logs (bottom rows y>=196 untouched).
  if (f === 0) {
    px(ctx, 411, 169, 1, 2, PALETTE.flameAmber);
    px(ctx, 412, 172, 2, 2, PALETTE.flameGold);
    px(ctx, 418, 179, 1, 2, PALETTE.flameAmber);
    px(ctx, 408, 166, 1, 1, PALETTE.flameGold);
  } else if (f === 1) {
    px(ctx, 411, 169, 2, 2, PALETTE.hearthDark);
    px(ctx, 412, 171, 2, 3, PALETTE.flameAmber);
    px(ctx, 413, 175, 2, 2, PALETTE.flameGold);
    px(ctx, 406, 181, 2, 2, PALETTE.flameAmber);
    px(ctx, 415, 165, 1, 1, PALETTE.flameAmber);
  } else if (f === 2) {
    px(ctx, 410, 170, 2, 3, PALETTE.flameAmber);
    px(ctx, 411, 173, 2, 3, PALETTE.flameGold);
    px(ctx, 413, 177, 2, 2, PALETTE.flameCore);
    px(ctx, 417, 176, 1, 2, PALETTE.flameAmber);
    px(ctx, 412, 163, 1, 1, PALETTE.flameGold);
  } else {
    px(ctx, 411, 169, 1, 3, PALETTE.hearthDark);
    px(ctx, 410, 172, 2, 2, PALETTE.flameAmber);
    px(ctx, 412, 175, 2, 2, PALETTE.flameGold);
    px(ctx, 407, 179, 2, 2, PALETTE.flameOrange);
    px(ctx, 416, 168, 1, 1, PALETTE.flameGold);
  }

  // Subtle warm pulse on two right-flank hearthstone/bolster highlight pixels when fire crests (f === 2).
  if (f === 2) {
    px(ctx, 369, 224, 1, 2, PALETTE.flameAmber);
    px(ctx, 368, 228, 1, 2, PALETTE.flameOrange);
  }
}

/** Draw Rey's stepped integer-pixel tail wag over her left cream cushion (x=52..66, y=236..243). */
export function drawReyTailWag(ctx: CanvasRenderingContext2D, wagPhase: number): void {
  if (wagPhase === 0) return;
  // Cover static tail tip with cream cushion before drawing lifted/swept tail tip.
  px(ctx, 54, 239, 8, 3, PALETTE.creamBed);
  px(ctx, 56, 241, 6, 2, PALETTE.creamBedShade);

  if (wagPhase === 1) {
    // Upward happy wag arc
    px(ctx, 55, 236, 3, 2, PALETTE.ink);
    px(ctx, 57, 237, 4, 2, PALETTE.reyDark);
    px(ctx, 60, 239, 4, 2, PALETTE.ink);
  } else {
    // Slightly higher exuberant tip
    px(ctx, 57, 235, 3, 2, PALETTE.ink);
    px(ctx, 59, 236, 3, 2, PALETTE.reyDark);
    px(ctx, 61, 238, 3, 2, PALETTE.ink);
  }
}

/** Draw Finn's dignified tail sweep along his right plaid bed bolster (x=351..364, y=224..237). */
export function drawFinnTailWag(ctx: CanvasRenderingContext2D, wagPhase: number): void {
  if (wagPhase === 0) return;
  // Subtle warm motion arc right beside Finn's curled red tail without overwriting his hip.
  if (wagPhase === 1) {
    px(ctx, 360, 229, 2, 2, PALETTE.finnRed);
    px(ctx, 361, 227, 2, 2, PALETTE.finnRedLight);
    px(ctx, 362, 226, 1, 1, PALETTE.ink);
  } else {
    px(ctx, 361, 231, 2, 2, PALETTE.finnRed);
    px(ctx, 362, 229, 2, 2, PALETTE.finnRedLight);
    px(ctx, 363, 228, 1, 1, PALETTE.ink);
  }
}

/** Draw subtle 1px anchored breathing shimmer on upper back (paws and belly stay planted). */
export function drawDogBreath(ctx: CanvasRenderingContext2D, dog: DogName, inhaling: boolean): void {
  if (!inhaling) return;
  if (dog === "rey") {
    px(ctx, 79, 224, 9, 1, PALETTE.reyDark);
    px(ctx, 82, 225, 5, 1, PALETTE.reyGray);
  } else {
    px(ctx, 322, 214, 14, 1, PALETTE.finnRedLight);
  }
}

/** Draw brief warm-lid eye blink or Rey's excited playful eye brightness. */
export function drawDogEyesState(
  ctx: CanvasRenderingContext2D,
  dog: DogName,
  state: "normal" | "blink" | "excited",
): void {
  if (state === "normal") return;
  if (dog === "rey") {
    if (state === "blink") {
      px(ctx, 105, 210, 3, 2, PALETTE.reyDark);
      px(ctx, 113, 209, 2, 2, PALETTE.reyDark);
    } else {
      // Excited/playful Rey: slightly brighter crisp glint while keeping dark eye rim intact.
      px(ctx, 106, 211, 1, 1, PALETTE.parchment);
      px(ctx, 114, 210, 1, 1, PALETTE.parchment);
    }
    return;
  }
  if (state === "blink") {
    px(ctx, 299, 204, 3, 2, PALETTE.finnLid);
    px(ctx, 307, 204, 3, 2, PALETTE.finnLid);
  }
}

/** Draw subtle 1px ear-perk cue on hover, greeting, or obedient alert. */
export function drawDogEarPerk(ctx: CanvasRenderingContext2D, dog: DogName, active: boolean): void {
  if (!active) return;
  if (dog === "rey") {
    px(ctx, 97, 206, 4, 1, PALETTE.ink);
    px(ctx, 98, 207, 3, 1, PALETTE.reyGray);
  } else {
    px(ctx, 293, 199, 3, 1, PALETTE.ink);
    px(ctx, 311, 199, 4, 1, PALETTE.ink);
    px(ctx, 312, 200, 3, 1, PALETTE.finnRedLight);
  }
}

/** Draw a tiny pixel dog biscuit and falling tan crumbs on the bed rim during treat reactions. */
export function drawTreatBiscuit(ctx: CanvasRenderingContext2D, dog: DogName, step: number): void {
  const bx = dog === "rey" ? 115 : 289;
  const by = dog === "rey" ? 236 : 231;

  if (step < 4) {
    // Small 6x3 bone biscuit sitting neatly on the cushion rim
    px(ctx, bx, by, 1, 3, PALETTE.biscuitShade);
    px(ctx, bx + 5, by, 1, 3, PALETTE.biscuitShade);
    px(ctx, bx + 1, by + 1, 4, 1, PALETTE.biscuit);
    px(ctx, bx + 1, by, 4, 1, PALETTE.inkSoft);
  } else {
    // Chomp crumbs falling 1px on peak bite frames
    const drop = step - 4;
    px(ctx, bx + 1, by + drop, 1, 1, PALETTE.biscuit);
    px(ctx, bx + 4, by + 1 + drop, 1, 1, PALETTE.biscuitShade);
    px(ctx, bx + 2, by + 2 + Math.min(2, drop), 1, 1, PALETTE.biscuit);
  }
}

/** Draw playful pixel sniff waves (~) and paw prints near the left crates when Rey is scrounging. */
export function drawCrateSniffCue(ctx: CanvasRenderingContext2D, step: number): void {
  const shift = step % 2;
  // Subtle sniff curls floating beside lower wooden crate (x=72..84, y=206..218)
  px(ctx, 74, 212 - shift, 2, 1, PALETTE.parchment);
  px(ctx, 76, 211 - shift, 2, 1, PALETTE.parchmentShade);
  px(ctx, 79, 215 - shift, 2, 1, PALETTE.parchment);
  px(ctx, 81, 214 - shift, 2, 1, PALETTE.parchmentShade);
  // Two tiny dark paw prints stepping from bed edge toward crates
  px(ctx, 68, 229, 2, 2, PALETTE.inkSoft);
  px(ctx, 73, 224, 2, 2, PALETTE.inkSoft);
}

/** Draw a crisp integer-grid pixel RPG emote bubble locked to the 480x270 canvas (zero emoji/blur). */
export function drawEmoteBubble(
  ctx: CanvasRenderingContext2D,
  centerX: number,
  bottomY: number,
  kind: EmoteKind,
  bobOffsetPx: number,
): void {
  const bitmap = EMOTE_BITMAPS[kind];
  const iconH = bitmap.length;
  const iconW = bitmap[0].length;
  const padX = 3;
  const padY = 2;
  const bw = iconW + padX * 2;
  const bh = iconH + padY * 2;
  const x0 = Math.round(centerX - bw / 2);
  const y0 = Math.round(bottomY - bh - 3 + bobOffsetPx);

  // Outer 1px warm-ink pixel speech box (notched corners)
  px(ctx, x0 + 1, y0, bw - 2, 1, PALETTE.ink);
  px(ctx, x0 + 1, y0 + bh - 1, bw - 2, 1, PALETTE.ink);
  px(ctx, x0, y0 + 1, 1, bh - 2, PALETTE.ink);
  px(ctx, x0 + bw - 1, y0 + 1, 1, bh - 2, PALETTE.ink);

  // Parchment interior + bottom shading line
  px(ctx, x0 + 1, y0 + 1, bw - 2, bh - 2, PALETTE.parchment);
  px(ctx, x0 + 1, y0 + bh - 2, bw - 2, 1, PALETTE.parchmentShade);

  // Pixel speech tail pointing downward
  const tx = Math.round(centerX);
  px(ctx, tx - 1, y0 + bh - 1, 3, 1, PALETTE.parchmentShade);
  px(ctx, tx - 1, y0 + bh, 1, 1, PALETTE.ink);
  px(ctx, tx + 1, y0 + bh, 1, 1, PALETTE.ink);
  px(ctx, tx, y0 + bh, 1, 1, PALETTE.parchmentShade);
  px(ctx, tx, y0 + bh + 1, 1, 1, PALETTE.ink);

  // Draw crisp 1x1 pixel icon centered inside bubble
  const ix = x0 + padX;
  const iy = y0 + padY;
  for (let row = 0; row < iconH; row += 1) {
    const line = bitmap[row];
    for (let col = 0; col < iconW; col += 1) {
      const ch = line[col];
      const color = BITMAP_COLOR_MAP[ch];
      if (color) {
        px(ctx, ix + col, iy + row, 1, 1, color);
      }
    }
  }
}

export function emoteForActionAndMood(
  action: DogAction | null,
  mood: string,
): EmoteKind | null {
  if (action === "pet") return "heart";
  if (action === "give_treat") return mood === "watchful_space" ? "alert" : "biscuit";
  if (action === "command_stay") return mood === "scrounging_crates" ? "mischief" : "star";
  if (action === "check_crates") return "sleep";
  if (mood === "scrounging_crates") return "mischief";
  if (mood === "watchful_space") return "alert";
  return null;
}
