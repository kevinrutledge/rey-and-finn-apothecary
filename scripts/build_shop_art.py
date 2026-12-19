"""Deterministic 16-bit pixel-art cleanup pipeline for Rey & Finn's Apothecary.

Converts a high-resolution shop-floor composite into a crisp, mixel-free 480x270
lossless indexed PNG-8 asset via:
1. Tight-mask compositing (preserving clean architectural props without tile bleed)
2. Unified warm dark-ink floor and subtle hearth rim-lighting integration
3. Contrast-aware PixelOE-style cell downsampling (preserving 1px outlines and glints)
4. Chroma-weighted Oklab perceptual quantization (<= 64 colors, fixed seed)
5. Protected 4-neighbor orphan despeckle and deterministic PNG-8 export

Usage (uses Pillow via uv without adding Pillow to runtime dependencies):
    uv run --with pillow python scripts/build_shop_art.py \\
        --room <round3_room.jpg> \\
        --rey-tile <rey_refined.jpg> \\
        --finn-tile <finn_refined.jpg> \\
        --out frontend/public/art/shop-floor.png
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFilter
from scipy.cluster.vq import kmeans2

TARGET_WIDTH = 480
TARGET_HEIGHT = 270
TARGET_COLORS = 64
FIXED_SEED = 42

# Unified warm apothecary iron-gall ink floor so foreground sprites match room outlines.
INK_FLOOR_RGB = np.array([30.0, 21.0, 16.0], dtype=np.float64)


def srgb_to_oklab(rgb_u8: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Convert sRGB [0, 255] array (..., 3) to Björn Ottosson Oklab (L, a, b)."""
    srgb = rgb_u8.astype(np.float64) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]

    l_cone = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_cone = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_cone = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_c = np.cbrt(np.maximum(l_cone, 0.0))
    m_c = np.cbrt(np.maximum(m_cone, 0.0))
    s_c = np.cbrt(np.maximum(s_cone, 0.0))

    big_l = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_ch = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack([big_l, a, b_ch], axis=-1)


def oklab_to_srgb(lab: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Convert Oklab (..., 3) back to clamped sRGB uint8."""
    big_l, a, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    l_c = big_l + 0.3963377774 * a + 0.2158037573 * b_ch
    m_c = big_l - 0.1055613458 * a - 0.0638541728 * b_ch
    s_c = big_l - 0.0894841775 * a - 1.2914855480 * b_ch

    l_cone = l_c**3
    m_cone = m_c**3
    s_cone = s_c**3

    r = +4.0767416621 * l_cone - 3.3077115913 * m_cone + 0.2309699292 * s_cone
    g = -1.2684380046 * l_cone + 2.6097574011 * m_cone - 0.3413193965 * s_cone
    b = -0.0041960863 * l_cone - 0.7034186147 * m_cone + 1.7076147010 * s_cone

    lin = np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def composite_clean_master(room_path: Path, rey_tile_path: Path, finn_tile_path: Path) -> Image.Image:
    """Composite refined Rey & Finn tiles onto the room using tight masks that exclude props."""
    room = Image.open(room_path).convert("RGB")
    rey_edit = Image.open(rey_tile_path).convert("RGB").resize((280, 280), Image.Resampling.LANCZOS)
    finn_edit = Image.open(finn_tile_path).convert("RGB").resize((280, 280), Image.Resampling.LANCZOS)

    # Tight dual-ellipse mask for Rey (head + body/bed) leaving the upper-left crates 100% untouched.
    rey_mask = Image.new("L", (280, 280), 0)
    rey_draw = ImageDraw.Draw(rey_mask)
    rey_draw.ellipse([166, 82, 266, 168], fill=255)
    rey_draw.ellipse([54, 148, 270, 266], fill=255)
    rey_mask = rey_mask.filter(ImageFilter.GaussianBlur(radius=6))

    # Tight mask for Finn's head, shorter ears, body, and plaid bed interior.
    finn_mask = Image.new("L", (280, 280), 0)
    finn_draw = ImageDraw.Draw(finn_mask)
    finn_draw.ellipse([36, 66, 268, 236], fill=255)
    finn_mask = finn_mask.filter(ImageFilter.GaussianBlur(radius=6))

    comp = room.copy()
    comp.paste(rey_edit, (80, 476), rey_mask)
    comp.paste(finn_edit, (750, 476), finn_mask)
    return comp


def harmonize_lighting_and_ink_floor(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Unify dark ink floor across sprites/room and add subtle hearth rim-light on Finn's right edge."""
    arr = rgb.astype(np.float64)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    # Smoothly lift near-black pixels (primarily Rey's dapple shadows) toward warm umber #1e1510.
    lift_weight = np.clip((30.0 - lum) / 30.0, 0.0, 1.0)[..., None] ** 1.4
    arr = arr * (1.0 - 0.65 * lift_weight) + INK_FLOOR_RGB * (0.65 * lift_weight)

    # Subtle warm hearth rim-light on Finn's fire-facing right flank and plaid bed right bolster.
    # Fireplace sits right of x=1040; Finn + bed span x=790..1025, y=545..705.
    roi = arr[545:705, 810:1025]
    roi_lum = 0.299 * roi[..., 0] + 0.587 * roi[..., 1] + 0.114 * roi[..., 2]
    # Horizontal gradient detects right-facing contours stepping down into darker outline/background.
    dx = np.zeros_like(roi_lum)
    dx[:, :-2] = roi_lum[:, :-2] - roi_lum[:, 2:]
    x_ramp = np.linspace(0.0, 1.0, roi.shape[1])[None, :] ** 1.8
    # Focus warmth on mid/highlight right-facing contours (avoid brightening deep floor shadows).
    rim = np.clip(dx / 40.0, 0.0, 1.0) * x_ramp * (roi_lum > 45.0)
    warm_glow = np.stack([rim * 34.0, rim * 20.0, rim * 6.0], axis=-1)
    # Gentle ambient bounce from fireplace onto Finn's right side.
    bounce = (x_ramp * 0.65 * np.clip((roi_lum - 38.0) / 80.0, 0.0, 1.0))[..., None]
    bounce_rgb = bounce * np.array([14.0, 7.0, 1.0], dtype=np.float64)
    arr[545:705, 810:1025] = np.clip(roi + warm_glow + bounce_rgb, 0.0, 255.0)

    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def contrast_aware_downsample(
    rgb: NDArray[np.uint8],
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
) -> NDArray[np.uint8]:
    """PixelOE-style cell sampling: preserves 1px dark ink lines and bright glints with zero averaging."""
    src_h, src_w, _ = rgb.shape
    y_edges = np.round(np.linspace(0, src_h, target_h + 1)).astype(np.int64)
    x_edges = np.round(np.linspace(0, src_w, target_w + 1)).astype(np.int64)
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    out = np.empty((target_h, target_w, 3), dtype=np.uint8)
    for ty in range(target_h):
        y0, y1 = int(y_edges[ty]), max(int(y_edges[ty + 1]), int(y_edges[ty]) + 1)
        for tx in range(target_w):
            x0, x1 = int(x_edges[tx]), max(int(x_edges[tx + 1]), int(x_edges[tx]) + 1)
            patch = rgb[y0:y1, x0:x1].reshape(-1, 3)
            p_lum = lum[y0:y1, x0:x1].reshape(-1)

            med = float(np.median(p_lum))
            min_idx = int(np.argmin(p_lum))
            max_idx = int(np.argmax(p_lum))
            min_val = float(p_lum[min_idx])
            max_val = float(p_lum[max_idx])

            if (med - min_val) > 26.0 and min_val < 76.0:
                out[ty, tx] = patch[min_idx]
            elif (max_val - med) > 42.0 and max_val > 185.0:
                out[ty, tx] = patch[max_idx]
            else:
                med_idx = int(np.argmin(np.abs(p_lum - med)))
                out[ty, tx] = patch[med_idx]
    return out


def refine_dog_eye_gloss(grid: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Tone down stark white eye specular pixels to a subtle warm chestnut-brown gloss (zero sclera look)."""
    out = grid.copy()
    # Soft warm-amber gloss (lum ~120 instead of stark lum 217-239 white) keeps dark eyes alive without white sclera.
    soft_gloss = np.array([148, 116, 88], dtype=np.uint8)
    for gx, gy in ((106, 211), (114, 210), (300, 204), (308, 204)):
        out[gy, gx] = soft_gloss
    return out


def quantize_oklab_chroma_weighted(
    grid: NDArray[np.uint8],
    k_colors: int = TARGET_COLORS,
    seed: int = FIXED_SEED,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], float, float]:
    """Stratified Oklab quantization reserving dedicated jewel-tone clusters for all 4 potion hues."""
    h, w, _ = grid.shape
    lab = srgb_to_oklab(grid).reshape(-1, 3)
    chroma = np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2)
    rng = np.random.default_rng(seed)

    # Stratified vivid-hue reservation so tiny sapphire/amethyst/emerald/ruby flasks never wash to gray.
    # Allocate 4 slots each to cool-blue/purple (b < -0.02), green (a < -0.02), crimson/red (a > 0.06),
    # and warm flame/gold (b > 0.08 & L > 0.55) -> 16 jewel/flame colors + 48 base room/dog colors = 64.
    vivid_buckets = [
        (lab[:, 2] < -0.025) & (chroma > 0.04),                    # Sapphire blue & amethyst purple flasks
        (lab[:, 1] < -0.025) & (chroma > 0.045),                   # Emerald green flasks & herbs
        (lab[:, 1] > 0.065) & (lab[:, 2] < 0.075) & (chroma > 0.07),  # Ruby crimson flasks
        (lab[:, 2] > 0.085) & (lab[:, 0] > 0.52),                  # Hearth flame & brass highlights
    ]
    reserved_list: list[NDArray[np.float64]] = []
    for mask in vivid_buckets:
        pts = lab[mask]
        if len(pts) >= 4:
            sub_k = min(4, len(pts))
            idx = rng.choice(len(pts), size=min(4_000, len(pts)), replace=True)
            c_sub, _ = kmeans2(pts[idx], sub_k, iter=35, minit="++", rng=rng)
            reserved_list.append(c_sub)

    reserved = np.vstack(reserved_list) if reserved_list else np.empty((0, 3), dtype=np.float64)
    base_k = max(8, k_colors - len(reserved))

    weights = 1.0 + 3.0 * chroma + 2.0 * (lab[:, 0] < 0.26)
    probs = weights / weights.sum()
    sample_idx = rng.choice(len(lab), size=min(36_000, len(lab)), replace=True, p=probs)
    base_centroids, _ = kmeans2(lab[sample_idx], base_k, iter=40, minit="++", rng=rng)

    centroids = np.vstack([base_centroids, reserved])[:k_colors]

    # Sort centroids by Oklab lightness and lock darkest centroid to unified warm ink #1e1510.
    order = np.argsort(centroids[:, 0])
    centroids = centroids[order]
    ink_lab = srgb_to_oklab(INK_FLOOR_RGB.astype(np.uint8).reshape(1, 1, 3)).reshape(3)
    centroids[0] = ink_lab

    # Assign every pixel to nearest Oklab centroid in chunks to stay memory-lean.
    indices = np.empty(len(lab), dtype=np.uint8)
    dists = np.empty(len(lab), dtype=np.float64)
    chunk = 16_384
    for start in range(0, len(lab), chunk):
        sub = lab[start : start + chunk]
        diff = sub[:, None, :] - centroids[None, :, :]
        sq = np.sum(diff * diff, axis=-1)
        best = np.argmin(sq, axis=1)
        indices[start : start + chunk] = best.astype(np.uint8)
        dists[start : start + chunk] = np.sqrt(sq[np.arange(len(sub)), best])

    palette_rgb = oklab_to_srgb(centroids)
    return (
        indices.reshape(h, w),
        palette_rgb,
        float(np.median(dists)),
        float(np.percentile(dists, 95)),
    )


def despeckle_orphans(
    indices: NDArray[np.uint8],
    palette_rgb: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Remove lone 1px confetti pixels while protecting ink outlines, glints, and vivid potions."""
    out = indices.copy()
    pal_lab = srgb_to_oklab(palette_rgb.reshape(-1, 1, 3)).reshape(-1, 3)
    pal_l = pal_lab[:, 0]
    pal_chroma = np.sqrt(pal_lab[:, 1] ** 2 + pal_lab[:, 2] ** 2)

    h, w = indices.shape
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            c = int(indices[y, x])
            # Protect dark outlines, bright highlights/eye glints, and vivid alchemical liquids.
            if pal_l[c] < 0.24 or pal_l[c] > 0.76 or pal_chroma[c] > 0.12:
                continue
            neighbors = (
                int(indices[y - 1, x]),
                int(indices[y + 1, x]),
                int(indices[y, x - 1]),
                int(indices[y, x + 1]),
            )
            if c in neighbors:
                continue
            # Pick most common neighbor, only replacing if perceptually close.
            mode_n = max(set(neighbors), key=neighbors.count)
            delta = float(np.linalg.norm(pal_lab[c] - pal_lab[mode_n]))
            if delta < 0.10:
                out[y, x] = mode_n
    return out


def export_indexed_png(
    indices: NDArray[np.uint8],
    palette_rgb: NDArray[np.uint8],
    out_path: Path,
) -> None:
    """Write a lossless indexed PNG-8 file with an exact trimmed PLTE table (no unused padding)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(indices, mode="P")
    img.putpalette(palette_rgb.reshape(-1).tolist())
    img.save(out_path, format="PNG", optimize=True, compress_level=9)


def verify_art_metrics(png_path: Path) -> dict[str, float | int | str]:
    """Compute forensic quality metrics on the exported PNG-8."""
    im = Image.open(png_path)
    rgb = np.asarray(im.convert("RGB"))
    h, w, _ = rgb.shape
    unique_colors = len(np.unique(rgb.reshape(-1, 3), axis=0))
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    # Regions scaled to 480x270: Rey (x=43..136, y=196..266), Finn (x=280..372, y=196..252), room.
    rey_p05 = float(np.percentile(lum[196:266, 43:136], 0.5))
    finn_p05 = float(np.percentile(lum[196:252, 280:372], 0.5))
    bg_p05 = float(np.percentile(lum[30:180, 100:440], 0.5))
    spread = max(rey_p05, finn_p05, bg_p05) - min(rey_p05, finn_p05, bg_p05)
    sha256 = hashlib.sha256(png_path.read_bytes()).hexdigest()

    return {
        "mode": im.mode,
        "width": w,
        "height": h,
        "bytes": png_path.stat().st_size,
        "unique_colors": unique_colors,
        "rey_p05": round(rey_p05, 2),
        "finn_p05": round(finn_p05, 2),
        "bg_p05": round(bg_p05, 2),
        "black_floor_spread": round(spread, 2),
        "sha256": sha256,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build crisp 480x270 lossless PNG-8 apothecary scene.")
    parser.add_argument("--room", type=Path, required=True)
    parser.add_argument("--rey-tile", type=Path, required=True)
    parser.add_argument("--finn-tile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--colors", type=int, default=TARGET_COLORS)
    args = parser.parse_args()

    master = composite_clean_master(args.room, args.rey_tile, args.finn_tile)
    harmonized = harmonize_lighting_and_ink_floor(np.asarray(master))
    grid = contrast_aware_downsample(harmonized, TARGET_WIDTH, TARGET_HEIGHT)
    grid = refine_dog_eye_gloss(grid)
    indices, palette_rgb, med_de, p95_de = quantize_oklab_chroma_weighted(grid, k_colors=args.colors)
    cleaned = despeckle_orphans(indices, palette_rgb)
    export_indexed_png(cleaned, palette_rgb, args.out)

    stats = verify_art_metrics(args.out)
    print(f"Exported {args.out}: {stats['width']}x{stats['height']} mode={stats['mode']}")
    print(
        f"Size: {stats['bytes']} bytes ({int(stats['bytes']) / 1024:.1f} KB), "
        f"unique_colors={stats['unique_colors']}, Oklab dE median={med_de:.4f} p95={p95_de:.4f}"
    )
    print(
        f"Black floor p0.5: rey={stats['rey_p05']} finn={stats['finn_p05']} "
        f"bg={stats['bg_p05']} (spread={stats['black_floor_spread']})"
    )
    print(f"SHA-256: {stats['sha256']}")


if __name__ == "__main__":
    main()
