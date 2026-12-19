"""Deterministic forensic quality gate for the shop-floor pixel-art asset.

Parses PNG chunks with stdlib struct + zlib + numpy (zero Pillow runtime dependency)
to guarantee lossless indexed PNG-8 encoding, locked 480x270 native grid, strict
<=64 color palette, lean file size, and unified black floor across Rey, Finn, and room.
"""

import struct
import zlib
from pathlib import Path

import numpy as np

ART_DIR = Path(__file__).resolve().parents[1] / "frontend" / "public" / "art"
SHOP_PNG = ART_DIR / "shop-floor.png"
LEGACY_LOSSY_WEBP = ART_DIR / "shop-floor.webp"


def decode_indexed_png(path: Path) -> tuple[int, int, int, np.ndarray, np.ndarray]:
    """Decode a non-interlaced indexed PNG-8 (color_type=3) into (w, h, color_type, palette_rgb, rgb_img)."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", "Asset is not a valid PNG file"

    pos = 8
    width = height = bit_depth = color_type = 0
    plte_bytes = b""
    idat_parts: list[bytes] = []

    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        chunk_type = raw[pos + 4 : pos + 8]
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length

        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", data)
            assert bit_depth == 8, f"Expected 8-bit indexed PNG, got {bit_depth}-bit"
            assert interlace == 0, "Expected non-interlaced PNG"
        elif chunk_type == b"PLTE":
            plte_bytes = data
        elif chunk_type == b"IDAT":
            idat_parts.append(data)
        elif chunk_type == b"IEND":
            break

    palette = np.frombuffer(plte_bytes, dtype=np.uint8).reshape(-1, 3)
    decompressed = zlib.decompress(b"".join(idat_parts))

    # Reconstruct PNG scanlines (indexed 8-bit has bpp = 1).
    stride = width
    recon = np.zeros((height, width), dtype=np.uint8)
    for y in range(height):
        row_start = y * (stride + 1)
        filt = decompressed[row_start]
        row = np.frombuffer(decompressed[row_start + 1 : row_start + 1 + stride], dtype=np.uint8).copy()
        prev = recon[y - 1] if y > 0 else np.zeros(width, dtype=np.uint8)

        if filt == 0:
            recon[y] = row
        elif filt == 1:  # Sub
            acc = 0
            for x in range(width):
                acc = (acc + int(row[x])) & 0xFF
                recon[y, x] = acc
        elif filt == 2:  # Up
            recon[y] = (row.astype(np.int32) + prev.astype(np.int32)) & 0xFF
        elif filt == 3:  # Average
            for x in range(width):
                left = int(recon[y, x - 1]) if x > 0 else 0
                up = int(prev[x])
                recon[y, x] = (int(row[x]) + ((left + up) >> 1)) & 0xFF
        elif filt == 4:  # Paeth
            for x in range(width):
                a = int(recon[y, x - 1]) if x > 0 else 0
                b = int(prev[x])
                c = int(prev[x - 1]) if x > 0 else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[y, x] = (int(row[x]) + pr) & 0xFF
        else:
            raise AssertionError(f"Unsupported PNG filter type {filt}")

    rgb = palette[recon]
    return (width, height, color_type, palette, rgb)


def test_shop_floor_art_is_lossless_quantized_pixel_grid_with_unified_ink_floor() -> None:
    assert not LEGACY_LOSSY_WEBP.exists(), "Legacy lossy VP8 WebP asset should be removed"
    assert SHOP_PNG.exists(), "Expected lossless indexed PNG-8 shop-floor.png"
    assert SHOP_PNG.stat().st_size <= 80_000, f"Expected lean PNG-8 <= 80 KB, got {SHOP_PNG.stat().st_size}"

    width, height, color_type, palette, rgb = decode_indexed_png(SHOP_PNG)
    assert (width, height) == (480, 270)
    assert color_type == 3, f"Expected indexed PNG-8 (color_type=3), got {color_type}"
    assert len(palette) <= 64

    unique_rgb = np.unique(rgb.reshape(-1, 3), axis=0)
    assert len(unique_rgb) <= 64

    # Verify unified warm ink floor across Rey, Finn, and background (no pasted #000000 seam).
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    rey_p05 = float(np.percentile(lum[196:266, 43:136], 0.5))
    finn_p05 = float(np.percentile(lum[196:252, 280:372], 0.5))
    bg_p05 = float(np.percentile(lum[30:180, 100:440], 0.5))
    spread = max(rey_p05, finn_p05, bg_p05) - min(rey_p05, finn_p05, bg_p05)
    assert spread < 6.0, f"Black floor mismatch across regions: rey={rey_p05:.1f}, finn={finn_p05:.1f}, bg={bg_p05:.1f}"
