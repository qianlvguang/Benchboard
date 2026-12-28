"""Deterministic 32x32 visual grid sizing and image encoding for Qwen3.8-Flash-Next."""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from typing import Any

QWEN38_PATCH_SIZE = 16
QWEN38_MERGE_SIZE = 2
QWEN38_GRID = QWEN38_PATCH_SIZE * QWEN38_MERGE_SIZE  # 32

VISION_TIERS: dict[str, dict[str, int]] = {
    "regular": {"max_pixels": 1344 * 1344, "max_tokens": 1764},
    "high_res": {"max_pixels": 2048 * 2048, "max_tokens": 4096},
}


def compute_qwen38_grid_size(
    width: int,
    height: int,
    max_pixels: int,
    min_pixels: int = QWEN38_GRID * QWEN38_GRID,
    grid: int = QWEN38_GRID,
) -> tuple[int, int, int]:
    """Compute resized (width, height, token_count) aligned to the equivalent 32x32 grid.

    For Qwen3.8-Flash-Next (patch_size=16, spatial_merge_size=2 -> grid=32):
    - 1344x1344 -> (1344, 1344, 1764)
    - 2048x2048 -> (2048, 2048, 4096)
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got ({width}, {height})")
    if grid <= 0:
        raise ValueError(f"Grid size must be positive, got {grid}")
    if max_pixels < grid * grid:
        raise ValueError(f"max_pixels ({max_pixels}) must be at least grid^2 ({grid * grid})")
    if min_pixels < grid * grid:
        min_pixels = grid * grid

    w_bar = max(grid, round(width / grid) * grid)
    h_bar = max(grid, round(height / grid) * grid)

    if w_bar * h_bar > max_pixels:
        beta = math.sqrt((width * height) / max_pixels)
        h_bar = max(grid, math.floor(height / beta / grid) * grid)
        w_bar = max(grid, math.floor(width / beta / grid) * grid)
    elif w_bar * h_bar < min_pixels:
        beta = math.sqrt(min_pixels / (width * height))
        h_bar = max(grid, math.ceil(height * beta / grid) * grid)
        w_bar = max(grid, math.ceil(width * beta / grid) * grid)

    # Guard against rounding overshoot above max_pixels.
    while w_bar * h_bar > max_pixels and (w_bar > grid or h_bar > grid):
        if w_bar >= h_bar and w_bar > grid:
            w_bar -= grid
        elif h_bar > grid:
            h_bar -= grid
        else:
            break

    token_count = (w_bar // grid) * (h_bar // grid)
    return w_bar, h_bar, token_count


def estimate_image_tokens(width: int, height: int, tier: str = "regular") -> int:
    """Estimate visual token count for an image under the specified vision tier."""
    if tier not in VISION_TIERS:
        valid = ", ".join(sorted(VISION_TIERS))
        raise ValueError(f"Unknown vision tier {tier!r}; expected one of: {valid}")
    max_pixels = VISION_TIERS[tier]["max_pixels"]
    _, _, tokens = compute_qwen38_grid_size(width, height, max_pixels=max_pixels)
    return tokens


def resize_image_to_base64(
    image_or_path: Any,
    tier: str = "regular",
    *,
    image_format: str = "PNG",
    max_pixels: int | None = None,
    min_pixels: int = QWEN38_GRID * QWEN38_GRID,
    grid: int = QWEN38_GRID,
) -> tuple[str, tuple[int, int, int]]:
    """Resize an image to the Qwen3.8 32x32 grid and return (base64_str, (w, h, tokens)).

    Requires optional Pillow (PIL) dependency. Raises a clear ImportError if missing.
    """
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Pillow (PIL) is required for resize_image_to_base64. "
            "Install it with: pip install Pillow"
        ) from exc

    if max_pixels is None:
        if tier not in VISION_TIERS:
            valid = ", ".join(sorted(VISION_TIERS))
            raise ValueError(f"Unknown vision tier {tier!r}; expected one of: {valid}")
        max_pixels = VISION_TIERS[tier]["max_pixels"]

    close_after = False
    if isinstance(image_or_path, (str, Path)):
        img = Image.open(image_or_path)
        close_after = True
    elif isinstance(image_or_path, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_or_path))
        close_after = True
    else:
        img = image_or_path

    try:
        rgb = img.convert("RGB")
        target_w, target_h, tokens = compute_qwen38_grid_size(
            rgb.width, rgb.height, max_pixels=max_pixels, min_pixels=min_pixels, grid=grid
        )
        if (target_w, target_h) != (rgb.width, rgb.height):
            resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
            rgb = rgb.resize((target_w, target_h), resample=resample)
        buf = io.BytesIO()
        rgb.save(buf, format=image_format)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return encoded, (target_w, target_h, tokens)
    finally:
        if close_after:
            img.close()
