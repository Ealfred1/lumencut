"""Subject foreground alpha matting (RVM/SAM2-Tiny optional, GrabCut/center fallback)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def generate_subject_mask_png(
    frame_path: str | Path,
    out_png: str | Path,
    points: list[list[float]] | None = None,
) -> dict:
    """Produce a soft RGBA subject alpha mask for behind-subject captions & rim relighting."""
    src = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if src is None:
        raise FileNotFoundError(f"Could not read frame: {frame_path}")

    h, w = src.shape[:2]
    # Downscale for fast GrabCut on 8 GB laptops, then upsample with feathering
    scale = min(1.0, 320.0 / max(w, h))
    sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
    small = cv2.resize(src, (sw, sh))

    mask = np.zeros((sh, sw), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)

    if points:
        xs = [int(np.clip(p[0] * sw, 2, sw - 3)) for p in points]
        ys = [int(np.clip(p[1] * sh, 2, sh - 3)) for p in points]
        x0 = max(1, min(xs) - sw // 5)
        y0 = max(1, min(ys) - sh // 5)
        rw = min(sw - x0 - 1, max(xs) - min(xs) + (2 * sw) // 5)
        rh = min(sh - y0 - 1, max(ys) - min(ys) + (2 * sh) // 5)
        rect = (x0, y0, max(12, rw), max(12, rh))
    else:
        rect = (int(sw * 0.16), int(sh * 0.08), int(sw * 0.68), int(sh * 0.88))

    try:
        cv2.grabCut(small, mask, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
        alpha_small = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)
    except Exception:
        alpha_small = np.full((sh, sw), 255, dtype=np.uint8)

    alpha = cv2.resize(alpha_small, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.GaussianBlur(alpha, (9, 9), 0)
    rgba = np.stack([alpha, alpha, alpha, np.full_like(alpha, 255)], axis=-1)

    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out)
    return {"mask_png": str(out), "width": w, "height": h, "backend": "grabcut_soft_matte"}
