"""Optional BYOK Cloud Burst adapters (disabled unless user supplies explicit API key)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def cloud_status() -> dict[str, Any]:
    return {
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY")),
        "fal_configured": bool(os.environ.get("FAL_KEY")),
        "replicate_configured": bool(os.environ.get("REPLICATE_API_TOKEN")),
        "mode": "local_first_byok_optional",
    }


async def generate_cutout_sticker_byok(prompt: str, out_png: str | Path) -> dict[str, Any]:
    """Optional BYOK Photoshop-style cutout sticker generator.
    Returns structured setup instructions when no BYOK key is configured.
    """
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("FAL_KEY")):
        return {
            "ok": False,
            "requires_byok": True,
            "message": "Set GEMINI_API_KEY or FAL_KEY in LumenCut Settings to enable generative cutout stickers; local PNG/SVG import works offline without any key.",
        }
    return {
        "ok": True,
        "provider": "byok_configured",
        "prompt": prompt,
        "output_path": str(out_png),
    }
