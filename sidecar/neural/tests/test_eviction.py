"""8 GB RAM eviction & Reference Style Blueprint extraction tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import cv2
import numpy as np

from eviction import current_rss_mb, governor
from tasks.depth_normals import generate_normal_depth_png
from tasks.matting import generate_subject_mask_png
from tasks.style_blueprint import extract_style_blueprint


def _make_synthetic_reference_video(path: Path) -> None:
    w, h, fps = 320, 568, 30
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    # Shot 1 (0..1.5s): warm amber portrait scene
    for i in range(45):
        frame = np.full((h, w, 3), (45, 78, 125), dtype=np.uint8)
        cv2.circle(frame, (w // 2, h // 2 - 20), 64 + (i % 5), (120, 155, 205), -1)
        writer.write(frame)
    # Shot 2 (1.5..3.0s): cool teal high-contrast scene (triggers shot cut)
    for i in range(45):
        frame = np.full((h, w, 3), (120, 90, 30), dtype=np.uint8)
        cv2.rectangle(frame, (50, 120), (270, 420), (210, 200, 170), -1)
        writer.write(frame)
    writer.release()


def test_eviction_and_style_blueprint_and_relight_maps(tmp_path: Path) -> None:
    ref_vid = tmp_path / "ref_reel.mp4"
    _make_synthetic_reference_video(ref_vid)

    async def _run_pipeline() -> dict:
        async with governor.acquire_stage("style_blueprint"):
            bp = extract_style_blueprint(ref_vid, tmp_path / "styles", "Viral Demo")
        assert governor.eviction_count >= 1
        assert current_rss_mb() < 2400.0

        # Extract a frame and run depth-normals + subject matte sequentially
        frame_png = tmp_path / "hero.png"
        cap = cv2.VideoCapture(str(ref_vid))
        ok, frame = cap.read()
        cap.release()
        assert ok
        cv2.imwrite(str(frame_png), frame)

        async with governor.acquire_stage("depth_normals"):
            nd = generate_normal_depth_png(frame_png, tmp_path / "normals.png")
        assert Path(nd["normal_depth_png"]).exists()

        async with governor.acquire_stage("subject_mask"):
            mk = generate_subject_mask_png(frame_png, tmp_path / "mask.png")
        assert Path(mk["mask_png"]).exists()

        assert current_rss_mb() < 2400.0
        return bp

    bp = asyncio.run(_run_pipeline())
    assert len(bp["pacing"]["cut_timestamps_s"]) >= 2
    assert Path(bp["contact_sheet_path"]).exists()
    assert bp["color"]["contrast_ratio"] > 1.0
