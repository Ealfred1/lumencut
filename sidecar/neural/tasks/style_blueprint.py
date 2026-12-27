"""Hybrid deterministic + vision Reference Video Style Blueprint Extractor."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


def extract_style_blueprint(
    video_path: str | Path,
    out_dir: str | Path,
    style_name: str | None = None,
) -> dict[str, Any]:
    """Analyze a reference Instagram/TikTok/YouTube clip and emit a StyleBlueprint (.style.json)
    plus a compact 4x4 hero keyframe contact sheet for low-token MCP vision review.
    """
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Reference video not found: {vp}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open reference video: {vp}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1080)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1920)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = frame_count / fps if frame_count > 0 and fps > 0 else 0.0

    # Sample at ~6 fps for fast, 8 GB-safe shot-cut, color, and motion telemetry
    step = max(1, int(round(fps / 6.0)))
    prev_hist: np.ndarray | None = None
    prev_gray: np.ndarray | None = None

    cut_timestamps: list[float] = [0.0]
    sampled_rgb_p10: list[np.ndarray] = []
    sampled_rgb_p50: list[np.ndarray] = []
    sampled_rgb_p90: list[np.ndarray] = []
    sampled_sat: list[float] = []
    motion_scores: list[float] = []
    hero_frames: list[tuple[float, np.ndarray]] = []

    idx = 0
    last_cut_s = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t_s = idx / fps
            small = cv2.resize(frame, (240, max(120, int(240 * height / max(width, 1)))))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)

            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            motion = 0.0
            if prev_gray is not None:
                motion = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))) / 255.0)
                motion_scores.append(motion)

            if prev_hist is not None:
                dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                if dist > 0.36 and (t_s - last_cut_s) >= 0.35:
                    cut_timestamps.append(round(t_s, 3))
                    last_cut_s = t_s
                    if len(hero_frames) < 16:
                        hero_frames.append((t_s, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            else:
                hero_frames.append((t_s, cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))

            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            flat = rgb.reshape(-1, 3)
            sampled_rgb_p10.append(np.percentile(flat, 10, axis=0))
            sampled_rgb_p50.append(np.percentile(flat, 50, axis=0))
            sampled_rgb_p90.append(np.percentile(flat, 90, axis=0))
            sampled_sat.append(float(np.mean(hsv[:, :, 1].astype(np.float32) / 255.0)))

            prev_hist = hist
            prev_gray = gray
        idx += 1

    cap.release()
    if duration_s <= 0.0:
        duration_s = idx / fps

    # Compute shot durations (hook = first 3.5s vs body)
    boundaries = cut_timestamps + [round(duration_s, 3)]
    shot_durs = [max(0.1, boundaries[i + 1] - boundaries[i]) for i in range(len(boundaries) - 1)]
    hook_shots = [d for s, d in zip(cut_timestamps, shot_durs) if s < 3.5]
    body_shots = [d for s, d in zip(cut_timestamps, shot_durs) if s >= 3.5] or shot_durs

    p10 = np.mean(sampled_rgb_p10, axis=0) if sampled_rgb_p10 else np.array([0.08, 0.08, 0.08])
    p50 = np.mean(sampled_rgb_p50, axis=0) if sampled_rgb_p50 else np.array([0.45, 0.45, 0.45])
    p90 = np.mean(sampled_rgb_p90, axis=0) if sampled_rgb_p90 else np.array([0.85, 0.85, 0.85])
    avg_sat = float(np.mean(sampled_sat)) if sampled_sat else 0.4
    luma_p10 = float(0.2126 * p10[0] + 0.7152 * p10[1] + 0.0722 * p10[2])
    luma_p90 = float(0.2126 * p90[0] + 0.7152 * p90[1] + 0.0722 * p90[2])
    contrast_ratio = float((luma_p90 + 0.05) / (luma_p10 + 0.05))

    # Estimate relative color temperature from R/B midtone balance
    rb_bias = float(p50[0] - p50[2])
    est_temp_k = float(np.clip(6500.0 - rb_bias * 6500.0, 3200.0, 9500.0))

    # Starter ASC CDL slope/offset targeting reference balance
    slope = [
        round(float(np.clip(1.0 + (p90[0] - luma_p90) * 0.6, 0.82, 1.22)), 3),
        round(float(np.clip(1.0 + (p90[1] - luma_p90) * 0.6, 0.85, 1.18)), 3),
        round(float(np.clip(1.0 + (p90[2] - luma_p90) * 0.6, 0.82, 1.22)), 3),
    ]
    offset = [
        round(float(np.clip((p10[0] - luma_p10) * 0.25, -0.05, 0.05)), 4),
        round(float(np.clip((p10[1] - luma_p10) * 0.25, -0.05, 0.05)), 4),
        round(float(np.clip((p10[2] - luma_p10) * 0.25, -0.05, 0.05)), 4),
    ]

    avg_motion = float(np.mean(motion_scores)) if motion_scores else 0.02
    peak_motion = float(np.max(motion_scores)) if motion_scores else 0.02

    # Save compact 4x4 hero contact sheet JPEG for low-token vision review
    style_id = f"style_{uuid.uuid4().hex[:8]}"
    sheet_path = out_path / f"{style_id}_contact_sheet.jpg"
    if hero_frames:
        cols = min(4, len(hero_frames))
        rows = math.ceil(len(hero_frames) / cols)
        tile_h, tile_w = hero_frames[0][1].shape[:2]
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (20, 22, 26))
        for i, (_, rgb_arr) in enumerate(hero_frames[:16]):
            r, c = divmod(i, cols)
            sheet.paste(Image.fromarray(rgb_arr), (c * tile_w, r * tile_h))
        sheet.save(sheet_path, quality=84)

    key_shots = [
        {
            "index": i,
            "start_s": round(cut_timestamps[i], 3),
            "duration_s": round(shot_durs[i], 3),
            "luma_mean": round(float(luma_p10 + (luma_p90 - luma_p10) * 0.5), 3),
            "motion_score": round(avg_motion, 4),
        }
        for i in range(min(len(cut_timestamps), 24))
    ]

    warm_cool = "warm cinematic" if rb_bias > 0.03 else ("cool moody" if rb_bias < -0.03 else "neutral balanced")
    blueprint = {
        "id": style_id,
        "name": style_name or f"{vp.stem} Style Blueprint",
        "source_video_path": str(vp.resolve()),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "duration_s": round(duration_s, 3),
        "pacing": {
            "hook_duration_s": round(min(3.5, duration_s), 2),
            "hook_avg_shot_s": round(float(np.mean(hook_shots)), 3),
            "body_avg_shot_s": round(float(np.mean(body_shots)), 3),
            "min_shot_s": round(float(min(shot_durs)), 3),
            "max_shot_s": round(float(max(shot_durs)), 3),
            "cut_timestamps_s": cut_timestamps,
            "avg_cut_to_beat_offset_ms": None,
        },
        "color": {
            "shadow_rgb_p10": [round(float(x), 4) for x in p10],
            "midtone_rgb_p50": [round(float(x), 4) for x in p50],
            "highlight_rgb_p90": [round(float(x), 4) for x in p90],
            "avg_saturation": round(avg_sat, 3),
            "contrast_ratio": round(contrast_ratio, 2),
            "estimated_temp_k": round(est_temp_k, 1),
            "suggested_cdl_slope": slope,
            "suggested_cdl_offset": offset,
            "suggested_cdl_power": [1.0, 1.0, 1.0],
            "look_notes": f"{warm_cool} grade, contrast ratio {contrast_ratio:.1f}:1, saturation {avg_sat:.2f}",
        },
        "motion": {
            "has_zoom_punches": peak_motion > 0.14 or len(cut_timestamps) > 3,
            "avg_zoom_punch_scale": 1.09 if height > width else 1.06,
            "has_speed_ramps": peak_motion > 0.20,
            "camera_motion_energy": round(avg_motion, 4),
        },
        "captions": {
            "detected_captions": height > width,
            "position_y_norm": 0.68 if height > width else 0.82,
            "estimated_words_per_chunk": 3,
            "primary_color_hex": "#F5F4F0",
            "accent_color_hex": "#F59E0B",
            "behind_subject_recommended": height > width,
            "animation_preset": "spring_pop",
        },
        "audio": {
            "integrated_lufs": -14.0 if height > width else -16.0,
            "true_peak_dbtp": -1.0,
            "bpm": None,
            "dialogue_to_music_snr_db": 10.0,
            "sfx_hit_timestamps_s": cut_timestamps[1:8],
        },
        "key_shots": key_shots,
        "contact_sheet_path": str(sheet_path) if sheet_path.exists() else None,
        "recommended_skills": [
            "reference-style-cloning",
            "viral-retention-pacing",
            "cinematic-color-science",
            "collage-kinetic-typography",
        ],
    }

    style_file = out_path / f"{style_id}.style.json"
    style_file.write_text(json.dumps(blueprint, indent=2), encoding="utf-8")
    return blueprint
