"""Viral Edit Brain Stage 2: Extract structured `.edit_blueprint.json` DNA from any video
and upsert into `~/.lumencut/rag/blueprints.db` with 64-dim hybrid embeddings matching `rag.rs`.
"""

from __future__ import annotations
import json
import math
import sqlite3
import subprocess
import uuid
import wave
from pathlib import Path
import numpy as np


def _embed_64(text: str, bpm: float, energy: float, shot_count: int) -> list[float]:
    vec = [0.0] * 64
    for tok in "".join(c if c.isalnum() else " " for c in text.lower()).split():
        h = 14695981039346656037
        for b in tok.encode("utf-8"):
            h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        idx = h % 48
        vec[idx] += 1.2 if ((h >> 8) & 1) == 0 else -1.2
        raw = tok.encode("utf-8")
        if len(raw) >= 3:
            for i in range(len(raw) - 2):
                g = 2166136261
                for b in raw[i : i + 3]:
                    g = ((g ^ b) * 16777619) & 0xFFFFFFFF
                gi = g % 48
                vec[gi] += 0.45 if ((g >> 7) & 1) == 0 else -0.45
    vec[48] = min(max(bpm / 160.0, 0.0), 1.5)
    vec[49] = min(max(energy / 10.0, 0.0), 1.0)
    vec[50] = min(max(shot_count / 20.0, 0.0), 1.5)
    vec[51] = 1.0 if bpm >= 118.0 else 0.2
    vec[52] = 1.0 if energy >= 7.0 else 0.2
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 1e-6:
        vec = [round(v / norm, 6) for v in vec]
    return vec


def extract_edit_blueprint(
    video_path: str,
    niche_tags: list[str] | None = None,
    source_sha256: str = "",
) -> dict:
    p = Path(video_path)
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(p)],
        text=True,
    )
    info = json.loads(raw)
    vst = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    ast = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    w, h = int(vst.get("width", 1080)), int(vst.get("height", 1920))
    dur = max(float(info.get("format", {}).get("duration", 10.0) or 10.0), 1.0)
    aspect = "9:16" if h > w * 1.2 else ("16:9" if w > h * 1.2 else "1:1")

    # 1. Scene-cut detection via FFmpeg `select='gt(scene,0.28)'`
    sc_out = subprocess.run(
        [
            "ffmpeg", "-v", "info", "-i", str(p),
            "-vf", "select='gt(scene,0.28)',showinfo", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
    )
    cuts = [0.0]
    for line in sc_out.stderr.splitlines():
        if "pts_time:" in line:
            try:
                t = float(line.split("pts_time:")[1].split()[0])
                if t - cuts[-1] >= 0.35 and t < dur - 0.25:
                    cuts.append(round(t, 3))
            except Exception:
                pass
    cuts.append(round(dur, 3))

    # 2. Audio BPM & drop estimation
    bpm = 120.0
    drops: list[float] = []
    if ast is not None:
        wav_tmp = p.with_suffix(".bp_tmp.wav")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(p), "-vn", "-ar", "22050", "-ac", "1", str(wav_tmp)],
                check=True,
            )
            with wave.open(str(wav_tmp), "rb") as wf:
                arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            hop = 512
            nf = len(arr) // hop
            if nf > 16:
                rms = np.array([float(np.sqrt(np.mean(arr[i * hop : (i + 1) * hop] ** 2))) for i in range(nf)])
                onset = np.maximum(np.diff(rms, prepend=rms[0]), 0.0)
                ac = np.correlate(onset - onset.mean(), onset - onset.mean(), mode="full")[len(onset) - 1 :]
                sr_env = 22050.0 / hop
                min_lag = int(sr_env * 60.0 / 165.0)
                max_lag = min(len(ac) - 1, int(sr_env * 60.0 / 75.0))
                if max_lag > min_lag:
                    best_lag = min_lag + int(np.argmax(ac[min_lag:max_lag]))
                    bpm = round(60.0 * sr_env / max(best_lag, 1), 1)
                # Detect biggest energy jump as primary drop timestamp
                jump_idx = int(np.argmax(onset))
                drops = [round(jump_idx / sr_env, 2)]
        except Exception:
            pass
        finally:
            wav_tmp.unlink(missing_ok=True)

    # 3. Color DNA from sampled RGB frame statistics
    raw_rgb = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", str(p), "-vf", "fps=1,scale=160:-2", "-frames:v", "6", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    )
    arr_rgb = np.frombuffer(raw_rgb, dtype=np.uint8).astype(np.float32) / 255.0
    if len(arr_rgb) >= 300:
        px = arr_rgb.reshape(-1, 3)
        luma = px @ np.array([0.2126, 0.7152, 0.0722])
        p10, p90 = float(np.percentile(luma, 10)), float(np.percentile(luma, 90))
        contrast_ratio = round(max(1.5, min(12.0, (p90 + 0.05) / (p10 + 0.05))), 2)
        rb_diff = float(np.mean(px[:, 0] - px[:, 2]))
        est_temp = round(max(4200.0, min(8800.0, 6500.0 - rb_diff * 4500.0)), 0)
        sat = round(float(np.mean(np.max(px, axis=1) - np.min(px, axis=1)) * 2.2 + 0.65), 2)
    else:
        contrast_ratio, est_temp, sat = 5.0, 6400.0, 1.05

    shots = []
    avg_shot = dur / max(len(cuts) - 1, 1)
    energy = round(min(10.0, max(2.0, 11.5 - avg_shot * 1.4 + (1.0 if bpm >= 120 else 0.0))), 1)
    tr_cycle = ["cut", "zoom_punch", "whip_pan", "film_burn", "cut"]

    for i in range(len(cuts) - 1):
        d = round(cuts[i + 1] - cuts[i], 3)
        shots.append({
            "shot_index": i,
            "start_s": cuts[i],
            "duration_s": d,
            "camera_motion": "spring_zoom_punch" if (energy >= 7.5 and i % 2 == 1) else "handheld_drift",
            "speed_ramp_preset": "montage_drop_dip" if (energy >= 8.0 and d >= 1.2) else None,
            "transition_in": "cut" if i == 0 else (tr_cycle[i % len(tr_cycle)] if energy >= 7.0 else "cut"),
            "sfx_cue": "whoosh" if (i > 0 and energy >= 7.5) else None,
        })

    tags = list(dict.fromkeys((niche_tags or ["viral_reel"]) + ([p.stem.lower().replace("_", " ")])))
    title = f"{p.stem.replace('_', ' ')} ({bpm:.0f} BPM, {len(shots)} cuts)"
    bp_id = f"bp_{uuid.uuid4().hex[:10]}"

    return {
        "blueprint_id": bp_id,
        "source_sha256": source_sha256,
        "title": title,
        "niche_tags": tags,
        "energy_score": energy,
        "duration_s": round(dur, 3),
        "aspect_ratio": aspect,
        "hook_duration_s": shots[0]["duration_s"] if shots else 2.0,
        "audio_profile": {
            "bpm": bpm,
            "beat_sync_offset_ms": 10.0,
            "drop_timestamps_s": drops,
            "target_lufs": -14.0,
            "has_dialogue": energy < 7.5,
        },
        "pacing_timeline": shots,
        "color_dna": {
            "contrast_ratio": contrast_ratio,
            "shadow_lift": -0.022 if contrast_ratio > 5.0 else -0.010,
            "estimated_temp_k": est_temp,
            "avg_saturation": sat,
            "subject_bg_stop_delta": 0.35,
            "film_grain": 0.12,
            "halation": 0.10,
        },
        "caption_grammar": {
            "enabled": True,
            "words_per_chunk": 3 if energy >= 7.5 else 4,
            "y_safe_zone_pct": 0.78,
            "template_id": "kinetic-karaoke-captions",
            "accent_hex": "#E85A34",
        },
        "embedding": _embed_64(f"{title} {' '.join(tags)}", bpm, energy, len(shots)),
    }


def upsert_blueprint_sqlite(db_path: Path, bp: dict) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS edit_blueprints (
            blueprint_id TEXT PRIMARY KEY,
            source_sha256 TEXT,
            title TEXT NOT NULL,
            niche_tags TEXT NOT NULL,
            energy_score REAL NOT NULL,
            bpm REAL NOT NULL,
            shot_count INTEGER NOT NULL,
            duration_s REAL NOT NULL,
            aspect_ratio TEXT NOT NULL,
            embedding_json TEXT NOT NULL,
            blueprint_json TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );"""
    )
    conn.execute(
        """INSERT OR REPLACE INTO edit_blueprints
           (blueprint_id, source_sha256, title, niche_tags, energy_score, bpm, shot_count, duration_s, aspect_ratio, embedding_json, blueprint_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            bp["blueprint_id"],
            bp.get("source_sha256", ""),
            bp["title"],
            ",".join(bp["niche_tags"]),
            bp["energy_score"],
            bp["audio_profile"]["bpm"],
            len(bp["pacing_timeline"]),
            bp["duration_s"],
            bp["aspect_ratio"],
            json.dumps(bp["embedding"]),
            json.dumps(bp),
        ),
    )
    conn.commit()
    conn.close()
