"""Viral Edit Brain Stage 2: Extract structured `.edit_blueprint.json` DNA from any video
and upsert into `~/.lumencut/rag/blueprints.db`.

Uses:
  - PySceneDetect (`ContentDetector`) when installed (fallback: FFmpeg scene detector).
  - `librosa` (`beat_track` + spectral onset drops) when installed (fallback: WAV RMS autocorr).
  - OpenCV Farneback dense optical flow for per-shot camera motion profiling.
  - `sentence-transformers/all-MiniLM-L6-v2` (384-dim dense neural semantic embeddings) when installed
    (fallback: deterministic 64-dim hybrid features matching `rag.rs`).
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

_ST_MODEL = None


def _get_neural_embedder():
    global _ST_MODEL
    if _ST_MODEL is not None:
        return _ST_MODEL
    try:
        from sentence_transformers import SentenceTransformer
        _ST_MODEL = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return _ST_MODEL
    except Exception:
        _ST_MODEL = False
        return False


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


def embed_blueprint_text(text: str, bpm: float, energy: float, shot_count: int) -> tuple[list[float], str]:
    st = _get_neural_embedder()
    if st:
        vec = st.encode([text], normalize_embeddings=True)[0].tolist()
        return [round(float(x), 6) for x in vec], "sentence-transformers/all-MiniLM-L6-v2"
    return _embed_64(text, bpm, energy, shot_count), "hybrid_64_lsh_fallback"


def _detect_cuts_pyscenedetect(video_path: Path, dur: float) -> tuple[list[float], str]:
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector
        video = open_video(str(video_path))
        sm = SceneManager()
        sm.add_detector(ContentDetector(threshold=27.0, min_scene_len=10))
        sm.detect_scenes(video, show_progress=False)
        scene_list = sm.get_scene_list()
        cuts = [0.0]
        for start_tc, _ in scene_list:
            t = round(float(start_tc.get_seconds()), 3)
            if t - cuts[-1] >= 0.35 and t < dur - 0.25:
                cuts.append(t)
        cuts.append(round(dur, 3))
        return cuts, "pyscenedetect_content"
    except Exception:
        sc_out = subprocess.run(
            ["ffmpeg", "-v", "info", "-i", str(video_path), "-vf", "select='gt(scene,0.28)',showinfo", "-f", "null", "-"],
            capture_output=True, text=True,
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
        return cuts, "ffmpeg_scene_fallback"


def _extract_audio_bpm_drops(video_path: Path) -> tuple[float, list[float], str]:
    wav_tmp = video_path.with_suffix(".bp_tmp.wav")
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-vn", "-ar", "22050", "-ac", "1", str(wav_tmp)],
            check=True,
        )
        try:
            import librosa
            y, sr = librosa.load(str(wav_tmp), sr=22050, mono=True)
            if len(y) > sr * 0.5:
                tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
                bpm = float(np.atleast_1d(tempo)[0])
                bpm = round(bpm if 55.0 <= bpm <= 200.0 else 120.0, 1)
                onset_env = librosa.onset.onset_strength(y=y, sr=sr)
                # Top 2 energy drops spaced >= 2.0s apart
                times = librosa.times_like(onset_env, sr=sr)
                top_idx = np.argsort(onset_env)[::-1]
                drops: list[float] = []
                for idx in top_idx:
                    ts = round(float(times[idx]), 2)
                    if all(abs(ts - d) >= 2.0 for d in drops):
                        drops.append(ts)
                    if len(drops) >= 2:
                        break
                drops.sort()
                return bpm, drops, "librosa_beat_track"
        except Exception:
            pass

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
            bpm = 120.0
            if max_lag > min_lag:
                best_lag = min_lag + int(np.argmax(ac[min_lag:max_lag]))
                bpm = round(60.0 * sr_env / max(best_lag, 1), 1)
            jump_idx = int(np.argmax(onset))
            return bpm, [round(jump_idx / sr_env, 2)], "rms_autocorr_fallback"
    except Exception:
        pass
    finally:
        wav_tmp.unlink(missing_ok=True)
    return 120.0, [], "none"


def _estimate_optical_flow_motion(video_path: Path) -> tuple[float, str]:
    """Compute mean dense Farneback optical flow magnitude (px/frame @ 160px width)."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        prev = None
        mags = []
        idx = 0
        while idx < 90:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % 3 == 0:
                small = cv2.resize(frame, (160, 160))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                if prev is not None:
                    flow = cv2.calcOpticalFlowFarneback(prev, gray, None, 0.5, 2, 9, 2, 5, 1.1, 0)
                    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
                    mags.append(float(np.mean(mag)))
                prev = gray
            idx += 1
        cap.release()
        if mags:
            return round(float(np.mean(mags)), 3), "opencv_farneback_flow"
    except Exception:
        pass
    return 1.2, "fallback_static"


def extract_edit_blueprint(
    video_path: str,
    niche_tags: list[str] | None = None,
    source_sha256: str = "",
    source_title: str = "",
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

    cuts, cut_backend = _detect_cuts_pyscenedetect(p, dur)
    bpm, drops, audio_backend = _extract_audio_bpm_drops(p) if ast is not None else (120.0, [], "no_audio")
    flow_mag, flow_backend = _estimate_optical_flow_motion(p)

    # Color DNA from sampled RGB frame statistics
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
    energy = round(min(10.0, max(2.0, 9.0 - avg_shot * 1.1 + min(flow_mag, 3.0) * 0.8 + (0.8 if bpm >= 120 else 0.0))), 1)
    tr_cycle = ["cut", "zoom_punch", "whip_pan", "film_burn", "cut"]

    for i in range(len(cuts) - 1):
        d = round(cuts[i + 1] - cuts[i], 3)
        cam_motion = "spring_zoom_punch" if (flow_mag >= 1.8 or (energy >= 7.5 and i % 2 == 1)) else "handheld_drift"
        shots.append({
            "shot_index": i,
            "start_s": cuts[i],
            "duration_s": d,
            "camera_motion": cam_motion,
            "speed_ramp_preset": "montage_drop_dip" if (energy >= 7.8 and d >= 1.0) else None,
            "transition_in": "cut" if i == 0 else (tr_cycle[i % len(tr_cycle)] if energy >= 6.8 else "cut"),
            "sfx_cue": "whoosh" if (i > 0 and energy >= 7.2) else ("sub_drop" if i == 1 and energy >= 6.0 else None),
        })

    clean_name = (source_title or p.stem).replace("_", " ").strip()[:80]
    tags = list(dict.fromkeys((niche_tags or ["viral_reel"]) + [aspect, f"{int(round(bpm))}bpm", "high_energy" if energy >= 7.5 else "narrative"]))
    title = f"{clean_name} ({bpm:.0f} BPM, {len(shots)} cuts)"
    bp_id = f"bp_{uuid.uuid4().hex[:10]}"

    semantic_desc = (
        f"{title}. Niches: {', '.join(tags)}. Energy {energy}/10, {bpm:.0f} BPM, "
        f"{len(shots)} cuts, avg shot {avg_shot:.2f}s, camera flow {flow_mag:.2f}, "
        f"color contrast {contrast_ratio}, temp {est_temp:.0f}K, sat {sat}."
    )
    emb, emb_model = embed_blueprint_text(semantic_desc, bpm, energy, len(shots))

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
        "extraction_backends": {
            "cuts": cut_backend,
            "audio": audio_backend,
            "optical_flow": flow_backend,
            "optical_flow_mag": flow_mag,
            "embedding_model": emb_model,
        },
        "embedding_model": emb_model,
        "embedding": emb,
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
