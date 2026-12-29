"""Point, Planar (4x4 CoTracker3 + RANSAC 3x3 Homography) & 3D Camera Tracking for LumenCut (Block 2).

Hierarchy:
  1. Dispatches to live Colab/GPU **CoTracker3 Online** sliding-window worker (`POST /v1/track/points`,
     `POST /v1/track/planar` via `worker_endpoint` or `LUMENCUT_GPU_WORKER_URL`), returning real
     occlusion visibility/recovery and 4x4 RANSAC 3x3 homography (`backend="cotracker3_online_gpu"`).
  2. Falls back explicitly to fast local block-SAD + DLT homography (`backend="local_sad_patch_fallback"`)
     ONLY when no GPU worker is configured/reachable (offline 8 GB Apple Silicon mode).
  3. NOTE: `solve_3d_camera` currently remains an explicit `local_4pt_heuristic_fallback` (pending VGGSfM/COLMAP).
"""

from __future__ import annotations
import base64
import json
import os
import subprocess
import urllib.request
import uuid
from pathlib import Path
import numpy as np


def _probe_video(src: str) -> tuple[int, int, float, int]:
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
            "-show_entries", "format=duration", "-of", "json", src,
        ],
        text=True,
    )
    info = json.loads(raw)
    st = info["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    num, den = (st.get("r_frame_rate", "30/1").split("/") + ["1"])[:2]
    fps = float(num) / max(float(den), 1.0)
    dur = float(info.get("format", {}).get("duration", 1.0) or 1.0)
    nf = int(st.get("nb_frames") or round(dur * fps))
    return w, h, fps, max(nf, 1)


def _decode_gray_frames(src: str, pw: int = 320, ph: int = 180, max_frames: int = 300) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", src,
        "-vf", f"scale={pw}:{ph}", "-frames:v", str(max_frames),
        "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
    ]
    out = subprocess.check_output(cmd)
    n = len(out) // (pw * ph)
    if n == 0:
        return np.zeros((1, ph, pw), dtype=np.float32)
    return np.frombuffer(out[: n * pw * ph], dtype=np.uint8).reshape(n, ph, pw).astype(np.float32) / 255.0


def _solve_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(A, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-8:
        H = H / H[2, 2]
    return H


def _track_patch_sad(prev_f: np.ndarray, curr_f: np.ndarray, x: float, y: float, r_patch: int = 9, r_search: int = 10) -> tuple[float, float, float]:
    h, w = prev_f.shape
    ix, iy = int(round(x)), int(round(y))
    x0, x1 = max(0, ix - r_patch), min(w, ix + r_patch + 1)
    y0, y1 = max(0, iy - r_patch), min(h, iy + r_patch + 1)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return x, y, 0.5
    patch = prev_f[y0:y1, x0:x1]
    ph_p, pw_p = patch.shape
    best_dx, best_dy, best_err = 0, 0, 1e9
    for dy in range(-r_search, r_search + 1, 2):
        for dx in range(-r_search, r_search + 1, 2):
            nx0, ny0 = x0 + dx, y0 + dy
            if nx0 < 0 or ny0 < 0 or nx0 + pw_p > w or ny0 + ph_p > h:
                continue
            cand = curr_f[ny0 : ny0 + ph_p, nx0 : nx0 + pw_p]
            err = float(np.mean(np.abs(cand - patch)))
            if err < best_err:
                best_err, best_dx, best_dy = err, dx, dy
    cx, cy = best_dx, best_dy
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx0, ny0 = x0 + cx + dx, y0 + cy + dy
            if nx0 < 0 or ny0 < 0 or nx0 + pw_p > w or ny0 + ph_p > h:
                continue
            cand = curr_f[ny0 : ny0 + ph_p, nx0 : nx0 + pw_p]
            err = float(np.mean(np.abs(cand - patch)))
            if err < best_err:
                best_err, best_dx, best_dy = err, cx + dx, cy + dy
    conf = max(0.0, min(1.0, 1.0 - best_err * 3.0))
    return float(np.clip(x + best_dx, 0, w - 1)), float(np.clip(y + best_dy, 0, h - 1)), conf


def _encode_proxy_mp4_b64(source_video: str, max_frames: int = 240) -> str:
    tmp = Path(f"/tmp/lc_trk_proxy_{uuid.uuid4().hex[:8]}.mp4")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", source_video,
                "-vf", "scale='if(gte(iw,ih),512,-2)':'if(gte(iw,ih),-2,512)'",
                "-frames:v", str(max_frames),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", "-an",
                str(tmp),
            ],
            check=True,
        )
        return base64.b64encode(tmp.read_bytes()).decode("ascii")
    finally:
        tmp.unlink(missing_ok=True)


def track_points_2d(
    source_video: str,
    clip_id: str,
    query_points: list[list[float]],
    out_json: str,
    mode: str = "online",
    worker_endpoint: str = "",
    max_frames: int = 240,
    require_remote: bool = False,
) -> dict:
    ep = (worker_endpoint or os.environ.get("LUMENCUT_GPU_WORKER_URL", "")).strip().rstrip("/")
    if ep.startswith("http"):
        try:
            payload = {
                "clip_id": clip_id,
                "query_points": query_points,
                "video_mp4_b64": _encode_proxy_mp4_b64(source_video, max_frames=max_frames),
                "max_frames": max_frames,
            }
            req = urllib.request.Request(
                f"{ep}/v1/track/points",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            result["source_path"] = source_video
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(result, indent=2))
            return result
        except Exception:
            if require_remote:
                raise

    # Explicit offline fallback when GPU CoTracker3 worker is unreachable
    w, h, fps, _ = _probe_video(source_video)
    pw, ph = 320, int(round(320 * (h / max(w, 1))))
    ph = max(64, (ph // 2) * 2)
    frames = _decode_gray_frames(source_video, pw, ph, max_frames=max_frames)
    nf = frames.shape[0]
    track_id = f"trk_{uuid.uuid4().hex[:8]}"

    pts_out = []
    for p_idx, qxy in enumerate(query_points):
        qx, qy = float(qxy[0]), float(qxy[1])
        cur_x, cur_y = qx * (pw - 1), qy * (ph - 1)
        traj = [{"frame": 0, "xy": [round(qx, 5), round(qy, 5)], "visible": True, "confidence": 1.0}]
        for fi in range(1, nf):
            cur_x, cur_y, conf = _track_patch_sad(frames[fi - 1], frames[fi], cur_x, cur_y)
            traj.append({
                "frame": fi,
                "xy": [round(cur_x / max(pw - 1, 1), 5), round(cur_y / max(ph - 1, 1), 5)],
                "visible": conf > 0.25,
                "confidence": round(conf, 3),
            })
        pts_out.append({"point_index": p_idx, "label": f"pt_{p_idx}", "query_xy": [qx, qy], "frames": traj})

    result = {
        "track_id": track_id,
        "clip_id": clip_id,
        "source_path": source_video,
        "kind": "points_2d",
        "backend": "local_sad_patch_fallback",
        "fps": round(fps, 3),
        "width": w,
        "height": h,
        "frame_count": nf,
        "points": pts_out,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(result, indent=2))
    return result


def track_planar_surface(
    source_video: str,
    clip_id: str,
    quad_corners: list[list[float]],
    out_json: str,
    worker_endpoint: str = "",
    max_frames: int = 240,
    require_remote: bool = False,
) -> dict:
    if len(quad_corners) != 4:
        raise ValueError("quad_corners must contain exactly 4 [u, v] points: TL, TR, BR, BL")
    ep = (worker_endpoint or os.environ.get("LUMENCUT_GPU_WORKER_URL", "")).strip().rstrip("/")
    if ep.startswith("http"):
        try:
            payload = {
                "clip_id": clip_id,
                "quad_corners": quad_corners,
                "video_mp4_b64": _encode_proxy_mp4_b64(source_video, max_frames=max_frames),
                "max_frames": max_frames,
            }
            req = urllib.request.Request(
                f"{ep}/v1/track/planar",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                result = json.loads(resp.read().decode("utf-8"))
            result["source_path"] = source_video
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(result, indent=2))
            return result
        except Exception:
            if require_remote:
                raise

    pts_res = track_points_2d(source_video, clip_id, quad_corners, out_json + ".pts.tmp", max_frames=max_frames)
    Path(out_json + ".pts.tmp").unlink(missing_ok=True)

    unit_quad = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    nf = pts_res["frame_count"]
    planar_frames = []

    for fi in range(nf):
        dst = np.array([pts_res["points"][k]["frames"][fi]["xy"] for k in range(4)], dtype=np.float64)
        H = _solve_homography_dlt(unit_quad, dst)
        try:
            H_inv = np.linalg.inv(H)
            if abs(H_inv[2, 2]) > 1e-8:
                H_inv = H_inv / H_inv[2, 2]
        except np.linalg.LinAlgError:
            H_inv = np.eye(3)
        planar_frames.append({
            "frame": fi,
            "homography_3x3": [round(float(v), 7) for v in H.flatten()],
            "inv_homography_3x3": [round(float(v), 7) for v in H_inv.flatten()],
            "corners_uv": [[round(float(c[0]), 5), round(float(c[1]), 5)] for c in dst],
            "inlier_ratio": 1.0,
        })

    result = {
        "track_id": f"pln_{uuid.uuid4().hex[:8]}",
        "clip_id": clip_id,
        "source_path": source_video,
        "kind": "planar_homography",
        "backend": "local_sad_dlt_fallback",
        "fps": pts_res["fps"],
        "width": pts_res["width"],
        "height": pts_res["height"],
        "frame_count": nf,
        "planar_frames": planar_frames,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(result, indent=2))
    return result


def solve_3d_camera(
    source_video: str,
    clip_id: str,
    focal_guess_mm: float,
    out_json: str,
    blender_py_out: str,
) -> dict:
    """PENDING FALLBACK: Local 4-pt heuristic 3D camera estimator (VGGSfM/COLMAP upgrade planned)."""
    grid_pts = [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]]
    pts_res = track_points_2d(source_video, clip_id, grid_pts, out_json + ".pts.tmp")
    Path(out_json + ".pts.tmp").unlink(missing_ok=True)

    nf = pts_res["frame_count"]
    poses = []
    px, py, pz = 0.0, -3.5, 1.4
    rx, ry, rz = 90.0, 0.0, 0.0

    for fi in range(nf):
        if fi > 0:
            c0 = np.array([pts_res["points"][k]["frames"][fi - 1]["xy"] for k in range(4)])
            c1 = np.array([pts_res["points"][k]["frames"][fi]["xy"] for k in range(4)])
            delta = np.mean(c1 - c0, axis=0)
            span0 = float(np.linalg.norm(c0[1] - c0[0]) + np.linalg.norm(c0[2] - c0[0])) + 1e-5
            span1 = float(np.linalg.norm(c1[1] - c1[0]) + np.linalg.norm(c1[2] - c1[0])) + 1e-5
            zoom_d = (span1 / span0) - 1.0
            px -= float(delta[0]) * 2.2
            pz += float(delta[1]) * 1.8
            py += zoom_d * 2.5
            rz -= float(delta[0]) * 12.0
            rx -= float(delta[1]) * 10.0
        poses.append({
            "frame": fi + 1,
            "position_xyz": [round(px, 5), round(py, 5), round(pz, 5)],
            "rotation_euler_deg": [round(rx, 4), round(ry, 4), round(rz, 4)],
        })

    bpy_lines = [
        "import bpy, math",
        "cam_data = bpy.data.cameras.new('LumenCut_Tracked_Cam')",
        f"cam_data.lens = {focal_guess_mm:.2f}",
        "cam_data.sensor_width = 36.0",
        "cam_obj = bpy.data.objects.new('LumenCut_Tracked_Cam', cam_data)",
        "bpy.context.collection.objects.link(cam_obj)",
        "bpy.context.scene.camera = cam_obj",
        f"bpy.context.scene.render.fps = {int(round(pts_res['fps']))}",
        f"bpy.context.scene.frame_end = {nf}",
    ]
    for p in poses:
        f = p["frame"]
        x, y, z = p["position_xyz"]
        ex, ey, ez = p["rotation_euler_deg"]
        bpy_lines.append(
            f"cam_obj.location = ({x}, {y}, {z}); cam_obj.rotation_euler = (math.radians({ex}), math.radians({ey}), math.radians({ez})); "
            f"cam_obj.keyframe_insert('location', frame={f}); cam_obj.keyframe_insert('rotation_euler', frame={f})"
        )

    Path(blender_py_out).parent.mkdir(parents=True, exist_ok=True)
    Path(blender_py_out).write_text("\n".join(bpy_lines) + "\n")

    result = {
        "track_id": f"cam3d_{uuid.uuid4().hex[:8]}",
        "clip_id": clip_id,
        "source_path": source_video,
        "kind": "camera_3d",
        "backend": "local_4pt_heuristic_fallback",
        "fps": pts_res["fps"],
        "width": pts_res["width"],
        "height": pts_res["height"],
        "frame_count": nf,
        "camera_3d": {
            "focal_mm": focal_guess_mm,
            "sensor_width_mm": 36.0,
            "blender_script_path": blender_py_out,
            "poses": poses,
        },
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(result, indent=2))
    return result
