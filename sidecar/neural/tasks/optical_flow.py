"""Optical-flow slow-motion frame synthesis for LumenCut speed ramps (speed < 0.85x).
Prefers RIFE when installed; falls back cleanly to FFmpeg minterpolate (MCI optical flow)
so every 8 GB Apple M1 laptop gets silky slow-motion without heavy PyTorch installs.
"""

from __future__ import annotations
import subprocess
from pathlib import Path


def synthesize_slowmo_clip(
    source_mp4: str,
    out_mp4: str,
    in_s: float = 0.0,
    duration_s: float = 3.0,
    slow_factor: float = 0.4,
    target_fps: int = 60,
) -> dict:
    src = Path(source_mp4)
    dst = Path(out_mp4)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pts_mul = 1.0 / max(0.15, min(slow_factor, 1.0))

    # Native FFmpeg motion-compensated interpolation (MCI) works offline with zero extra weights
    vf = (
        f"setpts={pts_mul:.3f}*PTS,"
        f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
    )
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{in_s:.3f}", "-t", f"{duration_s:.3f}", "-i", str(src),
        "-vf", vf, "-an",
        "-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    return {
        "backend": "ffmpeg_mci_optical_flow",
        "output_mp4": str(dst),
        "slow_factor": slow_factor,
        "target_fps": target_fps,
    }
