"""Local word-level transcription (faster-whisper when installed, VAD segment fallback otherwise)."""

from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

FILLER_WORDS = {"um", "uh", "erm", "like", "you know", "basically"}


def transcribe_media(media_path: str | Path, model_size: str = "small") -> dict[str, Any]:
    mp = Path(media_path)
    if not mp.exists():
        raise FileNotFoundError(f"Media file not found: {mp}")

    try:
        from faster_whisper import WhisperModel  # type: ignore

        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(mp), word_timestamps=True)
        words: list[dict[str, Any]] = []
        for seg in segments:
            for w in seg.words or []:
                token = w.word.strip()
                words.append(
                    {
                        "word": token,
                        "start_s": round(float(w.start), 3),
                        "end_s": round(float(w.end), 3),
                        "confidence": round(float(getattr(w, "probability", 0.9)), 3),
                        "speaker": "SPEAKER_00",
                        "is_filler": token.lower().strip(".,!?") in FILLER_WORDS,
                    }
                )
        del model
        return {"backend": "faster-whisper", "language": info.language, "words": words}
    except ImportError:
        # Energy-based VAD speech-region fallback when faster-whisper optional extra isn't installed yet
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(mp), "-vn", "-ar", "16000", "-ac", "1", tmp.name],
                check=False,
            )
            words = _vad_fallback_segments(Path(tmp.name))
        return {
            "backend": "energy_vad_fallback",
            "note": "Install optional ML extra (`uv sync --extra ml`) for full Whisper word-level ASR.",
            "language": "en",
            "words": words,
        }


def _vad_fallback_segments(wav_path: Path) -> list[dict[str, Any]]:
    if not wav_path.exists() or wav_path.stat().st_size < 100:
        return []
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    win = max(1, sr // 10)
    words: list[dict[str, Any]] = []
    start: float | None = None
    idx = 0
    for i in range(0, len(raw), win):
        rms = float(np.sqrt(np.mean(raw[i : i + win] ** 2) + 1e-12))
        t = i / sr
        if rms > 0.02:
            if start is None:
                start = t
        elif start is not None:
            if t - start >= 0.2:
                idx += 1
                words.append(
                    {
                        "word": f"[speech_{idx}]",
                        "start_s": round(start, 3),
                        "end_s": round(t, 3),
                        "confidence": 0.7,
                        "speaker": "SPEAKER_00",
                        "is_filler": False,
                    }
                )
            start = None
    if start is not None and len(raw) / sr - start >= 0.2:
        idx += 1
        words.append(
            {
                "word": f"[speech_{idx}]",
                "start_s": round(start, 3),
                "end_s": round(len(raw) / sr, 3),
                "confidence": 0.7,
                "speaker": "SPEAKER_00",
                "is_filler": False,
            }
        )
    return words
