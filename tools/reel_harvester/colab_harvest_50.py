"""Colab Bulk Harvester: Ingest >= 50 real public short-form Reels/Shorts across 4 niches
using yt-dlp + PySceneDetect + librosa + Farneback optical flow + sentence-transformers/all-MiniLM-L6-v2
with STRICT auto-purge (asserts raw_files_remaining == 0!)."""

from __future__ import annotations
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_blueprint import extract_edit_blueprint, upsert_blueprint_sqlite

NICHE_SEARCHES = [
    ("automotive_phonk", "ytsearch30:bmw m4 phonk car edit #shorts"),
    ("moody_commercial", "ytsearch35:cinematic dark moody commercial film edit #shorts"),
    ("product_3d_reveal", "ytsearch30:3d product commercial reveal animation #shorts"),
    ("talking_head_hooks", "ytsearch35:alex hormozi style captions talking head #shorts"),
    ("talking_head_hooks", "ytsearch25:viral video editing hook retention #shorts"),
    ("moody_commercial", "ytsearch25:netflix style cinematic color grading edit #shorts"),
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def harvest_50(out_db: Path, target_count: int = 52) -> dict:
    t0 = time.time()
    tmp_dir = Path(tempfile.mkdtemp(prefix="lc_harvest50_"))
    if out_db.exists():
        out_db.unlink()

    ingested = 0
    seen_shas: set[str] = set()
    per_niche: dict[str, int] = {}
    backends_seen: dict[str, set[str]] = {"cuts": set(), "audio": set(), "optical_flow": set(), "embedding_model": set()}
    failed = 0
    raw_downloaded_peak = 0

    try:
        for niche, query in NICHE_SEARCHES:
            if ingested >= target_count:
                break
            per_niche.setdefault(niche, 0)
            # Fetch candidate URLs + titles quickly via yt-dlp flat playlist
            flat = subprocess.run(
                ["yt-dlp", "--flat-playlist", "--dump-json", query],
                capture_output=True, text=True,
            )
            candidates = []
            for line in flat.stdout.splitlines():
                if not line.strip():
                    continue
                try:
                    info = json.loads(line)
                    dur = info.get("duration") or 0
                    if dur and dur > 75:
                        continue
                    url = info.get("url") or info.get("webpage_url") or f"https://www.youtube.com/watch?v={info.get('id','')}"
                    if not url.startswith("http"):
                        url = f"https://www.youtube.com/watch?v={url}"
                    candidates.append((url, info.get("title", niche)))
                except Exception:
                    pass

            niche_cap = 16
            for url, title in candidates:
                if ingested >= target_count or per_niche[niche] >= niche_cap:
                    break
                vid_path = tmp_dir / f"cur_{ingested}.mp4"
                vid_path.unlink(missing_ok=True)
                try:
                    subprocess.run(
                        [
                            "yt-dlp", "--no-playlist", "--quiet",
                            "-f", "best[height<=480][acodec!=none][vcodec!=none]/bestvideo[height<=480]+bestaudio/best",
                            "--merge-output-format", "mp4",
                            "--max-filesize", "20M",
                            "-o", str(vid_path),
                            url,
                        ],
                        check=True, timeout=45,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    )
                    if not vid_path.exists():
                        # Handle yt-dlp adding extension
                        cands = list(tmp_dir.glob(f"cur_{ingested}.*"))
                        if cands:
                            vid_path = cands[0]
                    if not vid_path.exists():
                        failed += 1
                        continue
                    raw_downloaded_peak += 1
                    sha = sha256_file(vid_path)
                    if sha in seen_shas:
                        continue
                    seen_shas.add(sha)
                    bp = extract_edit_blueprint(
                        str(vid_path),
                        niche_tags=[niche, "public_reel"],
                        source_sha256=sha,
                        source_title=title,
                    )
                    upsert_blueprint_sqlite(out_db, bp)
                    ingested += 1
                    per_niche[niche] += 1
                    for bk, bv in bp.get("extraction_backends", {}).items():
                        if bk in backends_seen:
                            backends_seen[bk].add(str(bv))
                except Exception:
                    failed += 1
                finally:
                    # STRICT AUTO-PURGE immediately after blueprint extraction!
                    for leftover in tmp_dir.glob("cur_*"):
                        leftover.unlink(missing_ok=True)

        remaining = list(tmp_dir.rglob("*"))
        raw_files_remaining = sum(1 for f in remaining if f.is_file())
        assert raw_files_remaining == 0, f"Auto-purge violation: {raw_files_remaining} raw files left!"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    conn = sqlite3.connect(out_db)
    db_rows = conn.execute("SELECT COUNT(*) FROM edit_blueprints").fetchone()[0]
    sample_row = conn.execute("SELECT blueprint_id, title, niche_tags, bpm, shot_count, length(embedding_json) FROM edit_blueprints LIMIT 3").fetchall()
    conn.close()

    return {
        "status": "completed",
        "elapsed_s": round(time.time() - t0, 1),
        "raw_videos_downloaded_and_purged": raw_downloaded_peak,
        "raw_files_remaining": raw_files_remaining,
        "blueprints_db_path": str(out_db),
        "blueprints_db_kb": round(out_db.stat().st_size / 1024.0, 1),
        "db_row_count": db_rows,
        "per_niche_counts": per_niche,
        "failed_downloads": failed,
        "backends_used": {k: sorted(v) for k, v in backends_seen.items()},
        "sample_rows": sample_row,
    }


if __name__ == "__main__":
    out_db = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/blueprints_50.db")
    target = int(sys.argv[2]) if len(sys.argv) > 2 else 52
    summary = harvest_50(out_db, target_count=target)
    Path("/content/harvest_50_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
