"""Viral Edit Brain Stage 1: Bulk Reference Reel Harvester (yt-dlp + SHA-256 dedup + auto-purge).
Downloads curated public Reels/TikToks/Shorts (or scans a local folder), extracts `.edit_blueprint.json`
via `extract_blueprint.py`, upserts into `~/.lumencut/rag/blueprints.db`, and immediately purges raw videos
so 8 GB Apple Silicon laptops store thousands of editing blueprints in < 35 MB.
"""

from __future__ import annotations
import argparse
import hashlib
import json
import random
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from extract_blueprint import extract_edit_blueprint, upsert_blueprint_sqlite

DEFAULT_DB = Path.home() / ".lumencut" / "rag" / "blueprints.db"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_already_indexed(db_path: Path, sha: str) -> bool:
    if not db_path.exists():
        return False
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.execute("SELECT 1 FROM edit_blueprints WHERE source_sha256 = ? LIMIT 1", (sha,))
        return cur.fetchone() is not None
    except sqlite3.OperationalError:
        return False
    finally:
        conn.close()


def download_url_with_retry(url: str, tmp_dir: Path, retries: int = 3) -> Path | None:
    out_tmpl = str(tmp_dir / "%(id)s.%(ext)s")
    for attempt in range(retries):
        try:
            subprocess.run(
                [
                    "yt-dlp",
                    "--no-playlist",
                    "-f", "mp4/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best",
                    "--merge-output-format", "mp4",
                    "-o", out_tmpl,
                    url,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            mp4s = sorted(tmp_dir.glob("*.mp4"))
            if mp4s:
                return mp4s[-1]
        except Exception:
            time.sleep(2.0 * (attempt + 1))
    return None


def ingest_batch(
    sources: list[str],
    niche_tag: str,
    db_path: Path = DEFAULT_DB,
    purge_downloaded: bool = True,
) -> dict:
    ingested = []
    skipped = 0
    failed = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="lumencut_harvest_"))

    try:
        for idx, item in enumerate(sources):
            p = Path(item)
            is_url = item.startswith("http://") or item.startswith("https://")
            video_files: list[tuple[Path, bool]] = []

            if is_url:
                if idx > 0:
                    time.sleep(random.uniform(2.0, 5.5))
                dl = download_url_with_retry(item, tmp_dir)
                if dl:
                    video_files.append((dl, True))
                else:
                    failed.append({"source": item, "error": "yt-dlp download failed"})
            elif p.is_dir():
                for vf in sorted(p.rglob("*")):
                    if vf.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"} and not vf.name.startswith("."):
                        video_files.append((vf, False))
            elif p.is_file():
                video_files.append((p, False))
            else:
                failed.append({"source": item, "error": "path not found"})

            for vf, was_downloaded in video_files:
                try:
                    sha = sha256_file(vf)
                    if is_already_indexed(db_path, sha):
                        skipped += 1
                    else:
                        bp = extract_edit_blueprint(str(vf), niche_tags=[niche_tag], source_sha256=sha)
                        upsert_blueprint_sqlite(db_path, bp)
                        ingested.append({
                            "blueprint_id": bp["blueprint_id"],
                            "title": bp["title"],
                            "bpm": bp["audio_profile"]["bpm"],
                            "shots": len(bp["pacing_timeline"]),
                            "energy": bp["energy_score"],
                        })
                except Exception as exc:
                    failed.append({"source": str(vf), "error": str(exc)})
                finally:
                    if was_downloaded and purge_downloaded:
                        vf.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {"ingested_count": len(ingested), "skipped_duplicates": skipped, "failed": failed, "blueprints": ingested}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LumenCut Viral Edit Brain Harvester")
    ap.add_argument("sources", nargs="+", help="URLs, local video files, or directories")
    ap.add_argument("--niche", default="viral_reel", help="Niche tag (e.g. automotive, fintech, fashion)")
    ap.add_argument("--db", default=str(DEFAULT_DB), help="Path to SQLite blueprints.db")
    args = ap.parse_args()
    res = ingest_batch(args.sources, args.niche, Path(args.db))
    print(json.dumps(res, indent=2))
