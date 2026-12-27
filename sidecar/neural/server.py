"""LumenCut Local Neural Sidecar HTTP Worker (127.0.0.1:47291) with 8 GB RAM Eviction."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from eviction import governor
from tasks.cloud_burst import cloud_status, generate_cutout_sticker_byok
from tasks.depth_normals import generate_normal_depth_png
from tasks.matting import generate_subject_mask_png
from tasks.style_blueprint import extract_style_blueprint
from tasks.transcribe import transcribe_media

app = FastAPI(title="LumenCut Local Neural Sidecar", version="0.1.0")
TASKS: dict[str, dict[str, Any]] = {}


class StyleReq(BaseModel):
    video_path: str
    out_dir: str
    style_name: str | None = None


class NormalReq(BaseModel):
    frame_path: str
    out_png: str


class MaskReq(BaseModel):
    frame_path: str
    out_png: str
    points: list[list[float]] | None = None


class TranscribeReq(BaseModel):
    media_path: str
    model_size: str = "small"


class StickerReq(BaseModel):
    prompt: str
    out_png: str


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"ok": True, "memory": governor.status(), "cloud": cloud_status()}


@app.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail="Task not found")
    return TASKS[task_id]


@app.post("/analyze/style-blueprint")
async def api_style_blueprint(req: StyleReq) -> dict[str, Any]:
    async with governor.acquire_stage("style_blueprint"):
        bp = await asyncio.to_thread(extract_style_blueprint, req.video_path, req.out_dir, req.style_name)
    return {"ok": True, "blueprint": bp, "memory": governor.status()}


@app.post("/neural/depth-normals")
async def api_depth_normals(req: NormalReq) -> dict[str, Any]:
    async with governor.acquire_stage("depth_normals"):
        res = await asyncio.to_thread(generate_normal_depth_png, req.frame_path, req.out_png)
    return {"ok": True, "result": res, "memory": governor.status()}


@app.post("/neural/subject-mask")
async def api_subject_mask(req: MaskReq) -> dict[str, Any]:
    async with governor.acquire_stage("subject_mask"):
        res = await asyncio.to_thread(generate_subject_mask_png, req.frame_path, req.out_png, req.points)
    return {"ok": True, "result": res, "memory": governor.status()}


@app.post("/neural/transcribe")
async def api_transcribe(req: TranscribeReq) -> dict[str, Any]:
    task_id = f"tsk_{uuid.uuid4().hex[:8]}"
    TASKS[task_id] = {"id": task_id, "status": "running", "stage": "transcribe"}

    async def _run() -> None:
        try:
            async with governor.acquire_stage("transcribe"):
                res = await asyncio.to_thread(transcribe_media, req.media_path, req.model_size)
            TASKS[task_id] = {"id": task_id, "status": "completed", "result": res, "memory": governor.status()}
        except Exception as exc:
            TASKS[task_id] = {"id": task_id, "status": "failed", "error": str(exc)}

    asyncio.create_task(_run())
    return {"task_id": task_id, "status": "running"}


@app.post("/cloud/cutout-sticker")
async def api_sticker(req: StickerReq) -> dict[str, Any]:
    return await generate_cutout_sticker_byok(req.prompt, Path(req.out_png))
