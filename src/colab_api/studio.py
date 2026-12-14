"""Local standalone Media Studio server (`colab-api studio` / `colab-api ui`)."""

from __future__ import annotations

import threading
import webbrowser
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from colab_api.media_harness import (
    ImageRequest,
    JobManager,
    MediaClient,
    MusicRequest,
    OutputStore,
    VideoRequest,
)

WEB_DIR = Path(__file__).resolve().parent / "web"


class ImageGenBody(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    width: int = Field(1024, ge=64, le=4096)
    height: int = Field(1024, ge=64, le=4096)
    steps: int = Field(0, ge=0, le=200)
    guidance_scale: float = Field(0.0, ge=0.0, le=50.0)
    seed: int = -1
    n: int = Field(1, ge=1, le=4)


class MusicGenBody(BaseModel):
    prompt: str = Field(..., min_length=1)
    lyrics: str = "[instrumental]"
    duration: float = Field(15.0, ge=1.0, le=600.0)
    steps: int = Field(27, ge=1, le=200)
    guidance_scale: float = Field(0.0, ge=0.0, le=50.0)
    seed: int = -1


class VideoGenBody(BaseModel):
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = ""
    width: int = Field(832, ge=64, le=2048)
    height: int = Field(480, ge=64, le=2048)
    num_frames: int = Field(49, ge=5, le=257)
    fps: int = Field(16, ge=1, le=60)
    steps: int = Field(30, ge=1, le=150)
    guidance_scale: float = Field(0.0, ge=0.0, le=50.0)
    seed: int = -1


class OutputPatchBody(BaseModel):
    favorite: bool | None = None
    note: str | None = None


def _resolve_static_asset(asset_path: str) -> Path | None:
    cleaned = (asset_path or "").strip()
    if not cleaned or "\x00" in cleaned or cleaned.startswith(("/", "\\")):
        return None
    base = WEB_DIR.resolve()
    try:
        candidate = (base / cleaned).resolve()
    except Exception:
        return None
    if not candidate.is_relative_to(base) or not candidate.is_file():
        return None
    if candidate.is_relative_to(base / "outputs"):
        return None
    return candidate


def create_studio_app(
    *,
    api_url: str = "http://127.0.0.1:8000",
    output_dir: Path | None = None,
    api_key: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
    poll_interval: float = 2.0,
) -> FastAPI:
    store = OutputStore(output_dir)
    client = MediaClient(api_url=api_url, api_key=api_key, transport=transport)
    jobs = JobManager(client, store, poll_interval=poll_interval)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await jobs.shutdown()

    app = FastAPI(title="colab-api Media Studio", lifespan=lifespan)
    app.state.store = store
    app.state.client = client
    app.state.jobs = jobs

    @app.get("/")
    async def index():
        idx = _resolve_static_asset("index.html")
        if idx is None:
            raise HTTPException(status_code=404, detail="Studio web assets not found")
        return FileResponse(idx, media_type="text/html; charset=utf-8")

    @app.get("/static/{asset_path:path}")
    async def static_asset(asset_path: str):
        resolved = _resolve_static_asset(asset_path)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Static asset not found")
        return FileResponse(resolved)

    @app.get("/outputs/{rel_path:path}")
    async def output_file(rel_path: str):
        resolved = store.resolve_media_path(rel_path)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Output file not found")
        return FileResponse(resolved)

    @app.get("/api/status")
    async def api_status():
        status = await client.fetch_status()
        payload = asdict(status)
        payload["output_dir"] = str(store.root)
        payload["total_outputs"] = len(store.list_items())
        return JSONResponse(payload)

    @app.post("/api/generate/image", status_code=202)
    async def generate_image(body: ImageGenBody):
        if not body.prompt.strip():
            raise HTTPException(status_code=422, detail="Prompt must not be empty")
        req = ImageRequest(
            prompt=body.prompt.strip(),
            negative_prompt=body.negative_prompt.strip(),
            width=body.width,
            height=body.height,
            steps=body.steps,
            guidance_scale=body.guidance_scale,
            seed=body.seed,
            n=body.n,
        )
        rec = jobs.submit_image(req)
        return JSONResponse({"job": jobs.get_job(rec.id) or rec.to_dict()}, status_code=202)

    @app.post("/api/generate/music", status_code=202)
    async def generate_music(body: MusicGenBody):
        if not body.prompt.strip():
            raise HTTPException(status_code=422, detail="Prompt must not be empty")
        req = MusicRequest(
            prompt=body.prompt.strip(),
            lyrics=body.lyrics.strip() or "[instrumental]",
            duration=body.duration,
            steps=body.steps,
            guidance_scale=body.guidance_scale,
            seed=body.seed,
        )
        rec = jobs.submit_music(req)
        return JSONResponse({"job": jobs.get_job(rec.id) or rec.to_dict()}, status_code=202)

    @app.post("/api/generate/video", status_code=202)
    async def generate_video(body: VideoGenBody):
        if not body.prompt.strip():
            raise HTTPException(status_code=422, detail="Prompt must not be empty")
        req = VideoRequest(
            prompt=body.prompt.strip(),
            negative_prompt=body.negative_prompt.strip(),
            width=body.width,
            height=body.height,
            num_frames=body.num_frames,
            fps=body.fps,
            steps=body.steps,
            guidance_scale=body.guidance_scale,
            seed=body.seed,
        )
        rec = jobs.submit_video(req)
        return JSONResponse({"job": jobs.get_job(rec.id) or rec.to_dict()}, status_code=202)

    @app.get("/api/jobs")
    async def list_jobs():
        return JSONResponse({"jobs": jobs.list_jobs()})

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str):
        job = jobs.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return JSONResponse({"job": job})

    @app.delete("/api/jobs/{job_id}")
    async def cancel_job(job_id: str):
        if not jobs.cancel_job(job_id):
            raise HTTPException(status_code=404, detail="Job not found")
        return JSONResponse({"cancelled": True, "job": jobs.get_job(job_id)})

    @app.get("/api/outputs")
    async def list_outputs(
        kind: str | None = Query(None),
        favorite: bool = Query(False),
        q: str = Query(""),
        sort: Literal["newest", "oldest"] = Query("newest"),
    ):
        items = store.list_items(kind=kind, favorite_only=favorite, query=q, sort=sort)
        return JSONResponse(
            {
                "items": [asdict(item) for item in items],
                "total": len(items),
                "output_dir": str(store.root),
            }
        )

    @app.get("/api/outputs/{item_id}")
    async def get_output(item_id: str):
        item = store.get_item(item_id)
        if item is None or store.resolve_media_path(item.file) is None:
            raise HTTPException(status_code=404, detail="Output item not found")
        return JSONResponse({"item": asdict(item)})

    @app.patch("/api/outputs/{item_id}")
    async def patch_output(item_id: str, body: OutputPatchBody):
        item = store.update_item(item_id, favorite=body.favorite, note=body.note)
        if item is None:
            raise HTTPException(status_code=404, detail="Output item not found")
        return JSONResponse({"item": asdict(item)})

    @app.delete("/api/outputs/{item_id}")
    async def delete_output(item_id: str):
        if not store.delete_item(item_id):
            raise HTTPException(status_code=404, detail="Output item not found")
        return JSONResponse({"deleted": True})

    return app


def run_studio(
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    api_url: str = "http://127.0.0.1:8000",
    output_dir: Path | None = None,
    api_key: str = "",
    open_browser: bool = True,
) -> None:
    app = create_studio_app(api_url=api_url, output_dir=output_dir, api_key=api_key)
    if open_browser:
        url = f"http://{host}:{port}"
        timer = threading.Timer(0.8, webbrowser.open, args=[url])
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
