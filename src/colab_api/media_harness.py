"""Reusable media generation harness, portable output store, and async job manager."""

from __future__ import annotations

import asyncio
import base64
import fcntl
import json
import os
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

SUBDIR_BY_KIND: dict[str, str] = {
    "image": "images",
    "music": "music",
    "video": "video",
}

MIME_BY_KIND: dict[str, str] = {
    "image": "image/png",
    "music": "audio/wav",
    "video": "video/mp4",
}

EXT_BY_KIND: dict[str, str] = {
    "image": "png",
    "music": "wav",
    "video": "mp4",
}


def parse_size_pair(size: str, default_w: int = 1024, default_h: int = 1024) -> tuple[int, int]:
    """Parse 'WxH' into positive clamped integer dimensions."""
    m = re.match(r"^\s*(\d+)\s*[xX×]\s*(\d+)\s*$", str(size or ""))
    if not m:
        return default_w, default_h
    w = max(64, min(4096, int(m.group(1))))
    h = max(64, min(4096, int(m.group(2))))
    return w, h


@dataclass
class ImageRequest:
    prompt: str
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 0
    guidance_scale: float = 0.0
    seed: int = -1
    n: int = 1

    def __post_init__(self) -> None:
        self.width = max(64, min(4096, int(self.width)))
        self.height = max(64, min(4096, int(self.height)))
        self.steps = max(0, int(self.steps))
        self.guidance_scale = max(0.0, float(self.guidance_scale))
        self.seed = int(self.seed)
        self.n = max(1, min(4, int(self.n)))

    @property
    def size(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass
class MusicRequest:
    prompt: str
    lyrics: str = "[instrumental]"
    duration: float = 15.0
    steps: int = 27
    guidance_scale: float = 0.0
    seed: int = -1

    def __post_init__(self) -> None:
        self.duration = max(1.0, min(600.0, float(self.duration)))
        self.steps = max(1, min(200, int(self.steps)))
        self.guidance_scale = max(0.0, float(self.guidance_scale))
        self.seed = int(self.seed)
        if not (self.lyrics or "").strip():
            self.lyrics = "[instrumental]"


@dataclass
class VideoRequest:
    prompt: str
    negative_prompt: str = ""
    width: int = 832
    height: int = 480
    num_frames: int = 49
    fps: int = 16
    steps: int = 30
    guidance_scale: float = 0.0
    seed: int = -1

    def __post_init__(self) -> None:
        self.width = max(64, min(2048, int(self.width)))
        self.height = max(64, min(2048, int(self.height)))
        self.num_frames = max(5, min(257, int(self.num_frames)))
        self.fps = max(1, min(60, int(self.fps)))
        self.steps = max(1, min(150, int(self.steps)))
        self.guidance_scale = max(0.0, float(self.guidance_scale))
        self.seed = int(self.seed)


@dataclass
class ServerStatus:
    connected: bool = False
    upstream_ok: bool = False
    api_url: str = "http://127.0.0.1:8000"
    model: str = ""
    category: str = ""
    backend: str = ""
    gpu: str = ""
    session: str = ""
    uptime_seconds: float = 0.0
    remaining_seconds: float = -1.0
    timeout_seconds: int = 0
    est_cu_spent: float = 0.0
    cu_rate_hourly: float = 0.0
    active_requests: int = 0
    active_jobs: int = 0
    error: str = ""


@dataclass
class MediaItem:
    id: str
    kind: str
    file: str
    mime_type: str
    created_at: float
    created_iso: str
    model: str
    backend: str
    gpu: str
    prompt: str
    params: dict[str, Any]
    duration_s: float
    file_size_bytes: int
    favorite: bool = False
    note: str = ""

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MediaItem | None:
        if not isinstance(raw, dict):
            return None
        item_id = str(raw.get("id") or "").strip()
        kind = str(raw.get("kind") or "").strip().lower()
        rel_file = str(raw.get("file") or "").strip()
        if not item_id or kind not in SUBDIR_BY_KIND or not rel_file:
            return None
        created_at = float(raw.get("created_at") or 0.0)
        created_iso = str(
            raw.get("created_iso")
            or datetime.fromtimestamp(created_at or time.time(), tz=timezone.utc).isoformat()
        )
        return cls(
            id=item_id,
            kind=kind,
            file=rel_file,
            mime_type=str(raw.get("mime_type") or MIME_BY_KIND[kind]),
            created_at=created_at,
            created_iso=created_iso,
            model=str(raw.get("model") or ""),
            backend=str(raw.get("backend") or ""),
            gpu=str(raw.get("gpu") or ""),
            prompt=str(raw.get("prompt") or ""),
            params=dict(raw.get("params") or {}),
            duration_s=float(raw.get("duration_s") or 0.0),
            file_size_bytes=int(raw.get("file_size_bytes") or 0),
            favorite=bool(raw.get("favorite", False)),
            note=str(raw.get("note") or ""),
        )


@dataclass
class JobRecord:
    id: str
    kind: str
    status: str
    prompt: str
    params: dict[str, Any]
    remote_job_id: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    item_ids: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        now = time.time()
        if self.finished_at is not None:
            ref = self.started_at or self.created_at
            elapsed = max(0.0, self.finished_at - ref)
        elif self.started_at is not None:
            elapsed = max(0.0, now - self.started_at)
        else:
            elapsed = max(0.0, now - self.created_at)
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "prompt": self.prompt,
            "params": self.params,
            "remote_job_id": self.remote_job_id,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round(elapsed, 2),
            "item_ids": list(self.item_ids),
            "error": self.error,
        }


def default_output_dir() -> Path:
    env_dir = os.environ.get("COLAB_API_OUTPUT_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parent / "web" / "outputs"


class OutputStore:
    """Media archive backed by an atomic `manifest.json` (defaults to `colab_api/web/outputs/`)."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or default_output_dir()).resolve()
        self._lock = threading.RLock()

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def lock_path(self) -> Path:
        return self.root / ".manifest.lock"

    def _acquire_file_lock(self):
        self.root.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        return fh

    def _release_file_lock(self, fh) -> None:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()

    def _read_items_unlocked(self) -> list[MediaItem]:
        if not self.manifest_path.exists():
            return []
        try:
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        raw_items = payload.get("items") if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
        items: list[MediaItem] = []
        for entry in raw_items or []:
            parsed = MediaItem.from_dict(entry)
            if parsed is not None:
                items.append(parsed)
        return items

    def _write_items_unlocked(self, items: list[MediaItem]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        payload = {
            "version": 1,
            "items": [asdict(item) for item in items],
        }
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def resolve_media_path(self, rel_path: str) -> Path | None:
        """Resolve a manifest relative path strictly inside `self.root`."""
        cleaned = (rel_path or "").strip()
        if not cleaned or "\x00" in cleaned or cleaned.startswith(("/", "\\")):
            return None
        try:
            candidate = (self.root / cleaned).resolve()
        except Exception:
            return None
        if not candidate.is_relative_to(self.root):
            return None
        if not candidate.is_file():
            return None
        return candidate

    def save_bytes(
        self,
        kind: str,
        data: bytes,
        *,
        prompt: str,
        params: dict[str, Any],
        model: str = "",
        backend: str = "",
        gpu: str = "",
        duration_s: float = 0.0,
        ext: str | None = None,
        mime_type: str | None = None,
    ) -> MediaItem:
        if kind not in SUBDIR_BY_KIND:
            raise ValueError(f"Unsupported media kind: {kind}")
        subdir = SUBDIR_BY_KIND[kind]
        eff_ext = (ext or EXT_BY_KIND[kind]).lstrip(".")
        eff_mime = mime_type or MIME_BY_KIND[kind]
        item_id = uuid.uuid4().hex[:10]
        now = time.time()
        stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        rel_posix = f"{subdir}/{stamp}_{item_id}.{eff_ext}"

        target_dir = self.root / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        target_file = target_dir / f"{stamp}_{item_id}.{eff_ext}"
        tmp_file = target_file.with_suffix(f".{eff_ext}.tmp")
        tmp_file.write_bytes(data)
        os.replace(tmp_file, target_file)

        item = MediaItem(
            id=item_id,
            kind=kind,
            file=rel_posix,
            mime_type=eff_mime,
            created_at=now,
            created_iso=datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            model=model,
            backend=backend,
            gpu=gpu,
            prompt=prompt,
            params=dict(params),
            duration_s=round(max(0.0, float(duration_s)), 2),
            file_size_bytes=len(data),
            favorite=False,
            note="",
        )

        with self._lock:
            fh = self._acquire_file_lock()
            try:
                items = self._read_items_unlocked()
                items.insert(0, item)
                self._write_items_unlocked(items)
            finally:
                self._release_file_lock(fh)
        return item

    def list_items(
        self,
        *,
        kind: str | None = None,
        favorite_only: bool = False,
        query: str = "",
        sort: str = "newest",
        include_missing: bool = False,
    ) -> list[MediaItem]:
        with self._lock:
            items = self._read_items_unlocked()

        filtered: list[MediaItem] = []
        q = query.strip().lower()
        kind_filter = (kind or "").strip().lower()
        if kind_filter in {"all", ""}:
            kind_filter = ""

        for item in items:
            if not include_missing and self.resolve_media_path(item.file) is None:
                continue
            if kind_filter and item.kind != kind_filter:
                continue
            if favorite_only and not item.favorite:
                continue
            if q:
                haystack = " ".join(
                    [
                        item.prompt,
                        item.model,
                        item.backend,
                        item.note,
                        str(item.params.get("negative_prompt", "")),
                        str(item.params.get("lyrics", "")),
                    ]
                ).lower()
                if q not in haystack:
                    continue
            filtered.append(item)

        reverse = sort != "oldest"
        filtered.sort(key=lambda i: i.created_at, reverse=reverse)
        return filtered

    def get_item(self, item_id: str) -> MediaItem | None:
        with self._lock:
            for item in self._read_items_unlocked():
                if item.id == item_id:
                    return item
        return None

    def update_item(
        self,
        item_id: str,
        *,
        favorite: bool | None = None,
        note: str | None = None,
    ) -> MediaItem | None:
        with self._lock:
            fh = self._acquire_file_lock()
            try:
                items = self._read_items_unlocked()
                target: MediaItem | None = None
                for item in items:
                    if item.id == item_id:
                        if favorite is not None:
                            item.favorite = bool(favorite)
                        if note is not None:
                            item.note = str(note)
                        target = item
                        break
                if target is not None:
                    self._write_items_unlocked(items)
                return target
            finally:
                self._release_file_lock(fh)

    def delete_item(self, item_id: str) -> bool:
        removed_item: MediaItem | None = None
        with self._lock:
            fh = self._acquire_file_lock()
            try:
                items = self._read_items_unlocked()
                kept: list[MediaItem] = []
                for item in items:
                    if item.id == item_id and removed_item is None:
                        removed_item = item
                    else:
                        kept.append(item)
                if removed_item is None:
                    return False
                self._write_items_unlocked(kept)
            finally:
                self._release_file_lock(fh)

        if removed_item is not None:
            path = self.resolve_media_path(removed_item.file)
            if path is not None:
                try:
                    path.unlink()
                except OSError:
                    pass
        return True


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            if isinstance(data.get("detail"), str):
                return data["detail"]
            if isinstance(data.get("error"), str):
                return data["error"]
            if isinstance(data.get("error"), dict) and data["error"].get("message"):
                return str(data["error"]["message"])
    except Exception:
        pass
    text = (resp.text or "").strip()
    return text[:400] if text else f"HTTP {resp.status_code}"


class MediaClient:
    """Async client talking to the local `colab-api` proxy."""

    def __init__(
        self,
        api_url: str = "http://127.0.0.1:8000",
        api_key: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.api_key = api_key.strip()
        self.transport = transport

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    def _client(self, timeout: float) -> httpx.AsyncClient:
        kwargs: dict[str, Any] = {"base_url": self.api_url, "timeout": timeout}
        if self.transport is not None:
            kwargs["transport"] = self.transport
        return httpx.AsyncClient(**kwargs)

    async def fetch_status(self, timeout: float = 1.5) -> ServerStatus:
        """Read-only proxy status using /_metrics and /health (never resets watchdog)."""
        try:
            async with self._client(timeout) as client:
                metrics_resp = await client.get("/_metrics", headers=self._headers())
                if metrics_resp.status_code != 200:
                    return ServerStatus(
                        connected=False,
                        api_url=self.api_url,
                        error=f"Proxy returned HTTP {metrics_resp.status_code}",
                    )
                m = metrics_resp.json()
                upstream_ok = False
                try:
                    health_resp = await client.get("/health", headers=self._headers())
                    upstream_ok = health_resp.status_code < 500 and bool(health_resp.json().get("upstream_ok", True))
                except Exception:
                    upstream_ok = False

                return ServerStatus(
                    connected=True,
                    upstream_ok=upstream_ok,
                    api_url=self.api_url,
                    model=str(m.get("model") or ""),
                    category=str(m.get("category") or ""),
                    backend=str(m.get("backend") or ""),
                    gpu=str(m.get("gpu") or ""),
                    session=str(m.get("session") or ""),
                    uptime_seconds=float(m.get("uptime_seconds") or 0.0),
                    remaining_seconds=float(m.get("remaining_seconds") if m.get("remaining_seconds") is not None else -1.0),
                    timeout_seconds=int(m.get("timeout_seconds") or 0),
                    est_cu_spent=float(m.get("est_cu_spent") or 0.0),
                    cu_rate_hourly=float(m.get("cu_rate_hourly") or 0.0),
                    active_requests=int(m.get("active_requests") or 0),
                    active_jobs=int(m.get("active_jobs") or 0),
                )
        except Exception as exc:
            return ServerStatus(
                connected=False,
                api_url=self.api_url,
                error=str(exc) or "Proxy unavailable",
            )

    async def generate_image(
        self,
        req: ImageRequest,
        *,
        store: OutputStore | None = None,
        status: ServerStatus | None = None,
        out_path: Path | None = None,
    ) -> tuple[list[MediaItem], list[Path]]:
        if not req.prompt.strip():
            raise ValueError("Image prompt must not be empty.")
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "size": req.size,
            "steps": req.steps,
            "seed": req.seed,
            "n": req.n,
        }
        if req.negative_prompt:
            payload["negative_prompt"] = req.negative_prompt
        if req.guidance_scale > 0:
            payload["guidance_scale"] = req.guidance_scale
            payload["cfg_scale"] = req.guidance_scale

        t0 = time.monotonic()
        async with self._client(600.0) as client:
            resp = await client.post("/v1/images/generations", json=payload, headers=self._headers())
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error_detail(resp))
        elapsed = time.monotonic() - t0
        body = resp.json()
        raw_items = body.get("data") or []
        if not raw_items:
            raise RuntimeError("Image endpoint returned no image data.")

        saved_items: list[MediaItem] = []
        written_paths: list[Path] = []
        model = status.model if status else ""
        backend = status.backend if status else ""
        gpu = status.gpu if status else ""

        for idx, entry in enumerate(raw_items):
            b64 = entry.get("b64_json")
            if not b64:
                continue
            img_bytes = base64.b64decode(b64)
            eff_seed = (req.seed + idx) if req.seed >= 0 else -1
            item_params = {
                "width": req.width,
                "height": req.height,
                "size": req.size,
                "steps": req.steps,
                "guidance_scale": req.guidance_scale,
                "negative_prompt": req.negative_prompt,
                "seed": eff_seed,
                "n": req.n,
                "index": idx,
            }
            if store is not None:
                saved = store.save_bytes(
                    "image",
                    img_bytes,
                    prompt=req.prompt,
                    params=item_params,
                    model=model,
                    backend=backend,
                    gpu=gpu,
                    duration_s=elapsed / max(1, len(raw_items)),
                )
                saved_items.append(saved)
                resolved = store.resolve_media_path(saved.file)
                if resolved is not None and out_path is None:
                    written_paths.append(resolved)

            if out_path is not None:
                target = out_path if len(raw_items) == 1 else out_path.with_name(
                    f"{out_path.stem}_{idx + 1}{out_path.suffix or '.png'}"
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(img_bytes)
                written_paths.append(target)

        return saved_items, written_paths

    async def generate_music(
        self,
        req: MusicRequest,
        *,
        store: OutputStore | None = None,
        status: ServerStatus | None = None,
        out_path: Path | None = None,
    ) -> tuple[MediaItem | None, Path | None]:
        if not req.prompt.strip():
            raise ValueError("Music prompt must not be empty.")
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "lyrics": req.lyrics,
            "duration": req.duration,
            "steps": req.steps,
            "seed": req.seed,
        }
        if req.guidance_scale > 0:
            payload["guidance_scale"] = req.guidance_scale

        t0 = time.monotonic()
        async with self._client(600.0) as client:
            resp = await client.post("/v1/audio/generations", json=payload, headers=self._headers())
        if resp.status_code >= 400:
            raise RuntimeError(_extract_error_detail(resp))
        elapsed = time.monotonic() - t0
        body = resp.json()
        b64 = body.get("b64_audio")
        if not b64:
            raise RuntimeError("Music endpoint returned no audio data.")
        audio_bytes = base64.b64decode(b64)
        sample_rate = int(body.get("sample_rate") or 44100)

        saved_item: MediaItem | None = None
        written_path: Path | None = None
        model = status.model if status else ""
        backend = status.backend if status else ""
        gpu = status.gpu if status else ""
        params = {
            "lyrics": req.lyrics,
            "duration": req.duration,
            "steps": req.steps,
            "guidance_scale": req.guidance_scale,
            "seed": req.seed,
            "sample_rate": sample_rate,
        }

        if store is not None:
            saved_item = store.save_bytes(
                "music",
                audio_bytes,
                prompt=req.prompt,
                params=params,
                model=model,
                backend=backend,
                gpu=gpu,
                duration_s=elapsed,
            )
            if out_path is None:
                written_path = store.resolve_media_path(saved_item.file)

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(audio_bytes)
            written_path = out_path

        return saved_item, written_path

    async def generate_video(
        self,
        req: VideoRequest,
        *,
        store: OutputStore | None = None,
        status: ServerStatus | None = None,
        out_path: Path | None = None,
        poll_interval: float = 2.0,
        on_progress: Callable[[str, str], None] | None = None,
    ) -> tuple[MediaItem | None, Path | None]:
        if not req.prompt.strip():
            raise ValueError("Video prompt must not be empty.")
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "width": req.width,
            "height": req.height,
            "num_frames": req.num_frames,
            "fps": req.fps,
            "steps": req.steps,
            "seed": req.seed,
        }
        if req.guidance_scale > 0:
            payload["guidance_scale"] = req.guidance_scale

        t0 = time.monotonic()
        async with self._client(60.0) as client:
            submit_resp = await client.post("/v1/videos/generations", json=payload, headers=self._headers())
            if submit_resp.status_code >= 400:
                raise RuntimeError(_extract_error_detail(submit_resp))
            job = submit_resp.json()
            remote_id = str(job.get("id") or "")
            if not remote_id:
                raise RuntimeError("Video endpoint did not return a job ID.")
            if on_progress is not None:
                on_progress(str(job.get("status") or "queued"), remote_id)

            while True:
                await asyncio.sleep(max(0.05, poll_interval))
                poll_resp = await client.get(f"/v1/videos/{remote_id}", headers=self._headers())
                if poll_resp.status_code >= 400:
                    raise RuntimeError(_extract_error_detail(poll_resp))
                res = poll_resp.json()
                state_str = str(res.get("status") or "running")
                if on_progress is not None:
                    on_progress(state_str, remote_id)
                if state_str == "completed":
                    b64 = res.get("b64_video")
                    if not b64:
                        raise RuntimeError("Video job completed without video bytes.")
                    video_bytes = base64.b64decode(b64)
                    break
                if state_str == "failed":
                    raise RuntimeError(str(res.get("error") or "Video generation failed"))

        elapsed = time.monotonic() - t0
        saved_item: MediaItem | None = None
        written_path: Path | None = None
        model = status.model if status else ""
        backend = status.backend if status else ""
        gpu = status.gpu if status else ""
        params = {
            "negative_prompt": req.negative_prompt,
            "width": req.width,
            "height": req.height,
            "num_frames": req.num_frames,
            "fps": req.fps,
            "steps": req.steps,
            "guidance_scale": req.guidance_scale,
            "seed": req.seed,
            "remote_job_id": remote_id,
        }

        if store is not None:
            saved_item = store.save_bytes(
                "video",
                video_bytes,
                prompt=req.prompt,
                params=params,
                model=model,
                backend=backend,
                gpu=gpu,
                duration_s=elapsed,
            )
            if out_path is None:
                written_path = store.resolve_media_path(saved_item.file)

        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(video_bytes)
            written_path = out_path

        return saved_item, written_path


class JobManager:
    """In-memory background job orchestrator for the local Web Studio."""

    def __init__(
        self,
        client: MediaClient,
        store: OutputStore,
        *,
        max_history: int = 30,
        poll_interval: float = 2.0,
    ) -> None:
        self.client = client
        self.store = store
        self.poll_interval = poll_interval
        self._jobs: dict[str, JobRecord] = {}
        self._order: deque[str] = deque(maxlen=max_history)
        self._tasks: dict[str, asyncio.Task[Any]] = {}

    def _register(self, kind: str, prompt: str, params: dict[str, Any]) -> JobRecord:
        jid = f"job_{uuid.uuid4().hex[:10]}"
        rec = JobRecord(id=jid, kind=kind, status="queued", prompt=prompt, params=params)
        if len(self._order) == self._order.maxlen:
            evicted = self._order[0]
            if evicted not in self._tasks or self._tasks[evicted].done():
                self._jobs.pop(evicted, None)
        self._jobs[jid] = rec
        self._order.append(jid)
        return rec

    def _spawn(self, rec: JobRecord, runner_coro) -> JobRecord:
        async def _runner() -> None:
            rec.status = "running"
            rec.started_at = time.time()
            try:
                status = await self.client.fetch_status()
                items = await runner_coro(status)
                rec.item_ids = [item.id for item in items]
                rec.status = "completed"
            except asyncio.CancelledError:
                rec.status = "cancelled"
                rec.error = "Cancelled by user"
                raise
            except Exception as exc:
                rec.status = "failed"
                rec.error = str(exc) or "Generation failed"
            finally:
                rec.finished_at = time.time()

        task = asyncio.create_task(_runner())
        self._tasks[rec.id] = task
        return rec

    def submit_image(self, req: ImageRequest) -> JobRecord:
        rec = self._register("image", req.prompt, asdict(req))

        async def _run(status: ServerStatus) -> list[MediaItem]:
            items, _ = await self.client.generate_image(req, store=self.store, status=status)
            return items

        return self._spawn(rec, _run)

    def submit_music(self, req: MusicRequest) -> JobRecord:
        rec = self._register("music", req.prompt, asdict(req))

        async def _run(status: ServerStatus) -> list[MediaItem]:
            item, _ = await self.client.generate_music(req, store=self.store, status=status)
            return [item] if item is not None else []

        return self._spawn(rec, _run)

    def submit_video(self, req: VideoRequest) -> JobRecord:
        rec = self._register("video", req.prompt, asdict(req))

        def _on_progress(state_str: str, remote_id: str) -> None:
            rec.remote_job_id = remote_id
            if state_str in {"queued", "running"}:
                rec.status = state_str

        async def _run(status: ServerStatus) -> list[MediaItem]:
            item, _ = await self.client.generate_video(
                req,
                store=self.store,
                status=status,
                poll_interval=self.poll_interval,
                on_progress=_on_progress,
            )
            return [item] if item is not None else []

        return self._spawn(rec, _run)

    def _serialize_job(self, rec: JobRecord) -> dict[str, Any]:
        data = rec.to_dict()
        if rec.item_ids:
            resolved = []
            for iid in rec.item_ids:
                item = self.store.get_item(iid)
                if item is not None:
                    resolved.append(asdict(item))
            data["items"] = resolved
        else:
            data["items"] = []
        return data

    def list_jobs(self) -> list[dict[str, Any]]:
        ordered = [self._jobs[jid] for jid in reversed(self._order) if jid in self._jobs]
        return [self._serialize_job(r) for r in ordered]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        rec = self._jobs.get(job_id)
        if rec is None:
            return None
        return self._serialize_job(rec)

    def cancel_job(self, job_id: str) -> bool:
        rec = self._jobs.get(job_id)
        if rec is None:
            return False
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        if rec.status in {"queued", "running"}:
            rec.status = "cancelled"
            rec.error = "Cancelled by user"
            rec.finished_at = time.time()
        return True

    async def shutdown(self) -> None:
        pending = [t for t in self._tasks.values() if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
