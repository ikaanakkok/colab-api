"""Tests for media_harness: OutputStore, MediaClient, and proxy watchdog non-reset."""

from __future__ import annotations

import asyncio
import base64
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from colab_api.media_harness import (
    ImageRequest,
    MediaClient,
    MusicRequest,
    OutputStore,
    ServerStatus,
    VideoRequest,
    parse_size_pair,
)
from colab_api.proxy import create_app as create_proxy_app
from colab_api.studio import create_studio_app


def test_parse_size_pair_and_requests():
    assert parse_size_pair("768x1344") == (768, 1344)
    assert parse_size_pair("1280X720") == (1280, 720)
    assert parse_size_pair("bad") == (1024, 1024)
    req = ImageRequest(prompt="test", n=10, width=10, height=99999)
    assert req.n == 4
    assert req.width == 64
    assert req.height == 4096


def test_output_store_save_list_filter_update_delete_and_security(tmp_path):
    store = OutputStore(tmp_path / "outputs")

    img = store.save_bytes(
        "image",
        b"\x89PNG\r\n\x1a\nfake",
        prompt="sunset courtyard with warm lanterns",
        params={"width": 1024, "height": 1024, "seed": 42},
        model="qwen-image-2.1-turbo",
        backend="sdcpp",
        gpu="L4",
        duration_s=2.4,
    )
    time.sleep(0.01)
    mus = store.save_bytes(
        "music",
        b"RIFF0000WAVEfmt ",
        prompt="uplifting lo-fi beats",
        params={"lyrics": "[verse]\nrain on glass", "duration": 15.0, "seed": 7},
        model="music-ace-step",
        backend="music",
        gpu="T4",
        duration_s=6.1,
    )

    assert img.file.startswith("images/")
    assert mus.file.startswith("music/")
    assert store.manifest_path.exists()

    # Relative path stored in manifest
    manifest_data = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    assert len(manifest_data["items"]) == 2
    assert not manifest_data["items"][0]["file"].startswith("/")

    # List & sort
    newest = store.list_items(sort="newest")
    assert [i.id for i in newest] == [mus.id, img.id]
    oldest = store.list_items(sort="oldest")
    assert [i.id for i in oldest] == [img.id, mus.id]

    # Filter by kind and query (including lyrics)
    assert [i.id for i in store.list_items(kind="image")] == [img.id]
    assert [i.id for i in store.list_items(query="rain on glass")] == [mus.id]
    assert [i.id for i in store.list_items(query="lanterns")] == [img.id]

    # Update favorite & note
    updated = store.update_item(img.id, favorite=True, note="Best lighting")
    assert updated is not None and updated.favorite is True and updated.note == "Best lighting"
    assert [i.id for i in store.list_items(favorite_only=True)] == [img.id]
    assert [i.id for i in store.list_items(query="Best lighting")] == [img.id]

    # Security: reject traversal & missing files
    assert store.resolve_media_path("../secret.txt") is None
    assert store.resolve_media_path("/etc/passwd") is None
    assert store.resolve_media_path("images/bad\x00.png") is None
    assert store.resolve_media_path(img.file) is not None

    # Delete removes both manifest entry and file
    img_path = store.resolve_media_path(img.file)
    assert img_path is not None and img_path.exists()
    assert store.delete_item(img.id) is True
    assert not img_path.exists()
    assert store.get_item(img.id) is None
    assert store.delete_item("missing") is False


def test_output_store_tolerates_missing_files_and_corrupt_manifest(tmp_path):
    store = OutputStore(tmp_path / "outputs")
    item = store.save_bytes("image", b"PNG", prompt="ephemeral", params={})
    store.resolve_media_path(item.file).unlink()
    assert store.list_items() == []
    assert len(store.list_items(include_missing=True)) == 1

    store.manifest_path.write_text("{broken json", encoding="utf-8")
    assert store.list_items() == []


def test_media_client_status_image_music_video_and_errors(tmp_path):
    seen_paths: list[str] = []
    seen_auth: list[str | None] = []
    seen_payloads: list[dict] = []
    video_polls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        seen_auth.append(request.headers.get("authorization"))

        if request.url.path == "/_metrics":
            return httpx.Response(
                200,
                json={
                    "model": "qwen-image-2.1-turbo",
                    "category": "image",
                    "backend": "sdcpp",
                    "gpu": "L4",
                    "session": "s1",
                    "uptime_seconds": 120.0,
                    "remaining_seconds": 780.0,
                    "timeout_seconds": 900,
                    "est_cu_spent": 0.1267,
                    "cu_rate_hourly": 3.8,
                    "active_requests": 0,
                    "active_jobs": 0,
                },
            )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "upstream_ok": True})
        if request.url.path == "/v1/images/generations":
            body = json.loads(request.content)
            seen_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"b64_json": base64.b64encode(b"img-one").decode("ascii")},
                        {"b64_json": base64.b64encode(b"img-two").decode("ascii")},
                    ]
                },
            )
        if request.url.path == "/v1/audio/generations":
            body = json.loads(request.content)
            seen_payloads.append(body)
            return httpx.Response(
                200,
                json={"format": "wav", "sample_rate": 44100, "b64_audio": base64.b64encode(b"wav-bytes").decode("ascii")},
            )
        if request.url.path == "/v1/videos/generations":
            body = json.loads(request.content)
            seen_payloads.append(body)
            return httpx.Response(200, json={"id": "vid_abc", "status": "queued"})
        if request.url.path == "/v1/videos/vid_abc":
            video_polls["count"] += 1
            if video_polls["count"] == 1:
                return httpx.Response(200, json={"id": "vid_abc", "status": "running"})
            return httpx.Response(
                200,
                json={"id": "vid_abc", "status": "completed", "b64_video": base64.b64encode(b"mp4-bytes").decode("ascii")},
            )
        return httpx.Response(404, json={"detail": "not found"})

    store = OutputStore(tmp_path / "outputs")
    client = MediaClient(
        "http://127.0.0.1:8000",
        api_key="my-secret",
        transport=httpx.MockTransport(handler),
    )

    async def _run():
        st = await client.fetch_status()
        assert st.connected is True
        assert st.upstream_ok is True
        assert st.model == "qwen-image-2.1-turbo"
        assert st.gpu == "L4"
        assert seen_paths == ["/_metrics", "/health"]
        assert all(a == "Bearer my-secret" for a in seen_auth)

        # Image n=2
        items, paths = await client.generate_image(
            ImageRequest(prompt="neon cat", width=512, height=512, steps=8, guidance_scale=3.5, seed=100, n=2),
            store=store,
            status=st,
        )
        assert len(items) == 2 and len(paths) == 2
        assert items[0].params["seed"] == 100
        assert items[1].params["seed"] == 101
        assert seen_payloads[0]["guidance_scale"] == 3.5
        assert seen_payloads[0]["cfg_scale"] == 3.5

        # Music
        m_item, m_path = await client.generate_music(
            MusicRequest(prompt="synthwave", lyrics="la la", duration=12.0, steps=20, guidance_scale=12.0, seed=7),
            store=store,
            status=ServerStatus(model="music-ace-step", backend="music", gpu="T4"),
        )
        assert m_item is not None and m_path is not None and m_path.read_bytes() == b"wav-bytes"
        assert m_item.params["sample_rate"] == 44100

        # Video polling
        progress_events: list[tuple[str, str]] = []
        v_item, v_path = await client.generate_video(
            VideoRequest(prompt="waves", width=640, height=384, num_frames=25, fps=12, steps=20, guidance_scale=5.0, seed=9),
            store=store,
            status=ServerStatus(model="video-wan21-1.3b", backend="video", gpu="L4"),
            poll_interval=0.05,
            on_progress=lambda s, jid: progress_events.append((s, jid)),
        )
        assert v_item is not None and v_path is not None and v_path.read_bytes() == b"mp4-bytes"
        assert ("queued", "vid_abc") in progress_events
        assert ("running", "vid_abc") in progress_events
        assert ("completed", "vid_abc") in progress_events

    asyncio.run(_run())


def test_media_client_offline_and_video_failure(tmp_path):
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    offline_client = MediaClient("http://127.0.0.1:8000", transport=httpx.MockTransport(offline_handler))
    st = asyncio.run(offline_client.fetch_status())
    assert st.connected is False
    assert "Connection refused" in st.error

    def fail_video_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/videos/generations":
            return httpx.Response(200, json={"id": "vid_fail", "status": "queued"})
        if request.url.path == "/v1/videos/vid_fail":
            return httpx.Response(200, json={"id": "vid_fail", "status": "failed", "error": "CUDA OOM"})
        return httpx.Response(404)

    fail_client = MediaClient("http://127.0.0.1:8000", transport=httpx.MockTransport(fail_video_handler))
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        asyncio.run(fail_client.generate_video(VideoRequest(prompt="boom"), poll_interval=0.05))


def test_studio_status_does_not_reset_proxy_watchdog(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_IDLE_TIMEOUT", "900")
    monkeypatch.setenv("COLAB_API_CATEGORY", "image")
    monkeypatch.setenv("COLAB_API_MODEL_NAME", "qwen-image-2.1")
    monkeypatch.setenv("WATCHDOG_DRY_RUN", "1")
    proxy_app = create_proxy_app()

    with TestClient(proxy_app) as proxy_client:
        time.sleep(0.12)
        wd_before = proxy_client.get("/_watchdog").json()["idle_seconds"]

        # Route studio's httpx calls directly into proxy ASGI app
        async def _bridge(request: httpx.Request) -> httpx.Response:
            r = proxy_client.request(request.method, str(request.url.raw_path, "ascii"), headers=dict(request.headers), content=request.content)
            return httpx.Response(r.status_code, headers=dict(r.headers), content=r.content)

        studio_app = create_studio_app(
            output_dir=tmp_path / "outputs",
            transport=httpx.MockTransport(_bridge),
        )
        with TestClient(studio_app) as studio_client:
            resp = studio_client.get("/api/status")
            assert resp.status_code == 200
            data = resp.json()
            assert data["connected"] is True
            assert data["model"] == "qwen-image-2.1"

        wd_after = proxy_client.get("/_watchdog").json()["idle_seconds"]
        assert wd_after >= wd_before
