"""Tests for the FastAPI Media Studio server and upgraded `colab-api studio/ui/gen` CLI."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from colab_api import cli as cli_mod
from colab_api.cli import app as cli_app
from colab_api.media_harness import OutputStore, default_output_dir
from colab_api.studio import WEB_DIR, _resolve_static_asset, create_studio_app


def _make_mock_transport():
    poll_counts: dict[str, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/_metrics":
            return httpx.Response(
                200,
                json={
                    "model": "qwen-image-2.1-turbo",
                    "category": "image",
                    "backend": "sdcpp",
                    "gpu": "L4",
                    "session": "model-api",
                    "uptime_seconds": 42.0,
                    "remaining_seconds": 858.0,
                    "timeout_seconds": 900,
                    "est_cu_spent": 0.044,
                    "cu_rate_hourly": 3.8,
                    "active_requests": 0,
                    "active_jobs": 0,
                },
            )
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "upstream_ok": True})
        if request.url.path == "/v1/images/generations":
            return httpx.Response(
                200,
                json={"data": [{"b64_json": base64.b64encode(b"\x89PNG\r\n\x1a\nmockpng").decode("ascii")}]},
            )
        if request.url.path == "/v1/audio/generations":
            return httpx.Response(
                200,
                json={"format": "wav", "sample_rate": 44100, "b64_audio": base64.b64encode(b"RIFFmockwav").decode("ascii")},
            )
        if request.url.path == "/v1/videos/generations":
            return httpx.Response(200, json={"id": "vid_123", "status": "queued"})
        if request.url.path == "/v1/videos/vid_123":
            poll_counts["vid_123"] = poll_counts.get("vid_123", 0) + 1
            if poll_counts["vid_123"] == 1:
                return httpx.Response(200, json={"id": "vid_123", "status": "running"})
            return httpx.Response(
                200,
                json={"id": "vid_123", "status": "completed", "b64_video": base64.b64encode(b"ftypmp4mock").decode("ascii")},
            )
        return httpx.Response(404, json={"detail": "not found"})

    return httpx.MockTransport(handler)


def _wait_job_done(client: TestClient, job_id: str) -> dict:
    for _ in range(50):
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        job = res.json()["job"]
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish in time")


def test_studio_serves_ui_status_and_blocks_traversal(tmp_path):
    app = create_studio_app(output_dir=tmp_path / "outputs", transport=_make_mock_transport(), poll_interval=0.05)
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "colab-api Studio" in r_html.text
        assert 'id="inspectorDialog"' in r_html.text

        assert client.get("/static/styles.css").status_code == 200
        assert client.get("/static/app.js").status_code == 200

        # Read-only status endpoint works, and no start/stop endpoints exist
        st = client.get("/api/status").json()
        assert st["connected"] is True
        assert st["model"] == "qwen-image-2.1-turbo"
        assert st["gpu"] == "L4"

        assert client.post("/api/start").status_code in {404, 405}
        assert client.post("/api/stop").status_code in {404, 405}

        # Path traversal security
        assert client.get("/outputs/../../etc/passwd").status_code == 404
        assert client.get("/static/../../pyproject.toml").status_code == 404


def test_studio_offline_still_serves_gallery(tmp_path):
    store = OutputStore(tmp_path / "outputs")
    item = store.save_bytes("image", b"\x89PNG\r\n\x1a\nhi", prompt="offline gallery item", params={"seed": 12})

    def offline(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=req)

    app = create_studio_app(output_dir=tmp_path / "outputs", transport=httpx.MockTransport(offline))
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["connected"] is False
        assert st["total_outputs"] == 1
        out = client.get("/api/outputs").json()
        assert len(out["items"]) == 1
        assert out["items"][0]["id"] == item.id
        assert client.get(f"/outputs/{item.file}").status_code == 200


def test_studio_end_to_end_image_music_video_and_crud(tmp_path):
    app = create_studio_app(output_dir=tmp_path / "outputs", transport=_make_mock_transport(), poll_interval=0.05)
    with TestClient(app) as client:
        # Image
        r_img = client.post("/api/generate/image", json={"prompt": "sunlit atrium", "width": 512, "height": 512, "steps": 8, "guidance_scale": 1.0, "seed": 42, "n": 1})
        assert r_img.status_code == 202
        img_job = _wait_job_done(client, r_img.json()["job"]["id"])
        assert img_job["status"] == "completed"
        assert len(img_job["item_ids"]) == 1

        # Music
        r_mus = client.post("/api/generate/music", json={"prompt": "lo-fi beats", "lyrics": "[instrumental]", "duration": 10, "steps": 20, "seed": 7})
        assert r_mus.status_code == 202
        mus_job = _wait_job_done(client, r_mus.json()["job"]["id"])
        assert mus_job["status"] == "completed"

        # Video
        r_vid = client.post("/api/generate/video", json={"prompt": "ocean waves", "width": 640, "height": 384, "num_frames": 25, "fps": 12, "steps": 20, "seed": 3})
        assert r_vid.status_code == 202
        vid_job = _wait_job_done(client, r_vid.json()["job"]["id"])
        assert vid_job["status"] == "completed"

        # List outputs & download files
        all_items = client.get("/api/outputs").json()["items"]
        assert len(all_items) == 3
        for item in all_items:
            dl = client.get(f"/outputs/{item['file']}")
            assert dl.status_code == 200

        # Patch favorite + note
        target_id = all_items[0]["id"]
        patched = client.patch(f"/api/outputs/{target_id}", json={"favorite": True, "note": "Keep this one"})
        assert patched.status_code == 200
        assert patched.json()["item"]["favorite"] is True
        assert patched.json()["item"]["note"] == "Keep this one"

        favs = client.get("/api/outputs?favorite=true").json()["items"]
        assert [i["id"] for i in favs] == [target_id]

        # Delete
        deleted = client.delete(f"/api/outputs/{target_id}")
        assert deleted.status_code == 200
        assert client.get(f"/api/outputs/{target_id}").status_code == 404
        assert len(client.get("/api/outputs").json()["items"]) == 2


def test_cli_studio_ui_and_gen_commands(tmp_path):
    runner = CliRunner()
    assert runner.invoke(cli_app, ["studio", "--help"]).exit_code == 0
    assert runner.invoke(cli_app, ["ui", "--help"]).exit_code == 0
    gen_help = runner.invoke(cli_app, ["gen", "--help"])
    assert gen_help.exit_code == 0
    assert "list" in gen_help.stdout

    store = OutputStore(tmp_path / "outputs")
    item = store.save_bytes("image", b"png", prompt="cli gallery test", params={"seed": 1}, model="sd-turbo")
    res = runner.invoke(
        cli_app,
        ["gen", "list", "--output-dir", str(tmp_path / "outputs")],
        env={"COLUMNS": "160"},
    )
    assert res.exit_code == 0
    assert item.id in res.stdout
    assert "cli gallery test" in res.stdout


def test_default_output_dir_uses_web_outputs_and_launch_studio(monkeypatch, tmp_path):
    monkeypatch.delenv("COLAB_API_OUTPUT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    expected = (WEB_DIR / "outputs").resolve()
    assert default_output_dir().resolve() == expected

    captured: dict[str, Path] = {}

    def fake_run_studio(**kwargs):
        captured["output_dir"] = kwargs["output_dir"]

    with (
        patch.object(cli_mod, "check_port_free", return_value=True),
        patch.object(cli_mod, "run_studio", side_effect=fake_run_studio),
    ):
        cli_mod._launch_studio("127.0.0.1", 8080, None, None, False)

    assert captured["output_dir"] == expected

    custom_dir = tmp_path / "custom-outputs"
    monkeypatch.setenv("COLAB_API_OUTPUT_DIR", str(custom_dir))
    assert default_output_dir() == custom_dir

    # Static asset resolver must never serve files under web/outputs/
    fake_output = tmp_path / "web" / "outputs" / "manifest.json"
    fake_output.parent.mkdir(parents=True)
    fake_output.write_text("{}", encoding="utf-8")
    with patch("colab_api.studio.WEB_DIR", tmp_path / "web"):
        assert _resolve_static_asset("outputs/manifest.json") is None
