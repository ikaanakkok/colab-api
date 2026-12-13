"""Tests for coding agent config writers (OpenCode, Pi, Codex, Claude) and CLI commands."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from colab_api.agents import claude_env, configure_codex, configure_opencode, configure_pi
from colab_api.cli import app
from colab_api.models_store import ModelEntry, all_models, load_saved_models, sanitize_model_id, upsert_saved_model


def test_agent_config_writers_preserve_existing(tmp_path):
    oc_file = tmp_path / "opencode.json"
    oc_file.write_text(json.dumps({"provider": {"existing": {"name": "Keep Me"}}}), encoding="utf-8")
    configure_opencode("http://127.0.0.1:8000", "qwen4-35b-a3b", 65536, config_file=oc_file)
    oc_data = json.loads(oc_file.read_text(encoding="utf-8"))
    assert "existing" in oc_data["provider"]
    assert oc_data["provider"]["colab-api"]["options"]["baseURL"] == "http://127.0.0.1:8000/v1"
    assert oc_data["provider"]["colab-api"]["options"]["apiKey"] == "colab-api"

    configure_opencode("http://127.0.0.1:8000", "qwen4-35b-a3b", 65536, config_file=oc_file, api_key="custom-oc")
    oc_data2 = json.loads(oc_file.read_text(encoding="utf-8"))
    assert oc_data2["provider"]["colab-api"]["options"]["apiKey"] == "custom-oc"

    pi_file = tmp_path / "models.json"
    pi_file.write_text(json.dumps({"providers": {"anthropic": {"baseUrl": "https://api.anthropic.com"}}}), encoding="utf-8")
    configure_pi("http://127.0.0.1:8000", "qwen4-35b-a3b", 65536, models_files=[pi_file], api_key="custom-pi")
    pi_data = json.loads(pi_file.read_text(encoding="utf-8"))
    assert "anthropic" in pi_data["providers"]
    assert pi_data["providers"]["colab-api"]["api"] == "openai-completions"
    assert pi_data["providers"]["colab-api"]["apiKey"] == "custom-pi"

    codex_file = tmp_path / "config.toml"
    codex_file.write_text('model = "gpt-5.4"\n\n[projects."/tmp"]\ntrust_level = "trusted"\n', encoding="utf-8")
    configure_codex("http://127.0.0.1:8000", "qwen4-35b-a3b", config_file=codex_file)
    # Call twice to confirm idempotency
    configure_codex("http://127.0.0.1:8000", "qwen4-35b-a3b", config_file=codex_file)
    txt = codex_file.read_text(encoding="utf-8")
    assert 'trust_level = "trusted"' in txt
    assert 'wire_api = "responses"' in txt
    assert txt.count("[profiles.colab-api]") == 1

    env = claude_env("http://127.0.0.1:8000", "qwen4-35b-a3b", ctx_size=65536)
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8000"
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "qwen4-35b-a3b"
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536"
    assert env["DISABLE_TELEMETRY"] == "1"
    assert env["DISABLE_ERROR_REPORTING"] == "1"


def test_cli_commands_and_model_saving(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
    runner = CliRunner()

    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    assert "colab-api" in res_help.stdout

    res_models = runner.invoke(app, ["models", "list"])
    assert res_models.exit_code == 0
    assert "qwen4-35b-uncensored" in res_models.stdout
    assert "qwen-image-2.1-turbo-uncensored" in res_models.stdout

    res_set = runner.invoke(app, ["config", "set", "gpu", "A100"])
    assert res_set.exit_code == 0
    res_show = runner.invoke(app, ["config", "show"])
    assert res_show.exit_code == 0
    assert "A100" in res_show.stdout

    # Model saving uses sanitized model ID
    default_id = sanitize_model_id("Qwen3-30B-A3B-Q4_K_M")
    upsert_saved_model(ModelEntry(name=default_id, url="https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF"))
    saved = load_saved_models()
    assert len(saved) == 1
    assert saved[0].name == "Qwen3-30B-A3B-Q4_K_M"
    assert any(m.name == "Qwen3-30B-A3B-Q4_K_M" and not m.is_builtin for m in all_models())


def test_cli_status_once_dashboard(tmp_path, monkeypatch):
    from unittest.mock import patch

    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
    runner = CliRunner()
    fake_metrics = {
        "session": "model-api",
        "model": "qwen4-35b-a3b",
        "category": "llm",
        "schema": "anthropic",
        "gpu": "L4",
        "backend": "strata",
        "uptime_seconds": 125.0,
        "cu_rate_hourly": 3.8,
        "est_cu_spent": 0.132,
        "remaining_seconds": 800.0,
        "timeout_seconds": 900,
        "active_requests": 1,
        "total_requests": 4,
        "total_input_tokens": 500,
        "total_output_tokens": 240,
        "live_tok_s": 52.4,
        "last_tok_s": 49.1,
        "avg_tok_s": 47.8,
        "in_flight": [
            {"ts": "15:40:00", "method": "POST", "path": "/v1/messages", "output_tokens": 30, "live_tok_s": 52.4, "elapsed_s": 0.6}
        ],
        "recent_requests": [
            {"ts": "15:39:10", "method": "POST", "path": "/v1/messages", "status": 200, "input_tokens": 100, "output_tokens": 80, "tok_s": 49.1, "duration_s": 1.63}
        ],
    }
    with patch("colab_api.cli._fetch_metrics", return_value=(True, fake_metrics)), patch(
        "colab_api.cli._fetch_sessions_text", return_value="model-api (L4)"
    ):
        res = runner.invoke(app, ["status", "--once"])
        assert res.exit_code == 0
        assert "52.4 tok/s" in res.stdout
        assert "LIVE" in res.stdout
        assert "/v1/messages" in res.stdout
        assert "0.132 CU" in res.stdout


def test_cli_gen_image_music_video_end_to_end(tmp_path, monkeypatch):
    import base64
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    png_bytes = b"\x89PNG\r\n\x1a\nmockpng"
    wav_bytes = b"RIFFmockwav"
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42mockmp4"

    class MockMedia(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/v1/videos/vid_1":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"id": "vid_1", "status": "completed", "b64_video": base64.b64encode(mp4_bytes).decode()}).encode()
                )
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if self.path == "/v1/images/generations":
                self.wfile.write(json.dumps({"data": [{"b64_json": base64.b64encode(png_bytes).decode()}]}).encode())
            elif self.path == "/v1/audio/generations":
                self.wfile.write(json.dumps({"b64_audio": base64.b64encode(wav_bytes).decode()}).encode())
            elif self.path == "/v1/videos/generations":
                self.wfile.write(json.dumps({"id": "vid_1", "status": "queued"}).encode())

    srv = HTTPServer(("127.0.0.1", 0), MockMedia)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
        runner = CliRunner()
        runner.invoke(app, ["config", "set", "local_port", str(port)])

        out_png = tmp_path / "pic.png"
        out_wav = tmp_path / "song.wav"
        out_mp4 = tmp_path / "clip.mp4"

        r_img = runner.invoke(app, ["gen", "image", "a cat", "-o", str(out_png)])
        assert r_img.exit_code == 0 and out_png.read_bytes() == png_bytes

        r_mus = runner.invoke(app, ["gen", "music", "lo-fi", "-o", str(out_wav)])
        assert r_mus.exit_code == 0 and out_wav.read_bytes() == wav_bytes

        r_vid = runner.invoke(app, ["gen", "video", "waves", "-o", str(out_mp4)])
        assert r_vid.exit_code == 0 and out_mp4.read_bytes() == mp4_bytes
    finally:
        srv.shutdown()
        srv.server_close()
