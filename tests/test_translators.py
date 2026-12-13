"""Tests for Anthropic /v1/messages and OpenAI /v1/responses translators + proxy endpoints."""

from __future__ import annotations

import asyncio
import json

from fastapi.testclient import TestClient

from colab_api.proxy import create_app
from colab_api.translators.anthropic import (
    anthropic_to_openai_request,
    openai_to_anthropic_response,
    stream_openai_to_anthropic,
)
from colab_api.translators.responses import (
    openai_to_responses_response,
    responses_to_openai_request,
    stream_openai_to_responses,
)


def test_anthropic_request_and_response_translation():
    anth_req = {
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": "You are helpful."}],
        "max_tokens": 512,
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            }
        ],
        "messages": [
            {"role": "user", "content": "Read foo.py"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "foo.py"}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "print(1)"}]},
        ],
    }
    oai = anthropic_to_openai_request(anth_req, active_model="qwen4-35b-a3b")
    assert oai["model"] == "qwen4-35b-a3b"
    assert oai["messages"][0] == {"role": "system", "content": "You are helpful."}
    assert oai["messages"][2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert oai["messages"][3] == {"role": "tool", "tool_call_id": "toolu_1", "content": "print(1)"}

    oai_resp = {
        "id": "chatcmpl-1",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "Checking file.",
                    "tool_calls": [
                        {"id": "call_99", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "bar.py"}'}}
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }
    anth_resp = openai_to_anthropic_response(oai_resp, requested_model="claude-sonnet-4-5")
    assert anth_resp["model"] == "claude-sonnet-4-5"
    assert anth_resp["stop_reason"] == "tool_use"
    assert anth_resp["content"][0] == {"type": "text", "text": "Checking file."}
    assert anth_resp["content"][1]["type"] == "tool_use"
    assert anth_resp["content"][1]["input"] == {"path": "bar.py"}


def test_anthropic_streaming_sse():
    async def _collect():
        async def lines():
            yield 'data: {"choices":[{"delta":{"content":"Hello "}}]}'
            yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"ls","arguments":"{\\"p\\":"}}]}}]}'
            yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\".\\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":5,"completion_tokens":7}}'
            yield "data: [DONE]"

        chunks = []
        async for b in stream_openai_to_anthropic(lines(), "claude-sonnet-4-5"):
            chunks.append(b.decode("utf-8"))
        return "".join(chunks)

    out = asyncio.run(_collect())
    assert "event: message_start" in out
    assert "text_delta" in out
    assert "input_json_delta" in out
    assert '"stop_reason": "tool_use"' in out
    assert '"input_tokens": 5' in out
    assert "event: message_stop" in out


def test_responses_translation_and_streaming():
    req_payload = {
        "model": "gpt-5",
        "instructions": "Be concise.",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "Run pwd"}]},
            {"type": "function_call", "call_id": "call_a", "name": "shell", "arguments": '{"cmd":"pwd"}'},
            {"type": "function_call_output", "call_id": "call_a", "output": "/tmp"},
        ],
        "tools": [{"type": "function", "name": "shell", "parameters": {"type": "object"}}],
    }
    oai = responses_to_openai_request(req_payload, active_model="active-model")
    assert oai["model"] == "active-model"
    assert oai["messages"][0]["role"] == "system"
    assert oai["messages"][2]["tool_calls"][0]["id"] == "call_a"
    assert oai["messages"][3]["role"] == "tool"

    oai_resp = {
        "id": "chat-2",
        "choices": [{"finish_reason": "stop", "message": {"content": "Done."}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
    }
    resp_obj = openai_to_responses_response(oai_resp, requested_model="gpt-5")
    assert resp_obj["object"] == "response"
    assert resp_obj["output"][0]["content"][0]["text"] == "Done."

    async def _collect_resp():
        async def lines():
            yield 'data: {"choices":[{"delta":{"content":"Hi"}}]}'
            yield 'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}'
            yield "data: [DONE]"

        out = []
        async for b in stream_openai_to_responses(lines(), "gpt-5"):
            out.append(b.decode("utf-8"))
        return "".join(out)

    sse = asyncio.run(_collect_resp())
    assert "event: response.created" in sse
    assert "event: response.output_text.delta" in sse
    assert "event: response.completed" in sse


def test_proxy_watchdog_and_count_tokens(monkeypatch):
    monkeypatch.setenv("COLAB_API_IDLE_TIMEOUT", "0")
    monkeypatch.setenv("WATCHDOG_DRY_RUN", "1")
    app = create_app()
    with TestClient(app) as client:
        wd1 = client.get("/_watchdog")
        assert wd1.status_code == 200
        idle1 = wd1.json()["idle_seconds"]
        wd2 = client.get("/_watchdog")
        assert wd2.status_code == 200
        assert wd2.json()["idle_seconds"] >= idle1

        m = client.get("/_metrics")
        assert m.status_code == 200
        assert m.json()["total_requests"] == 0
        assert "est_cu_spent" in m.json()

        ct = client.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "hello world"}]})
        assert ct.status_code == 200
        assert ct.json()["input_tokens"] >= 1


def test_proxy_end_to_end_streaming_metrics(monkeypatch):
    """Spin up a real local mock upstream HTTP server and verify streaming + /_metrics tok/s tracking."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"object":"list","data":[{"id":"active-model"}]}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [
                    b'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"world!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20}}\n\n',
                    b"data: [DONE]\n\n",
                ]
                for c in chunks:
                    self.wfile.write(c)
                    self.wfile.flush()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "id": "cmpl-1",
                            "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
                            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                        }
                    ).encode("utf-8")
                )

    srv = HTTPServer(("127.0.0.1", 0), MockUpstream)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setenv("COLAB_API_UPSTREAM_BASE", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("COLAB_API_IDLE_TIMEOUT", "0")
        monkeypatch.setenv("WATCHDOG_DRY_RUN", "1")
        monkeypatch.setenv("COLAB_API_GPU", "L4")
        monkeypatch.setenv("COLAB_API_CU_RATE", "3.8")
        app = create_app()
        with TestClient(app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["upstream_ok"] is True

            # 1) Anthropic /v1/messages streaming
            r1 = client.post(
                "/v1/messages",
                json={"model": "claude-sonnet-4-5", "max_tokens": 32, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r1.status_code == 200
            assert "message_stop" in r1.text

            # 2) Codex /v1/responses streaming
            r2 = client.post(
                "/v1/responses",
                json={"model": "gpt-5", "input": "hi", "stream": True},
            )
            assert r2.status_code == 200
            assert "response.completed" in r2.text

            # 3) OpenAI /v1/models (proxy_all non-SSE) and /v1/chat/completions (non-streaming + streaming)
            rmodels = client.get("/v1/models")
            assert rmodels.status_code == 200
            assert rmodels.json()["data"][0]["id"] == "active-model"

            r3 = client.post(
                "/v1/chat/completions",
                json={"model": "active-model", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r3.status_code == 200

            r4 = client.post(
                "/v1/chat/completions",
                json={"model": "active-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r4.status_code == 200
            assert "[DONE]" in r4.text

            m = client.get("/_metrics").json()
            assert m["total_requests"] == 5
            assert m["total_output_tokens"] == 26  # 8 + 8 + 2 + 8
            assert m["total_input_tokens"] == 41   # 12 + 12 + 5 + 12
            assert m["last_tok_s"] > 0
            assert m["avg_tok_s"] > 0
            assert len(m["recent_requests"]) == 5
            assert all("ttft_s" in r for r in m["recent_requests"])
            paths = {r["path"] for r in m["recent_requests"]}
            assert paths == {"/v1/models", "/v1/messages", "/v1/responses", "/v1/chat/completions"}
    finally:
        srv.shutdown()
        srv.server_close()


def test_proxy_api_key_cors_and_watchdog_trigger(monkeypatch):
    import time
    from unittest.mock import patch

    monkeypatch.setenv("COLAB_API_KEY", "secret-123")
    monkeypatch.setenv("COLAB_API_CORS", "http://localhost:3000")
    monkeypatch.setenv("COLAB_API_IDLE_TIMEOUT", "1")
    monkeypatch.setenv("WATCHDOG_DRY_RUN", "1")

    app = create_app()
    with patch("colab_api.proxy.os.kill") as mock_kill, TestClient(app) as client:
        # CORS preflight / header + Auth enforcement
        r_unauth = client.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "hi"}]})
        assert r_unauth.status_code == 401

        r_auth = client.post(
            "/v1/messages/count_tokens",
            headers={"Authorization": "Bearer secret-123", "Origin": "http://localhost:3000"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_auth.status_code == 200
        assert r_auth.headers.get("access-control-allow-origin") == "http://localhost:3000"

        # Wait > 1s for idle watchdog to fire
        time.sleep(1.4)
        wd = client.get("/_watchdog").json()
        assert wd["shutting_down"] is True
        assert mock_kill.called


def test_anthropic_edge_cases_and_keepalive_pings():
    # Assistant thinking-only turn uses "" (not None), input_schema None falls back cleanly, tool_result dict dumps JSON
    anth_req = {
        "model": "claude-sonnet-4-5",
        "tools": [{"name": "ping", "input_schema": None}],
        "messages": [
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": {"ok": True}}]},
        ],
    }
    oai = anthropic_to_openai_request(anth_req, active_model="active-model")
    assert oai["messages"][0] == {"role": "assistant", "content": ""}
    assert oai["messages"][1] == {"role": "tool", "tool_call_id": "t1", "content": '{"ok": true}'}
    assert oai["tools"][0]["function"]["parameters"] == {"type": "object", "properties": {}}

    # Non-streaming tool_calls forces stop_reason == "tool_use" even if finish_reason == "stop"
    oai_resp = {
        "id": "chat-tc",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"content": None, "tool_calls": [{"id": "c1", "function": {"name": "ping", "arguments": "{}"}}]},
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }
    anth_resp = openai_to_anthropic_response(oai_resp, "claude-sonnet-4-5")
    assert anth_resp["stop_reason"] == "tool_use"

    # Streaming keepalive pings + tool_use stop_reason fallback
    async def _collect_slow():
        async def slow_lines():
            await asyncio.sleep(0.12)
            yield 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"ping","arguments":"{}"}}]},"finish_reason":"stop"}]}'
            yield "data: [DONE]"

        out = []
        async for b in stream_openai_to_anthropic(slow_lines(), "claude-sonnet-4-5", keepalive_interval=0.04):
            out.append(b.decode("utf-8"))
        return "".join(out)

    sse = asyncio.run(_collect_slow())
    assert "event: ping" in sse
    assert '"stop_reason": "tool_use"' in sse
    assert "event: message_stop" in sse


def test_responses_stream_keepalive():
    async def _collect_slow():
        async def slow_lines():
            await asyncio.sleep(0.12)
            yield 'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}'
            yield "data: [DONE]"

        out = []
        async for b in stream_openai_to_responses(slow_lines(), "gpt-5", keepalive_interval=0.04):
            out.append(b.decode("utf-8"))
        return "".join(out)

    sse = asyncio.run(_collect_slow())
    assert ": keepalive" in sse
    assert "event: response.completed" in sse
