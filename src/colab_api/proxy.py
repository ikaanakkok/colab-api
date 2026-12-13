"""Async FastAPI reverse proxy with idle watchdog, real-time metrics, /health, /v1/messages, and /v1/responses."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from colab_api.translators.anthropic import (
    anthropic_to_openai_request,
    count_tokens_estimate,
    openai_to_anthropic_response,
    stream_openai_to_anthropic,
)
from colab_api.translators.responses import (
    openai_to_responses_response,
    responses_to_openai_request,
    stream_openai_to_responses,
)


def create_app() -> FastAPI:
    tunnel_port = int(os.environ.get("COLAB_API_TUNNEL_PORT", "18000"))
    local_port = int(os.environ.get("COLAB_API_LOCAL_PORT", "8000"))
    idle_timeout = int(os.environ.get("COLAB_API_IDLE_TIMEOUT", "900"))
    session = os.environ.get("COLAB_API_SESSION", "model-api")
    active_model = os.environ.get("COLAB_API_MODEL_NAME", "active-model")
    category = os.environ.get("COLAB_API_CATEGORY", "llm")
    primary_schema = os.environ.get("COLAB_API_SCHEMA", "openai-chat")
    gpu_name = os.environ.get("COLAB_API_GPU", "L4")
    backend_name = os.environ.get("COLAB_API_BACKEND", "auto")
    cu_rate_hourly = float(os.environ.get("COLAB_API_CU_RATE", "3.8"))
    started_wall = float(os.environ.get("COLAB_API_STARTED_AT", str(time.time())))
    api_key = os.environ.get("COLAB_API_KEY", "").strip()
    cors_raw = os.environ.get("COLAB_API_CORS", "").strip()
    dry_run = os.environ.get("WATCHDOG_DRY_RUN", "0") == "1"
    upstream_base = os.environ.get("COLAB_API_UPSTREAM_BASE", f"http://127.0.0.1:{tunnel_port}")

    state: dict[str, Any] = {
        "active_requests": 0,
        "active_jobs": set(),
        "last_activity": time.monotonic(),
        "shutting_down": False,
        "shutdown_triggered": False,
        "local_port": local_port,
        "upstream": upstream_base,
        # Real-time throughput & request tracking
        "started_wall": started_wall,
        "total_requests": 0,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
        "total_gen_seconds": 0.0,
        "last_tok_s": 0.0,
        "in_flight": {},
        "recent_requests": deque(maxlen=50),
    }
    client_holder: dict[str, httpx.AsyncClient | None] = {"client": None}

    def begin_request(method: str, path: str) -> str:
        rid = uuid.uuid4().hex[:8]
        state["active_requests"] += 1
        state["last_activity"] = time.monotonic()
        state["in_flight"][rid] = {
            "id": rid,
            "method": method,
            "path": path,
            "started_mono": time.monotonic(),
            "first_token_mono": None,
            "ts": time.strftime("%H:%M:%S"),
            "input_tokens": 0,
            "output_tokens": 0,
            "live_tok_s": 0.0,
        }
        return rid

    def update_stream_progress(rid: str, delta_chars: int = 0, in_tok: int = 0, out_tok: int = 0) -> None:
        entry = state["in_flight"].get(rid)
        if not entry:
            return
        now = time.monotonic()
        if delta_chars > 0 and entry["first_token_mono"] is None:
            entry["first_token_mono"] = now
        if in_tok:
            entry["input_tokens"] = in_tok
        if out_tok:
            entry["output_tokens"] = out_tok
        elif delta_chars > 0:
            entry["output_tokens"] += max(1, delta_chars // 4) if delta_chars >= 4 else 1
        base_t = entry["first_token_mono"] or entry["started_mono"]
        elapsed = max(0.05, now - base_t)
        entry["live_tok_s"] = round(entry["output_tokens"] / elapsed, 1)

    def end_request(rid: str, status_code: int, in_tok: int | None = None, out_tok: int | None = None) -> None:
        state["active_requests"] = max(0, state["active_requests"] - 1)
        state["last_activity"] = time.monotonic()
        entry = state["in_flight"].pop(rid, None)
        if not entry:
            return
        now = time.monotonic()
        duration = max(0.01, now - entry["started_mono"])
        ft = entry.get("first_token_mono")
        ttft_s = round(max(0.0, ft - entry["started_mono"]), 2) if ft is not None else 0.0
        decode_s = max(0.05, now - ft) if ft is not None else duration
        final_in = in_tok if in_tok is not None else entry["input_tokens"]
        final_out = out_tok if out_tok is not None else entry["output_tokens"]
        tok_s = round(final_out / decode_s, 1) if final_out > 0 else 0.0

        state["total_requests"] += 1
        state["total_input_tokens"] += final_in
        state["total_output_tokens"] += final_out
        if final_out > 0:
            state["total_gen_seconds"] += decode_s
            state["last_tok_s"] = tok_s

        rec = {
            "ts": entry["ts"],
            "method": entry["method"],
            "path": entry["path"],
            "status": status_code,
            "input_tokens": final_in,
            "output_tokens": final_out,
            "ttft_s": ttft_s,
            "tok_s": tok_s,
            "duration_s": round(duration, 2),
        }
        state["recent_requests"].appendleft(rec)
        if final_out > 0:
            ttft_txt = f"ttft={ttft_s:.2f}s | " if ft is not None else ""
            tok_part = f"in={final_in} out={final_out} | {ttft_txt}{tok_s:.1f} tok/s"
        else:
            tok_part = f"status={status_code}"
        print(
            f"[api] {rec['ts']} {rec['method']} {rec['path']} {status_code} | {tok_part} | {duration:.2f}s",
            flush=True,
        )

    async def trigger_shutdown(reason: str) -> None:
        if state["shutting_down"]:
            return
        state["shutting_down"] = True
        state["shutdown_triggered"] = True
        print(f"[watchdog] {reason}", flush=True)
        if not dry_run:
            try:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "colab_api.cli",
                    "stop",
                    "--skip-proxy-kill",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                )
                await asyncio.wait_for(proc.wait(), timeout=45.0)
            except Exception as exc:
                print(f"[watchdog] stop error: {exc}", flush=True)
        os.kill(os.getpid(), signal.SIGTERM)

    async def watchdog_loop() -> None:
        if idle_timeout <= 0:
            return
        interval = min(5.0, max(0.5, idle_timeout / 4.0))
        while not state["shutting_down"]:
            await asyncio.sleep(interval)
            if state["active_requests"] > 0 or state["active_jobs"]:
                continue
            idle = time.monotonic() - state["last_activity"]
            if idle >= idle_timeout:
                await trigger_shutdown(
                    f"Idle for {idle:.1f}s (>= {idle_timeout}s) with 0 active requests. Stopping Colab session '{session}'..."
                )
                break

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        limits = httpx.Limits(max_keepalive_connections=32, max_connections=64)
        client_holder["client"] = httpx.AsyncClient(base_url=upstream_base, timeout=None, limits=limits)
        task = asyncio.create_task(watchdog_loop())
        try:
            yield
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            if client_holder["client"] is not None:
                await client_holder["client"].aclose()

    app = FastAPI(title="colab-api Proxy", lifespan=lifespan)

    if cors_raw:
        origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def _auth_failed(request: Request) -> JSONResponse | None:
        if not api_key:
            return None
        auth_h = request.headers.get("authorization", "")
        x_key = request.headers.get("x-api-key", "")
        if auth_h == f"Bearer {api_key}" or x_key == api_key:
            return None
        return JSONResponse(status_code=401, content={"error": "Unauthorized"})

    @app.get("/_watchdog")
    async def watchdog_status():
        """Inspect idle timer without resetting last_activity."""
        idle = time.monotonic() - state["last_activity"]
        remaining = max(0.0, idle_timeout - idle) if idle_timeout > 0 else -1.0
        return JSONResponse(
            {
                "session": session,
                "model": active_model,
                "category": category,
                "schema": primary_schema,
                "upstream": upstream_base,
                "idle_seconds": round(idle, 2),
                "remaining_seconds": round(remaining, 2),
                "timeout_seconds": idle_timeout,
                "active_requests": state["active_requests"],
                "active_jobs": len(state["active_jobs"]),
                "shutting_down": state["shutting_down"],
            }
        )

    @app.get("/_metrics")
    async def metrics_status():
        """Return real-time throughput, CU cost estimate, and API request history without resetting watchdog."""
        now_wall = time.time()
        now_mono = time.monotonic()
        uptime_s = max(0.0, now_wall - state["started_wall"])
        idle = now_mono - state["last_activity"]
        remaining = max(0.0, idle_timeout - idle) if idle_timeout > 0 else -1.0
        avg_tok_s = (
            round(state["total_output_tokens"] / state["total_gen_seconds"], 1)
            if state["total_gen_seconds"] > 0
            else 0.0
        )
        in_flight_list = [
            {
                "id": v["id"],
                "method": v["method"],
                "path": v["path"],
                "ts": v["ts"],
                "elapsed_s": round(now_mono - v["started_mono"], 1),
                "output_tokens": v["output_tokens"],
                "live_tok_s": v["live_tok_s"],
            }
            for v in state["in_flight"].values()
        ]
        live_tok_s = sum(item["live_tok_s"] for item in in_flight_list)
        est_cu = round((uptime_s / 3600.0) * cu_rate_hourly, 4)

        return JSONResponse(
            {
                "session": session,
                "model": active_model,
                "category": category,
                "schema": primary_schema,
                "gpu": gpu_name,
                "backend": backend_name,
                "uptime_seconds": round(uptime_s, 1),
                "cu_rate_hourly": cu_rate_hourly,
                "est_cu_spent": est_cu,
                "idle_seconds": round(idle, 1),
                "remaining_seconds": round(remaining, 1),
                "timeout_seconds": idle_timeout,
                "active_requests": state["active_requests"],
                "active_jobs": len(state["active_jobs"]),
                "total_requests": state["total_requests"],
                "total_input_tokens": state["total_input_tokens"],
                "total_output_tokens": state["total_output_tokens"],
                "live_tok_s": round(live_tok_s, 1),
                "last_tok_s": state["last_tok_s"],
                "avg_tok_s": avg_tok_s,
                "in_flight": in_flight_list,
                "recent_requests": list(state["recent_requests"]),
                "shutting_down": state["shutting_down"],
            }
        )

    @app.get("/health")
    async def health():
        """Check upstream health without resetting last_activity."""
        client = client_holder["client"]
        upstream_ok = False
        if client is not None:
            try:
                check_path = "/health" if category != "llm" else "/v1/models"
                resp = await client.get(check_path, timeout=3.0)
                upstream_ok = resp.status_code < 500
            except Exception:
                upstream_ok = False
        return JSONResponse(
            {
                "status": "ok" if upstream_ok else "degraded",
                "upstream_ok": upstream_ok,
                "model": active_model,
                "category": category,
                "schema": primary_schema,
                "shutting_down": state["shutting_down"],
            },
            status_code=200 if upstream_ok else 503,
        )

    def _inspect_oai_sse_line(rid: str, line: str) -> tuple[int | None, int | None]:
        """Extract delta char count or exact usage tokens from an upstream OpenAI SSE line."""
        if not line or not line.startswith("data: "):
            return None, None
        raw = line[6:].strip()
        if raw == "[DONE]":
            return None, None
        try:
            chunk = json.loads(raw)
        except json.JSONDecodeError:
            return None, None
        in_tok = None
        out_tok = None
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                in_tok = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                out_tok = int(usage["completion_tokens"])
        delta_chars = 0
        choices = chunk.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            delta_chars += len(str(delta.get("content") or ""))
            delta_chars += len(str(delta.get("reasoning_content") or delta.get("reasoning") or ""))
            for tc in delta.get("tool_calls") or []:
                delta_chars += len(str((tc.get("function") or {}).get("arguments") or ""))
        update_stream_progress(rid, delta_chars=delta_chars, in_tok=in_tok or 0, out_tok=out_tok or 0)
        return in_tok, out_tok

    @app.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request):
        if denied := _auth_failed(request):
            return denied
        payload = await request.json()
        return JSONResponse(count_tokens_estimate(payload))

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        if denied := _auth_failed(request):
            return denied
        if state["shutting_down"]:
            return JSONResponse(
                status_code=503,
                content={"type": "error", "error": {"type": "api_error", "message": "Server is shutting down"}},
            )
        client = client_holder["client"]
        assert client is not None

        payload = await request.json()
        req_model = str(payload.get("model") or active_model)
        oai_payload = anthropic_to_openai_request(payload, active_model)
        rid = begin_request("POST", "/v1/messages")

        if oai_payload.get("stream"):
            try:
                req = client.build_request("POST", "/v1/chat/completions", json=oai_payload)
                upstream_resp = await client.send(req, stream=True)
            except Exception as exc:
                end_request(rid, 502)
                return JSONResponse(
                    status_code=502,
                    content={"type": "error", "error": {"type": "api_error", "message": f"Upstream unavailable: {exc}"}},
                )

            if upstream_resp.status_code >= 400:
                body = await upstream_resp.aread()
                await upstream_resp.aclose()
                end_request(rid, upstream_resp.status_code)
                return JSONResponse(
                    status_code=upstream_resp.status_code,
                    content={"type": "error", "error": {"type": "api_error", "message": body.decode("utf-8", "replace")}},
                )

            async def sse_gen():
                final_in: int | None = None
                final_out: int | None = None
                try:
                    async def lines():
                        nonlocal final_in, final_out
                        async for line in upstream_resp.aiter_lines():
                            state["last_activity"] = time.monotonic()
                            i_t, o_t = _inspect_oai_sse_line(rid, line)
                            if i_t is not None:
                                final_in = i_t
                            if o_t is not None:
                                final_out = o_t
                            yield line

                    async for out_bytes in stream_openai_to_anthropic(lines(), req_model):
                        yield out_bytes
                finally:
                    await upstream_resp.aclose()
                    end_request(rid, upstream_resp.status_code, final_in, final_out)

            return StreamingResponse(sse_gen(), media_type="text/event-stream")

        try:
            upstream_resp = await client.post("/v1/chat/completions", json=oai_payload)
            if upstream_resp.status_code >= 400:
                end_request(rid, upstream_resp.status_code)
                return JSONResponse(
                    status_code=upstream_resp.status_code,
                    content={"type": "error", "error": {"type": "api_error", "message": upstream_resp.text}},
                )
            data = upstream_resp.json()
            usage = data.get("usage") or {}
            end_request(
                rid,
                200,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )
            return JSONResponse(openai_to_anthropic_response(data, req_model))
        except Exception as exc:
            end_request(rid, 502)
            return JSONResponse(
                status_code=502,
                content={"type": "error", "error": {"type": "api_error", "message": f"Upstream unavailable: {exc}"}},
            )

    @app.post("/v1/responses")
    async def openai_responses(request: Request):
        if denied := _auth_failed(request):
            return denied
        if state["shutting_down"]:
            return JSONResponse(status_code=503, content={"error": "Server is shutting down"})
        client = client_holder["client"]
        assert client is not None

        payload = await request.json()
        req_model = str(payload.get("model") or active_model)
        oai_payload = responses_to_openai_request(payload, active_model)
        rid = begin_request("POST", "/v1/responses")

        if oai_payload.get("stream"):
            try:
                req = client.build_request("POST", "/v1/chat/completions", json=oai_payload)
                upstream_resp = await client.send(req, stream=True)
            except Exception as exc:
                end_request(rid, 502)
                return JSONResponse(status_code=502, content={"error": f"Upstream unavailable: {exc}"})

            if upstream_resp.status_code >= 400:
                body = await upstream_resp.aread()
                await upstream_resp.aclose()
                end_request(rid, upstream_resp.status_code)
                return JSONResponse(
                    status_code=upstream_resp.status_code,
                    content={"error": body.decode("utf-8", "replace")},
                )

            async def sse_gen():
                final_in: int | None = None
                final_out: int | None = None
                try:
                    async def lines():
                        nonlocal final_in, final_out
                        async for line in upstream_resp.aiter_lines():
                            state["last_activity"] = time.monotonic()
                            i_t, o_t = _inspect_oai_sse_line(rid, line)
                            if i_t is not None:
                                final_in = i_t
                            if o_t is not None:
                                final_out = o_t
                            yield line

                    async for out_bytes in stream_openai_to_responses(lines(), req_model):
                        yield out_bytes
                finally:
                    await upstream_resp.aclose()
                    end_request(rid, upstream_resp.status_code, final_in, final_out)

            return StreamingResponse(sse_gen(), media_type="text/event-stream")

        try:
            upstream_resp = await client.post("/v1/chat/completions", json=oai_payload)
            if upstream_resp.status_code >= 400:
                end_request(rid, upstream_resp.status_code)
                return JSONResponse(status_code=upstream_resp.status_code, content={"error": upstream_resp.text})
            data = upstream_resp.json()
            usage = data.get("usage") or {}
            end_request(
                rid,
                200,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
            )
            return JSONResponse(openai_to_responses_response(data, req_model))
        except Exception as exc:
            end_request(rid, 502)
            return JSONResponse(
                status_code=502,
                content={"type": "error", "error": {"type": "api_error", "message": f"Upstream unavailable: {exc}"}},
            )

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    async def proxy_all(request: Request, full_path: str):
        if denied := _auth_failed(request):
            return denied
        if state["shutting_down"]:
            return JSONResponse(status_code=503, content={"error": "Server is shutting down"})
        client = client_holder["client"]
        assert client is not None

        url = f"/{full_path}"
        req_path = url
        if request.url.query:
            url = f"{url}?{request.url.query}"
        headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in {"host", "content-length", "connection"}
        }
        body = await request.body()

        is_video_poll = request.method == "GET" and full_path.startswith("v1/videos/")
        if is_video_poll:
            rid = begin_request(request.method, req_path)
            try:
                resp = await client.request(request.method, url, headers=headers, content=body)
                if resp.status_code == 200:
                    try:
                        info = resp.json()
                        jid = info.get("id")
                        if jid and info.get("status") in {"queued", "running"}:
                            state["active_jobs"].add(jid)
                        elif jid:
                            state["active_jobs"].discard(jid)
                    except Exception:
                        pass
                resp_headers = {
                    k: v
                    for k, v in resp.headers.items()
                    if k.lower() not in {"content-length", "transfer-encoding", "connection"}
                }
                end_request(rid, resp.status_code)
                return JSONResponse(content=resp.json(), status_code=resp.status_code, headers=resp_headers)
            except Exception as exc:
                end_request(rid, 502)
                return JSONResponse(status_code=502, content={"error": f"Upstream Colab tunnel unavailable: {exc}"})

        rid = begin_request(request.method, req_path)
        try:
            req = client.build_request(method=request.method, url=url, headers=headers, content=body)
            upstream_resp = await client.send(req, stream=True)
        except Exception as exc:
            end_request(rid, 502)
            return JSONResponse(
                status_code=502,
                content={"error": f"Upstream Colab tunnel unavailable: {exc}"},
            )

        resp_headers = {
            k: v
            for k, v in upstream_resp.headers.items()
            if k.lower() not in {"content-length", "transfer-encoding", "connection"}
        }

        if request.method == "POST" and full_path == "v1/videos/generations" and upstream_resp.status_code < 400:
            raw_body = await upstream_resp.aread()
            await upstream_resp.aclose()
            end_request(rid, upstream_resp.status_code)
            try:
                parsed = json.loads(raw_body)
                if parsed.get("id"):
                    state["active_jobs"].add(parsed["id"])
                return JSONResponse(content=parsed, status_code=upstream_resp.status_code, headers=resp_headers)
            except Exception:
                return JSONResponse(status_code=upstream_resp.status_code, content={"raw": raw_body.decode("utf-8", "replace")})

        is_sse = "text/event-stream" in (upstream_resp.headers.get("content-type") or "").lower()

        # For non-streaming JSON responses on chat/completions, parse usage tokens cleanly
        if not is_sse and full_path == "v1/chat/completions":
            raw_body = await upstream_resp.aread()
            await upstream_resp.aclose()
            in_t, out_t = 0, 0
            try:
                parsed = json.loads(raw_body)
                usage = parsed.get("usage") or {}
                in_t = int(usage.get("prompt_tokens") or 0)
                out_t = int(usage.get("completion_tokens") or 0)
            except Exception:
                parsed = None
            end_request(rid, upstream_resp.status_code, in_t, out_t)
            if parsed is not None:
                return JSONResponse(content=parsed, status_code=upstream_resp.status_code, headers=resp_headers)
            return JSONResponse(status_code=upstream_resp.status_code, content={"raw": raw_body.decode("utf-8", "replace")})

        async def stream_generator():
            final_in: int | None = None
            final_out: int | None = None
            buf = ""
            it = aiter(upstream_resp.aiter_raw())

            async def _next_chunk() -> tuple[bool, bytes]:
                try:
                    return True, await anext(it)
                except StopAsyncIteration:
                    return False, b""

            next_task: asyncio.Task[tuple[bool, bytes]] | None = None
            try:
                while True:
                    if not is_sse:
                        has_chunk, chunk = await _next_chunk()
                        if not has_chunk:
                            break
                    else:
                        if next_task is None:
                            next_task = asyncio.create_task(_next_chunk())
                        done, _ = await asyncio.wait({next_task}, timeout=10.0)
                        if not done:
                            yield b": keepalive\n\n"
                            continue
                        has_chunk, chunk = await next_task
                        next_task = None
                        if not has_chunk:
                            break

                    state["last_activity"] = time.monotonic()
                    if is_sse:
                        buf += chunk.decode("utf-8", "replace")
                        while "\n" in buf:
                            line, buf = buf.split("\n", 1)
                            i_t, o_t = _inspect_oai_sse_line(rid, line.strip())
                            if i_t is not None:
                                final_in = i_t
                            if o_t is not None:
                                final_out = o_t
                    yield chunk
            finally:
                if next_task is not None and not next_task.done():
                    next_task.cancel()
                    try:
                        await next_task
                    except (asyncio.CancelledError, StopAsyncIteration):
                        pass
                await upstream_resp.aclose()
                end_request(rid, upstream_resp.status_code, final_in, final_out)

        return StreamingResponse(
            stream_generator(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    return app


def main() -> None:
    local_port = int(os.environ.get("COLAB_API_LOCAL_PORT", "8000"))
    tunnel_port = int(os.environ.get("COLAB_API_TUNNEL_PORT", "18000"))
    idle_timeout = int(os.environ.get("COLAB_API_IDLE_TIMEOUT", "900"))
    print(
        f"[watchdog] Listening on http://127.0.0.1:{local_port} -> http://127.0.0.1:{tunnel_port} "
        f"(idle timeout: {idle_timeout}s)",
        flush=True,
    )
    uvicorn.run(create_app(), host="127.0.0.1", port=local_port, log_level="warning")


if __name__ == "__main__":
    main()
