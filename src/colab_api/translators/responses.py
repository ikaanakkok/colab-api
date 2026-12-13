"""OpenAI Responses API (/v1/responses) <-> OpenAI Chat Completions translator (for Codex CLI)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any


def _extract_input_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in {"input_text", "output_text", "text"}:
                    parts.append(str(item.get("text", "")))
        return "\n".join(p for p in parts if p)
    return ""


def responses_to_openai_request(payload: dict[str, Any], active_model: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    instructions = payload.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    raw_input = payload.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "function_call":
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                                "type": "function",
                                "function": {
                                    "name": str(item.get("name", "")),
                                    "arguments": str(item.get("arguments", "{}")),
                                },
                            }
                        ],
                    }
                )
            elif itype == "function_call_output":
                out_val = item.get("output", "")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id", "")),
                        "content": out_val if isinstance(out_val, str) else json.dumps(out_val),
                    }
                )
            else:
                role = str(item.get("role") or "user")
                if role == "developer":
                    role = "system"
                messages.append({"role": role, "content": _extract_input_content(item.get("content"))})

    req: dict[str, Any] = {
        "model": active_model,
        "messages": messages or [{"role": "user", "content": ""}],
        "stream": bool(payload.get("stream", False)),
    }
    if payload.get("max_output_tokens") is not None:
        req["max_tokens"] = int(payload["max_output_tokens"])
    if payload.get("temperature") is not None:
        req["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        req["top_p"] = payload["top_p"]

    tools = payload.get("tools") or []
    oai_tools: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict) or t.get("type") != "function":
            continue
        if "function" in t and isinstance(t["function"], dict):
            oai_tools.append({"type": "function", "function": t["function"]})
        elif t.get("name"):
            oai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
    if oai_tools:
        req["tools"] = oai_tools

    if payload.get("tool_choice") is not None:
        req["tool_choice"] = payload["tool_choice"]
    if req["stream"]:
        req["stream_options"] = {"include_usage": True}
    return req


def openai_to_responses_response(data: dict[str, Any], requested_model: str) -> dict[str, Any]:
    resp_id = f"resp_{data.get('id') or uuid.uuid4().hex[:16]}"
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    output: list[dict[str, Any]] = []

    text = msg.get("content")
    if text:
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:12]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": str(text), "annotations": []}],
            }
        )

    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"
        output.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": fn.get("name", ""),
                "arguments": str(fn.get("arguments") or "{}"),
            }
        )

    usage = data.get("usage") or {}
    return {
        "id": resp_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": "completed",
        "model": requested_model,
        "output": output,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        },
    }


def _sse(event: str, data: dict[str, Any]) -> bytes:
    payload = {"type": event, **data}
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")


async def stream_openai_to_responses(
    lines: AsyncIterator[str],
    requested_model: str,
    *,
    keepalive_interval: float = 10.0,
) -> AsyncIterator[bytes]:
    resp_id = f"resp_{uuid.uuid4().hex[:16]}"
    msg_item_id = f"msg_{uuid.uuid4().hex[:12]}"
    created_at = int(time.time())

    base_resp = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "in_progress",
        "model": requested_model,
        "output": [],
    }
    yield _sse("response.created", {"response": base_resp})
    yield _sse("response.in_progress", {"response": base_resp})

    text_started = False
    text_output_idx = -1
    accumulated_text: list[str] = []
    next_output_idx = 0
    tool_items: dict[int, dict[str, Any]] = {}
    usage_obj = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

    async def _next_item() -> tuple[bool, str]:
        try:
            return True, await anext(it)
        except StopAsyncIteration:
            return False, ""

    it = aiter(lines)
    next_task: asyncio.Task[tuple[bool, str]] | None = None
    try:
        while True:
            if next_task is None:
                next_task = asyncio.create_task(_next_item())
            if keepalive_interval > 0:
                done, _ = await asyncio.wait({next_task}, timeout=keepalive_interval)
                if not done:
                    yield b": keepalive\n\n"
                    continue
            has_item, line = await next_task
            next_task = None
            if not has_item:
                break

            if not line or not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            try:
                chunk = json.loads(raw)
            except json.JSONDecodeError:
                continue

            usage = chunk.get("usage")
            if isinstance(usage, dict):
                usage_obj = {
                    "input_tokens": int(usage.get("prompt_tokens") or 0),
                    "output_tokens": int(usage.get("completion_tokens") or 0),
                    "total_tokens": int(usage.get("total_tokens") or 0),
                }

            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}

            text_delta = delta.get("content")
            if text_delta:
                if not text_started:
                    text_started = True
                    text_output_idx = next_output_idx
                    next_output_idx += 1
                    msg_item = {
                        "id": msg_item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    }
                    yield _sse("response.output_item.added", {"output_index": text_output_idx, "item": msg_item})
                    yield _sse(
                        "response.content_part.added",
                        {
                            "item_id": msg_item_id,
                            "output_index": text_output_idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        },
                    )
                accumulated_text.append(text_delta)
                yield _sse(
                    "response.output_text.delta",
                    {
                        "item_id": msg_item_id,
                        "output_index": text_output_idx,
                        "content_index": 0,
                        "delta": text_delta,
                    },
                )

            for tc in delta.get("tool_calls") or []:
                tc_idx = int(tc.get("index", 0))
                fn = tc.get("function") or {}
                if tc_idx not in tool_items:
                    out_idx = next_output_idx
                    next_output_idx += 1
                    item_id = f"fc_{uuid.uuid4().hex[:12]}"
                    call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                    item = {
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "name": fn.get("name", ""),
                        "arguments": "",
                        "_output_index": out_idx,
                    }
                    tool_items[tc_idx] = item
                    public_item = {k: v for k, v in item.items() if not k.startswith("_")}
                    yield _sse("response.output_item.added", {"output_index": out_idx, "item": public_item})
                item = tool_items[tc_idx]
                args_part = fn.get("arguments")
                if args_part:
                    item["arguments"] += args_part
                    yield _sse(
                        "response.function_call_arguments.delta",
                        {
                            "item_id": item["id"],
                            "output_index": item["_output_index"],
                            "delta": args_part,
                        },
                    )
    finally:
        if next_task is not None and not next_task.done():
            next_task.cancel()
            try:
                await next_task
            except (asyncio.CancelledError, StopAsyncIteration):
                pass

    final_output: list[dict[str, Any]] = []
    if text_started:
        full_text = "".join(accumulated_text)
        yield _sse(
            "response.output_text.done",
            {"item_id": msg_item_id, "output_index": text_output_idx, "content_index": 0, "text": full_text},
        )
        part_done = {"type": "output_text", "text": full_text, "annotations": []}
        yield _sse(
            "response.content_part.done",
            {"item_id": msg_item_id, "output_index": text_output_idx, "content_index": 0, "part": part_done},
        )
        done_msg = {
            "id": msg_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [part_done],
        }
        yield _sse("response.output_item.done", {"output_index": text_output_idx, "item": done_msg})
        final_output.append(done_msg)

    for item in sorted(tool_items.values(), key=lambda x: x["_output_index"]):
        out_idx = item["_output_index"]
        yield _sse(
            "response.function_call_arguments.done",
            {"item_id": item["id"], "output_index": out_idx, "arguments": item["arguments"]},
        )
        done_fc = {k: v for k, v in item.items() if not k.startswith("_")}
        done_fc["status"] = "completed"
        yield _sse("response.output_item.done", {"output_index": out_idx, "item": done_fc})
        final_output.append(done_fc)

    completed = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": "completed",
        "model": requested_model,
        "output": final_output,
        "usage": usage_obj,
    }
    yield _sse("response.completed", {"response": completed})
