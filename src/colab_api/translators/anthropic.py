"""Anthropic Messages API (/v1/messages) <-> OpenAI Chat Completions translator."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any


def _extract_text_blocks(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p)
    return ""


def _convert_user_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out_parts: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            out_parts.append({"type": "text", "text": str(block.get("text", ""))})
        elif btype == "image":
            src = block.get("source") or {}
            if src.get("type") == "base64":
                mime = src.get("media_type", "image/png")
                data = src.get("data", "")
                out_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}})
            elif src.get("type") == "url":
                out_parts.append({"type": "image_url", "image_url": {"url": str(src.get("url", ""))}})
    if len(out_parts) == 1 and out_parts[0].get("type") == "text":
        return out_parts[0]["text"]
    return out_parts or ""


def anthropic_to_openai_request(payload: dict[str, Any], active_model: str) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []

    sys_prompt = _extract_text_blocks(payload.get("system"))
    if sys_prompt:
        messages.append({"role": "system", "content": sys_prompt})

    for msg in payload.get("messages") or []:
        role = msg.get("role", "user")
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": ""})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "tool_use":
                    args = block.get("input", {})
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name", "")),
                                "arguments": args if isinstance(args, str) else json.dumps(args),
                            },
                        }
                    )
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else (None if tool_calls else ""),
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)
        else:
            # User messages may interleave tool_result and normal text/image blocks
            normal_blocks: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    if normal_blocks:
                        messages.append({"role": "user", "content": _convert_user_content(normal_blocks)})
                        normal_blocks = []
                    tool_content = block.get("content")
                    if isinstance(tool_content, str):
                        text_val = tool_content
                    else:
                        text_val = _extract_text_blocks(tool_content)
                        if not text_val and tool_content:
                            text_val = json.dumps(tool_content, ensure_ascii=False)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id", "")),
                            "content": text_val or "",
                        }
                    )
                else:
                    normal_blocks.append(block)
            if normal_blocks:
                messages.append({"role": "user", "content": _convert_user_content(normal_blocks)})

    req: dict[str, Any] = {
        "model": active_model,
        "messages": messages,
        "stream": bool(payload.get("stream", False)),
    }
    if payload.get("max_tokens") is not None:
        req["max_tokens"] = int(payload["max_tokens"])
    if payload.get("temperature") is not None:
        req["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        req["top_p"] = payload["top_p"]
    if payload.get("stop_sequences"):
        req["stop"] = payload["stop_sequences"]

    tools = payload.get("tools") or []
    if tools:
        oai_tools = []
        for t in tools:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            oai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
        if oai_tools:
            req["tools"] = oai_tools

    tc = payload.get("tool_choice")
    if isinstance(tc, dict):
        tctype = tc.get("type")
        if tctype == "auto":
            req["tool_choice"] = "auto"
        elif tctype == "any":
            req["tool_choice"] = "required"
        elif tctype == "none":
            req["tool_choice"] = "none"
        elif tctype == "tool" and tc.get("name"):
            req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}

    if req["stream"]:
        req["stream_options"] = {"include_usage": True}
    return req


def _map_finish_reason(reason: str | None) -> str:
    if reason == "tool_calls":
        return "tool_use"
    if reason == "length":
        return "max_tokens"
    return "end_turn"


def openai_to_anthropic_response(data: dict[str, Any], requested_model: str) -> dict[str, Any]:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content_blocks: list[dict[str, Any]] = []

    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        content_blocks.append({"type": "thinking", "thinking": str(reasoning)})

    text = msg.get("content")
    if text:
        content_blocks.append({"type": "text", "text": str(text)})

    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_args = {"raw": raw_args}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                "name": fn.get("name", ""),
                "input": parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    usage = data.get("usage") or {}
    stop_reason = _map_finish_reason(choice.get("finish_reason"))
    if msg.get("tool_calls") and stop_reason == "end_turn":
        stop_reason = "tool_use"
    return {
        "id": f"msg_{data.get('id') or uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")


async def stream_openai_to_anthropic(
    lines: AsyncIterator[str],
    requested_model: str,
    *,
    keepalive_interval: float = 10.0,
) -> AsyncIterator[bytes]:
    msg_id = f"msg_{uuid.uuid4().hex[:16]}"
    yield _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )

    block_idx = -1
    active_kind: str | None = None  # thinking | text | tool
    tool_indices: dict[int, int] = {}
    closed_blocks: set[int] = set()
    stop_reason = "end_turn"
    input_tokens = 0
    output_tokens = 0

    def close_active() -> list[bytes]:
        nonlocal active_kind
        if active_kind is not None and block_idx >= 0:
            active_kind = None
            closed_blocks.add(block_idx)
            return [_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})]
        return []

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
                    yield _sse("ping", {"type": "ping"})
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
                input_tokens = int(usage.get("prompt_tokens") or input_tokens)
                output_tokens = int(usage.get("completion_tokens") or output_tokens)

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                stop_reason = _map_finish_reason(choice["finish_reason"])

            delta = choice.get("delta") or {}

            reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning_delta:
                if active_kind != "thinking":
                    for ev in close_active():
                        yield ev
                    block_idx += 1
                    active_kind = "thinking"
                    yield _sse(
                        "content_block_start",
                        {"type": "content_block_start", "index": block_idx, "content_block": {"type": "thinking", "thinking": ""}},
                    )
                yield _sse(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": block_idx, "delta": {"type": "thinking_delta", "thinking": reasoning_delta}},
                )

            text_delta = delta.get("content")
            if text_delta:
                if active_kind != "text":
                    for ev in close_active():
                        yield ev
                    block_idx += 1
                    active_kind = "text"
                    yield _sse(
                        "content_block_start",
                        {"type": "content_block_start", "index": block_idx, "content_block": {"type": "text", "text": ""}},
                    )
                yield _sse(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": block_idx, "delta": {"type": "text_delta", "text": text_delta}},
                )

            for tc in delta.get("tool_calls") or []:
                tc_idx = int(tc.get("index", 0))
                if tc_idx not in tool_indices:
                    for ev in close_active():
                        yield ev
                    block_idx += 1
                    active_kind = "tool"
                    tool_indices[tc_idx] = block_idx
                    fn = tc.get("function") or {}
                    yield _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                "name": fn.get("name", ""),
                                "input": {},
                            },
                        },
                    )
                cur_idx = tool_indices[tc_idx]
                fn = tc.get("function") or {}
                args_part = fn.get("arguments")
                if args_part and cur_idx not in closed_blocks:
                    yield _sse(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": cur_idx, "delta": {"type": "input_json_delta", "partial_json": args_part}},
                    )
    finally:
        if next_task is not None and not next_task.done():
            next_task.cancel()
            try:
                await next_task
            except (asyncio.CancelledError, StopAsyncIteration):
                pass

    for ev in close_active():
        yield ev
    if tool_indices and stop_reason == "end_turn":
        stop_reason = "tool_use"
    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})


def count_tokens_estimate(payload: dict[str, Any]) -> dict[str, int]:
    raw = json.dumps(payload, ensure_ascii=False)
    return {"input_tokens": max(1, len(raw) // 4)}
