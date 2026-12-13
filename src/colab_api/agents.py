"""Auto-configure and launch coding agents (Claude Code, Codex CLI, OpenCode, Pi)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console

AGENT_CHOICES = ("claude", "codex", "opencode", "pi")


def check_proxy_ready(local_port: int) -> tuple[bool, dict[str, Any]]:
    try:
        resp = httpx.get(f"http://127.0.0.1:{local_port}/_watchdog", timeout=3.0)
        if resp.status_code == 200:
            return True, resp.json()
    except Exception:
        pass
    return False, {}


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def configure_opencode(
    base_url: str,
    model_id: str,
    ctx_size: int,
    config_file: Path | None = None,
    *,
    api_key: str = "",
) -> Path:
    path = config_file or (Path.home() / ".config" / "opencode" / "opencode.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _read_json_safe(path)
    if "$schema" not in data:
        data["$schema"] = "https://opencode.ai/config.json"

    providers = data.setdefault("provider", {})
    providers["colab-api"] = {
        "npm": "@ai-sdk/openai-compatible",
        "name": "colab-api (Google Colab)",
        "options": {"baseURL": f"{base_url}/v1", "apiKey": api_key or "colab-api"},
        "models": {
            model_id: {
                "name": f"{model_id} (Colab)",
                "tool_call": True,
                "limit": {"context": ctx_size, "output": min(32768, max(4096, ctx_size // 4))},
            }
        },
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def configure_pi(
    base_url: str,
    model_id: str,
    ctx_size: int,
    models_files: list[Path] | None = None,
    *,
    api_key: str = "",
) -> list[Path]:
    targets = models_files
    if targets is None:
        targets = [Path.home() / ".pi" / "agent" / "models.json"]
        omp_dir = Path.home() / ".omp" / "agent"
        if omp_dir.is_dir():
            targets.append(omp_dir / "models.json")

    written: list[Path] = []
    for path in targets:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = _read_json_safe(path)
        providers = data.setdefault("providers", {})
        providers["colab-api"] = {
            "baseUrl": f"{base_url}/v1",
            "api": "openai-completions",
            "apiKey": api_key or "colab-api",
            "models": [
                {
                    "id": model_id,
                    "name": f"{model_id} (colab-api)",
                    "contextWindow": ctx_size,
                    "maxTokens": min(32768, max(4096, ctx_size // 4)),
                }
            ],
        }
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def configure_codex(
    base_url: str,
    model_id: str,
    config_file: Path | None = None,
) -> Path:
    """Safely upsert [model_providers.colab-api] and [profiles.colab-api] in ~/.codex/config.toml."""
    path = config_file or (Path.home() / ".codex" / "config.toml")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = path.read_text(encoding="utf-8") if path.exists() else ""

    # Remove previously managed colab-api sections while preserving everything else intact
    section_re = re.compile(
        r"(?ms)^\[(?:model_providers\.colab-api|profiles\.colab-api)\]\n.*?(?=^\[|\Z)"
    )
    cleaned = section_re.sub("", text).rstrip()

    block = (
        "\n\n[model_providers.colab-api]\n"
        'name = "colab-api"\n'
        f'base_url = "{base_url}/v1"\n'
        'wire_api = "responses"\n'
        'env_key = "COLAB_API_KEY"\n\n'
        "[profiles.colab-api]\n"
        f'model = "{model_id}"\n'
        'model_provider = "colab-api"\n'
    )
    new_text = (cleaned + block).lstrip("\n")
    path.write_text(new_text, encoding="utf-8")
    return path


def claude_env(base_url: str, model_id: str, api_key: str = "", ctx_size: int = 0) -> dict[str, str]:
    env = os.environ.copy()
    env["ANTHROPIC_BASE_URL"] = base_url  # Claude Code appends /v1/messages automatically
    env["ANTHROPIC_AUTH_TOKEN"] = api_key or "colab-api"
    env["ANTHROPIC_API_KEY"] = ""
    env["ANTHROPIC_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model_id
    env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model_id
    env["CLAUDE_CODE_SUBAGENT_MODEL"] = model_id
    if ctx_size > 0:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(ctx_size)
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env["DISABLE_TELEMETRY"] = "1"
    env["DISABLE_ERROR_REPORTING"] = "1"
    return env


def launch_agent(
    agent: str,
    *,
    local_port: int,
    model_id: str,
    ctx_size: int,
    api_key: str = "",
    configure_only: bool = False,
    console: Console,
) -> int:
    name = agent.strip().lower()
    if name not in AGENT_CHOICES:
        console.print(f"[red]Unknown agent '{agent}'. Choose from: {', '.join(AGENT_CHOICES)}[/red]")
        return 1

    base_url = f"http://127.0.0.1:{local_port}"

    if name == "claude":
        env = claude_env(base_url, model_id, api_key=api_key, ctx_size=ctx_size)
        console.print(f"[green]✓ Claude Code configured for[/green] {base_url} (Anthropic /v1/messages, model={model_id})")
        if configure_only:
            ctx_part = f" CLAUDE_CODE_MAX_CONTEXT_TOKENS={ctx_size}" if ctx_size > 0 else ""
            console.print(
                f"\nRun manually:\n  [bold]ANTHROPIC_BASE_URL={base_url} ANTHROPIC_AUTH_TOKEN={env['ANTHROPIC_AUTH_TOKEN']} ANTHROPIC_API_KEY=\"\"{ctx_part} claude --model {model_id}[/bold]"
            )
            return 0
        exe = shutil.which("claude")
        if not exe:
            console.print("[red]Error:[/red] `claude` CLI not found in PATH.")
            return 1
        return subprocess.run([exe, "--model", model_id], env=env).returncode

    if name == "codex":
        cfg_path = configure_codex(base_url, model_id)
        console.print(
            f"[green]✓ Codex CLI configured[/green] in [cyan]{cfg_path}[/cyan] "
            f"(profile=[bold]colab-api[/bold], wire_api=[bold]responses[/bold])"
        )
        if configure_only:
            console.print("\nRun manually:\n  [bold]COLAB_API_KEY=colab-api codex --profile colab-api[/bold]")
            return 0
        exe = shutil.which("codex")
        if not exe:
            console.print("[red]Error:[/red] `codex` CLI not found in PATH.")
            return 1
        env = os.environ.copy()
        env["COLAB_API_KEY"] = api_key or "colab-api"
        proc = subprocess.run([exe, "--profile", "colab-api"], env=env)
        if proc.returncode != 0:
            console.print(
                "[yellow]Tip:[/yellow] If your `codex` wrapper failed to find its binary, fix `~/.local/bin/codex` or update Codex CLI."
            )
        return proc.returncode

    if name == "opencode":
        cfg_path = configure_opencode(base_url, model_id, ctx_size, api_key=api_key)
        console.print(f"[green]✓ OpenCode configured[/green] in [cyan]{cfg_path}[/cyan] (provider=[bold]colab-api[/bold])")
        if configure_only:
            console.print(f"\nRun manually:\n  [bold]opencode[/bold]  (select model [cyan]colab-api/{model_id}[/cyan])")
            return 0
        exe = shutil.which("opencode")
        if not exe:
            console.print("[red]Error:[/red] `opencode` CLI not found in PATH.")
            return 1
        return subprocess.run([exe]).returncode

    if name == "pi":
        paths = configure_pi(base_url, model_id, ctx_size, api_key=api_key)
        for p in paths:
            console.print(f"[green]✓ Pi configured[/green] in [cyan]{p}[/cyan] (provider=[bold]colab-api[/bold])")
        if configure_only:
            console.print(f"\nRun manually:\n  [bold]pi --provider colab-api --model {model_id}[/bold]")
            return 0
        exe = shutil.which("pi")
        if not exe:
            console.print("[red]Error:[/red] `pi` CLI not found in PATH.")
            return 1
        return subprocess.run([exe, "--provider", "colab-api", "--model", model_id]).returncode

    return 1
