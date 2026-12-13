"""Authentication helpers for Google Colab CLI and Hugging Face tokens."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import httpx
import typer
from rich.console import Console

from colab_api.config import clear_hf_token, get_hf_token, load_config, save_config, set_hf_token


def colab_cli_path() -> str | None:
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "colab"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def verify_hf_token(token: str) -> tuple[bool, str]:
    tok = token.strip()
    if not tok:
        return False, "Empty token."
    try:
        resp = httpx.get(
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {tok}"},
            timeout=15.0,
        )
        if resp.status_code == 200:
            info = resp.json()
            name = info.get("name") or info.get("fullname") or "authenticated"
            return True, str(name)
        return False, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)


def check_colab_auth(timeout: float = 20.0) -> tuple[bool, str]:
    cli = colab_cli_path()
    if not cli:
        return False, "colab CLI not found in PATH"
    try:
        proc = subprocess.run(
            [cli, "usage"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode == 0:
            return True, output
        # Distinguish network/DNS outage from actual unauthenticated state
        if any(k in output for k in ("ConnectionError", "NameResolutionError", "Network is unreachable", "Max retries exceeded")):
            return True, "Network unavailable (cached login assumed)"
        return False, output or f"exit code {proc.returncode}"
    except subprocess.TimeoutExpired:
        return True, "Timed out checking Colab balance (cached login assumed)"
    except Exception as exc:
        return False, str(exc)


def login_colab_interactive(console: Console) -> bool:
    cli = colab_cli_path()
    if not cli:
        console.print(
            "[red]Error:[/red] `colab` CLI was not found. Install Google Colab CLI and ensure it is in your PATH."
        )
        return False
    console.print("[cyan]Starting Google Colab authentication...[/cyan]")
    console.print("[dim]Follow the browser OAuth prompt if opened.[/dim]")
    proc = subprocess.run([cli, "usage"])
    return proc.returncode == 0


def ensure_logged_in(console: Console, interactive: bool = True) -> bool:
    """Verify Google Colab login; run OAuth flow automatically if not signed in."""
    cli = colab_cli_path()
    if not cli:
        console.print(
            "[red]Error:[/red] `colab` CLI is not installed or not in PATH.\n"
            "Install it first so `colab-api` can manage Colab runtimes."
        )
        return False

    ok, detail = check_colab_auth()
    if not ok:
        if not interactive:
            console.print(
                f"[red]You are not logged in to Google Colab[/red] ({detail}).\n"
                "Run [bold]colab-api login[/bold] to authenticate."
            )
            return False
        console.print("[yellow]You are not logged in to Google Colab.[/yellow]")
        if not login_colab_interactive(console):
            console.print("[red]Google Colab login failed.[/red]")
            return False
        console.print("[green]✓ Signed in to Google Colab.[/green]")

    cfg = load_config()
    if interactive and not cfg.onboarded:
        if not get_hf_token():
            console.print(
                "\n[bold]Hugging Face token[/bold] [dim](optional — only needed for private/gated models; press Enter to skip)[/dim]"
            )
            token = typer.prompt("HF token", default="", hide_input=True, show_default=False)
            if token.strip():
                valid, user_or_err = verify_hf_token(token)
                if valid:
                    set_hf_token(token)
                    console.print(f"[green]✓ Verified HF token as @{user_or_err}[/green]")
                else:
                    console.print(f"[yellow]Warning: HF token check failed ({user_or_err}). Skipping.[/yellow]")
            else:
                console.print("[dim]Skipped HF token (public models work without a token).[/dim]")
        cfg.onboarded = True
        save_config(cfg)

    return True


def logout_colab() -> bool:
    cli = colab_cli_path()
    if not cli:
        return False
    proc = subprocess.run([cli, "logout"], capture_output=True, text=True)
    return proc.returncode == 0


def logout_hf() -> bool:
    return clear_hf_token()
