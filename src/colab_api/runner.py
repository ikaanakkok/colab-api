"""Orchestration for starting, stopping, and interacting with Colab model runtimes."""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from rich.console import Console
from rich.panel import Panel

from colab_api.agents import launch_agent
from colab_api.auth import colab_cli_path
from colab_api.config import AppConfig, GPU_INFO, get_hf_token, logs_dir
from colab_api.lifecycle import (
    LifecycleLock,
    RuntimeState,
    check_port_free,
    clear_state,
    is_pid_alive,
    kill_process_group,
    read_state,
    stop_active_startup,
    write_state,
)
from colab_api.preflight import ModelPlan, parse_hf_url

REMOTE_DIR = Path(__file__).resolve().parent / "remote"

_ALLOC_RETRY_KEYWORDS = (
    "503",
    "service unavailable",
    "temporarily unavailable",
    "capacity",
    "allocation refused",
    "precondition failed",
    "too many assignments",
    "backend rejected accelerator",
    "quota or entitlement",
    "try another accelerator",
    "accelerator unavailable",
    "gpu not available",
)


@dataclass
class LaunchUpdate:
    plan: ModelPlan
    served_alias: str
    ctx_size: int
    kv_cache: str
    moe_offload: str
    backend_override: str | None = None
    tpu_model: str | None = None


class ColabAllocationError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        gpu: str,
        high_mem: bool = False,
        status_code: int | None = None,
        retryable_switch: bool = False,
        raw_output: str = "",
    ) -> None:
        super().__init__(message)
        self.gpu = gpu
        self.high_mem = high_mem
        self.status_code = status_code
        self.retryable_switch = retryable_switch
        self.raw_output = raw_output


def _classify_colab_new_failure(output: str) -> tuple[bool, int | None]:
    text = output or ""
    low = text.lower()
    status_code: int | None = None
    m = re.search(r"\bhttp\s+(400|429|502|503|504)\b", low)
    if not m:
        m = re.search(
            r"(?:status|code|error|unavailable|service|backend)[^\n]{0,30}\b(502|503|504)\b",
            low,
        )
    if m:
        status_code = int(m.group(1))
    if status_code in {400, 429, 502, 503, 504}:
        return True, status_code
    if any(kw in low for kw in _ALLOC_RETRY_KEYWORDS):
        return True, status_code
    return False, status_code


def _load_remote_script(name: str, env_vars: dict[str, str]) -> str:
    helpers = (REMOTE_DIR / "helpers.sh").read_text(encoding="utf-8")
    body = (REMOTE_DIR / name).read_text(encoding="utf-8")
    body = body.replace("__HELPERS__", helpers)
    header_lines = [f"export {k}={shlex.quote(str(v))}" for k, v in env_vars.items() if v is not None]
    # Insert exported variables right after `set -euo pipefail`
    lines = body.splitlines(keepends=True)
    out: list[str] = []
    inserted = False
    for line in lines:
        out.append(line)
        if not inserted and line.strip().startswith("set -euo"):
            out.extend(f"{hl}\n" for hl in header_lines)
            inserted = True
    if not inserted:
        return "\n".join(header_lines) + "\n" + body
    return "".join(out)


def resolve_effective_backend(cfg: AppConfig, plan: ModelPlan) -> str:
    gpu_u = plan.gpu.upper()
    if plan.category == "image":
        if plan.engine == "sdcpp":
            return "sdcpp"
        if plan.engine == "comfyui":
            return "comfyui"
        return "diffusers"
    if plan.category == "music":
        return "music"
    if plan.category == "video":
        return "comfyui" if plan.engine == "comfyui" else "video"

    if GPU_INFO.get(gpu_u, GPU_INFO["L4"]).is_tpu:
        return "llama" if cfg.backend == "llama" else plan.engine
    if cfg.backend == "tpu":
        return plan.engine
    if cfg.backend == "strata" and gpu_u == "CPU":
        return "llama"
    if cfg.backend == "auto":
        return plan.engine  # preflight picks strata for qwen4 on CUDA, else llama
    return cfg.backend


def _kv_to_llama(kv: str) -> tuple[str, str]:
    k = kv.lower()
    if k in {"int8", "q8_0"}:
        return "q8_0", "q8_0"
    if k in {"fp16", "f16"}:
        return "f16", "f16"
    if k == "k8v4":
        return "q8_0", "q4_0"
    return k, k


def _kv_to_strata(kv: str) -> str:
    k = kv.lower()
    if k in {"q8_0", "int8"}:
        return "int8"
    if k in {"f16", "fp16"}:
        return "fp16"
    if k in {"k8v4", "q4_0"}:
        return k
    return "int8"


_UNHEALTHY_RUNTIME_STATUSES = frozenset({0, 401, 404, 502, 503, 504})
_MAX_UNHEALTHY_RUNTIME_RETRIES = 4
_MAX_SSH_RECOVERY_ATTEMPTS = 4


def _format_runtime_status(status: int | None) -> str:
    if status == 0:
        return "connection/timeout error"
    if status:
        return f"HTTP {status}"
    return "HTTP 404"


def _colab_cli_sessions_path() -> Path | None:
    """Return colab-cli's sessions.json path, isolated from tests when COLAB_API_HOME is set."""
    override = os.environ.get("COLAB_CLI_SESSIONS_PATH")
    if override:
        return Path(override)
    if os.environ.get("COLAB_API_HOME"):
        return None
    return Path.home() / ".config" / "colab-cli" / "sessions.json"


def _read_colab_cli_session(session: str) -> tuple[str, str] | None:
    """Read (url, token) for *session* from colab-cli's local session store."""
    path = _colab_cli_sessions_path()
    if path is None or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    entry = data.get(session)
    if not isinstance(entry, dict):
        return None
    url = str(entry.get("url") or "").strip()
    token = str(entry.get("token") or "").strip()
    if not url or not token:
        return None
    return url, token


def _probe_colab_runtime(session: str, *, timeout_s: float = 5.0) -> int | None:
    """Probe the Colab runtime proxy (/api/kernels); return HTTP status, 0 on network/timeout error, or None if unavailable."""
    info = _read_colab_cli_session(session)
    if info is None:
        return None
    url, token = info
    try:
        resp = httpx.get(
            f"{url.rstrip('/')}/api/kernels",
            headers={
                "X-Colab-Runtime-Proxy-Token": token,
                "X-Colab-Client-Agent": "colab-cli",
            },
            timeout=timeout_s,
        )
        return resp.status_code
    except httpx.HTTPError:
        return 0


def _wait_for_runtime_ready(
    session: str,
    *,
    delays: tuple[float, ...] = (0.0, 2.0, 3.0, 4.0),
) -> int | None:
    """Poll runtime proxy readiness briefly after `colab new`; return final status code or None."""
    last_status: int | None = None
    for delay in delays:
        if delay > 0:
            time.sleep(delay)
        status = _probe_colab_runtime(session)
        if status is None:
            return None
        last_status = status
        if status not in _UNHEALTHY_RUNTIME_STATUSES:
            return status
    return last_status


def _ssh_failure_is_404(colab_bin: str, session: str) -> bool:
    """Confirm whether `colab ssh` fails with HTTP 404 (/colab/ssh missing or proxy dead)."""
    try:
        probe = subprocess.run(
            [colab_bin, "ssh", "-s", session, "--", "true"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception:
        return False
    combined = f"{probe.stdout or ''}\n{probe.stderr or ''}".lower()
    return "http 404" in combined or "/colab/ssh" in combined or "404 client error" in combined


def _session_exists(sessions_output: str, session: str) -> bool:
    pat = re.compile(rf"(?:^|\[|\s){re.escape(session)}(?:\]|\s|$)")
    return any(pat.search(line) for line in sessions_output.splitlines())


def _ensure_colab_session(colab_bin: str, session: str, gpu: str, high_mem: bool, timeout_s: int, console: Console) -> None:
    env = os.environ.copy()
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(timeout_s)
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "1")
    env.setdefault("COLAB_CLI_RETRY_BACKOFF", "3")
    res = subprocess.run([colab_bin, "sessions"], env=env, capture_output=True, text=True)
    existing = res.stdout or ""
    if _session_exists(existing, session):
        existing_status = _probe_colab_runtime(session)
        if existing_status is not None and existing_status in _UNHEALTHY_RUNTIME_STATUSES:
            console.print(
                f"[yellow]Existing Colab session '[bold]{session}[/bold]' is unreachable "
                f"({_format_runtime_status(existing_status)}). Stopping it and creating a fresh session...[/yellow]"
            )
            _run_colab_stop_with_retry(colab_bin, ["-s", session], console)
        else:
            console.print(f"[cyan]==>[/cyan] Reusing existing Colab session '[bold]{session}[/bold]'.")
            return

    gpu_u = gpu.upper()
    spec = GPU_INFO.get(gpu_u, GPU_INFO["L4"])
    eff_high_mem = bool(high_mem and spec.supports_high_mem)
    cmd = [colab_bin, "new", "-s", session]
    if spec.is_tpu:
        cmd += ["--tpu", gpu_u]
        eff_high_mem = False
    elif gpu_u == "CPU":
        if eff_high_mem:
            cmd.append("--high-mem")
    else:
        cmd += ["--gpu", gpu_u]
        if eff_high_mem:
            cmd.append("--high-mem")

    for attempt in range(1, _MAX_UNHEALTHY_RUNTIME_RETRIES + 1):
        console.print(f"[cyan]==>[/cyan] Creating Colab session '[bold]{session}[/bold]' (ACCEL={gpu_u}, HIGH_MEM={eff_high_mem})...")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if out:
            console.print(out, style="dim" if proc.returncode == 0 else "yellow")
        if err:
            console.print(err, style="dim" if proc.returncode == 0 else "yellow")
        if proc.returncode != 0:
            combined = "\n".join(p for p in (out, err) if p).strip()
            retryable, status_code = _classify_colab_new_failure(combined)
            msg = f"Failed to create Colab session '{session}' on {gpu_u}"
            if status_code:
                msg += f" (HTTP {status_code})"
            msg += f" (exit {proc.returncode})."
            raise ColabAllocationError(
                msg,
                gpu=gpu_u,
                high_mem=eff_high_mem,
                status_code=status_code,
                retryable_switch=retryable,
                raw_output=combined,
            )

        ready_status = _wait_for_runtime_ready(session)
        if ready_status is None or ready_status not in _UNHEALTHY_RUNTIME_STATUSES:
            return

        status_label = _format_runtime_status(ready_status)
        console.print(
            f"[yellow]Colab assigned an unreachable runtime ({status_label}). "
            f"Stopping '[bold]{session}[/bold]' to avoid a broken session...[/yellow]"
        )
        _run_colab_stop_with_retry(colab_bin, ["-s", session], console)
        if attempt < _MAX_UNHEALTHY_RUNTIME_RETRIES:
            console.print(
                f"[cyan]==>[/cyan] Requesting a fresh Colab runtime "
                f"(attempt {attempt + 1}/{_MAX_UNHEALTHY_RUNTIME_RETRIES})..."
            )
            time.sleep(1.0)
            continue

        raise ColabAllocationError(
            f"Colab assigned unreachable {gpu_u} runtime(s) ({status_label}) "
            f"across {_MAX_UNHEALTHY_RUNTIME_RETRIES} attempts.",
            gpu=gpu_u,
            high_mem=eff_high_mem,
            status_code=ready_status or None,
            retryable_switch=True,
        )


def _build_remote_payload(
    cfg: AppConfig,
    plan: ModelPlan,
    backend: str,
    served_alias: str,
    ctx_size: int,
    kv_cache: str,
    moe_offload: str,
    hf_token: str,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[str, dict[str, str]]:
    common_env: dict[str, str] = {
        "TUNNEL_PORT": str(cfg.tunnel_port),
        "LOCAL_MODEL_ROOT": "/content/models",
        "DRIVE_MODEL_DIR": cfg.drive_model_dir,
        "MODEL_REPO": plan.repo,
        "MODEL_REV": plan.rev,
        "MODEL_SLUG": plan.slug,
        "MODEL_FILES": " ".join(plan.files),
        "FIRST_FILE": plan.first_file,
        "WEIGHTS_GIB": f"{plan.weights_gib:.1f}",
        "NEED_GIB": f"{min(plan.needed_vram_gib, plan.vram_gib):.1f}" if plan.vram_gib > 0 else "",
        "SERVED_ALIAS": served_alias,
        "CTX_SIZE": str(ctx_size),
        "USE_CPU_OFFLOAD": "1" if plan.use_cpu_offload else "0",
    }
    if hf_token:
        common_env["HF_TOKEN"] = hf_token

    if backend == "sdcpp":
        common_env.update(
            {
                "SDCPP_PREBUILT_URL": cfg.sdcpp_prebuilt_url,
                "LLAMA_CPP_TAG": cfg.llama_cpp_tag,
                "LLM_REPO": plan.llm_repo,
                "LLM_REV": plan.llm_rev,
                "LLM_FILE": plan.llm_file,
                "VAE_REPO": plan.vae_repo,
                "VAE_REV": plan.vae_rev,
                "VAE_FILE": plan.vae_file,
            }
        )
        return "media_sdcpp.sh", common_env

    if backend == "diffusers":
        return "media_image.sh", common_env
    if backend == "comfyui":
        common_env.update(
            {
                "DIFFUSION_FILE": plan.first_file,
                "TEXT_ENCODER_REPO": plan.llm_repo or plan.repo,
                "TEXT_ENCODER_REV": plan.llm_rev or plan.rev,
                "TEXT_ENCODER_FILE": plan.llm_file,
                "VAE_REPO": plan.vae_repo or plan.repo,
                "VAE_REV": plan.vae_rev or plan.rev,
                "VAE_FILE": plan.vae_file,
                "COMFY_ARCH": str((plan.meta or {}).get("comfy_arch") or "generic"),
            }
        )
        return "media_comfyui.sh", common_env
    if backend == "music":
        return "media_music.sh", common_env
    if backend == "video":
        return "media_video.sh", common_env
    if backend == "tpu":
        tpu_model = cfg.tpu_model if cfg.tpu_model != "auto" else (
            str((plan.meta or {}).get("tpu_model_id") or "") or plan.repo
        )
        common_env["TPU_MODEL_ID"] = tpu_model
        common_env["TPU_KV_CACHE_DTYPE"] = (
            "fp8" if kv_cache.lower() in {"fp8", "q8_0", "int8", "k8v4", "q4_0"} else "auto"
        )
        return "tpu.sh", common_env

    if backend == "strata":
        em = extra_meta or {}
        strata_addons = [a for a in (plan.selected_addons or []) if a.backend_hint in {"strata", "both"}]
        addons_configured = bool(em.get("addons_configured")) or bool(plan.selected_addons)

        dflash_addon = next((a for a in strata_addons if a.kind == "dflash" and a.file), None)
        cvec_addon = next((a for a in strata_addons if a.kind == "cvec" and a.file), None)
        profile_addon = next((a for a in strata_addons if a.kind == "expert_profile" and a.file), None)

        aux_repo_default = str(em.get("strata_cvec_repo", "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"))
        if dflash_addon is not None:
            draft_enabled = True
            draft_repo = dflash_addon.repo
            draft_rev = dflash_addon.rev or "main"
            draft_file = dflash_addon.file
        else:
            draft_enabled = False if addons_configured else bool(cfg.strata_enable_draft)
            draft_repo = aux_repo_default
            draft_rev = "main"
            draft_file = str(em.get("strata_draft_file", "dflash2-q4_0-sel4.pack"))

        if cvec_addon is not None:
            cvec_enabled = True
            cvec_repo = cvec_addon.repo
            cvec_rev = cvec_addon.rev or "main"
            cvec_file = cvec_addon.file
        else:
            cvec_enabled = False if addons_configured else bool(em.get("default_cvec", cfg.strata_enable_cvec))
            cvec_repo = aux_repo_default
            cvec_rev = "main"
            cvec_file = str(em.get("strata_cvec_file", "qwen4-35b-a3b-cvec-nht.gguf"))

        if profile_addon is not None:
            profile_repo = profile_addon.repo
            profile_rev = profile_addon.rev or "main"
            profile_file = profile_addon.file
        else:
            profile_repo = aux_repo_default
            profile_rev = "main"
            profile_file = str(em.get("strata_profile_file", "expert-profile-40x256.bin"))

        # `--ple-io ram` synchronously mlocks the entire n-gram/PLE table (~100s on Colab disk)
        # and disables Strata's expert-arena RAM fallback (`ple_ram_by_hand`).
        # Only allow `ram` when system RAM fits n-gram + expert arena (weights) + 8 GiB headroom
        # (matching Strata's ple_residency.hpp). Otherwise use `mmap` (instant start, page-cache backed).
        raw_ple_io = (cfg.strata_ple_io or "mmap").strip().lower()
        if raw_ple_io == "auto":
            raw_ple_io = "mmap"
        if raw_ple_io == "ram" and plan.ram_gib > 0 and (plan.ngram_gib + plan.weights_gib + 8.0) > plan.ram_gib:
            ple_io = "mmap"
        else:
            ple_io = raw_ple_io
        common_env.update(
            {
                "STRATA_REPO_URL": "https://github.com/Niko1221/Strata.git",
                "STRATA_PREBUILT_TAG": cfg.strata_prebuilt_tag,
                "STRATA_PREBUILT_ASSET": cfg.strata_prebuilt_asset,
                "STRATA_REF": cfg.strata_prebuilt_tag or "main",
                "STRATA_KV": _kv_to_strata(kv_cache),
                "STRATA_PLE_IO": ple_io,
                "VRAM_RESERVE_MIB": "512" if plan.gpu in {"L4", "T4"} else "256",
                "EXPERT_CACHE_MB": "1024" if plan.gpu == "T4" else ("auto" if plan.gpu in {"L4", "A100"} else "20480"),
                "NGRAM_REPO": plan.ngram_repo or plan.repo,
                "NGRAM_REV": plan.ngram_rev or "main",
                "NGRAM_FILE": plan.ngram_file,
                "STRATA_AUX_REPO": aux_repo_default,
                "STRATA_CVEC_REPO": cvec_repo,
                "STRATA_CVEC_REV": cvec_rev,
                "STRATA_CVEC_FILE": cvec_file,
                "STRATA_DRAFT_REPO": draft_repo,
                "STRATA_DRAFT_REV": draft_rev,
                "STRATA_DRAFT_FILE": draft_file,
                "STRATA_PROFILE_REPO": profile_repo,
                "STRATA_PROFILE_REV": profile_rev,
                "STRATA_EXPERT_PROFILE_FILE": profile_file,
                "STRATA_ENABLE_CVEC": "1" if cvec_enabled else "0",
                "STRATA_ENABLE_DRAFT": "1" if draft_enabled else "0",
            }
        )
        return "strata.sh", common_env

    # Default: llama.cpp
    em = extra_meta or {}
    ctk, ctv = _kv_to_llama(kv_cache)
    is_non_cuda = (plan.gpu.upper() == "CPU") or GPU_INFO.get(plan.gpu.upper(), GPU_INFO["L4"]).is_tpu
    eff_ngl = 0 if is_non_cuda else cfg.ngl
    if not plan.fits_vram and plan.suggested_cpu_moe == "none" and plan.suggested_ngl < eff_ngl:
        eff_ngl = plan.suggested_ngl

    eff_cpu_moe = "none"
    if moe_offload == "auto":
        eff_cpu_moe = plan.suggested_cpu_moe
    elif moe_offload in {"none", "all"} or moe_offload.isdigit():
        eff_cpu_moe = moe_offload
    elif moe_offload == "cpu":
        eff_cpu_moe = "all"

    llama_addons = [a for a in (plan.selected_addons or []) if a.backend_hint in {"llama", "both"}]
    mmproj_addon = next((a for a in llama_addons if a.kind == "mmproj" and a.file), None)
    spec_addon = next((a for a in llama_addons if a.kind in {"dflash", "mtp", "eagle", "draft"}), None)
    cvec_addons = [a for a in llama_addons if a.kind == "cvec" and a.file]
    lora_addons = [a for a in llama_addons if a.kind == "lora" and a.file]
    chat_tpl_addon = next((a for a in llama_addons if a.kind == "chat_template" and a.file), None)

    draft_repo, draft_rev, draft_file = "", "main", ""
    spec_type = str(em.get("spec_type", ""))
    if spec_addon is not None:
        spec_type = spec_addon.spec_type or spec_type
        if not spec_addon.is_embedded and spec_addon.file:
            draft_repo = spec_addon.repo
            draft_rev = spec_addon.rev or "main"
            draft_file = spec_addon.file
    elif cfg.draft_model_url:
        dp = parse_hf_url(cfg.draft_model_url)
        if dp and dp[2]:
            draft_repo, draft_rev, draft_file = dp[0], dp[1], dp[2]

    if spec_type == "draft-dflash":
        draft_max = "7"
    elif spec_type == "draft-mtp":
        draft_max = "2"
    elif spec_type.startswith("draft-eagle"):
        draft_max = "8"
    elif draft_file or spec_type:
        draft_max = "16"
    else:
        draft_max = ""

    mmproj_repo = mmproj_addon.repo if mmproj_addon else ""
    mmproj_rev = (mmproj_addon.rev or "main") if mmproj_addon else "main"
    mmproj_file = mmproj_addon.file if mmproj_addon else ""

    cvec_specs = "\n".join(f"{a.repo}|{a.rev or 'main'}|{a.file}" for a in cvec_addons)
    lora_specs = "\n".join(f"{a.repo}|{a.rev or 'main'}|{a.file}" for a in lora_addons)

    chat_tpl_repo = chat_tpl_addon.repo if chat_tpl_addon else ""
    chat_tpl_rev = (chat_tpl_addon.rev or "main") if chat_tpl_addon else "main"
    chat_tpl_file = chat_tpl_addon.file if chat_tpl_addon else ""

    common_env.update(
        {
            "LLAMA_CPP_TAG": cfg.llama_cpp_tag,
            "LLAMA_CPP_CUDA": cfg.llama_cpp_cuda,
            "LLAMA_CTK": ctk,
            "LLAMA_CTV": ctv,
            "NGL": str(eff_ngl),
            "FLASH_ATTN": cfg.flash_attn,
            "BATCH_SIZE": str(cfg.batch_size),
            "UBATCH_SIZE": str(cfg.ubatch_size),
            "PARALLEL_SLOTS": str(cfg.parallel_slots),
            "CACHE_REUSE": str(cfg.cache_reuse),
            "CPU_MOE": eff_cpu_moe,
            "USE_NO_MMAP": "1" if (plan.fits_vram and not plan.ngram_file and not is_non_cuda) else "0",
            "NGRAM_REPO": plan.ngram_repo,
            "NGRAM_REV": plan.ngram_rev,
            "NGRAM_FILE": plan.ngram_file,
            "DRAFT_REPO": draft_repo,
            "DRAFT_REV": draft_rev,
            "DRAFT_FILE": draft_file,
            "SPEC_TYPE": spec_type,
            "DRAFT_MAX": draft_max,
            "MMPROJ_REPO": mmproj_repo,
            "MMPROJ_REV": mmproj_rev,
            "MMPROJ_FILE": mmproj_file,
            "CVEC_SPECS": cvec_specs,
            "LORA_SPECS": lora_specs,
            "CHAT_TEMPLATE_REPO": chat_tpl_repo,
            "CHAT_TEMPLATE_REV": chat_tpl_rev,
            "CHAT_TEMPLATE_FILE": chat_tpl_file,
            "EXTRA_BACKEND_ARGS": cfg.extra_backend_args,
        }
    )
    return "llama.sh", common_env


def _print_ready_panel(
    console: Console,
    *,
    cfg: AppConfig,
    plan: ModelPlan,
    backend: str,
    served_alias: str,
    ctx_size: int,
    kv_cache: str,
    api_schema: str,
    elapsed: float,
) -> None:
    base_url = f"http://127.0.0.1:{cfg.local_port}"
    timeout_text = f"{cfg.idle_timeout}s auto-shutdown" if cfg.idle_timeout > 0 else "disabled"

    if plan.category == "image":
        body = (
            f"[bold green]READY in {elapsed:.1f}s![/bold green] ({plan.name} · Image · {backend})\n\n"
            f"[bold]OpenAI Images API:[/bold]  POST {base_url}/v1/images/generations\n"
            f"[bold]Quick CLI:[/bold]          [cyan]colab-api gen image \"a cinematic neon city\" -o out.png[/cyan]\n"
            f"[bold]Web Studio:[/bold]         [cyan]colab-api ui[/cyan]\n"
            f"[bold]SDK / Tools:[/bold]        OpenAI SDK (`client.images.generate`), Open WebUI\n"
            f"[dim]Watchdog: {timeout_text} | Status: curl {base_url}/_watchdog[/dim]"
        )
    elif plan.category == "music":
        body = (
            f"[bold green]READY in {elapsed:.1f}s![/bold green] ({plan.name} · Music)\n\n"
            f"[bold]Audio API:[/bold]          POST {base_url}/v1/audio/generations\n"
            f"[bold]Quick CLI:[/bold]          [cyan]colab-api gen music \"lo-fi chill beats, 90 bpm\" -o track.wav[/cyan]\n"
            f"[bold]Web Studio:[/bold]         [cyan]colab-api ui[/cyan]\n"
            f"[bold]Payload:[/bold]            {{\"prompt\": \"...\", \"duration\": 15}}\n"
            f"[dim]Watchdog: {timeout_text} | Status: curl {base_url}/_watchdog[/dim]"
        )
    elif plan.category == "video":
        body = (
            f"[bold green]READY in {elapsed:.1f}s![/bold green] ({plan.name} · Video)\n\n"
            f"[bold]Async Video API:[/bold]    POST {base_url}/v1/videos/generations  ->  GET {base_url}/v1/videos/{{id}}\n"
            f"[bold]Quick CLI:[/bold]          [cyan]colab-api gen video \"ocean waves at sunset\" -o clip.mp4[/cyan]\n"
            f"[bold]Web Studio:[/bold]         [cyan]colab-api ui[/cyan]\n"
            f"[dim]Watchdog: {timeout_text} (paused automatically during active renders)[/dim]"
        )
    else:
        schema_info = {
            "openai-chat": f"OpenAI Chat:         {base_url}/v1/chat/completions  (base_url={base_url}/v1)",
            "anthropic": f"Anthropic Messages:  {base_url}/v1/messages          (ANTHROPIC_BASE_URL={base_url})",
            "openai-responses": f"OpenAI Responses:    {base_url}/v1/responses         (wire_api=responses)",
        }.get(api_schema, f"OpenAI Chat: {base_url}/v1")
        body = (
            f"[bold green]READY in {elapsed:.1f}s![/bold green] ({plan.name} · {plan.model_type.upper()} · {backend})\n\n"
            f"[bold]Model ID:[/bold]           [cyan]{served_alias}[/cyan]  (GPU={plan.gpu}, CTX={ctx_size}, KV={kv_cache})\n"
            f"[bold]Primary API:[/bold]        {schema_info}\n"
            f"[bold]Launch Agents:[/bold]      [cyan]colab-api launch claude | codex | opencode | pi[/cyan]\n"
            f"[dim]Note: All 3 schemas (/v1/chat/completions, /v1/messages, /v1/responses) are active | Watchdog: {timeout_text}[/dim]"
        )

    console.print(Panel(body, title="colab-api", border_style="green"))


def start_server(
    cfg: AppConfig,
    plan: ModelPlan,
    *,
    served_alias: str,
    ctx_size: int,
    kv_cache: str,
    api_schema: str,
    moe_offload: str = "auto",
    launch_target: str | None = None,
    daemon: bool = False,
    keep_alive: bool = False,
    extra_meta: dict[str, Any] | None = None,
    on_gpu_unavailable: Callable[[ColabAllocationError, set[tuple[str, bool]]], LaunchUpdate | None] | None = None,
    console: Console,
) -> int:
    colab_bin = colab_cli_path()
    if not colab_bin:
        console.print("[red]Error:[/red] `colab` CLI not found in PATH.")
        return 1

    existing = read_state()
    if existing and is_pid_alive(existing.proxy_pid):
        console.print(
            f"[red]Error:[/red] colab-api is already running (PID {existing.proxy_pid}, model={existing.model_name}). "
            "Run [bold]colab-api stop[/bold] first."
        )
        return 1

    t0 = time.monotonic()
    tunnel_proc: subprocess.Popen | None = None
    proxy_proc: subprocess.Popen | None = None

    try:
        with LifecycleLock(blocking=False):
            if not check_port_free(cfg.local_port):
                console.print(f"[red]Error:[/red] Local port {cfg.local_port} is already in use.")
                return 1
            if not check_port_free(cfg.tunnel_port):
                console.print(f"[red]Error:[/red] Tunnel port {cfg.tunnel_port} is already in use.")
                return 1

            def _cleanup_children(*_args):
                kill_process_group(proxy_proc.pid if proxy_proc else None)
                kill_process_group(tunnel_proc.pid if tunnel_proc else None)
                clear_state()

            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, lambda s, f: (_cleanup_children(), sys.exit(130)))

            try:
                failed_accels: set[tuple[str, bool]] = set()
                for ssh_recovery in range(1, _MAX_SSH_RECOVERY_ATTEMPTS + 1):
                    while True:
                        backend = resolve_effective_backend(cfg, plan)
                        state = RuntimeState(
                            start_pid=os.getpid(),
                            session=cfg.session,
                            model_name=plan.name,
                            served_alias=served_alias,
                            category=plan.category,
                            model_type=plan.model_type,
                            backend=backend,
                            gpu=plan.gpu,
                            ctx_size=ctx_size,
                            api_schema=api_schema,
                            local_port=cfg.local_port,
                            tunnel_port=cfg.tunnel_port,
                            started_at=time.time(),
                        )
                        write_state(state)
                        try:
                            _ensure_colab_session(
                                colab_bin,
                                cfg.session,
                                plan.gpu,
                                plan.high_mem,
                                cfg.colab_request_timeout,
                                console,
                            )
                            break
                        except ColabAllocationError as alloc_err:
                            failed_accels.add((alloc_err.gpu, alloc_err.high_mem))
                            if not alloc_err.retryable_switch or on_gpu_unavailable is None:
                                raise
                            updated = on_gpu_unavailable(alloc_err, set(failed_accels))
                            if updated is None:
                                console.print("[yellow]Startup cancelled.[/yellow]")
                                _cleanup_children()
                                return 1
                            plan = updated.plan
                            served_alias = updated.served_alias
                            ctx_size = updated.ctx_size
                            kv_cache = updated.kv_cache
                            moe_offload = updated.moe_offload
                            cfg.gpu = plan.gpu
                            cfg.high_mem = plan.high_mem
                            if updated.backend_override is not None:
                                cfg.backend = updated.backend_override
                            if updated.tpu_model is not None:
                                cfg.tpu_model = updated.tpu_model

                    script_name, remote_env = _build_remote_payload(
                        cfg,
                        plan,
                        backend,
                        served_alias,
                        ctx_size,
                        kv_cache,
                        moe_offload,
                        get_hf_token(),
                        extra_meta=extra_meta,
                    )
                    remote_script = _load_remote_script(script_name, remote_env)

                    console.print(
                        f"[cyan]==>[/cyan] Provisioning [bold]{backend}[/bold] on Colab [bold]{plan.gpu}[/bold]..."
                    )
                    ssh_proc = subprocess.run(
                        [colab_bin, "ssh", "-s", cfg.session, "--", "bash", "-s"],
                        input=remote_script,
                        text=True,
                    )
                    if ssh_proc.returncode == 0:
                        break

                    broken_status = _probe_colab_runtime(cfg.session)
                    runtime_broken = broken_status is not None and broken_status in _UNHEALTHY_RUNTIME_STATUSES
                    if not runtime_broken:
                        console.print("[yellow]Retrying SSH connection with --force...[/yellow]")
                        ssh_proc = subprocess.run(
                            [colab_bin, "ssh", "--force", "-s", cfg.session, "--", "bash", "-s"],
                            input=remote_script,
                            text=True,
                        )
                        if ssh_proc.returncode == 0:
                            break
                        broken_status = _probe_colab_runtime(cfg.session)
                        runtime_broken = (
                            (broken_status is not None and broken_status in _UNHEALTHY_RUNTIME_STATUSES)
                            or (ssh_proc.returncode == 255 and _ssh_failure_is_404(colab_bin, cfg.session))
                        )

                    if runtime_broken and ssh_recovery < _MAX_SSH_RECOVERY_ATTEMPTS:
                        reason = _format_runtime_status(broken_status)
                        console.print(
                            f"[yellow]Colab runtime '[bold]{cfg.session}[/bold]' failed with {reason}. "
                            f"Stopping it and requesting a fresh runtime...[/yellow]"
                        )
                        _run_colab_stop_with_retry(colab_bin, ["-s", cfg.session], console)
                        time.sleep(1.0)
                        continue

                    if runtime_broken:
                        console.print(
                            f"[yellow]Cleaning up unreachable Colab session '[bold]{cfg.session}[/bold]'...[/yellow]"
                        )
                        _run_colab_stop_with_retry(colab_bin, ["-s", cfg.session], console)
                    console.print(f"[red]Error:[/red] Remote setup failed (exit {ssh_proc.returncode}).")
                    _cleanup_children()
                    return 1

                console.print(
                    f"[cyan]==>[/cyan] Starting SSH tunnel (127.0.0.1:{cfg.tunnel_port} -> Colab:{cfg.tunnel_port})..."
                )
                tunnel_proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "colab_api.tunnel",
                        "--session",
                        cfg.session,
                        "--port",
                        str(cfg.tunnel_port),
                        "--colab-bin",
                        colab_bin,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                state.tunnel_pid = tunnel_proc.pid
                write_state(state)

                ready_path = "/health" if plan.category != "llm" else "/v1/models"
                ready_url = f"http://127.0.0.1:{cfg.tunnel_port}{ready_path}"
                console.print(f"[cyan]==>[/cyan] Waiting for tunnel endpoint ({ready_path})...")
                ready = False
                for _ in range(240):
                    if tunnel_proc.poll() is not None:
                        console.print("[red]Error:[/red] SSH tunnel supervisor exited unexpectedly.")
                        _cleanup_children()
                        return 1
                    try:
                        r = httpx.get(ready_url, timeout=2.0)
                        if r.status_code < 500:
                            ready = True
                            break
                    except Exception:
                        pass
                    time.sleep(0.5)

                if not ready:
                    console.print("[red]Error:[/red] Timed out waiting for tunneled backend.")
                    _cleanup_children()
                    return 1

                logs_dir().mkdir(parents=True, exist_ok=True)
                proxy_log = (logs_dir() / "proxy.log").open("a", encoding="utf-8")
                proxy_env = os.environ.copy()
                cu_rate = GPU_INFO.get(plan.gpu.upper(), GPU_INFO["L4"]).cu_rate_for(plan.high_mem)
                proxy_env.update(
                    {
                        "COLAB_API_LOCAL_PORT": str(cfg.local_port),
                        "COLAB_API_TUNNEL_PORT": str(cfg.tunnel_port),
                        "COLAB_API_IDLE_TIMEOUT": str(cfg.idle_timeout),
                        "COLAB_API_SESSION": cfg.session,
                        "COLAB_API_MODEL_NAME": served_alias,
                        "COLAB_API_CATEGORY": plan.category,
                        "COLAB_API_SCHEMA": api_schema,
                        "COLAB_API_GPU": plan.gpu,
                        "COLAB_API_BACKEND": backend,
                        "COLAB_API_CU_RATE": str(cu_rate),
                        "COLAB_API_STARTED_AT": str(state.started_at),
                        "COLAB_API_KEY": cfg.api_key,
                        "COLAB_API_CORS": cfg.cors_origins,
                    }
                )
                proxy_proc = subprocess.Popen(
                    [sys.executable, "-m", "colab_api.proxy"],
                    stdin=subprocess.DEVNULL,
                    stdout=proxy_log,
                    stderr=proxy_log,
                    env=proxy_env,
                    start_new_session=True,
                )
                state.proxy_pid = proxy_proc.pid
                state.start_pid = None
                write_state(state)

                # Confirm proxy is listening before printing ready / launching agent
                for _ in range(40):
                    if proxy_proc.poll() is not None:
                        console.print("[red]Error:[/red] Local proxy failed to start. Check `colab-api logs --proxy`.")
                        _cleanup_children()
                        return 1
                    try:
                        if httpx.get(f"http://127.0.0.1:{cfg.local_port}/_watchdog", timeout=1.0).status_code == 200:
                            break
                    except Exception:
                        pass
                    time.sleep(0.25)

            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted during startup. Cleaning up...[/yellow]")
                _cleanup_children()
                return 130
            except Exception as exc:
                console.print(f"\n[red]Startup error:[/red] {exc}")
                _cleanup_children()
                return 1
            finally:
                signal.signal(signal.SIGTERM, prev_sigterm)

        # Lock is released once proxy & tunnel are up so `colab-api stop` or `launch` can operate freely
        elapsed = time.monotonic() - t0
        _print_ready_panel(
            console,
            cfg=cfg,
            plan=plan,
            backend=backend,
            served_alias=served_alias,
            ctx_size=ctx_size,
            kv_cache=kv_cache,
            api_schema=api_schema,
            elapsed=elapsed,
        )

        if launch_target:
            try:
                rc = launch_agent(
                    launch_target,
                    local_port=cfg.local_port,
                    model_id=served_alias,
                    ctx_size=ctx_size,
                    api_key=cfg.api_key,
                    configure_only=False,
                    console=console,
                )
            finally:
                if not keep_alive and not daemon:
                    console.print(f"\n[cyan]==>[/cyan] {launch_target} exited. Auto-stopping Colab session to save compute units...")
                    stop_server(cfg=cfg, local_only=False, stop_all=False, skip_proxy_kill=False, console=console)
                else:
                    console.print("[dim]Session kept alive (--keep-alive). Run `colab-api stop` when done.[/dim]")
            return rc

        if daemon:
            console.print("[dim]Running in background (--daemon). Stop anytime with `colab-api stop`.[/dim]")
            return 0

        console.print("[dim]Press Ctrl+C to stop local proxy & Colab session (or wait for idle watchdog).[/dim]")
        try:
            return proxy_proc.wait()
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopping colab-api...[/yellow]")
            return stop_server(cfg=cfg, local_only=False, stop_all=False, skip_proxy_kill=False, console=console)

    except TimeoutError as exc:
        console.print(f"[red]Conflict prevented:[/red] {exc}")
        return 1


def _run_colab_stop_with_retry(colab_bin: str, args: list[str], console: Console) -> tuple[bool, str]:
    delays = (0.0, 2.0, 4.0)
    last_err = ""
    for attempt, delay in enumerate(delays, start=1):
        if delay > 0:
            console.print(f"[yellow]Retrying `colab stop` (attempt {attempt}/3)...[/yellow]")
            time.sleep(delay)
        try:
            proc = subprocess.run([colab_bin, "stop", *args], capture_output=True, text=True, timeout=30)
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            if proc.returncode == 0:
                if out:
                    console.print(out)
                return True, ""
            combined = f"{out}\n{err}".strip()
            # Keep last meaningful line instead of dumping a huge urllib3 traceback
            lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
            last_err = lines[-1] if lines else f"exit code {proc.returncode}"
        except subprocess.TimeoutExpired:
            last_err = "timed out after 30s"
        except Exception as exc:
            last_err = str(exc)
    return False, last_err


def stop_server(
    *,
    cfg: AppConfig,
    local_only: bool = False,
    stop_all: bool = False,
    skip_proxy_kill: bool = False,
    console: Console,
) -> int:
    # Terminate any in-progress startup BEFORE acquiring lock so it doesn't hold the lock forever
    stop_active_startup(wait_seconds=5.0)

    try:
        with LifecycleLock(blocking=True, timeout=15.0):
            state = read_state()
            if state:
                if not skip_proxy_kill and state.proxy_pid:
                    kill_process_group(state.proxy_pid)
                if state.tunnel_pid:
                    kill_process_group(state.tunnel_pid)
                if state.start_pid and state.start_pid != os.getpid():
                    kill_process_group(state.start_pid)
                clear_state()

            if local_only:
                console.print("[green]✓ Stopped local proxy and SSH tunnel (Colab VM left running).[/green]")
                return 0

            colab_bin = colab_cli_path()
            if not colab_bin:
                console.print("[yellow]Warning:[/yellow] `colab` CLI not found; local processes cleaned up.")
                return 0

            if stop_all:
                console.print("[cyan]==>[/cyan] Stopping ALL active Colab sessions...")
                ok, err = _run_colab_stop_with_retry(colab_bin, ["--all"], console)
            else:
                session = state.session if state else cfg.session
                console.print(f"[cyan]==>[/cyan] Stopping Colab session '[bold]{session}[/bold]'...")
                ok, err = _run_colab_stop_with_retry(colab_bin, ["-s", session], console)

            if not ok:
                console.print(
                    f"[red]Warning:[/red] Local proxy & tunnel stopped, but could not reach Colab API ({err}).\n"
                    f"Check your internet connection and run [bold]colab-api stop[/bold] or [bold]colab stop -s {cfg.session}[/bold]."
                )
                return 1

            console.print("[cyan]==>[/cyan] Remaining Colab compute units:")
            try:
                uproc = subprocess.run([colab_bin, "usage"], capture_output=True, text=True, timeout=15)
                if uproc.returncode == 0 and uproc.stdout.strip():
                    console.print(uproc.stdout.strip())
                elif uproc.stderr.strip():
                    last_line = [ln.strip() for ln in uproc.stderr.splitlines() if ln.strip()][-1]
                    console.print(f"[yellow]Could not fetch compute-unit balance:[/yellow] {last_line}")
            except Exception as exc:
                console.print(f"[yellow]Could not fetch compute-unit balance:[/yellow] {exc}")
            return 0
    except TimeoutError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1
