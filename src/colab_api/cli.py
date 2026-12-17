"""Main CLI entry point for colab-api."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
import typer
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from colab_api import __version__
from colab_api.agents import AGENT_CHOICES, check_proxy_ready, launch_agent
from colab_api.auth import (
    check_colab_auth,
    colab_cli_path,
    ensure_logged_in,
    login_colab_interactive,
    logout_colab,
    logout_hf,
    verify_hf_token,
)
from colab_api.config import (
    ACCELERATOR_FALLBACK_ORDER,
    AppConfig,
    GPU_INFO,
    config_path,
    get_hf_token,
    load_config,
    logs_dir,
    save_config,
    set_config_value,
    set_hf_token,
)
from colab_api.lifecycle import check_port_free, is_pid_alive, read_state
from colab_api.media_harness import (
    ImageRequest,
    MediaClient,
    MusicRequest,
    OutputStore,
    VideoRequest,
    default_output_dir,
    parse_size_pair,
)
from colab_api.studio import run_studio
from colab_api.models_store import (
    ModelEntry,
    all_models,
    load_saved_models,
    remove_saved_model,
    resolve_model_ref,
    sanitize_model_id,
    upsert_saved_model,
)
from colab_api.preflight import (
    ModelPlan,
    RepoAddon,
    analyze_model,
    apply_selected_addons,
    detect_category,
    detect_repo_addons,
    fetch_repo_info,
    list_quantizations,
    parse_hf_url,
)
from colab_api.runner import (
    ColabAllocationError,
    LaunchUpdate,
    _build_remote_payload,
    resolve_effective_backend,
    start_server,
    stop_server,
)

console = Console()
app = typer.Typer(
    name="colab-api",
    help="Run any Hugging Face LLM (Dense, MoE, 16-bit N-Gram) or Media (Image, Music, Video) model on Google Colab.",
    no_args_is_help=False,
    add_completion=False,
)

auth_app = typer.Typer(help="Authenticate with Google Colab and Hugging Face.")
models_app = typer.Typer(help="List, save, inspect, or remove models.")
config_app = typer.Typer(help="Inspect and edit colab-api configuration.")
gen_app = typer.Typer(help="Generate images, music, or video from the active colab-api media server.")

app.add_typer(auth_app, name="auth")
app.add_typer(models_app, name="models")
app.add_typer(config_app, name="config")
app.add_typer(gen_app, name="gen")


def _fmt_ctx(val: int) -> str:
    if val <= 0:
        return "0"
    if val >= 1024 and val % 1024 == 0:
        return f"{val // 1024}K"
    return str(val)


def _interactive_pick_model(cfg: AppConfig) -> tuple[str, ModelEntry | None]:
    entries = all_models()
    saved_count = sum(1 for e in entries if not e.is_builtin)
    active_lbl = _format_accel_label(cfg.gpu, cfg.high_mem)

    console.print(f"\n[bold cyan]colab-api[/bold cyan] v{__version__}  [dim](Active GPU: {active_lbl})[/dim]\n")
    table = Table(show_header=True, header_style="bold")
    table.add_column("#", style="cyan", width=3)
    table.add_column("Name", style="bold", no_wrap=True)
    table.add_column("Type")
    table.add_column("Description")

    for idx, entry in enumerate(entries, start=1):
        prefix = "★ " if not entry.is_builtin else ""
        cat = entry.category.upper()
        table.add_row(str(idx), f"{prefix}{entry.name}", cat, entry.description or entry.url)

    paste_idx = len(entries) + 1
    table.add_row(str(paste_idx), "[green]+ Paste a new Hugging Face URL[/green]", "AUTO", "Any LLM / Image / Music / Video repo or .gguf")
    console.print(table)
    if saved_count:
        console.print("[dim]★ = your saved models[/dim]")

    raw = typer.prompt(f"Select a model [1-{paste_idx}]", default="1").strip()
    if raw.isdigit():
        num = int(raw)
        if 1 <= num <= len(entries):
            chosen = entries[num - 1]
            return chosen.url, chosen
        if num == paste_idx:
            url = typer.prompt("Paste Hugging Face repo or .gguf URL").strip()
            return url, None
    # Allow typing a preset name or URL directly
    matched = resolve_model_ref(raw)
    if matched:
        return matched.url, matched
    return raw, None


def _interactive_pick_quant(
    repo: str,
    rev: str,
    gpu: str,
    high_mem: bool,
    ngram_url: str,
) -> str:
    info = fetch_repo_info(repo, rev)
    quants = list_quantizations(info.files, gpu=gpu, high_mem=high_mem, repo=repo, rev=rev, ngram_url=ngram_url)
    if len(quants) <= 1:
        return quants[0].first_file if quants else ""

    spec = GPU_INFO.get(gpu.upper(), GPU_INFO["L4"])
    vram = spec.vram_for(high_mem)
    console.print(f"\n[bold]Available quantizations in {repo}[/bold] [dim](GPU: {spec.name} — {vram:.1f} GiB usable)[/dim]")
    table = Table(show_header=True, header_style="bold")
    table.add_column("#", style="cyan", width=3)
    table.add_column("Quant", style="bold")
    table.add_column("Size")
    table.add_column("Status")

    default_idx = 1
    for i, q in enumerate(quants, start=1):
        if q.recommended:
            default_idx = i
        if q.fit_status == "fits":
            badge = f"[green]✓ {q.fit_note}[/green]"
        elif q.fit_status == "tight":
            badge = f"[yellow]⚠ {q.fit_note}[/yellow]"
        else:
            badge = f"[red]✗ {q.fit_note}[/red]"
        if q.recommended:
            badge += "  [bold cyan]★ Recommended[/bold cyan]"
        ng_note = f" + {q.ngram_gib:.1f}G ngram" if q.ngram_gib else ""
        table.add_row(str(i), q.name, f"{q.weights_gib:.1f} GiB{ng_note}", badge)
    console.print(table)

    pick = typer.prompt(f"Select quantization [1-{len(quants)}]", default=str(default_idx)).strip()
    if pick.isdigit() and 1 <= int(pick) <= len(quants):
        return quants[int(pick) - 1].first_file
    return quants[default_idx - 1].first_file


def _format_accel_label(gpu: str, high_mem: bool) -> str:
    g = gpu.upper()
    spec = GPU_INFO.get(g)
    if spec and spec.is_tpu:
        return f"{g} (TPU)"
    if high_mem and spec and spec.supports_high_mem:
        return f"{g} High-RAM"
    return g


def _parse_accel_choice(raw: str, candidates: list[tuple[str, bool]]) -> tuple[str, bool] | None:
    raw_s = raw.strip()
    low = raw_s.lower()
    if raw_s.isdigit():
        num = int(raw_s)
        if 1 <= num <= len(candidates):
            return candidates[num - 1]
        return None
    norm = low.replace("_", "-")
    if norm in {"a100-high", "a100 high", "a100-high-ram", "a100-80g"}:
        return ("A100", True)
    if norm in {"t4-high", "t4 high", "t4-high-ram"}:
        return ("T4", True)
    if norm in {"cpu-high", "cpu high"}:
        return ("CPU", True)
    g_key = norm.upper()
    if g_key in GPU_INFO:
        return (g_key, True if g_key == "CPU" else False)
    return None


def _reconcile_backend_for_accel(cfg_backend: str, target_gpu: str) -> tuple[str, str | None]:
    g = target_gpu.upper()
    spec = GPU_INFO.get(g, GPU_INFO["L4"])
    if cfg_backend == "strata" and (g in {"T4", "CPU"} or spec.is_tpu):
        target_label = "vLLM-TPU" if spec.is_tpu else "llama.cpp"
        return (
            "auto",
            f"Strata is only available on L4/A100/G4/H100; switching backend to auto ({target_label}).",
        )
    if cfg_backend == "tpu" and not spec.is_tpu:
        return ("auto", "Switching backend from tpu to auto for CUDA/CPU.")
    return (cfg_backend, None)


def _interactive_pick_gpu(cfg: AppConfig, *, allow_tpu_cpu: bool = True) -> tuple[str, bool]:
    candidates = [
        (g, hm, desc)
        for g, hm, desc in ACCELERATOR_FALLBACK_ORDER
        if allow_tpu_cpu or (not GPU_INFO[g].is_tpu and g != "CPU")
    ]
    cur_gpu = cfg.gpu.upper()
    cur_spec = GPU_INFO.get(cur_gpu, GPU_INFO["L4"])
    cur_hm = bool(cfg.high_mem and cur_spec.supports_high_mem)

    default_idx = next((i for i, (g, hm, _) in enumerate(candidates, start=1) if (g, hm) == (cur_gpu, cur_hm)), 0)
    if not default_idx:
        default_idx = next((i for i, (g, _, _) in enumerate(candidates, start=1) if g == cur_gpu), 1)

    console.print(f"\n[bold cyan]colab-api[/bold cyan] v{__version__}\n")
    table = Table(title="Select Colab GPU / TPU", show_header=True, header_style="bold")
    table.add_column("#", style="cyan", width=3)
    table.add_column("Accelerator", style="bold")
    table.add_column("VRAM / HBM")
    table.add_column("System RAM")
    table.add_column("Bandwidth")
    table.add_column("Approx Cost")

    for idx, (g, hm, desc) in enumerate(candidates, start=1):
        spec = GPU_INFO[g]
        vram_s = f"{spec.vram_for(hm):.1f} GiB" if spec.vram_for(hm) > 0 else "0 GiB (RAM)"
        ram_s = f"{spec.ram_for(hm):.0f} GiB"
        badge = " [bold cyan]★ Default[/bold cyan]" if idx == default_idx else ""
        table.add_row(str(idx), f"{desc}{badge}", vram_s, ram_s, spec.bandwidth, spec.cu_per_hour)
    console.print(table)

    cand_pairs = [(g, hm) for g, hm, _ in candidates]
    while True:
        raw = typer.prompt(f"Select GPU/TPU [1-{len(candidates)}]", default=str(default_idx)).strip()
        selected = _parse_accel_choice(raw, cand_pairs)
        if selected is None:
            console.print(f"[red]Invalid choice '{raw}'. Enter 1-{len(candidates)} or GPU name (e.g. L4, A100, T4, V6E1).[/red]")
            continue
        sel_gpu, _ = selected
        if not allow_tpu_cpu and (GPU_INFO[sel_gpu].is_tpu or sel_gpu == "CPU"):
            console.print(f"[red]{sel_gpu} only supports LLM models; pick a CUDA GPU.[/red]")
            continue
        return selected


def _prompt_int(prompt_text: str, default: int) -> int:
    while True:
        raw = typer.prompt(prompt_text, default=str(default)).strip()
        if not raw:
            return default
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
        console.print("[yellow]Please enter a positive integer.[/yellow]")


def _predict_backend_for_accel(cfg: AppConfig, plan: ModelPlan, target_gpu: str) -> str:
    g = target_gpu.upper()
    if plan.category == "image":
        if plan.engine == "sdcpp":
            return "sdcpp"
        if plan.engine == "comfyui":
            return "comfyui"
        return "diffusers"
    if plan.category in {"music", "video"}:
        return "comfyui" if plan.engine == "comfyui" else plan.category
    if GPU_INFO.get(g, GPU_INFO["L4"]).is_tpu:
        if plan.engine == "tpu" or not (plan.first_file or "").lower().endswith(".gguf"):
            return "tpu"
        return "llama"
    if g == "CPU":
        return "llama"
    is_qwen4 = plan.arch.lower().startswith("qwen4")
    if cfg.backend in {"auto", "tpu"}:
        return "strata" if (is_qwen4 and g in {"L4", "A100", "G4", "H100"}) else "llama"
    if cfg.backend == "strata" and g == "T4":
        return "llama"
    return cfg.backend


def _prompt_tpu_kv_and_ctx(
    plan: ModelPlan,
    *,
    cur_kv: str,
    cur_ctx: int,
    cli_kv: str | None,
    cli_ctx: int | None,
) -> tuple[str, int]:
    new_kv = cur_kv
    if cli_kv is None:
        console.print(f"\n[bold]Select vLLM-TPU KV cache dtype for {plan.gpu}[/bold]:")
        tpu_kv_opts = [
            ("f16", "auto / bfloat16 (Default quality)"),
            ("fp8", "FP8 KV cache (Smaller HBM footprint)"),
        ]
        for idx, (kname, desc) in enumerate(tpu_kv_opts, start=1):
            map_key = "q8_0" if kname == "fp8" else "f16"
            max_c = plan.max_ctx_map.get(map_key)
            fit_txt = f" | fits up to ~{_fmt_ctx(max_c)} ctx on {plan.gpu}" if max_c else ""
            label = "auto" if kname == "f16" else "fp8 "
            console.print(f"  {idx}) {label} — {desc}[cyan]{fit_txt}[/cyan]")
        default_idx = "2" if cur_kv.lower() in {"fp8", "q8_0", "int8", "k8v4", "q4_0"} and not plan.fits_vram else "1"
        kv_choice = typer.prompt("Choice", default=default_idx).strip().lower()
        if kv_choice == "2" or kv_choice == "fp8":
            new_kv = "fp8"
        elif kv_choice == "1" or kv_choice in {"auto", "f16", "fp16", "bf16"}:
            new_kv = "f16"

    map_key = "q8_0" if new_kv.lower() in {"fp8", "q8_0", "int8", "k8v4", "q4_0"} else "f16"
    max_fit_ctx = plan.max_ctx_map.get(map_key)
    new_ctx = cur_ctx
    if cli_ctx is None or (max_fit_ctx and cur_ctx > max_fit_ctx):
        rec_ctx = max_fit_ctx or cur_ctx
        if plan.train_ctx:
            rec_ctx = min(rec_ctx, plan.train_ctx)
        rec_ctx = max(4096, min(rec_ctx, 262144))
        train_txt = f"model max: {plan.train_ctx}" if plan.train_ctx else "model max: unknown"
        fit_txt = f"fits on {plan.gpu} HBM: ~{max_fit_ctx}" if max_fit_ctx else f"TPU {plan.gpu}"
        new_ctx = _prompt_int(f"Context length ({train_txt} | {fit_txt})", rec_ctx)
    return new_kv, new_ctx


_SPEC_KINDS = frozenset({"dflash", "mtp", "eagle", "draft"})
_SPEC_PRIORITY = {"dflash": 0, "eagle": 1, "mtp": 2, "draft": 3}


def _filter_addons_for_backend(addons: list[RepoAddon], backend: str) -> list[RepoAddon]:
    return [a for a in addons if a.backend_hint in {"both", backend}]


def _dedupe_selected_addons(selected: list[RepoAddon]) -> list[RepoAddon]:
    """Ensure mutually exclusive addon slots (mmproj, single spec draft, chat_template, expert_profile) stay clean."""
    out: list[RepoAddon] = []
    seen_exact: set[tuple[str, str, str]] = set()
    best_spec: RepoAddon | None = None
    has_mmproj = False
    has_template = False
    has_profile = False

    for addon in selected:
        key = (addon.kind, addon.repo, addon.file)
        if key in seen_exact:
            continue
        seen_exact.add(key)
        if addon.kind in _SPEC_KINDS:
            if best_spec is None or _SPEC_PRIORITY.get(addon.kind, 99) < _SPEC_PRIORITY.get(best_spec.kind, 99):
                best_spec = addon
            continue
        if addon.kind == "mmproj":
            if has_mmproj:
                continue
            has_mmproj = True
        elif addon.kind == "chat_template":
            if has_template:
                continue
            has_template = True
        elif addon.kind == "expert_profile":
            if has_profile:
                continue
            has_profile = True
        out.append(addon)

    if best_spec is not None:
        out.insert(0, best_spec)
    return out


def _resolve_addon_selection(available: list[RepoAddon], raw: str) -> list[RepoAddon]:
    """Parse 'all', 'none', 'auto', or comma-separated indices/kinds into deduplicated RepoAddons."""
    text = raw.strip().lower()
    if text in {"", "none", "no", "n", "0"}:
        return []
    if text in {"all", "yes", "y"}:
        return _dedupe_selected_addons(available)
    if text == "auto":
        return _dedupe_selected_addons([a for a in available if a.default_enabled])

    alias_map = {
        "template": "chat_template",
        "chat-template": "chat_template",
        "chat_template": "chat_template",
        "profile": "expert_profile",
        "expert-profile": "expert_profile",
        "expert_profile": "expert_profile",
        "uncensored": "cvec",
    }
    picked: list[RepoAddon] = []
    for tok in re.split(r"[\s,]+", raw.strip()):
        t = tok.strip()
        if not t:
            continue
        if t.isdigit():
            idx = int(t)
            if 1 <= idx <= len(available):
                picked.append(available[idx - 1])
            continue
        kind_tok = alias_map.get(t.lower(), t.lower())
        picked.extend(a for a in available if a.kind.lower() == kind_tok)
    return _dedupe_selected_addons(picked)


def _interactive_pick_addons(
    plan: ModelPlan,
    backend: str,
    *,
    preselected: list[RepoAddon] | None = None,
) -> list[RepoAddon]:
    compat = _filter_addons_for_backend(plan.available_addons, backend)
    if not compat:
        return []

    table = Table(title=f"Detected Optional Addons in {plan.repo}", show_header=True, header_style="bold")
    table.add_column("#", style="cyan", width=3)
    table.add_column("Type", style="bold", no_wrap=True)
    table.add_column("File / Feature")
    table.add_column("Size", justify="right", no_wrap=True)
    table.add_column("Description")

    for idx, addon in enumerate(compat, start=1):
        feat = "[italic]embedded in GGUF[/italic]" if addon.is_embedded else (addon.file or addon.label)
        size_s = "-" if addon.is_embedded or addon.size_gib <= 0 else f"{addon.size_gib:.2f} GiB"
        table.add_row(str(idx), addon.kind.upper(), feat, size_s, addon.description)
    console.print()
    console.print(table)

    if preselected is not None:
        default_keys = {(a.kind, a.file) for a in preselected}
    else:
        default_keys = {(a.kind, a.file) for a in compat if a.default_enabled}

    if len(compat) == 1:
        addon = compat[0]
        default_yes = (addon.kind, addon.file) in default_keys
        size_txt = f" ({addon.size_gib:.2f} GiB)" if (not addon.is_embedded and addon.size_gib > 0) else ""
        if typer.confirm(f"Enable {addon.label}{size_txt}?", default=default_yes):
            return [addon]
        return []

    default_indices = [
        str(i) for i, a in enumerate(compat, start=1) if (a.kind, a.file) in default_keys
    ]
    default_str = ",".join(default_indices) if default_indices else "none"
    raw = typer.prompt("Enable addons? (numbers like '1,2', 'all', or 'none')", default=default_str).strip()
    chosen = _resolve_addon_selection(compat, raw)
    spec_requested = [a for a in chosen if a.kind in _SPEC_KINDS]
    if len(spec_requested) > 1:
        console.print("[dim]Note: only one speculative decoding method can be active at once.[/dim]")
    return chosen


def _addon_from_cli_arg(
    kind: str,
    raw_ref: str,
    *,
    repo: str,
    rev: str,
    spec_type: str = "",
    backend_hint: str = "llama",
) -> RepoAddon:
    parsed = parse_hf_url(raw_ref)
    if parsed and parsed[2]:
        a_repo, a_rev, a_file = parsed[0], parsed[1], parsed[2]
    else:
        a_repo, a_rev, a_file = repo, rev, raw_ref.strip().lstrip("/")
    base = a_file.rsplit("/", 1)[-1] or kind
    return RepoAddon(
        kind=kind,
        label=f"{kind.upper()} ({base})",
        file=a_file,
        repo=a_repo,
        rev=a_rev,
        backend_hint=backend_hint,
        spec_type=spec_type,
        default_enabled=True,
    )


def _build_explicit_cli_addons(
    *,
    repo: str,
    rev: str,
    mmproj: str = "",
    draft: str = "",
    spec_type: str = "",
    lora: str = "",
    cvec: str = "",
) -> list[RepoAddon]:
    out: list[RepoAddon] = []
    if mmproj.strip():
        out.append(_addon_from_cli_arg("mmproj", mmproj.strip(), repo=repo, rev=rev))
    if draft.strip():
        low = draft.lower()
        kind = "dflash" if "dflash" in low else ("eagle" if "eagle" in low else ("mtp" if "mtp" in low else "draft"))
        eff_spec = spec_type.strip() or {
            "dflash": "draft-dflash",
            "eagle": "draft-eagle3" if "eagle3" in low else "draft-eagle",
            "mtp": "draft-mtp",
            "draft": "draft-simple",
        }[kind]
        out.append(_addon_from_cli_arg(kind, draft.strip(), repo=repo, rev=rev, spec_type=eff_spec))
    elif spec_type.strip():
        st = spec_type.strip()
        kind = "mtp" if "mtp" in st else ("dflash" if "dflash" in st else ("eagle" if "eagle" in st else "draft"))
        out.append(
            RepoAddon(
                kind=kind,
                label=f"Speculative ({st})",
                file="",
                repo=repo,
                rev=rev,
                backend_hint="llama",
                spec_type=st,
                default_enabled=True,
                is_embedded=True,
            )
        )
    if lora.strip():
        for item in lora.split(","):
            if item.strip():
                out.append(_addon_from_cli_arg("lora", item.strip(), repo=repo, rev=rev))
    if cvec.strip():
        for item in cvec.split(","):
            if item.strip():
                out.append(_addon_from_cli_arg("cvec", item.strip(), repo=repo, rev=rev, backend_hint="both"))
    return out


def _serialize_addons(addons: list[RepoAddon]) -> list[dict[str, Any]]:
    return [asdict(a) for a in addons]


def _deserialize_addons(raw_items: Any) -> list[RepoAddon]:
    if not isinstance(raw_items, list):
        return []
    out: list[RepoAddon] = []
    for item in raw_items:
        if not isinstance(item, dict) or not item.get("kind"):
            continue
        out.append(
            RepoAddon(
                kind=str(item["kind"]),
                label=str(item.get("label") or item["kind"]),
                file=str(item.get("file") or ""),
                repo=str(item.get("repo") or ""),
                rev=str(item.get("rev") or "main"),
                size_gib=float(item.get("size_gib") or 0.0),
                backend_hint=str(item.get("backend_hint") or "both"),
                spec_type=str(item.get("spec_type") or ""),
                description=str(item.get("description") or ""),
                default_enabled=bool(item.get("default_enabled", False)),
                is_embedded=bool(item.get("is_embedded", False)),
                meta=dict(item.get("meta") or {}),
            )
        )
    return out


def _print_runtime_plan_panel(
    *,
    plan: ModelPlan,
    backend: str,
    cfg: AppConfig,
    served_alias: str,
    ctx_size: int,
    kv_cache: str,
    moe_offload: str,
    extra_meta: dict[str, Any] | None,
    title: str = "Selected Runtime Plan",
) -> None:
    _, remote_env = _build_remote_payload(
        cfg,
        plan,
        backend,
        served_alias,
        ctx_size,
        kv_cache,
        moe_offload,
        "",
        extra_meta=extra_meta,
    )
    lbl = _format_accel_label(plan.gpu, plan.high_mem)
    lines = [
        f"[bold]Accelerator:[/bold] [cyan]{lbl}[/cyan] "
        f"(VRAM {plan.vram_gib:.1f} GiB | RAM {plan.ram_gib:.0f} GiB)",
        f"[bold]Backend:[/bold]     [cyan]{backend}[/cyan]",
    ]
    if plan.first_file:
        lines.append(f"[bold]Quant/File:[/bold]  {plan.first_file}")
    if backend == "strata":
        lines.append(
            f"[bold]Strata:[/bold]      KV={remote_env['STRATA_KV']} | CTX={remote_env['CTX_SIZE']} | "
            f"PLE_IO={remote_env['STRATA_PLE_IO']} | EXPERT_CACHE={remote_env['EXPERT_CACHE_MB']} | "
            f"VRAM_RESERVE={remote_env['VRAM_RESERVE_MIB']} MiB | "
            f"SLOTS={remote_env.get('PARALLEL_SLOTS', '1')} | KV_GROW={remote_env.get('STRATA_KV_GROW', '1')} | "
            f"CONV_CACHE={remote_env.get('STRATA_CONV_CACHE_SLOTS', '8')} | "
            f"CVEC={remote_env['STRATA_ENABLE_CVEC']} | DRAFT={remote_env['STRATA_ENABLE_DRAFT']}"
        )
    elif backend == "llama":
        lines.append(
            f"[bold]llama.cpp:[/bold]   KV={remote_env['LLAMA_CTK']}/{remote_env['LLAMA_CTV']} | "
            f"CTX={remote_env['CTX_SIZE']} | NGL={remote_env['NGL']} | "
            f"CPU_MOE={remote_env['CPU_MOE']} | NO_MMAP={remote_env['USE_NO_MMAP']}"
        )
    elif backend == "tpu":
        lines.append(
            f"[bold]vLLM-TPU:[/bold]    TPU_MODEL_ID={remote_env['TPU_MODEL_ID']} | "
            f"KV={remote_env['TPU_KV_CACHE_DTYPE']} | CTX={remote_env['CTX_SIZE']}"
        )
    else:
        lines.append(
            f"[bold]Media:[/bold]       USE_CPU_OFFLOAD={remote_env['USE_CPU_OFFLOAD']} | "
            f"VAE_TILING={'1' if plan.use_vae_tiling else '0'}"
        )
    if plan.selected_addons:
        parts = []
        for a in plan.selected_addons:
            target_txt = "embedded" if a.is_embedded else (a.file.rsplit("/", 1)[-1] or a.label)
            spec_txt = f" [{a.spec_type}]" if a.spec_type else ""
            parts.append(f"{a.kind}:{target_txt}{spec_txt}")
        lines.append(f"[bold]Addons:[/bold]      {', '.join(parts)}")
    console.print(Panel("\n".join(lines), title=title, border_style="cyan"))


def _print_reconfig_summary(
    *,
    old_gpu: str,
    old_high_mem: bool,
    old_backend: str,
    new_plan: ModelPlan,
    new_backend: str,
    cfg: AppConfig,
    served_alias: str,
    ctx_size: int,
    kv_cache: str,
    moe_offload: str,
    extra_meta: dict[str, Any] | None,
) -> None:
    old_lbl = _format_accel_label(old_gpu, old_high_mem)
    new_lbl = _format_accel_label(new_plan.gpu, new_plan.high_mem)
    console.print(
        f"[cyan]==>[/cyan] Switched [bold]{old_lbl}[/bold] ({old_backend}) -> "
        f"[bold]{new_lbl}[/bold] ({new_backend})"
    )
    _print_runtime_plan_panel(
        plan=new_plan,
        backend=new_backend,
        cfg=cfg,
        served_alias=served_alias,
        ctx_size=ctx_size,
        kv_cache=kv_cache,
        moe_offload=moe_offload,
        extra_meta=extra_meta,
        title="Reconfigured Runtime Plan",
    )


def _build_retry_launch_update(
    *,
    current_plan: ModelPlan,
    cur_alias: str,
    cur_ctx: int,
    cur_kv: str,
    moe_offload: str,
    failed_lbl: str,
    keep_retrying: bool,
) -> LaunchUpdate:
    if keep_retrying:
        console.print(
            f"[cyan]==>[/cyan] Will keep searching for [bold]{failed_lbl}[/bold] until available "
            "(press Ctrl+C to cancel)..."
        )
    return LaunchUpdate(
        plan=current_plan,
        served_alias=cur_alias,
        ctx_size=cur_ctx,
        kv_cache=cur_kv,
        moe_offload=moe_offload,
        keep_retrying=keep_retrying,
    )


def _prompt_fallback_gpu_and_reconfigure(
    alloc_err: ColabAllocationError,
    failed_accels: set[tuple[str, bool]],
    *,
    cfg: AppConfig,
    current_plan: ModelPlan,
    raw_url: str,
    url_file: str | None,
    cur_ctx: int,
    cur_kv: str,
    cur_preferred_file: str,
    cur_alias: str,
    cur_backend: str,
    eff_ngram: str,
    eff_llm_url: str,
    eff_vae_url: str,
    eff_type: str,
    cli_kv: str | None,
    cli_ctx: int | None,
    cli_alias: str | None,
    extra_meta: dict[str, Any] | None,
) -> LaunchUpdate | None:
    try:
        failed_lbl = _format_accel_label(alloc_err.gpu, alloc_err.high_mem)
        status_badge = f"HTTP {alloc_err.status_code}" if alloc_err.status_code else "Capacity / Unavailable"
        console.print(
            Panel(
                f"[bold yellow]Accelerator Unavailable ({status_badge})[/bold yellow]\n\n"
                f"Colab could not allocate [bold]{failed_lbl}[/bold] for session '[bold]{cfg.session}[/bold]'.\n"
                "You can switch to another GPU/TPU now — backend (Strata / llama.cpp / vLLM-TPU) "
                "and parameters (KV cache, context, offload, Strata flags) will be recalculated automatically.\n"
                f"Or answer [bold]No[/bold] to keep searching for [bold]{failed_lbl}[/bold] until it becomes available.",
                title="Colab Allocation Failed",
                border_style="yellow",
            )
        )
        if not typer.confirm("Switch to another GPU/TPU and reconfigure settings?", default=True):
            if typer.confirm(f"Keep searching for {failed_lbl} until available?", default=True):
                return _build_retry_launch_update(
                    current_plan=current_plan,
                    cur_alias=cur_alias,
                    cur_ctx=cur_ctx,
                    cur_kv=cur_kv,
                    moe_offload=cfg.moe_offload,
                    failed_lbl=failed_lbl,
                    keep_retrying=True,
                )
            return None

        while True:
            candidates: list[tuple[str, bool, str, str, str, bool]] = []
            for g, hm, desc in ACCELERATOR_FALLBACK_ORDER:
                if (g, hm) in failed_accels:
                    continue
                spec = GPU_INFO[g]
                if current_plan.category != "llm" and (spec.is_tpu or g == "CPU"):
                    continue
                pred_backend = _predict_backend_for_accel(cfg, current_plan, g)
                vram = spec.vram_for(hm)
                ram = spec.ram_for(hm)
                if spec.is_tpu:
                    fit_note = "vLLM-TPU (safetensors)" if pred_backend == "tpu" else f"llama.cpp RAM ({ram:.0f} GiB)"
                    fits = False
                elif g == "CPU":
                    fits = False
                    fit_note = f"CPU-only ({ram:.0f} GiB RAM)"
                elif current_plan.weights_gib + 3.0 <= vram:
                    fits = True
                    fit_note = "[green]Fits in VRAM[/green]"
                elif current_plan.weights_gib <= vram + ram * 0.75:
                    fits = False
                    fit_note = "[yellow]CPU offload / tight[/yellow]"
                else:
                    fits = False
                    fit_note = "[red]Exceeds VRAM + RAM[/red]"
                candidates.append((g, hm, desc, pred_backend, fit_note, fits))

            if not candidates:
                console.print("[yellow]All fallback accelerators have been tried.[/yellow]")
                if typer.confirm(f"Keep searching for {failed_lbl} until available?", default=True):
                    return _build_retry_launch_update(
                        current_plan=current_plan,
                        cur_alias=cur_alias,
                        cur_ctx=cur_ctx,
                        cur_kv=cur_kv,
                        moe_offload=cfg.moe_offload,
                        failed_lbl=failed_lbl,
                        keep_retrying=True,
                    )
                if typer.confirm(f"Retry {failed_lbl} once?", default=False):
                    return _build_retry_launch_update(
                        current_plan=current_plan,
                        cur_alias=cur_alias,
                        cur_ctx=cur_ctx,
                        cur_kv=cur_kv,
                        moe_offload=cfg.moe_offload,
                        failed_lbl=failed_lbl,
                        keep_retrying=False,
                    )
                return None

            default_idx = next((i for i, c in enumerate(candidates, start=1) if c[5]), 1)
            table = Table(title="Select Fallback GPU / TPU", show_header=True, header_style="bold")
            table.add_column("#", style="cyan", width=3)
            table.add_column("Accelerator", style="bold")
            table.add_column("VRAM / HBM")
            table.add_column("Backend", style="cyan")
            table.add_column("Fit / Notes")
            for idx, (g, hm, desc, pred_b, fit_note, _fits) in enumerate(candidates, start=1):
                spec = GPU_INFO[g]
                vram_s = f"{spec.vram_for(hm):.1f} GiB" if spec.vram_for(hm) > 0 else "0 GiB (RAM)"
                star = " [bold cyan]★[/bold cyan]" if idx == default_idx else ""
                table.add_row(str(idx), f"{desc}{star}", vram_s, pred_b, fit_note)
            console.print(table)
            console.print(f"  0) Cancel   |   r) Retry {failed_lbl}   |   s) Keep searching {failed_lbl}")

            raw_pick = typer.prompt(f"Select accelerator [1-{len(candidates)}, 0, r, s]", default=str(default_idx)).strip()
            low_pick = raw_pick.lower()
            if low_pick in {"0", "cancel", "q", "quit"}:
                return None
            if low_pick in {"r", "retry"}:
                return _build_retry_launch_update(
                    current_plan=current_plan,
                    cur_alias=cur_alias,
                    cur_ctx=cur_ctx,
                    cur_kv=cur_kv,
                    moe_offload=cfg.moe_offload,
                    failed_lbl=failed_lbl,
                    keep_retrying=False,
                )
            if low_pick in {"s", "search", "wait", "w"}:
                return _build_retry_launch_update(
                    current_plan=current_plan,
                    cur_alias=cur_alias,
                    cur_ctx=cur_ctx,
                    cur_kv=cur_kv,
                    moe_offload=cfg.moe_offload,
                    failed_lbl=failed_lbl,
                    keep_retrying=True,
                )

            cand_pairs = [(c[0], c[1]) for c in candidates]
            selected = _parse_accel_choice(raw_pick, cand_pairs)

            if selected is None:
                console.print(f"[red]Invalid choice '{raw_pick}'. Try a number or GPU name (e.g. A100, L4, V6E1).[/red]")
                continue

            new_gpu, new_hm = selected
            new_spec = GPU_INFO[new_gpu]
            if current_plan.category != "llm" and (new_spec.is_tpu or new_gpu == "CPU"):
                console.print(f"[red]{new_gpu} only supports LLM models, not {current_plan.category}.[/red]")
                continue

            eff_backend_cfg, notice = _reconcile_backend_for_accel(cfg.backend, new_gpu)
            if notice:
                console.print(f"[cyan]==>[/cyan] {notice}")

            new_lbl = _format_accel_label(new_gpu, new_hm)
            console.print(f"[cyan]==>[/cyan] Re-analyzing [bold]{raw_url}[/bold] for [bold]{new_lbl}[/bold]...")
            try:
                new_plan = analyze_model(
                    raw_url,
                    gpu=new_gpu,
                    high_mem=new_hm,
                    ctx_size=cur_ctx,
                    kv_cache=cur_kv,
                    ngram_url=eff_ngram,
                    llm_url=eff_llm_url,
                    vae_url=eff_vae_url,
                    explicit_type=eff_type,
                    preferred_file=cur_preferred_file or current_plan.first_file,
                )
            except Exception as exc:
                console.print(f"[red]Preflight error on {new_lbl}:[/red] {exc}")
                continue

            for info_line in new_plan.infos:
                console.print(f"  [dim]{info_line}[/dim]")

            cfg_preview = AppConfig(**asdict(cfg))
            cfg_preview.gpu = new_gpu
            cfg_preview.high_mem = new_hm
            cfg_preview.backend = eff_backend_cfg

            if new_spec.is_tpu and new_plan.engine == "llama" and (new_plan.meta or {}).get("tpu_safetensors_candidate"):
                cand_repo = str(new_plan.meta["tpu_safetensors_candidate"])
                console.print(f"\n[bold]How do you want to run your model on {new_lbl}?[/bold]")
                console.print(f"  1) Run your exact GGUF ({new_plan.first_file or new_plan.repo}) via llama.cpp on TPU RAM [green](Default)[/green]")
                console.print(f"  2) Run this model's safetensors upstream ({cand_repo}) via vLLM-TPU")
                tpu_mode = typer.prompt("Choice", default="1").strip()
                if tpu_mode == "2":
                    raw_url = f"https://huggingface.co/{cand_repo}"
                    cur_preferred_file = ""
                    new_plan = analyze_model(
                        raw_url,
                        gpu=new_gpu,
                        high_mem=new_hm,
                        ctx_size=cur_ctx,
                        kv_cache=cur_kv,
                        ngram_url=eff_ngram,
                        llm_url=eff_llm_url,
                        vae_url=eff_vae_url,
                        explicit_type=eff_type,
                    )

            if new_plan.engine == "tpu":
                tpu_model_id = str((new_plan.meta or {}).get("tpu_model_id") or new_plan.repo)
                new_kv, new_ctx = _prompt_tpu_kv_and_ctx(
                    new_plan,
                    cur_kv=cur_kv,
                    cur_ctx=cur_ctx,
                    cli_kv=cli_kv,
                    cli_ctx=cli_ctx,
                )
                new_plan = analyze_model(
                    raw_url,
                    gpu=new_gpu,
                    high_mem=new_hm,
                    ctx_size=new_ctx,
                    kv_cache=new_kv,
                    ngram_url=eff_ngram,
                    llm_url=eff_llm_url,
                    vae_url=eff_vae_url,
                    explicit_type=eff_type,
                )
                for w in new_plan.warnings:
                    console.print(f"[yellow]⚠ Warning:[/yellow] {w}")
                cfg_preview.tpu_model = tpu_model_id
                new_alias = cli_alias or (
                    sanitize_model_id(tpu_model_id.split("/")[-1])
                    if cfg.served_model_name == "auto"
                    else cfg.served_model_name
                )
                new_backend = resolve_effective_backend(cfg_preview, new_plan)
                if current_plan.selected_addons:
                    re_addons = _dedupe_selected_addons(_filter_addons_for_backend(current_plan.selected_addons, new_backend))
                    new_plan = apply_selected_addons(new_plan, re_addons, ctx_size=new_ctx, kv_cache=new_kv)
                _print_reconfig_summary(
                    old_gpu=alloc_err.gpu,
                    old_high_mem=alloc_err.high_mem,
                    old_backend=cur_backend,
                    new_plan=new_plan,
                    new_backend=new_backend,
                    cfg=cfg_preview,
                    served_alias=new_alias,
                    ctx_size=new_ctx,
                    kv_cache=new_kv,
                    moe_offload=cfg.moe_offload,
                    extra_meta=extra_meta,
                )
                return LaunchUpdate(
                    plan=new_plan,
                    served_alias=new_alias,
                    ctx_size=new_ctx,
                    kv_cache=new_kv,
                    moe_offload=cfg.moe_offload,
                    backend_override=eff_backend_cfg,
                    tpu_model=tpu_model_id,
                )

            if new_plan.category == "llm":
                new_preferred_file = cur_preferred_file or new_plan.first_file
                if (new_plan.errors or not new_plan.fits_vram) and not url_file:
                    try:
                        rinfo = fetch_repo_info(new_plan.repo, new_plan.rev)
                        quants = list_quantizations(
                            rinfo.files,
                            gpu=new_gpu,
                            high_mem=new_hm,
                            repo=new_plan.repo,
                            rev=new_plan.rev,
                            ngram_url=eff_ngram,
                        )
                        if len(quants) > 1 and typer.confirm(
                            f"Pick a quantization better suited for {new_lbl}?",
                            default=bool(new_plan.errors),
                        ):
                            new_preferred_file = _interactive_pick_quant(
                                new_plan.repo,
                                new_plan.rev,
                                new_gpu,
                                new_hm,
                                eff_ngram,
                            )
                            new_plan = analyze_model(
                                raw_url,
                                gpu=new_gpu,
                                high_mem=new_hm,
                                ctx_size=cur_ctx,
                                kv_cache=cur_kv,
                                ngram_url=eff_ngram,
                                llm_url=eff_llm_url,
                                vae_url=eff_vae_url,
                                explicit_type=eff_type,
                                preferred_file=new_preferred_file,
                            )
                    except Exception as exc:
                        console.print(f"[yellow]Could not list quantizations:[/yellow] {exc}")

                if new_plan.errors:
                    for err in new_plan.errors:
                        console.print(f"[red]Error:[/red] {err}")
                    continue

                new_kv = cur_kv
                if cli_kv is None:
                    kv_opts = [
                        ("q8_0", "Balanced quality & VRAM"),
                        ("k8v4", "INT8 Key + Q4 Value"),
                        ("q4_0", "Smallest VRAM footprint"),
                        ("f16", "Unquantized FP16"),
                    ]
                    default_kv = cur_kv
                    if new_plan.max_ctx_map.get(default_kv, 0) == 0 and new_plan.max_ctx_map.get("q4_0", 0) > 0:
                        default_kv = "q4_0"
                    default_kv_idx = next((i for i, (k, _) in enumerate(kv_opts, start=1) if k == default_kv), 1)
                    console.print(f"\n[bold]Select KV cache quantization for {new_lbl}[/bold]:")
                    for idx, (kname, desc) in enumerate(kv_opts, start=1):
                        max_c = new_plan.max_ctx_map.get(kname)
                        fit_txt = f" | fits up to ~{_fmt_ctx(max_c)} ctx on {new_gpu}" if max_c else ""
                        console.print(f"  {idx}) {kname:<5} — {desc}[cyan]{fit_txt}[/cyan]")
                    kv_choice = typer.prompt("Choice", default=str(default_kv_idx)).strip()
                    if kv_choice.isdigit() and 1 <= int(kv_choice) <= 4:
                        new_kv = kv_opts[int(kv_choice) - 1][0]
                    elif kv_choice.lower() in {"q8_0", "k8v4", "q4_0", "f16", "int8", "fp16"}:
                        new_kv = kv_choice.lower()

                max_fit_ctx = new_plan.max_ctx_map.get(new_kv) or cur_ctx
                new_ctx = cur_ctx
                if cli_ctx is None or cur_ctx > max_fit_ctx:
                    rec_ctx = new_plan.max_ctx_map.get(new_kv) or cur_ctx
                    if new_plan.train_ctx:
                        rec_ctx = min(rec_ctx, new_plan.train_ctx)
                    rec_ctx = max(4096, min(rec_ctx, 262144))
                    train_txt = f"model max: {new_plan.train_ctx}" if new_plan.train_ctx else "model max: unknown"
                    fit_txt = f"fits on {new_gpu} w/ {new_kv}: ~{new_plan.max_ctx_map.get(new_kv, rec_ctx)}"
                    new_ctx = _prompt_int(f"Context length ({train_txt} | {fit_txt})", rec_ctx)

                new_plan = analyze_model(
                    raw_url,
                    gpu=new_gpu,
                    high_mem=new_hm,
                    ctx_size=new_ctx,
                    kv_cache=new_kv,
                    ngram_url=eff_ngram,
                    llm_url=eff_llm_url,
                    vae_url=eff_vae_url,
                    explicit_type=eff_type,
                    preferred_file=new_preferred_file or new_plan.first_file,
                )
                if new_plan.errors:
                    for err in new_plan.errors:
                        console.print(f"[red]Error:[/red] {err}")
                    continue
                for w in new_plan.warnings:
                    console.print(f"[yellow]⚠ Warning:[/yellow] {w}")

                if cli_alias:
                    new_alias = cli_alias
                elif cfg.served_model_name != "auto":
                    new_alias = cfg.served_model_name
                elif new_plan.first_file and new_plan.first_file != current_plan.first_file:
                    new_alias = sanitize_model_id(new_plan.first_file.rsplit("/", 1)[-1].replace(".gguf", ""))
                else:
                    new_alias = cur_alias

                new_backend = resolve_effective_backend(cfg_preview, new_plan)
                if current_plan.selected_addons:
                    re_addons = _dedupe_selected_addons(_filter_addons_for_backend(current_plan.selected_addons, new_backend))
                    new_plan = apply_selected_addons(new_plan, re_addons, ctx_size=new_ctx, kv_cache=new_kv)
                _print_reconfig_summary(
                    old_gpu=alloc_err.gpu,
                    old_high_mem=alloc_err.high_mem,
                    old_backend=cur_backend,
                    new_plan=new_plan,
                    new_backend=new_backend,
                    cfg=cfg_preview,
                    served_alias=new_alias,
                    ctx_size=new_ctx,
                    kv_cache=new_kv,
                    moe_offload=cfg.moe_offload,
                    extra_meta=extra_meta,
                )
                return LaunchUpdate(
                    plan=new_plan,
                    served_alias=new_alias,
                    ctx_size=new_ctx,
                    kv_cache=new_kv,
                    moe_offload=cfg.moe_offload,
                    backend_override=eff_backend_cfg,
                )

            # Media (image / music / video)
            if new_plan.errors:
                for err in new_plan.errors:
                    console.print(f"[red]Error:[/red] {err}")
                continue
            for w in new_plan.warnings:
                console.print(f"[yellow]⚠ Warning:[/yellow] {w}")
            new_backend = resolve_effective_backend(cfg_preview, new_plan)
            _print_reconfig_summary(
                old_gpu=alloc_err.gpu,
                old_high_mem=alloc_err.high_mem,
                old_backend=cur_backend,
                new_plan=new_plan,
                new_backend=new_backend,
                cfg=cfg_preview,
                served_alias=cur_alias,
                ctx_size=cur_ctx,
                kv_cache=cur_kv,
                moe_offload=cfg.moe_offload,
                extra_meta=extra_meta,
            )
            return LaunchUpdate(
                plan=new_plan,
                served_alias=cur_alias,
                ctx_size=cur_ctx,
                kv_cache=cur_kv,
                moe_offload=cfg.moe_offload,
                backend_override=eff_backend_cfg,
            )
    except (typer.Abort, KeyboardInterrupt):
        return None


def _handle_gpu_fit_warning(
    plan: ModelPlan,
    url: str,
    *,
    ctx_size: int,
    kv_cache: str,
    ngram_url: str,
    llm_url: str,
    vae_url: str,
    explicit_type: str,
    preferred_file: str,
    interactive: bool,
) -> tuple[ModelPlan, str, bool]:
    """If model doesn't fit on current GPU, warn and offer one-step switch to recommended GPU."""
    if plan.errors:
        for err in plan.errors:
            console.print(f"[red]Error:[/red] {err}")
        if plan.recommended_gpu and interactive:
            if typer.confirm(f"Switch to {plan.recommended_gpu_label}?", default=True):
                new_plan = analyze_model(
                    url,
                    gpu=plan.recommended_gpu,
                    high_mem=plan.recommended_high_mem,
                    ctx_size=ctx_size,
                    kv_cache=kv_cache,
                    ngram_url=ngram_url,
                    llm_url=llm_url,
                    vae_url=vae_url,
                    explicit_type=explicit_type,
                    preferred_file=preferred_file,
                )
                return new_plan, plan.recommended_gpu, plan.recommended_high_mem
        raise typer.Exit(1)

    if not plan.fits_vram and plan.warnings:
        for w in plan.warnings:
            console.print(f"[yellow]⚠ Warning:[/yellow] {w}")
        if not interactive:
            return plan, plan.gpu, plan.high_mem
        if plan.recommended_gpu:
            console.print(f"\n[bold]Do you want to switch to {plan.recommended_gpu_label}?[/bold]")
            console.print(f"  1) Yes, switch to {plan.recommended_gpu_label} [green](Recommended)[/green]")
            console.print(f"  2) No, continue on {plan.gpu} anyway (may be slower)")
            console.print("  3) Cancel")
            choice = typer.prompt("Choice", default="1").strip()
            if choice == "1":
                console.print(f"[green]✓ Switching to {plan.recommended_gpu_label} and recalculating...[/green]")
                new_plan = analyze_model(
                    url,
                    gpu=plan.recommended_gpu,
                    high_mem=plan.recommended_high_mem,
                    ctx_size=ctx_size,
                    kv_cache=kv_cache,
                    ngram_url=ngram_url,
                    llm_url=llm_url,
                    vae_url=vae_url,
                    explicit_type=explicit_type,
                    preferred_file=preferred_file,
                )
                return new_plan, plan.recommended_gpu, plan.recommended_high_mem
            if choice == "3":
                raise typer.Exit(0)
        else:
            if not typer.confirm("Continue anyway?", default=False):
                raise typer.Exit(0)
    return plan, plan.gpu, plan.high_mem


def _run_start_flow(
    target: str | None,
    *,
    gpu: str | None = None,
    high_mem: bool | None = None,
    backend: str | None = None,
    model_type: str = "auto",
    ngram: str = "",
    addons: str = "auto",
    mmproj: str = "",
    draft: str = "",
    spec_type: str = "",
    lora: str = "",
    cvec: str = "",
    ctx: int | None = None,
    kv: str | None = None,
    schema: str | None = None,
    moe_offload: str | None = None,
    parallel: int | None = None,
    timeout: int | None = None,
    port: int | None = None,
    alias: str | None = None,
    launch: str | None = None,
    save_name: str | None = None,
    daemon: bool = False,
    keep_alive: bool = False,
    yes: bool = False,
) -> None:
    interactive = not yes
    if not ensure_logged_in(console, interactive=interactive):
        raise typer.Exit(1)

    cfg = load_config()
    if gpu:
        cfg.gpu = gpu.upper()
    if high_mem is not None:
        cfg.high_mem = high_mem
    if backend:
        cfg.backend = backend.lower()
    if timeout is not None:
        cfg.idle_timeout = timeout
    if port is not None:
        cfg.local_port = port
    if moe_offload:
        cfg.moe_offload = moe_offload
    if parallel is not None:
        if parallel < 1:
            console.print("[red]--parallel must be at least 1.[/red]")
            raise typer.Exit(1)
        cfg.parallel_slots = parallel

    if cfg.gpu not in GPU_INFO:
        console.print(f"[red]Unknown GPU '{cfg.gpu}'. Valid: {', '.join(GPU_INFO)}[/red]")
        raise typer.Exit(1)

    matched_entry: ModelEntry | None = resolve_model_ref(target) if target else None
    pre_type = model_type if model_type != "auto" else (matched_entry.category if matched_entry else "auto")
    if matched_entry and not gpu and matched_entry.gpu:
        cfg.gpu = matched_entry.gpu.upper()

    gpu_chosen = bool(gpu)
    if interactive and gpu is None:
        allow_tpu_cpu = pre_type in {"auto", "llm"}
        cfg.gpu, cfg.high_mem = _interactive_pick_gpu(cfg, allow_tpu_cpu=allow_tpu_cpu)
        gpu_chosen = True

    if target:
        raw_url = matched_entry.url if matched_entry else target
    elif interactive:
        raw_url, matched_entry = _interactive_pick_model(cfg)
    else:
        matched_entry = resolve_model_ref(cfg.model)
        raw_url = matched_entry.url if matched_entry else cfg.model

    eff_ngram = ngram or (matched_entry.ngram_url if matched_entry else "")
    eff_llm_url = matched_entry.llm_url if matched_entry else ""
    eff_vae_url = matched_entry.vae_url if matched_entry else ""
    eff_type = model_type if model_type != "auto" else (matched_entry.category if matched_entry else "auto")
    if matched_entry and not gpu_chosen and matched_entry.gpu:
        cfg.gpu = matched_entry.gpu.upper()
    if matched_entry and not backend and matched_entry.backend != "auto":
        cfg.backend = matched_entry.backend

    cfg.backend, backend_notice = _reconcile_backend_for_accel(cfg.backend, cfg.gpu)
    if backend_notice:
        console.print(f"[cyan]==>[/cyan] {backend_notice}")

    parsed = parse_hf_url(raw_url)
    if not parsed:
        console.print(f"[red]Error:[/red] Could not recognize Hugging Face URL or preset '{raw_url}'.")
        raise typer.Exit(1)
    repo, rev, url_file = parsed

    # If user passed a repo URL (or preset pointing to a repo), let them pick quant interactively for LLM/sdcpp GGUFs
    preferred_file = url_file or ""
    if not preferred_file and interactive:
        try:
            rinfo = fetch_repo_info(repo, rev)
            cat, eng = detect_category(rinfo, explicit_type=eff_type)
            has_gguf = any(f.lower().endswith(".gguf") for f in rinfo.files)
            if has_gguf and (cat == "llm" or (cat == "image" and eng == "sdcpp")):
                preferred_file = _interactive_pick_quant(repo, rev, cfg.gpu, cfg.high_mem, eff_ngram)
        except Exception as exc:
            console.print(f"[red]Error:[/red] {exc}")
            raise typer.Exit(1)

    eff_kv = (kv or cfg.kv_cache or "q8_0").lower()
    eff_ctx = ctx or cfg.ctx_size

    console.print(f"[cyan]==>[/cyan] Inspecting [bold]{repo}[/bold] for [bold]{_format_accel_label(cfg.gpu, cfg.high_mem)}[/bold] (no download)...")
    try:
        plan = analyze_model(
            raw_url,
            gpu=cfg.gpu,
            high_mem=cfg.high_mem,
            ctx_size=eff_ctx,
            kv_cache=eff_kv,
            ngram_url=eff_ngram,
            llm_url=eff_llm_url,
            vae_url=eff_vae_url,
            explicit_type=eff_type,
            preferred_file=preferred_file,
        )
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1)

    for info_line in plan.infos:
        console.print(f"  [dim]{info_line}[/dim]")

    ngram_note = f" + {plan.ngram_gib:.1f} GiB 16-bit N-Gram (RAM/SSD)" if plan.ngram_file else ""
    console.print(
        f"[bold]Detected:[/bold] {plan.name} | Type: [cyan]{plan.model_type.upper()}[/cyan] | "
        f"Attn: {plan.attention_kind} | Weights: {plan.weights_gib:.1f} GiB{ngram_note}"
    )

    plan, new_gpu, new_hm = _handle_gpu_fit_warning(
        plan,
        raw_url,
        ctx_size=eff_ctx,
        kv_cache=eff_kv,
        ngram_url=eff_ngram,
        llm_url=eff_llm_url,
        vae_url=eff_vae_url,
        explicit_type=eff_type,
        preferred_file=preferred_file,
        interactive=interactive,
    )
    cfg.gpu = new_gpu
    cfg.high_mem = new_hm
    cfg.backend, backend_notice2 = _reconcile_backend_for_accel(cfg.backend, cfg.gpu)
    if backend_notice2:
        console.print(f"[cyan]==>[/cyan] {backend_notice2}")

    extra_meta: dict[str, Any] = dict(matched_entry.extra) if matched_entry and matched_entry.extra else {}
    eff_backend_now = resolve_effective_backend(cfg, plan)
    selected_addons: list[RepoAddon] = []

    if plan.category == "llm":
        compat_addons = _filter_addons_for_backend(plan.available_addons, eff_backend_now)
        saved_addons = _deserialize_addons(extra_meta.get("selected_addons"))
        explicit_cli_addons = _build_explicit_cli_addons(
            repo=plan.repo,
            rev=plan.rev,
            mmproj=mmproj,
            draft=draft,
            spec_type=spec_type,
            lora=lora,
            cvec=cvec,
        )
        if addons.strip().lower() != "auto":
            selected_addons = _resolve_addon_selection(compat_addons, addons)
            extra_meta["addons_configured"] = True
        elif saved_addons:
            selected_addons = _dedupe_selected_addons(_filter_addons_for_backend(saved_addons, eff_backend_now))
            extra_meta["addons_configured"] = True
        elif interactive and compat_addons:
            preselected = [
                a
                for a in compat_addons
                if a.default_enabled or (a.kind == "cvec" and bool(extra_meta.get("default_cvec")))
            ]
            selected_addons = _interactive_pick_addons(plan, eff_backend_now, preselected=preselected)
            extra_meta["addons_configured"] = True
        else:
            selected_addons = _dedupe_selected_addons(
                [
                    a
                    for a in compat_addons
                    if a.default_enabled or (a.kind == "cvec" and bool(extra_meta.get("default_cvec")))
                ]
            )
            if compat_addons:
                extra_meta["addons_configured"] = True

        if explicit_cli_addons:
            selected_addons = _dedupe_selected_addons(explicit_cli_addons + selected_addons)
            extra_meta["addons_configured"] = True

        if selected_addons:
            plan = apply_selected_addons(plan, selected_addons, ctx_size=eff_ctx, kv_cache=eff_kv)

    # Interactive LLM KV Cache + Context + Agent/Schema prompts
    eff_schema = schema or cfg.api_schema or "openai-chat"
    eff_launch = launch

    if plan.category == "llm" and interactive:
        if GPU_INFO[cfg.gpu].is_tpu and plan.engine == "llama" and (plan.meta or {}).get("tpu_safetensors_candidate"):
            cand_repo = str(plan.meta["tpu_safetensors_candidate"])
            console.print(f"\n[bold]How do you want to run your model on {_format_accel_label(cfg.gpu, cfg.high_mem)}?[/bold]")
            console.print(f"  1) Run your exact GGUF ({plan.first_file or plan.repo}) via llama.cpp on TPU RAM [green](Default)[/green]")
            console.print(f"  2) Run this model's safetensors upstream ({cand_repo}) via vLLM-TPU")
            tpu_mode = typer.prompt("Choice", default="1").strip()
            if tpu_mode == "2":
                raw_url = f"https://huggingface.co/{cand_repo}"
                preferred_file = ""
                plan = analyze_model(
                    raw_url,
                    gpu=cfg.gpu,
                    high_mem=cfg.high_mem,
                    ctx_size=eff_ctx,
                    kv_cache=eff_kv,
                    ngram_url=eff_ngram,
                    llm_url=eff_llm_url,
                    vae_url=eff_vae_url,
                    explicit_type=eff_type,
                )

        if plan.engine == "tpu":
            tpu_model_id = str((plan.meta or {}).get("tpu_model_id") or plan.repo)
            cfg.tpu_model = tpu_model_id
            eff_kv, eff_ctx = _prompt_tpu_kv_and_ctx(
                plan,
                cur_kv=eff_kv,
                cur_ctx=eff_ctx,
                cli_kv=kv,
                cli_ctx=ctx,
            )
            plan = analyze_model(
                raw_url,
                gpu=cfg.gpu,
                high_mem=cfg.high_mem,
                ctx_size=eff_ctx,
                kv_cache=eff_kv,
                ngram_url=eff_ngram,
                llm_url=eff_llm_url,
                vae_url=eff_vae_url,
                explicit_type=eff_type,
            )
            for w in plan.warnings:
                console.print(f"[yellow]⚠ Warning:[/yellow] {w}")
        else:
            if kv is None:
                console.print("\n[bold]Select KV cache quantization[/bold] [dim](default: q8_0)[/dim]:")
                kv_opts = [
                    ("q8_0", "Balanced quality & VRAM (Default)"),
                    ("k8v4", "INT8 Key + Q4 Value"),
                    ("q4_0", "Smallest VRAM footprint"),
                    ("f16", "Unquantized FP16"),
                ]
                for idx, (kname, desc) in enumerate(kv_opts, start=1):
                    max_c = plan.max_ctx_map.get(kname)
                    fit_txt = f" | fits up to ~{_fmt_ctx(max_c)} ctx on {plan.gpu}" if max_c else ""
                    console.print(f"  {idx}) {kname:<5} — {desc}[cyan]{fit_txt}[/cyan]")
                kv_choice = typer.prompt("Choice", default="1").strip()
                if kv_choice.isdigit() and 1 <= int(kv_choice) <= 4:
                    eff_kv = kv_opts[int(kv_choice) - 1][0]
                elif kv_choice.lower() in {"q8_0", "k8v4", "q4_0", "f16", "int8", "fp16"}:
                    eff_kv = kv_choice.lower()

            if ctx is None:
                rec_ctx = plan.max_ctx_map.get(eff_kv) or cfg.ctx_size
                if plan.train_ctx:
                    rec_ctx = min(rec_ctx, plan.train_ctx)
                rec_ctx = max(4096, min(rec_ctx, 262144))
                train_txt = f"model max: {plan.train_ctx}" if plan.train_ctx else "model max: unknown"
                fit_txt = f"fits on {plan.gpu} w/ {eff_kv}: ~{plan.max_ctx_map.get(eff_kv, rec_ctx)}"
                eff_ctx = _prompt_int(f"Context length ({train_txt} | {fit_txt})", rec_ctx)
                # Re-check fit with chosen KV & Context
                plan = analyze_model(
                    raw_url,
                    gpu=cfg.gpu,
                    high_mem=cfg.high_mem,
                    ctx_size=eff_ctx,
                    kv_cache=eff_kv,
                    ngram_url=eff_ngram,
                    llm_url=eff_llm_url,
                    vae_url=eff_vae_url,
                    explicit_type=eff_type,
                    preferred_file=preferred_file or plan.first_file,
                )
                if selected_addons:
                    plan = apply_selected_addons(plan, selected_addons, ctx_size=eff_ctx, kv_cache=eff_kv)

            if parallel is None:
                eff_be = resolve_effective_backend(cfg, plan)
                cur_par = max(1, int(cfg.parallel_slots or 1))
                par_default_n = cur_par if cur_par > 1 else 4
                console.print("\n[bold]Enable parallel chat slots?[/bold]")
                if eff_be == "strata":
                    console.print("  1) Solo — 1 slot + DFlash2 [dim](max tok/s per chat, e.g. ~90+ tok/s on L4)[/dim]")
                    console.print(
                        f"  2) Parallel — {par_default_n} elastic slots [dim](concurrent chats, 0 idle VRAM, DFlash2 off)[/dim]"
                    )
                    console.print("  3) Custom slot count [dim](2–8)[/dim]")
                else:
                    console.print("  1) Solo — 1 slot [dim](full context per request)[/dim]")
                    console.print(f"  2) Parallel — {par_default_n} concurrent slots")
                    console.print("  3) Custom slot count")
                default_par_choice = "2" if cur_par > 1 else "1"
                par_pick = typer.prompt("Choice", default=default_par_choice).strip().lower()
                if par_pick in {"1", "no", "n", "solo", "off"}:
                    cfg.parallel_slots = 1
                elif par_pick in {"2", "yes", "y", "on"}:
                    cfg.parallel_slots = par_default_n
                elif par_pick == "3":
                    chosen_slots = _prompt_int(
                        "Number of parallel slots (2-8 for Strata)" if eff_be == "strata" else "Number of parallel slots",
                        par_default_n,
                    )
                    cfg.parallel_slots = max(1, min(8, chosen_slots)) if eff_be == "strata" else max(1, chosen_slots)
                elif par_pick.isdigit() and int(par_pick) >= 1:
                    val = int(par_pick)
                    cfg.parallel_slots = min(8, val) if eff_be == "strata" else val

        if eff_launch is None:
            console.print("\n[bold]Launch a coding agent automatically once ready?[/bold]")
            console.print("  1) Claude Code  [dim](auto-configures Anthropic /v1/messages)[/dim]")
            console.print("  2) Codex CLI    [dim](auto-configures OpenAI /v1/responses)[/dim]")
            console.print("  3) OpenCode     [dim](auto-configures opencode.json)[/dim]")
            console.print("  4) Pi           [dim](auto-configures models.json)[/dim]")
            console.print("  5) No — just start the API server")
            ag_pick = typer.prompt("Choice", default="5").strip()
            agent_map = {"1": "claude", "2": "codex", "3": "opencode", "4": "pi"}
            if ag_pick in agent_map:
                eff_launch = agent_map[ag_pick]
                eff_schema = {"claude": "anthropic", "codex": "openai-responses"}.get(eff_launch, "openai-chat")
            elif schema is None:
                console.print("\n[bold]Select primary API schema[/bold] [dim](all 3 remain active)[/dim]:")
                console.print("  1) OpenAI Chat Completions (/v1/chat/completions) [green][Default][/green]")
                console.print("  2) Anthropic Messages (/v1/messages)")
                console.print("  3) OpenAI Responses (/v1/responses)")
                sc_pick = typer.prompt("Choice", default="1").strip()
                eff_schema = {"1": "openai-chat", "2": "anthropic", "3": "openai-responses"}.get(sc_pick, "openai-chat")

    if eff_launch and not schema:
        eff_schema = {"claude": "anthropic", "codex": "openai-responses"}.get(eff_launch.lower(), eff_schema)

    if plan.engine == "tpu" and (plan.meta or {}).get("tpu_model_id"):
        default_id = sanitize_model_id(str(plan.meta["tpu_model_id"]).split("/")[-1])
    else:
        default_id = sanitize_model_id(
            (plan.first_file.rsplit("/", 1)[-1].replace(".gguf", "") if plan.first_file else plan.name)
        )
    served_alias = alias or (default_id if cfg.served_model_name == "auto" else cfg.served_model_name)

    # Save model prompt (with default = model ID if user presses Enter)
    save_extra = {"selected_addons": _serialize_addons(plan.selected_addons)} if plan.selected_addons else {}
    if save_name:
        saved_entry = ModelEntry(
            name=sanitize_model_id(save_name),
            url=f"https://huggingface.co/{plan.repo}/blob/{plan.rev}/{plan.first_file}" if plan.first_file else raw_url,
            ngram_url=f"https://huggingface.co/{plan.ngram_repo}/blob/{plan.ngram_rev}/{plan.ngram_file}" if plan.ngram_file else eff_ngram,
            category=plan.category,
            description=f"{plan.model_type.upper()} ({plan.weights_gib:.1f} GiB)",
            backend=cfg.backend,
            gpu=cfg.gpu,
            llm_url=eff_llm_url,
            vae_url=eff_vae_url,
            extra=save_extra,
        )
        upsert_saved_model(saved_entry)
        console.print(f"[green]✓ Saved model as '{saved_entry.name}'[/green]")
    elif interactive and matched_entry is None:
        if typer.confirm("Save this model for quick launch next time?", default=False):
            chosen_name = typer.prompt("Model name (press Enter to use model ID)", default=default_id).strip() or default_id
            saved_entry = ModelEntry(
                name=sanitize_model_id(chosen_name),
                url=f"https://huggingface.co/{plan.repo}/blob/{plan.rev}/{plan.first_file}" if plan.first_file else raw_url,
                ngram_url=f"https://huggingface.co/{plan.ngram_repo}/blob/{plan.ngram_rev}/{plan.ngram_file}" if plan.ngram_file else eff_ngram,
                category=plan.category,
                description=f"{plan.model_type.upper()} ({plan.weights_gib:.1f} GiB)",
                backend=cfg.backend,
                gpu=cfg.gpu,
                llm_url=eff_llm_url,
                vae_url=eff_vae_url,
                extra=save_extra,
            )
            upsert_saved_model(saved_entry)
            console.print(f"[green]✓ Saved model as '{saved_entry.name}'[/green]")

    if not extra_meta and matched_entry:
        extra_meta = dict(matched_entry.extra)
    if interactive:
        _print_runtime_plan_panel(
            plan=plan,
            backend=resolve_effective_backend(cfg, plan),
            cfg=cfg,
            served_alias=served_alias,
            ctx_size=eff_ctx,
            kv_cache=eff_kv,
            moe_offload=cfg.moe_offload,
            extra_meta=extra_meta,
        )
    on_gpu_unavailable = None
    if interactive:
        fallback_state: dict[str, Any] = {
            "plan": plan,
            "ctx": eff_ctx,
            "kv": eff_kv,
            "preferred_file": preferred_file or plan.first_file,
            "alias": served_alias,
            "backend": resolve_effective_backend(cfg, plan),
        }

        def _on_gpu_unavailable(
            alloc_err: ColabAllocationError,
            failed_accels: set[tuple[str, bool]],
        ) -> LaunchUpdate | None:
            upd = _prompt_fallback_gpu_and_reconfigure(
                alloc_err,
                failed_accels,
                cfg=cfg,
                current_plan=fallback_state["plan"],
                raw_url=raw_url,
                url_file=url_file,
                cur_ctx=fallback_state["ctx"],
                cur_kv=fallback_state["kv"],
                cur_preferred_file=fallback_state["preferred_file"],
                cur_alias=fallback_state["alias"],
                cur_backend=fallback_state["backend"],
                eff_ngram=eff_ngram,
                eff_llm_url=eff_llm_url,
                eff_vae_url=eff_vae_url,
                eff_type=eff_type,
                cli_kv=kv,
                cli_ctx=ctx,
                cli_alias=alias,
                extra_meta=extra_meta,
            )
            if upd is not None:
                fallback_state["plan"] = upd.plan
                fallback_state["ctx"] = upd.ctx_size
                fallback_state["kv"] = upd.kv_cache
                if upd.plan.first_file:
                    fallback_state["preferred_file"] = upd.plan.first_file
                fallback_state["alias"] = upd.served_alias
                cfg_next = AppConfig(**asdict(cfg))
                cfg_next.gpu = upd.plan.gpu
                cfg_next.high_mem = upd.plan.high_mem
                if upd.backend_override is not None:
                    cfg_next.backend = upd.backend_override
                fallback_state["backend"] = resolve_effective_backend(cfg_next, upd.plan)
            return upd

        on_gpu_unavailable = _on_gpu_unavailable

    rc = start_server(
        cfg,
        plan,
        served_alias=served_alias,
        ctx_size=eff_ctx,
        kv_cache=eff_kv,
        api_schema=eff_schema,
        moe_offload=cfg.moe_offload,
        launch_target=eff_launch,
        daemon=daemon,
        keep_alive=keep_alive,
        extra_meta=extra_meta,
        on_gpu_unavailable=on_gpu_unavailable,
        console=console,
    )
    raise typer.Exit(rc)


@app.callback(invoke_without_command=True)
def root_callback(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", "-v", help="Show version and exit."),
) -> None:
    if version:
        console.print(f"colab-api {__version__}")
        raise typer.Exit(0)
    if ctx.invoked_subcommand is None:
        _run_start_flow(None)


@app.command()
def start(
    model: str | None = typer.Argument(None, help="Preset name, Hugging Face repo URL, or .gguf file URL."),
    gpu: str | None = typer.Option(None, "--gpu", "-g", help="GPU/TPU: T4, L4, A100, G4, H100, V5E1, V6E1, CPU."),
    high_mem: bool | None = typer.Option(None, "--high-mem/--no-high-mem", help="Request Colab High-RAM profile (T4/A100/CPU)."),
    backend: str | None = typer.Option(None, "--backend", "-b", help="Backend: auto, llama, strata, tpu."),
    model_type: str = typer.Option("auto", "--type", "-t", help="Model type: auto, llm, image, music, video."),
    ngram: str = typer.Option("", "--ngram", help="Override N-Gram table Hugging Face URL."),
    addons: str = typer.Option("auto", "--addons", help="Repo addons: auto, all, none, or comma-separated types (e.g. dflash,mtp,mmproj,lora,cvec)."),
    mmproj: str = typer.Option("", "--mmproj", help="Explicit multimodal projector (mmproj) HF URL or repo file path."),
    draft: str = typer.Option("", "--draft", help="Explicit draft/DFlash/EAGLE HF URL or repo file path."),
    spec_type: str = typer.Option("", "--spec-type", help="Explicit llama.cpp speculative decoding type (e.g. draft-mtp, draft-dflash, draft-eagle3, draft-simple, ngram-mod)."),
    lora: str = typer.Option("", "--lora", help="Explicit LoRA adapter HF URL or repo file path."),
    cvec: str = typer.Option("", "--cvec", help="Explicit Control Vector (cvec) HF URL or repo file path."),
    ctx: int | None = typer.Option(None, "--ctx", "-c", help="Context length for LLM."),
    kv: str | None = typer.Option(None, "--kv", help="KV cache quantization: q8_0, k8v4, q4_0, f16."),
    schema: str | None = typer.Option(None, "--schema", help="Primary API schema: openai-chat, anthropic, openai-responses."),
    moe_offload: str | None = typer.Option(None, "--moe-offload", help="MoE expert offload: auto, none, cpu, or layer count."),
    parallel: int | None = typer.Option(None, "--parallel", help="Concurrent chat slots (default: 4 elastic parallel slots; 1 = solo + DFlash2, max 8 on Strata)."),
    timeout: int | None = typer.Option(None, "--timeout", help="Idle auto-shutdown timeout in seconds (0 = disable)."),
    port: int | None = typer.Option(None, "--port", "-p", help="Local proxy port."),
    alias: str | None = typer.Option(None, "--alias", help="Served API model ID override."),
    launch_target: str | None = typer.Option(None, "--launch", "-l", help="Auto-launch agent: claude, codex, opencode, pi."),
    save: str | None = typer.Option(None, "--save", help="Save this model under a custom name."),
    daemon: bool = typer.Option(False, "--daemon", "-d", help="Run proxy in background and return immediately."),
    keep_alive: bool = typer.Option(False, "--keep-alive", help="Keep Colab session running after a launched agent exits."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Non-interactive mode: accept defaults without prompts."),
) -> None:
    """Start a Colab inference server for any LLM, Image, Music, or Video model."""
    _run_start_flow(
        model,
        gpu=gpu,
        high_mem=high_mem,
        backend=backend,
        model_type=model_type,
        ngram=ngram,
        addons=addons,
        mmproj=mmproj,
        draft=draft,
        spec_type=spec_type,
        lora=lora,
        cvec=cvec,
        ctx=ctx,
        kv=kv,
        schema=schema,
        moe_offload=moe_offload,
        parallel=parallel,
        timeout=timeout,
        port=port,
        alias=alias,
        launch=launch_target,
        save_name=save,
        daemon=daemon,
        keep_alive=keep_alive,
        yes=yes,
    )


@app.command()
def stop(
    local_only: bool = typer.Option(False, "--local-only", help="Stop only local proxy & tunnel without stopping Colab VM."),
    stop_all: bool = typer.Option(False, "--all", help="Stop all active Colab sessions."),
    skip_proxy_kill: bool = typer.Option(False, "--skip-proxy-kill", hidden=True),
) -> None:
    """Stop the local proxy, SSH tunnel, and Colab session cleanly."""
    cfg = load_config()
    rc = stop_server(
        cfg=cfg,
        local_only=local_only,
        stop_all=stop_all,
        skip_proxy_kill=skip_proxy_kill,
        console=console,
    )
    raise typer.Exit(rc)


@app.command()
def launch(
    agent: str = typer.Argument(..., help=f"Coding agent to configure and open ({', '.join(AGENT_CHOICES)})."),
    configure_only: bool = typer.Option(False, "--configure-only", help="Write provider config without launching the agent."),
    port: int | None = typer.Option(None, "--port", help="Override local proxy port."),
    model: str | None = typer.Option(None, "--model", help="Override model ID."),
) -> None:
    """Connect Claude Code, Codex CLI, OpenCode, or Pi to the running colab-api server."""
    cfg = load_config()
    eff_port = port or cfg.local_port
    ok, wd = check_proxy_ready(eff_port)
    state = read_state()
    eff_model = model or wd.get("model") or (state.served_alias if state else "") or "active-model"
    eff_ctx = (state.ctx_size if state else 0) or cfg.ctx_size
    if not ok and not configure_only:
        console.print(
            f"[yellow]Warning:[/yellow] colab-api proxy is not responding on port {eff_port}. "
            "Start a model first with [bold]colab-api start[/bold]."
        )
        raise typer.Exit(1)
    rc = launch_agent(
        agent,
        local_port=eff_port,
        model_id=eff_model,
        ctx_size=eff_ctx,
        api_key=cfg.api_key,
        configure_only=configure_only,
        console=console,
    )
    raise typer.Exit(rc)


@app.command()
def login() -> None:
    """Sign in to Google Colab and optionally add a Hugging Face token."""
    cfg = load_config()
    cfg.onboarded = False
    save_config(cfg)
    if not ensure_logged_in(console, interactive=True):
        raise typer.Exit(1)


@auth_app.command("colab")
def auth_colab_cmd() -> None:
    """Sign in to Google Colab via browser OAuth."""
    if not login_colab_interactive(console):
        raise typer.Exit(1)
    console.print("[green]✓ Signed in to Google Colab.[/green]")


@auth_app.command("hf")
def auth_hf_cmd(
    token: str | None = typer.Option(None, "--token", help="Hugging Face access token (hf_...)."),
) -> None:
    """Save and verify a Hugging Face token (optional, for gated/private models)."""
    tok = token or typer.prompt("Hugging Face token", hide_input=True)
    ok, info = verify_hf_token(tok)
    if not ok:
        console.print(f"[red]HF token verification failed:[/red] {info}")
        raise typer.Exit(1)
    path = set_hf_token(tok)
    console.print(f"[green]✓ Verified as @{info}[/green] (saved with 0600 permissions to [cyan]{path}[/cyan])")


@auth_app.command("status")
def auth_status_cmd() -> None:
    """Show Google Colab and Hugging Face authentication status."""
    colab_ok, colab_detail = check_colab_auth()
    console.print(f"[bold]Google Colab:[/bold] {'[green]Signed in[/green]' if colab_ok else '[red]Not signed in[/red]'} ({colab_detail.splitlines()[0] if colab_detail else ''})")
    tok = get_hf_token()
    if tok:
        hf_ok, hf_user = verify_hf_token(tok)
        console.print(f"[bold]Hugging Face:[/bold] {'[green]Verified @' + hf_user + '[/green]' if hf_ok else '[yellow]Invalid (' + hf_user + ')[/yellow]'}")
    else:
        console.print("[bold]Hugging Face:[/bold] [dim]No token configured (public models work without one)[/dim]")


@auth_app.command("logout")
def auth_logout_cmd(
    colab: bool = typer.Option(False, "--colab", help="Clear Google Colab OAuth session."),
    hf: bool = typer.Option(False, "--hf", help="Remove saved Hugging Face token."),
    all_auth: bool = typer.Option(False, "--all", help="Clear both Colab and HF credentials."),
) -> None:
    """Sign out of Google Colab and/or remove saved HF token."""
    if not (colab or hf or all_auth):
        all_auth = True
    if colab or all_auth:
        console.print("[green]✓ Cleared Google Colab login.[/green]" if logout_colab() else "[dim]Colab CLI not found or already logged out.[/dim]")
    if hf or all_auth:
        console.print("[green]✓ Removed saved HF token.[/green]" if logout_hf() else "[dim]No saved HF token found.[/dim]")


@models_app.command("list")
def models_list_cmd() -> None:
    """List saved models and built-in presets."""
    table = Table(title="Models & Presets", show_header=True, header_style="bold")
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Category")
    table.add_column("Source")
    table.add_column("Description")
    for m in all_models():
        src = "Built-in" if m.is_builtin else "Saved"
        table.add_row(m.name, m.category.upper(), src, m.description or m.url)
    console.print(table)


@models_app.command("add")
def models_add_cmd(
    url: str = typer.Argument(..., help="Hugging Face repo or .gguf URL."),
    name: str | None = typer.Option(None, "--name", "-n", help="Model name (defaults to model ID)."),
    ngram: str = typer.Option("", "--ngram", help="Optional N-Gram table URL."),
    model_type: str = typer.Option("auto", "--type", "-t", help="Category: auto, llm, image, music, video."),
) -> None:
    """Inspect and save a Hugging Face model for quick launch."""
    cfg = load_config()
    plan = analyze_model(url, gpu=cfg.gpu, high_mem=cfg.high_mem, ngram_url=ngram, explicit_type=model_type)
    if plan.errors:
        for e in plan.errors:
            console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(1)
    default_id = sanitize_model_id(plan.first_file.rsplit("/", 1)[-1].replace(".gguf", "") if plan.first_file else plan.name)
    chosen = sanitize_model_id(name) if name else default_id
    entry = ModelEntry(
        name=chosen,
        url=url,
        ngram_url=ngram,
        category=plan.category,
        description=f"{plan.model_type.upper()} ({plan.weights_gib:.1f} GiB)",
    )
    path = upsert_saved_model(entry)
    console.print(f"[green]✓ Saved '{entry.name}' ({entry.category}) to {path}[/green]")


@models_app.command("remove")
def models_remove_cmd(name: str = typer.Argument(..., help="Saved model name to remove.")) -> None:
    """Delete a user-saved model."""
    if remove_saved_model(name):
        console.print(f"[green]✓ Removed '{name}'.[/green]")
    else:
        console.print(f"[yellow]No saved model named '{name}'.[/yellow]")


@models_app.command("inspect")
def models_inspect_cmd(
    url: str = typer.Argument(..., help="Hugging Face repo or .gguf URL."),
    gpu: str | None = typer.Option(None, "--gpu", "-g", help="Target GPU to check fit against."),
) -> None:
    """Inspect a Hugging Face model without downloading or starting Colab."""
    cfg = load_config()
    target_gpu = (gpu or cfg.gpu).upper()
    parsed = parse_hf_url(url)
    if not parsed:
        console.print(f"[red]Invalid HF URL:[/red] {url}")
        raise typer.Exit(1)
    repo, rev, fpath = parsed
    info = fetch_repo_info(repo, rev)
    cat, eng = detect_category(info, file_path=fpath)
    if (cat == "llm" or eng == "sdcpp") and not fpath:
        quants = list_quantizations(info.files, gpu=target_gpu, high_mem=cfg.high_mem, repo=repo, rev=rev)
        table = Table(title=f"{repo} ({target_gpu})", show_header=True, header_style="bold")
        table.add_column("Quant", style="cyan")
        table.add_column("Weights")
        table.add_column("N-Gram")
        table.add_column("Status")
        for q in quants:
            table.add_row(
                q.name + (" ★" if q.recommended else ""),
                f"{q.weights_gib:.1f} GiB",
                f"{q.ngram_gib:.1f} GiB" if q.ngram_gib else "-",
                q.fit_note,
            )
        console.print(table)
    else:
        plan = analyze_model(url, gpu=target_gpu, high_mem=cfg.high_mem)
        console.print(f"Name: [bold]{plan.name}[/bold] | Category: [cyan]{plan.category}[/cyan] | Type: {plan.model_type}")
        console.print(f"Weights: {plan.weights_gib:.1f} GiB | Needed VRAM: ~{plan.needed_vram_gib:.1f} GiB | Fits {target_gpu}: {'Yes' if plan.fits_vram else 'No'}")
        for w in plan.warnings:
            console.print(f"[yellow]Warning:[/yellow] {w}")

    detected_addons = detect_repo_addons(info)
    if detected_addons:
        addon_table = Table(title=f"Detected Optional Addons in {repo}", show_header=True, header_style="bold")
        addon_table.add_column("Type", style="cyan", no_wrap=True)
        addon_table.add_column("Backend", no_wrap=True)
        addon_table.add_column("File / Feature")
        addon_table.add_column("Size", justify="right", no_wrap=True)
        addon_table.add_column("Description")
        for a in detected_addons:
            feat = "[italic]embedded in GGUF[/italic]" if a.is_embedded else (a.file or a.label)
            size_s = "-" if a.is_embedded or a.size_gib <= 0 else f"{a.size_gib:.2f} GiB"
            addon_table.add_row(a.kind.upper(), a.backend_hint, feat, size_s, a.description)
        console.print(addon_table)


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def _fetch_metrics(local_port: int) -> tuple[bool, dict]:
    try:
        r = httpx.get(f"http://127.0.0.1:{local_port}/_metrics", timeout=2.0)
        if r.status_code == 200:
            return True, r.json()
    except Exception:
        pass
    ok, wd = check_proxy_ready(local_port)
    return ok, wd


def _render_status_dashboard(cfg: AppConfig, ok: bool, data: dict, sessions_txt: str, live_mode: bool) -> Group:
    if ok:
        uptime_s = float(data.get("uptime_seconds") or 0.0)
        rem_s = float(data.get("remaining_seconds") or 0.0)
        wd_txt = _fmt_duration(rem_s) if float(data.get("timeout_seconds") or 0) > 0 else "disabled"
        cu_spent = float(data.get("est_cu_spent") or 0.0)
        cu_rate = float(data.get("cu_rate_hourly") or 0.0)

        header = Panel(
            f"[bold green]RUNNING[/bold green] on http://127.0.0.1:{cfg.local_port}   "
            f"[dim](Session: {data.get('session')} | Schema: {data.get('schema')})[/dim]\n"
            f"[bold]Model:[/bold]    [cyan]{data.get('model')}[/cyan] ({data.get('category')}) · "
            f"GPU=[bold]{data.get('gpu', cfg.gpu)}[/bold] · Backend=[bold]{data.get('backend', '-')}[/bold]\n"
            f"[bold]Uptime:[/bold]   [yellow]{_fmt_duration(uptime_s)}[/yellow]   "
            f"[bold]Est. Burn:[/bold] ~{cu_spent:.3f} CU ({cu_rate:.1f} CU/hr)   "
            f"[bold]Watchdog:[/bold] {wd_txt}\n"
            f"[bold]Speed:[/bold]    Live=[green]{data.get('live_tok_s', 0.0):.1f} tok/s[/green]  |  "
            f"Last=[cyan]{data.get('last_tok_s', 0.0):.1f} tok/s[/cyan]  |  "
            f"Avg=[cyan]{data.get('avg_tok_s', 0.0):.1f} tok/s[/cyan]\n"
            f"[bold]Totals:[/bold]   Requests={data.get('total_requests', 0)} (Active={data.get('active_requests', 0)})  |  "
            f"Tokens: {data.get('total_input_tokens', 0)} in / {data.get('total_output_tokens', 0)} out",
            title="colab-api Live Dashboard" if live_mode else "colab-api Status",
            border_style="green",
        )

        req_table = Table(title="API Requests (Live + Recent)", show_header=True, header_style="bold")
        req_table.add_column("Time", style="dim", no_wrap=True)
        req_table.add_column("Method", no_wrap=True)
        req_table.add_column("Endpoint", no_wrap=True)
        req_table.add_column("Status", no_wrap=True)
        req_table.add_column("Tokens", justify="right", no_wrap=True)
        req_table.add_column("TTFT", justify="right", no_wrap=True)
        req_table.add_column("Decode", justify="right", no_wrap=True)
        req_table.add_column("Dur", justify="right", no_wrap=True)

        for inf in data.get("in_flight") or []:
            req_table.add_row(
                str(inf.get("ts", "")),
                str(inf.get("method", "")),
                str(inf.get("path", "")),
                "[yellow]LIVE[/yellow]",
                f"{inf.get('output_tokens', 0)} out",
                "-",
                f"[green]{inf.get('live_tok_s', 0.0):.1f} tok/s[/green]",
                f"{inf.get('elapsed_s', 0.0):.1f}s",
            )
        for rec in (data.get("recent_requests") or [])[:15]:
            st = int(rec.get("status", 0))
            st_badge = f"[green]{st}[/green]" if 200 <= st < 400 else f"[red]{st}[/red]"
            tok_s = float(rec.get("tok_s") or 0.0)
            ttft_s = float(rec.get("ttft_s") or 0.0)
            req_table.add_row(
                str(rec.get("ts", "")),
                str(rec.get("method", "")),
                str(rec.get("path", "")),
                st_badge,
                f"{rec.get('input_tokens', 0)}/{rec.get('output_tokens', 0)}",
                f"{ttft_s:.2f}s" if ttft_s > 0 else "-",
                f"{tok_s:.1f} tok/s" if tok_s > 0 else "-",
                f"{rec.get('duration_s', 0.0):.2f}s",
            )
        if not (data.get("in_flight") or data.get("recent_requests")):
            req_table.add_row("-", "-", "[dim]No API requests yet[/dim]", "-", "-", "-", "-", "-")
    else:
        state = read_state()
        alive = bool(state and is_pid_alive(state.proxy_pid))
        header = Panel(
            f"[yellow]Proxy is not responding on port {cfg.local_port}[/yellow] (tracked alive={alive}).\n"
            "Start a model with [bold]colab-api[/bold] or [bold]colab-api start <URL>[/bold].",
            title="colab-api Status",
            border_style="yellow",
        )
        req_table = Table(show_header=False, box=None)

    sess_panel = Panel(sessions_txt or "(none)", title="Colab Sessions", border_style="dim")
    footer = Table.grid()
    if live_mode:
        footer.add_row("[dim]Refreshing live... Press Ctrl+C to exit.[/dim]")
    return Group(header, req_table, sess_panel, footer)


def _fetch_sessions_text() -> str:
    cli = colab_cli_path()
    if not cli:
        return "colab CLI not found"
    try:
        res = subprocess.run([cli, "sessions"], capture_output=True, text=True, timeout=8)
        return (res.stdout or res.stderr or "(none)").strip()
    except Exception as exc:
        return f"(unavailable: {exc})"


@app.command()
def status(
    once: bool = typer.Option(False, "--once", help="Print a single status snapshot and exit."),
    interval: float = typer.Option(0.5, "--interval", help="Refresh interval in seconds for live dashboard."),
) -> None:
    """Show live dashboard: uptime, est. CU spent, tok/s throughput, and API requests."""
    cfg = load_config()
    sessions_txt = _fetch_sessions_text()
    ok, data = _fetch_metrics(cfg.local_port)
    if once:
        console.print(_render_status_dashboard(cfg, ok, data, sessions_txt, live_mode=False))
        return

    last_sess_check = time.monotonic()
    try:
        with Live(
            _render_status_dashboard(cfg, ok, data, sessions_txt, live_mode=True),
            console=console,
            refresh_per_second=4,
            transient=False,
        ) as live:
            while True:
                time.sleep(max(0.2, interval))
                ok, data = _fetch_metrics(cfg.local_port)
                if time.monotonic() - last_sess_check >= 15.0:
                    sessions_txt = _fetch_sessions_text()
                    last_sess_check = time.monotonic()
                live.update(_render_status_dashboard(cfg, ok, data, sessions_txt, live_mode=True))
    except KeyboardInterrupt:
        pass


@app.command()
def usage() -> None:
    """Show Colab compute unit balance and GPU cost reference."""
    cli = colab_cli_path()
    if cli:
        subprocess.run([cli, "usage"], check=False)
    table = Table(title="Colab Accelerator Reference", show_header=True, header_style="bold")
    table.add_column("GPU/TPU", style="cyan")
    table.add_column("VRAM / HBM")
    table.add_column("System RAM")
    table.add_column("Bandwidth")
    table.add_column("Approx Cost")
    for spec in GPU_INFO.values():
        ram_s = f"{spec.normal_ram_gib:.0f}G / {spec.high_ram_gib:.0f}G (high-mem)" if spec.supports_high_mem else f"{spec.normal_ram_gib:.0f}G"
        table.add_row(spec.name, f"{spec.usable_vram_gib:.1f} GiB", ram_s, spec.bandwidth, spec.cu_per_hour)
    console.print(table)


@app.command()
def logs(
    proxy: bool = typer.Option(False, "--proxy", help="Show local proxy & API request log."),
    tunnel: bool = typer.Option(False, "--tunnel", help="Show SSH tunnel log."),
    backend: bool = typer.Option(False, "--backend", help="Fetch /content/backend.log from Colab VM (when tunnel is stopped)."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Stream new log lines in real time."),
    lines: int = typer.Option(60, "--lines", "-n", help="Number of trailing lines."),
) -> None:
    """View local proxy/tunnel logs or remote Colab backend log."""
    if not (proxy or tunnel or backend):
        proxy = True
    if follow and (proxy or tunnel):
        target_path = logs_dir() / ("tunnel.log" if tunnel and not proxy else "proxy.log")
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.touch(exist_ok=True)
        existing = target_path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
        for ln in existing:
            console.print(ln)
        console.print(f"[dim]--- Following {target_path} (Ctrl+C to stop) ---[/dim]")
        try:
            with target_path.open("r", encoding="utf-8", errors="replace") as fh:
                fh.seek(0, os.SEEK_END)
                while True:
                    line = fh.readline()
                    if line:
                        print(line, end="", flush=True)
                    else:
                        time.sleep(0.25)
        except KeyboardInterrupt:
            return
    if proxy:
        p = logs_dir() / "proxy.log"
        console.print(f"[bold]--- {p} ---[/bold]")
        console.print("\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]) if p.exists() else "(empty)")
    if tunnel:
        p = logs_dir() / "tunnel.log"
        console.print(f"[bold]--- {p} ---[/bold]")
        console.print("\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]) if p.exists() else "(empty)")
    if backend:
        cfg = load_config()
        cli = colab_cli_path()
        if not cli:
            console.print("[red]colab CLI not found.[/red]")
            raise typer.Exit(1)
        cmd = f"tail -n {lines} {'-f ' if follow else ''}/content/backend.log"
        subprocess.run([cli, "ssh", "-s", cfg.session, "--", cmd], check=False)


@app.command()
def test(
    prompt: str = typer.Option("Say hello in one short sentence.", "--prompt", help="Prompt to test the LLM endpoint."),
) -> None:
    """Run a quick streaming smoke test against the running OpenAI-compatible API."""
    cfg = load_config()
    base = f"http://127.0.0.1:{cfg.local_port}/v1"
    with httpx.Client(timeout=60.0) as client:
        models = client.get(f"{base}/models").json()
        model_id = (models.get("data") or [{}])[0].get("id") or "active-model"
        console.print(f"[cyan]Testing streaming completion on[/cyan] [bold]{model_id}[/bold]...\n")
        with client.stream(
            "POST",
            f"{base}/chat/completions",
            json={"model": model_id, "messages": [{"role": "user", "content": prompt}], "stream": True, "max_tokens": 128},
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                raw = line[6:]
                if raw == "[DONE]":
                    break
                chunk = json.loads(raw)
                d = (chunk.get("choices") or [{}])[0].get("delta") or {}
                delta = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
                print(delta, end="", flush=True)
        print("\n")


def _launch_studio(
    host: str,
    port: int,
    api_url: str | None,
    output_dir: Path | None,
    open_browser: bool,
) -> None:
    cfg = load_config()
    resolved_api = (api_url or f"http://127.0.0.1:{cfg.local_port}").rstrip("/")
    resolved_out = (output_dir or default_output_dir()).resolve()
    if not check_port_free(port, host):
        console.print(f"[red]Error:[/red] Studio port {port} on {host} is already in use.")
        raise typer.Exit(1)
    console.print(
        Panel(
            f"[bold green]Media Studio UI:[/bold green] http://{host}:{port}\n"
            f"[bold]Proxy API:[/bold]       {resolved_api} [dim](read-only model status; start/stop models via CLI)[/dim]\n"
            f"[bold]Output Folder:[/bold]   {resolved_out}\n"
            "[dim]Press Ctrl+C to stop Studio UI (does not affect your Colab session).[/dim]",
            title="colab-api studio",
            border_style="cyan",
        )
    )
    run_studio(
        host=host,
        port=port,
        api_url=resolved_api,
        output_dir=resolved_out,
        api_key=cfg.api_key,
        open_browser=open_browser,
    )


@app.command("studio")
def studio_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Local bind host for Media Studio UI."),
    port: int = typer.Option(8080, "--port", "-p", help="Local port for Media Studio UI."),
    api_url: str | None = typer.Option(None, "--api-url", help="Proxy base URL (defaults to http://127.0.0.1:<local_port>)."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o", help="Output folder (defaults to colab_api/web/outputs)."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open Web Studio automatically in your browser."),
) -> None:
    """Launch the local Media Studio Web UI for Image, Music, and Video generation."""
    _launch_studio(host, port, api_url, output_dir, open_browser)


@app.command("ui")
def ui_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="Local bind host for Media Studio UI."),
    port: int = typer.Option(8080, "--port", "-p", help="Local port for Media Studio UI."),
    api_url: str | None = typer.Option(None, "--api-url", help="Proxy base URL (defaults to http://127.0.0.1:<local_port>)."),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o", help="Output folder (defaults to colab_api/web/outputs)."),
    open_browser: bool = typer.Option(True, "--open/--no-open", help="Open Web Studio automatically in your browser."),
) -> None:
    """Alias for `colab-api studio`."""
    _launch_studio(host, port, api_url, output_dir, open_browser)


@gen_app.command("image")
def gen_image_cmd(
    prompt: str = typer.Argument(..., help="Image generation prompt."),
    negative_prompt: str = typer.Option("", "--negative-prompt", "-n", help="Negative prompt."),
    size: str = typer.Option("1024x1024", "--size", help="WidthxHeight, e.g. 1024x1024."),
    steps: int = typer.Option(0, "--steps", help="Inference steps (0 = use model/server default)."),
    guidance: float = typer.Option(0.0, "--guidance", "--cfg", help="Guidance/CFG scale (0 = server default)."),
    seed: int = typer.Option(-1, "--seed", help="Random seed (-1 = random)."),
    count: int = typer.Option(1, "--count", "-c", min=1, max=4, help="Number of images to generate (1-4)."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Explicit output PNG path (omit to save into web/outputs)."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Output folder when --out is omitted."),
) -> None:
    """Generate an image using the running Image server."""
    cfg = load_config()
    w, h = parse_size_pair(size)
    req = ImageRequest(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=w,
        height=h,
        steps=steps,
        guidance_scale=guidance,
        seed=seed,
        n=count,
    )
    client = MediaClient(f"http://127.0.0.1:{cfg.local_port}", api_key=cfg.api_key)
    store = OutputStore(output_dir) if out is None else None
    step_txt = f"{steps} steps" if steps > 0 else "default steps"
    console.print(f"[cyan]Generating image ({req.size}, {step_txt}, n={req.n})...[/cyan]")

    async def _run():
        status = await client.fetch_status()
        return await client.generate_image(req, store=store, status=status, out_path=out)

    try:
        items, paths = asyncio.run(_run())
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1)

    for idx, path in enumerate(paths):
        id_suffix = f" [dim](id={items[idx].id})[/dim]" if idx < len(items) else ""
        console.print(f"[green]✓ Saved image to {path}[/green]{id_suffix}")


@gen_app.command("music")
def gen_music_cmd(
    prompt: str = typer.Argument(..., help="Music description prompt."),
    lyrics: str = typer.Option("[instrumental]", "--lyrics", help="Lyrics text or [instrumental]."),
    duration: float = typer.Option(15.0, "--duration", "-d", help="Duration in seconds."),
    steps: int = typer.Option(27, "--steps", help="Inference steps."),
    guidance: float = typer.Option(0.0, "--guidance", "--cfg", help="Guidance scale (0 = server default)."),
    seed: int = typer.Option(-1, "--seed", help="Random seed (-1 = random)."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Explicit output WAV path (omit to save into web/outputs)."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Output folder when --out is omitted."),
) -> None:
    """Generate music using the running Music server."""
    cfg = load_config()
    req = MusicRequest(
        prompt=prompt,
        lyrics=lyrics,
        duration=duration,
        steps=steps,
        guidance_scale=guidance,
        seed=seed,
    )
    client = MediaClient(f"http://127.0.0.1:{cfg.local_port}", api_key=cfg.api_key)
    store = OutputStore(output_dir) if out is None else None
    console.print(f"[cyan]Generating {req.duration}s audio...[/cyan]")

    async def _run():
        status = await client.fetch_status()
        return await client.generate_music(req, store=store, status=status, out_path=out)

    try:
        item, path = asyncio.run(_run())
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1)

    id_suffix = f" [dim](id={item.id})[/dim]" if item is not None else ""
    console.print(f"[green]✓ Saved audio to {path}[/green]{id_suffix}")


@gen_app.command("video")
def gen_video_cmd(
    prompt: str = typer.Argument(..., help="Video generation prompt."),
    negative_prompt: str = typer.Option("", "--negative-prompt", "-n", help="Negative prompt."),
    width: int = typer.Option(832, "--width"),
    height: int = typer.Option(480, "--height"),
    frames: int = typer.Option(49, "--frames"),
    fps: int = typer.Option(16, "--fps"),
    steps: int = typer.Option(30, "--steps"),
    guidance: float = typer.Option(0.0, "--guidance", "--cfg", help="Guidance scale (0 = server default)."),
    seed: int = typer.Option(-1, "--seed", help="Random seed (-1 = random)."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Explicit output MP4 path (omit to save into web/outputs)."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Output folder when --out is omitted."),
) -> None:
    """Generate a video via the async Video job API."""
    cfg = load_config()
    req = VideoRequest(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_frames=frames,
        fps=fps,
        steps=steps,
        guidance_scale=guidance,
        seed=seed,
    )
    client = MediaClient(f"http://127.0.0.1:{cfg.local_port}", api_key=cfg.api_key)
    store = OutputStore(output_dir) if out is None else None
    console.print(f"[cyan]Submitting video job ({req.width}x{req.height}, {req.num_frames} frames)...[/cyan]")
    last_state = {"val": ""}

    def _on_progress(state_str: str, job_id: str) -> None:
        if state_str != last_state["val"]:
            last_state["val"] = state_str
            console.print(f"[dim]Job {job_id}: {state_str}[/dim]")

    async def _run():
        status = await client.fetch_status()
        return await client.generate_video(
            req,
            store=store,
            status=status,
            out_path=out,
            poll_interval=3.0,
            on_progress=_on_progress,
        )

    try:
        item, path = asyncio.run(_run())
    except Exception as exc:
        console.print(f"[red]Video generation failed:[/red] {exc}")
        raise typer.Exit(1)

    id_suffix = f" [dim](id={item.id})[/dim]" if item is not None else ""
    console.print(f"[green]✓ Saved video to {path}[/green]{id_suffix}")


@gen_app.command("list")
def gen_list_cmd(
    kind: str = typer.Option("all", "--kind", "-k", help="Filter by kind: all, image, music, video."),
    limit: int = typer.Option(20, "--limit", "-n", help="Max items to show."),
    output_dir: Path | None = typer.Option(None, "--output-dir", help="Output folder (defaults to colab_api/web/outputs)."),
) -> None:
    """List saved media outputs in `web/outputs/manifest.json`."""
    store = OutputStore(output_dir)
    items = store.list_items(kind=kind)[: max(1, limit)]
    if not items:
        console.print(f"[dim]No saved outputs found in {store.root}[/dim]")
        return
    table = Table(title=f"Media Outputs ({store.root})", show_header=True, header_style="bold")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Kind", no_wrap=True)
    table.add_column("File")
    table.add_column("Model")
    table.add_column("Prompt", overflow="fold")
    for item in items:
        fav = "★ " if item.favorite else ""
        prompt_short = item.prompt if len(item.prompt) <= 48 else item.prompt[:45] + "..."
        table.add_row(item.id, item.kind.upper(), item.file, item.model or "-", fav + prompt_short)
    console.print(table)


@config_app.command("show")
def config_show_cmd() -> None:
    """Print current configuration values."""
    cfg = load_config()
    table = Table(title=f"Configuration ({config_path()})", show_header=True, header_style="bold")
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    for k, v in asdict(cfg).items():
        table.add_row(k, str(v))
    console.print(table)


@config_app.command("set")
def config_set_cmd(key: str, value: str) -> None:
    """Update a configuration key."""
    try:
        cfg = set_config_value(key, value)
        console.print(f"[green]✓ Set {key} = {getattr(cfg, key)}[/green]")
    except (KeyError, ValueError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1)


@config_app.command("reset")
def config_reset_cmd() -> None:
    """Reset configuration to defaults."""
    save_config(AppConfig())
    console.print(f"[green]✓ Reset configuration at {config_path()}[/green]")


@config_app.command("path")
def config_path_cmd() -> None:
    """Print config file path."""
    console.print(str(config_path()))


@app.command()
def doctor() -> None:
    """Check local environment, dependencies, ports, and auth status."""
    cfg = load_config()
    checks: list[tuple[str, bool, str]] = []
    colab_bin = colab_cli_path()
    checks.append(("colab CLI", bool(colab_bin), colab_bin or "not found"))
    ssh_bin = shutil.which("ssh")
    checks.append(("ssh", bool(ssh_bin), ssh_bin or "not found"))
    colab_ok, colab_msg = check_colab_auth(timeout=8.0)
    checks.append(("Google Colab Auth", colab_ok, "signed in" if colab_ok else colab_msg))
    checks.append(("HF Token (optional)", True, "configured" if get_hf_token() else "not set (public models OK)"))
    checks.append((f"Local port {cfg.local_port}", check_port_free(cfg.local_port), "free" if check_port_free(cfg.local_port) else "in use"))
    checks.append((f"Tunnel port {cfg.tunnel_port}", check_port_free(cfg.tunnel_port), "free" if check_port_free(cfg.tunnel_port) else "in use"))

    for ag in ("claude", "codex", "opencode", "pi"):
        p = shutil.which(ag)
        checks.append((f"Agent: {ag}", bool(p), p or "not installed (optional)"))

    table = Table(title="colab-api doctor", show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details")
    for label, ok, detail in checks:
        table.add_row(label, "[green]OK[/green]" if ok else "[yellow]WARN[/yellow]", detail)
    console.print(table)


if __name__ == "__main__":
    app()
