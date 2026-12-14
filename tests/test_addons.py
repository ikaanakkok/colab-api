"""Tests for automatic detection, interactive selection, and runtime wiring of Hugging Face repo addons."""

from __future__ import annotations

import struct
from unittest.mock import patch

from colab_api.cli import (
    _build_explicit_cli_addons,
    _dedupe_selected_addons,
    _interactive_pick_addons,
    _resolve_addon_selection,
)
from colab_api.config import GIB, AppConfig
from colab_api.preflight import (
    ModelPlan,
    RepoAddon,
    RepoInfo,
    analyze_model,
    apply_selected_addons,
    detect_repo_addons,
    list_quantizations,
)
from colab_api.runner import _build_remote_payload, _load_remote_script


def _pack_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_mock_gguf(kv_items: dict[str, tuple[str, object]]) -> bytes:
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kv_items))
    for k, (kind, val) in kv_items.items():
        buf += _pack_gguf_string(k)
        if kind == "str":
            buf += struct.pack("<I", 8) + _pack_gguf_string(str(val))
        elif kind == "u32":
            buf += struct.pack("<II", 4, int(val))
    return bytes(buf)


def test_nested_hierarchy_quant_discovery_excludes_sidecars():
    files = {
        "quants/Q4_K_M/model-00001-of-00002.gguf": 8 * GIB,
        "quants/Q4_K_M/model-00002-of-00002.gguf": 8 * GIB,
        "Qwen3-30B-MTP-Q4_K_M.gguf": 16 * GIB,
        "vision/mmproj-BF16.gguf": 1 * GIB,
        "vision/nested/mmproj-Q8_0.gguf": 1 * GIB // 2,
        "speculative/dflash/dflash2-q4_0.gguf": 2 * GIB,
        "speculative/eagle/eagle3-draft.gguf": 1 * GIB,
        "speculative/mtp-head.gguf": 1 * GIB,
        "adapters/lora/style-lora.gguf": 256 * 1024 * 1024,
        "steering/cvec/helpful-cvec.gguf": 32 * 1024 * 1024,
        "strata/dflash2-q4_0-sel4.pack": 900 * 1024 * 1024,
        "profiles/expert-profile-40x256.bin": 10 * 1024 * 1024,
        "templates/chat_template.jinja": 4096,
    }
    quants = list_quantizations(files, gpu="L4")
    quant_firsts = {q.first_file for q in quants}
    assert "quants/Q4_K_M/model-00001-of-00002.gguf" in quant_firsts
    assert "Qwen3-30B-MTP-Q4_K_M.gguf" in quant_firsts
    # Sidecars must not appear as main model quants
    assert all("mmproj" not in f for f in quant_firsts)
    assert all("dflash" not in f for f in quant_firsts)
    assert all("eagle3" not in f for f in quant_firsts)
    assert all("mtp-head" not in f for f in quant_firsts)
    assert all("lora" not in f for f in quant_firsts)
    assert all("cvec" not in f for f in quant_firsts)

    nested_q = next(q for q in quants if q.first_file == "quants/Q4_K_M/model-00001-of-00002.gguf")
    assert nested_q.name == "Q4_K_M"


def test_detect_repo_addons_nested_and_embedded_mtp():
    info = RepoInfo(
        repo="org/Qwen3-Coder-MTP-GGUF",
        rev="main",
        pipeline_tag="text-generation",
        tags=["gguf"],
        files={
            "Q4_K_M/Qwen3-Coder-Q4_K_M.gguf": 12 * GIB,
            "nested/dflash/dflash2-q4_0.gguf": int(1.5 * GIB),
            "vision/mmproj-Q8_0.gguf": int(0.6 * GIB),
            "vision/mmproj-BF16.gguf": int(1.2 * GIB),
            "adapters/lora/coding-lora.gguf": int(0.2 * GIB),
            "steering/qwen-cvec.gguf": int(0.05 * GIB),
            "templates/custom.jinja": 2048,
            "strata/dflash2-q4_0-sel4.pack": int(0.8 * GIB),
            "strata/expert-profile-40x256.bin": 1024 * 1024,
        },
    )
    meta = {
        "general.architecture": "qwen3moe",
        "qwen3moe.block_count": 48,
        "qwen3moe.attention.head_count": 32,
        "qwen3moe.attention.head_count_kv": 4,
        "qwen3moe.attention.key_length": 128,
        "qwen3moe.attention.value_length": 128,
        "qwen3moe.nextn_predict_layers": 1,
    }
    addons = detect_repo_addons(info, meta=meta, selected_files=["Q4_K_M/Qwen3-Coder-Q4_K_M.gguf"])
    kinds = [a.kind for a in addons]
    assert "dflash" in kinds
    assert "mtp" in kinds
    assert "mmproj" in kinds
    assert "lora" in kinds
    assert "cvec" in kinds
    assert "chat_template" in kinds
    assert "expert_profile" in kinds

    embedded_mtp = next(a for a in addons if a.kind == "mtp")
    assert embedded_mtp.is_embedded is True
    assert embedded_mtp.spec_type == "draft-mtp"
    assert embedded_mtp.file == ""

    # Higher-precision BF16 mmproj should be ranked ahead of Q8_0
    mmprojs = [a for a in addons if a.kind == "mmproj"]
    assert len(mmprojs) == 2
    assert mmprojs[0].file == "vision/mmproj-BF16.gguf"


def test_analyze_model_and_apply_selected_addons_updates_vram_and_ctx():
    raw_gguf = _build_mock_gguf(
        {
            "general.architecture": ("str", "llama"),
            "llama.block_count": ("u32", 32),
            "llama.attention.head_count": ("u32", 32),
            "llama.attention.head_count_kv": ("u32", 8),
            "llama.attention.key_length": ("u32", 128),
            "llama.attention.value_length": ("u32", 128),
            "llama.context_length": ("u32", 131072),
            "llama.nextn_predict_layers": ("u32", 1),
        }
    )
    repo_info = RepoInfo(
        repo="org/Test-Vision-MTP-GGUF",
        rev="main",
        pipeline_tag="image-text-to-text",
        tags=["gguf"],
        files={
            "model-Q4_K_M.gguf": 10 * GIB,
            "vision/mmproj-BF16.gguf": 2 * GIB,
            "dflash/dflash-q4_0.gguf": 1 * GIB,
        },
    )
    with patch("colab_api.preflight.fetch_repo_info", return_value=repo_info), patch(
        "colab_api.preflight.http_get", return_value=raw_gguf
    ):
        plan = analyze_model("https://huggingface.co/org/Test-Vision-MTP-GGUF", gpu="L4", ctx_size=16384)

    assert len(plan.available_addons) == 3
    base_needed = plan.needed_vram_gib
    base_max_ctx = plan.max_ctx_map["q8_0"]

    mmproj_addon = next(a for a in plan.available_addons if a.kind == "mmproj")
    dflash_addon = next(a for a in plan.available_addons if a.kind == "dflash")
    apply_selected_addons(plan, [dflash_addon, mmproj_addon], ctx_size=16384, kv_cache="q8_0")

    assert abs((plan.needed_vram_gib - base_needed) - 3.0) < 0.01
    assert plan.max_ctx_map["q8_0"] < base_max_ctx
    assert len(plan.selected_addons) == 2


def test_cli_addon_selection_helpers_and_interactive_prompts():
    a_dflash = RepoAddon(
        kind="dflash",
        label="DFlash Draft (dflash2.gguf)",
        file="dflash/dflash2.gguf",
        repo="org/repo",
        size_gib=1.5,
        backend_hint="llama",
        spec_type="draft-dflash",
    )
    a_mtp = RepoAddon(
        kind="mtp",
        label="MTP (Built-in)",
        file="",
        repo="org/repo",
        backend_hint="llama",
        spec_type="draft-mtp",
        is_embedded=True,
    )
    a_mmproj = RepoAddon(
        kind="mmproj",
        label="mmproj (mmproj-BF16.gguf)",
        file="vision/mmproj-BF16.gguf",
        repo="org/repo",
        size_gib=1.2,
        backend_hint="llama",
    )
    a_lora = RepoAddon(
        kind="lora",
        label="LoRA (style-lora.gguf)",
        file="lora/style-lora.gguf",
        repo="org/repo",
        size_gib=0.2,
        backend_hint="llama",
    )

    # Selecting both dflash + mtp + mmproj + lora should dedupe conflicting spec drafts (prefer dflash)
    resolved = _resolve_addon_selection([a_dflash, a_mtp, a_mmproj, a_lora], "all")
    assert [a.kind for a in resolved] == ["dflash", "mmproj", "lora"]

    by_names = _resolve_addon_selection([a_dflash, a_mtp, a_mmproj, a_lora], "mtp,lora")
    assert [a.kind for a in by_names] == ["mtp", "lora"]

    assert _resolve_addon_selection([a_dflash, a_mmproj], "none") == []

    # Interactive prompt for single addon uses typer.confirm
    plan_single = ModelPlan(
        category="llm",
        engine="llama",
        repo="org/repo",
        rev="main",
        name="repo",
        slug="org__repo",
        model_type="dense",
        available_addons=[a_mtp],
    )
    with patch("colab_api.cli.typer.confirm", return_value=True):
        picked_one = _interactive_pick_addons(plan_single, "llama")
    assert picked_one == [a_mtp]

    # Interactive prompt for multiple addons uses typer.prompt
    plan_multi = ModelPlan(
        category="llm",
        engine="llama",
        repo="org/repo",
        rev="main",
        name="repo",
        slug="org__repo",
        model_type="dense",
        available_addons=[a_dflash, a_mmproj, a_lora],
    )
    with patch("colab_api.cli.typer.prompt", return_value="1,3"):
        picked_multi = _interactive_pick_addons(plan_multi, "llama")
    assert [a.kind for a in picked_multi] == ["dflash", "lora"]

    # Explicit CLI addon parsing supports both HF URLs and relative repo paths
    explicit = _build_explicit_cli_addons(
        repo="org/repo",
        rev="main",
        mmproj="https://huggingface.co/other/vis/blob/main/vision/mmproj-F16.gguf",
        draft="dflash/dflash2.gguf",
        lora="adapters/a.gguf,adapters/b.gguf",
    )
    assert len(explicit) == 4
    deduped = _dedupe_selected_addons(explicit)
    assert [a.kind for a in deduped] == ["dflash", "mmproj", "lora", "lora"]


def test_runner_payload_and_scripts_for_llama_and_strata_addons():
    cfg = AppConfig()
    # 1) llama.cpp with nested dflash, cross-repo mmproj, lora, cvec, chat_template
    plan_llama = ModelPlan(
        category="llm",
        engine="llama",
        repo="org/Model-GGUF",
        rev="main",
        name="Model",
        slug="org__Model-GGUF",
        model_type="dense",
        files=["Q4_K_M/model.gguf"],
        first_file="Q4_K_M/model.gguf",
        weights_gib=8.0,
        gpu="L4",
        selected_addons=[
            RepoAddon(
                kind="dflash",
                label="DFlash",
                file="spec/dflash2-q4_0.gguf",
                repo="org/Model-GGUF",
                backend_hint="llama",
                spec_type="draft-dflash",
            ),
            RepoAddon(
                kind="mmproj",
                label="mmproj",
                file="vision/mmproj-BF16.gguf",
                repo="other/Vision-GGUF",
                backend_hint="llama",
            ),
            RepoAddon(
                kind="lora",
                label="LoRA",
                file="adapters/style-lora.gguf",
                repo="org/Model-GGUF",
                backend_hint="llama",
            ),
            RepoAddon(
                kind="cvec",
                label="cvec",
                file="steering/honest-cvec.gguf",
                repo="other/Steer",
                backend_hint="both",
            ),
            RepoAddon(
                kind="chat_template",
                label="tpl",
                file="templates/chat.jinja",
                repo="org/Model-GGUF",
                backend_hint="llama",
            ),
        ],
    )
    script, env = _build_remote_payload(cfg, plan_llama, "llama", "model", 32768, "q8_0", "auto", "")
    assert script == "llama.sh"
    assert env["SPEC_TYPE"] == "draft-dflash"
    assert env["DRAFT_MAX"] == "7"
    assert env["DRAFT_FILE"] == "spec/dflash2-q4_0.gguf"
    assert env["MMPROJ_REPO"] == "other/Vision-GGUF"
    assert env["MMPROJ_FILE"] == "vision/mmproj-BF16.gguf"
    assert "org/Model-GGUF|main|adapters/style-lora.gguf" in env["LORA_SPECS"]
    assert "other/Steer|main|steering/honest-cvec.gguf" in env["CVEC_SPECS"]
    assert env["CHAT_TEMPLATE_FILE"] == "templates/chat.jinja"

    rendered_llama = _load_remote_script(script, env)
    assert "--spec-type" in rendered_llama
    assert "--mmproj" in rendered_llama
    assert "--control-vector-scaled" in rendered_llama
    assert "--lora" in rendered_llama
    assert "--chat-template-file" in rendered_llama

    # 2) llama.cpp with embedded MTP (no external draft file)
    plan_mtp = ModelPlan(
        category="llm",
        engine="llama",
        repo="org/Qwen3-MTP-GGUF",
        rev="main",
        name="Qwen3-MTP",
        slug="org__Qwen3-MTP",
        model_type="moe",
        files=["Qwen3-MTP-Q4_K_M.gguf"],
        first_file="Qwen3-MTP-Q4_K_M.gguf",
        weights_gib=15.0,
        gpu="L4",
        selected_addons=[
            RepoAddon(
                kind="mtp",
                label="MTP (Built-in)",
                file="",
                repo="org/Qwen3-MTP-GGUF",
                backend_hint="llama",
                spec_type="draft-mtp",
                is_embedded=True,
            )
        ],
    )
    _, env_mtp = _build_remote_payload(cfg, plan_mtp, "llama", "qwen3-mtp", 32768, "q8_0", "auto", "")
    assert env_mtp["SPEC_TYPE"] == "draft-mtp"
    assert env_mtp["DRAFT_MAX"] == "2"
    assert env_mtp["DRAFT_FILE"] == ""

    # 3) strata with nested dflash pack & explicit disabled addons
    plan_strata = ModelPlan(
        category="llm",
        engine="strata",
        repo="org/Qwen4-GGUF",
        rev="main",
        name="Qwen4",
        slug="org__Qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["Qwen4-00001-of-00002.gguf"],
        first_file="Qwen4-00001-of-00002.gguf",
        weights_gib=15.5,
        ngram_file="ngram/ngram-BF16.gguf",
        ngram_gib=23.0,
        gpu="L4",
        ram_gib=53.0,
        selected_addons=[
            RepoAddon(
                kind="dflash",
                label="DFlash2",
                file="strata/dflash2-q4_0-sel4.pack",
                repo="other/Aux",
                backend_hint="strata",
                spec_type="dflash2",
            )
        ],
    )
    script_s, env_s = _build_remote_payload(
        cfg,
        plan_strata,
        "strata",
        "qwen4",
        65536,
        "q8_0",
        "auto",
        "",
        extra_meta={"addons_configured": True},
    )
    assert script_s == "strata.sh"
    assert env_s["STRATA_ENABLE_DRAFT"] == "1"
    assert env_s["STRATA_DRAFT_REPO"] == "other/Aux"
    assert env_s["STRATA_DRAFT_FILE"] == "strata/dflash2-q4_0-sel4.pack"
    assert env_s["STRATA_ENABLE_CVEC"] == "0"
    rendered_strata = _load_remote_script(script_s, env_s)
    assert "STRATA_DRAFT_REPO" in rendered_strata
