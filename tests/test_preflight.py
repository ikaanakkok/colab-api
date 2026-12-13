"""Tests for preflight model analysis: Dense, MoE, 16-bit N-Gram, Hybrid/SWA/MLA KV cache, and Media models."""

from __future__ import annotations

import struct
from unittest.mock import patch

from colab_api.config import GIB
from colab_api.preflight import (
    RepoInfo,
    analyze_model,
    classify_attention,
    kv_bytes_per_token,
    list_quantizations,
    max_context_for_kv,
    parse_gguf_header,
    pick_ngram_16bit,
    recommend_gpu,
)


def _pack_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _build_mock_gguf(kv_items: dict[str, tuple[str, object]]) -> bytes:
    """Build a minimal valid GGUF v3 binary header for unit testing."""
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 0, len(kv_items))
    for k, (kind, val) in kv_items.items():
        buf += _pack_gguf_string(k)
        if kind == "str":
            buf += struct.pack("<I", 8) + _pack_gguf_string(str(val))
        elif kind == "u32":
            buf += struct.pack("<II", 4, int(val))
        elif kind == "int_arr":
            arr = list(val)  # type: ignore[arg-type]
            buf += struct.pack("<IIQ", 9, 4, len(arr))
            for x in arr:
                buf += struct.pack("<I", int(x))
    return bytes(buf)


def test_parse_gguf_header_and_attention_types():
    # Hybrid model (full_attention_interval = 4)
    raw = _build_mock_gguf(
        {
            "general.architecture": ("str", "qwen35moe"),
            "qwen35moe.block_count": ("u32", 40),
            "qwen35moe.full_attention_interval": ("u32", 4),
            "qwen35moe.attention.head_count": ("u32", 32),
            "qwen35moe.attention.head_count_kv": ("u32", 4),
            "qwen35moe.attention.key_length": ("u32", 128),
            "qwen35moe.attention.value_length": ("u32", 128),
            "qwen35moe.expert_count": ("u32", 256),
            "qwen35moe.expert_used_count": ("u32", 8),
            "qwen35moe.context_length": ("u32", 262144),
        }
    )
    meta = parse_gguf_header(raw)
    assert meta["general.architecture"] == "qwen35moe"
    assert meta["qwen35moe.expert_count"] == 256
    assert classify_attention(meta) == "hybrid"

    bpt_hybrid, fixed_hybrid = kv_bytes_per_token(meta, "q8_0", ctx_size=65536)
    assert bpt_hybrid is not None
    assert fixed_hybrid > 0
    # Only 10 of 40 layers are full attention -> much smaller KV than 40 full layers!
    assert bpt_hybrid < 15_000

    # DeepSeek MLA model
    mla_meta = {
        "general.architecture": "deepseek2",
        "deepseek2.block_count": 60,
        "deepseek2.attention.kv_lora_rank": 512,
        "deepseek2.attention.qk_rope_head_dim": 64,
    }
    assert classify_attention(mla_meta) == "mla"
    bpt_mla, _ = kv_bytes_per_token(mla_meta, "q8_0")
    assert bpt_mla is not None and bpt_mla > 0

    # Sliding window attention (SWA)
    swa_meta = {
        "general.architecture": "gemma3",
        "gemma3.block_count": 48,
        "gemma3.attention.head_count": 16,
        "gemma3.attention.head_count_kv": 8,
        "gemma3.attention.key_length": 256,
        "gemma3.attention.sliding_window": 1024,
    }
    assert classify_attention(swa_meta) == "swa"
    bpt_swa, fixed_swa = kv_bytes_per_token(swa_meta, "q8_0", ctx_size=65536)
    assert bpt_swa is not None and fixed_swa > 0


def test_16bit_ngram_always_preferred():
    files = {
        "Qwen4-35B-A3B-IQ3_S-00001-of-00002.gguf": 16 * GIB,
        "ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf": 11 * GIB,
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf": 15 * GIB,
        "ngram/Qwen4-35B-A3B-ngram-BF16.gguf": 23 * GIB,
    }
    picked = pick_ngram_16bit(files, "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", "main")
    assert picked is not None
    assert picked[2] == "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"

    # Community Qwen4 repo with only IQ4_NL falls back to official 16-bit BF16 n-gram
    comm_files = {
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf": 16 * GIB,
        "ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf": 11 * GIB,
    }
    official_info = RepoInfo(
        repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        rev="main",
        pipeline_tag="image-text-to-text",
        tags=[],
        files={"ngram/Qwen4-35B-A3B-ngram-BF16.gguf": 38 * GIB},
    )
    with patch("colab_api.preflight.fetch_repo_info", return_value=official_info):
        picked2 = pick_ngram_16bit(comm_files, "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF", "main")
        assert picked2 is not None
        assert picked2[0] == "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
        assert picked2[2] == "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"


def test_quant_listing_and_gpu_switch_recommendation():
    files = {
        "model-Q3_K_M.gguf": 14 * GIB,
        "model-Q4_K_M.gguf": 18 * GIB,
        "model-Q8_0.gguf": 32 * GIB,
    }
    quants = list_quantizations(files, gpu="L4")
    by_name = {q.name: q for q in quants}
    assert by_name["Q3_K_M"].fit_status == "fits"
    assert by_name["Q4_K_M"].fit_status == "fits"
    assert by_name["Q8_0"].fit_status == "tight"
    assert by_name["Q4_K_M"].recommended is True

    rec_gpu, rec_hm, label = recommend_gpu(needed_gib=35.0, current_gpu="L4")
    assert rec_gpu == "A100"
    assert rec_hm is False
    assert "A100" in label


def test_analyze_moe_and_ngram_auto_offload():
    repo_info = RepoInfo(
        repo="org/qwen4-test",
        rev="main",
        pipeline_tag="text-generation",
        tags=["gguf"],
        files={
            "qwen4-IQ3_S-00001-of-00002.gguf": 18 * GIB,
            "ngram/qwen4-ngram-BF16.gguf": 23 * GIB,
            "qwen4-Q8_0-00001-of-00002.gguf": 36 * GIB,
        },
    )
    meta = {
        "general.architecture": "qwen35moe",
        "general.name": "Qwen4-35B-A3B",
        "qwen35moe.block_count": 40,
        "qwen35moe.full_attention_interval": 4,
        "qwen35moe.attention.head_count": 32,
        "qwen35moe.attention.head_count_kv": 4,
        "qwen35moe.attention.key_length": 128,
        "qwen35moe.expert_count": 256,
        "qwen35moe.expert_used_count": 8,
        "qwen35moe.context_length": 262144,
    }

    with patch("colab_api.preflight.fetch_repo_info", return_value=repo_info), patch(
        "colab_api.preflight.read_gguf_meta", return_value=meta
    ):
        # On L4, Q8_0 (36 GiB) won't fit in VRAM -> suggests A100 + CPU MoE offload
        plan = analyze_model(
            "https://huggingface.co/org/qwen4-test/blob/main/qwen4-Q8_0-00001-of-00002.gguf",
            gpu="L4",
            ctx_size=65536,
            kv_cache="q8_0",
        )
        assert plan.model_type == "moe+ngram"
        assert plan.ngram_file == "ngram/qwen4-ngram-BF16.gguf"
        assert plan.fits_vram is False
        assert plan.recommended_gpu == "A100"
        assert plan.suggested_cpu_moe != "none"

        # On L4, IQ3_S (18 GiB) fits in VRAM with hybrid KV!
        plan_fit = analyze_model(
            "https://huggingface.co/org/qwen4-test",
            gpu="L4",
            ctx_size=65536,
            kv_cache="q8_0",
        )
        assert plan_fit.first_file == "qwen4-IQ3_S-00001-of-00002.gguf"
        assert plan_fit.fits_vram is True
        assert max_context_for_kv(meta, 18.0, 22.5, "q4_0") >= max_context_for_kv(meta, 18.0, 22.5, "q8_0")


def test_analyze_media_image_music_video():
    img_info = RepoInfo(
        repo="AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF",
        rev="main",
        pipeline_tag="text-to-image",
        tags=["stable-diffusion.cpp", "text-encoder", "uncensored", "gguf"],
        files={"Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf": 5 * GIB},
    )
    denoiser_info = RepoInfo(
        repo="AtomicChat/Qwen-Image-2.1-Turbo-GGUF",
        rev="main",
        pipeline_tag="text-to-image",
        tags=["stable-diffusion.cpp", "gguf"],
        files={"Qwen-Image-2.1-Turbo-Q4_K_M.gguf": 5 * GIB, "qwen_image_vae.safetensors": int(0.3 * GIB)},
    )
    with patch("colab_api.preflight.fetch_repo_info", side_effect=[img_info, denoiser_info]):
        plan = analyze_model("AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF", gpu="L4")
        assert plan.category == "image"
        assert plan.engine == "sdcpp"
        assert plan.llm_file == "Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf"
        assert plan.vae_file == "qwen_image_vae.safetensors"
        assert plan.fits_vram is True

    vid_info = RepoInfo(
        repo="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        rev="main",
        pipeline_tag="text-to-video",
        tags=["diffusers", "text-to-video"],
        files={"diffusion_pytorch_model.safetensors": 28 * GIB},
    )
    with patch("colab_api.preflight.fetch_repo_info", return_value=vid_info):
        plan_v = analyze_model("Wan-AI/Wan2.1-T2V-14B-Diffusers", gpu="L4")
        assert plan_v.category == "video"
        assert plan_v.fits_vram is False
        assert plan_v.use_cpu_offload is True
        assert plan_v.use_vae_tiling is True
        assert plan_v.recommended_gpu == "A100"


def test_analyze_model_tpu_llm_and_media_error():
    # GGUF repo on TPU must NEVER substitute another model — preserves user's GGUF via llama.cpp (NGL=0)
    gguf_info = RepoInfo(
        repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        rev="main",
        pipeline_tag="text-generation",
        tags=["gguf"],
        files={
            "Qwen4-IQ3_S-00001-of-00002.gguf": 15 * GIB,
            "ngram/Qwen4-ngram-BF16.gguf": 23 * GIB,
        },
        base_model="Qwen/Qwen4-35B-A3B",
    )
    gguf_meta = {
        "general.architecture": "qwen35moe",
        "general.name": "Qwen4-35B-A3B",
        "qwen35moe.block_count": 40,
        "qwen35moe.full_attention_interval": 4,
        "qwen35moe.attention.head_count": 32,
        "qwen35moe.attention.head_count_kv": 4,
        "qwen35moe.attention.key_length": 128,
        "qwen35moe.expert_count": 256,
        "qwen35moe.expert_used_count": 8,
        "qwen35moe.context_length": 262144,
    }
    with patch("colab_api.preflight.fetch_repo_info", return_value=gguf_info), patch(
        "colab_api.preflight.read_gguf_meta", return_value=gguf_meta
    ):
        plan_v6 = analyze_model("alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF", gpu="V6E1", ctx_size=65536)
        assert plan_v6.category == "llm"
        assert plan_v6.engine == "llama"
        assert plan_v6.repo == "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"
        assert plan_v6.first_file == "Qwen4-IQ3_S-00001-of-00002.gguf"
        assert plan_v6.suggested_ngl == 0
        assert plan_v6.meta.get("tpu_safetensors_candidate") == "Qwen/Qwen4-35B-A3B"
        assert "Qwen2.5" not in str(plan_v6.meta)

    # Safetensors repo on TPU uses vLLM-TPU directly on that exact repo and computes real max_ctx_map
    safetensors_info = RepoInfo(
        repo="org/Qwen4-14B-Instruct",
        rev="main",
        pipeline_tag="text-generation",
        tags=["transformers", "safetensors"],
        files={"config.json": 1024, "model-00001-of-00004.safetensors": 20 * GIB},
    )
    hf_cfg_meta = {
        "general.architecture": "qwen3",
        "general.name": "Qwen4-14B-Instruct",
        "qwen3.block_count": 40,
        "qwen3.attention.head_count": 32,
        "qwen3.attention.head_count_kv": 8,
        "qwen3.attention.key_length": 128,
        "qwen3.attention.value_length": 128,
        "qwen3.context_length": 131072,
    }
    with patch("colab_api.preflight.fetch_repo_info", return_value=safetensors_info), patch(
        "colab_api.preflight.read_hf_config_json", return_value=hf_cfg_meta
    ):
        plan_st = analyze_model("org/Qwen4-14B-Instruct", gpu="V6E1", ctx_size=16384, kv_cache="fp8")
        assert plan_st.engine == "tpu"
        assert plan_st.model_type == "dense"
        assert plan_st.meta["tpu_model_id"] == "org/Qwen4-14B-Instruct"
        assert plan_st.max_ctx_map["q8_0"] > plan_st.max_ctx_map["f16"] > 0

    img_info = RepoInfo(
        repo="org/flux-image",
        rev="main",
        pipeline_tag="text-to-image",
        tags=["diffusers"],
        files={"model_index.json": 512, "unet.safetensors": 8 * GIB},
    )
    with patch("colab_api.preflight.fetch_repo_info", return_value=img_info):
        plan_err = analyze_model("org/flux-image", gpu="V6E1")
        assert plan_err.errors
        assert "only supports LLM models" in plan_err.errors[0]
        assert plan_err.recommended_gpu == "L4"


def test_analyze_comfyui_split_component_repos_and_sdcpp_autopair():
    minimax_info = RepoInfo(
        repo="Comfy-Org/MiniMax-H3-Image",
        rev="main",
        pipeline_tag="text-to-image",
        tags=["comfyui", "diffusion-single-file"],
        files={
            "diffusion_models/minimax_h3_image_pruned_bf16.safetensors": int(37.47 * GIB),
            "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors": int(19.54 * GIB),
            "diffusion_models/minimax_h3_image_pruned_nvfp4.safetensors": int(11.68 * GIB),
            "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors": int(11.69 * GIB),
            "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors": int(6.84 * GIB),
            "text_encoders/qwen3.8_27b_minimax_h3_image_pe_w4a8_gptq.safetensors": int(16.10 * GIB),
            "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors": int(25.28 * GIB),
            "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": int(14.61 * GIB),
            "vae/minimax_h3_image_vae_fp16.safetensors": int(1.09 * GIB),
        },
    )
    with patch("colab_api.preflight.fetch_repo_info", return_value=minimax_info):
        plan_a100_hm = analyze_model("https://huggingface.co/Comfy-Org/MiniMax-H3-Image", gpu="A100", high_mem=True)
        assert plan_a100_hm.category == "image"
        assert plan_a100_hm.engine == "comfyui"
        assert plan_a100_hm.errors == []
        assert plan_a100_hm.weights_gib < 65.0
        assert "nvfp4" not in plan_a100_hm.first_file
        assert "qwen3vl_32b_minimax_h3_int8_convrot" in plan_a100_hm.llm_file
        assert plan_a100_hm.vae_file == "vae/minimax_h3_image_vae_fp16.safetensors"

        plan_l4 = analyze_model("https://huggingface.co/Comfy-Org/MiniMax-H3-Image", gpu="L4")
        assert plan_l4.errors == []
        assert plan_l4.use_cpu_offload is True
        assert "nvfp4" not in plan_l4.first_file

        plan_g4 = analyze_model("https://huggingface.co/Comfy-Org/MiniMax-H3-Image", gpu="G4")
        assert plan_g4.errors == []
        assert plan_g4.fits_vram is True

    qwen_comfy = RepoInfo(
        repo="Comfy-Org/Qwen-Image-2.1",
        rev="main",
        pipeline_tag="text-to-image",
        tags=["comfyui", "diffusion-single-file"],
        files={
            "diffusion_models/qwen_image_2.1_bf16.safetensors": int(13.25 * GIB),
            "diffusion_models/qwen_image_2.1_int8_convrot.safetensors": int(6.76 * GIB),
            "loras/qwen_image_2.1_turbo_lora.safetensors": int(0.85 * GIB),
            "model_patches/controlnet.safetensors": int(3.52 * GIB),
            "text_encoders/qwen3vl_8b_bf16.safetensors": int(16.33 * GIB),
            "text_encoders/qwen3vl_8b_w4a8.safetensors": int(5.88 * GIB),
            "vae/qwen_image_2.1_vae_bf16.safetensors": int(0.63 * GIB),
        },
    )
    with patch("colab_api.preflight.fetch_repo_info", return_value=qwen_comfy):
        plan_q = analyze_model("Comfy-Org/Qwen-Image-2.1", gpu="L4")
        assert plan_q.engine == "comfyui"
        assert plan_q.errors == []
        assert plan_q.fits_vram is True
        assert "int8_convrot" in plan_q.first_file
        assert "loras/" not in " ".join(plan_q.files)
        assert "model_patches/" not in " ".join(plan_q.files)

    qwen_gguf = RepoInfo(
        repo="AtomicChat/Qwen-Image-2.1-Turbo-GGUF",
        rev="main",
        pipeline_tag="text-to-image",
        tags=["gguf", "stable-diffusion.cpp"],
        files={"Qwen-Image-2.1-Turbo-AD-Q4_K.gguf": 4 * GIB},
    )
    enc_gguf = RepoInfo(
        repo="AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF",
        rev="main",
        pipeline_tag="text-to-image",
        tags=["gguf", "text-encoder"],
        files={"Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf": 5 * GIB},
    )
    with patch("colab_api.preflight.fetch_repo_info", side_effect=[qwen_gguf, enc_gguf]):
        plan_sd = analyze_model("https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-GGUF", gpu="L4")
        assert plan_sd.engine == "sdcpp"
        assert plan_sd.llm_repo == "AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF"
        assert plan_sd.vae_repo == "Comfy-Org/Qwen-Image-2.1"

    acestep_info = RepoInfo(
        repo="ACE-Step/ACE-Step-v1-3.5B",
        rev="main",
        pipeline_tag="",
        tags=[],
        files={"ace_step_transformer/config.json": 512, "ace_step_transformer/diffusion_pytorch_model.safetensors": 6 * GIB},
    )
    with patch("colab_api.preflight.fetch_repo_info", return_value=acestep_info):
        plan_m = analyze_model("ACE-Step/ACE-Step-v1-3.5B", gpu="L4")
        assert plan_m.category == "music"
        assert plan_m.engine == "music"
