"""Tests for interactive 503 GPU/TPU fallback picker and reconfiguration in cli.py."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import typer

from colab_api.cli import (
    _interactive_pick_gpu,
    _interactive_pick_model,
    _prompt_fallback_gpu_and_reconfigure,
    _reconcile_backend_for_accel,
    _run_start_flow,
)
from colab_api.config import AppConfig
from colab_api.models_store import all_models
from colab_api.preflight import ModelPlan, RepoInfo
from colab_api.runner import ColabAllocationError


def _make_plan(gpu: str, *, engine: str = "strata", fits_vram: bool = True, category: str = "llm") -> ModelPlan:
    return ModelPlan(
        category=category,
        engine=engine,
        repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        rev="main",
        name="Qwen4-35B-A3B",
        slug="alesha-pro__Qwen4",
        model_type="moe+ngram" if category == "llm" else category,
        arch="qwen4exp" if category == "llm" else category,
        files=["Qwen4-IQ3_S-00001-of-00002.gguf"] if category == "llm" else [],
        first_file="Qwen4-IQ3_S-00001-of-00002.gguf" if category == "llm" else "",
        weights_gib=15.5,
        ngram_file="ngram/Qwen4-35B-A3B-ngram-BF16.gguf" if category == "llm" else "",
        ngram_gib=23.0 if category == "llm" else 0.0,
        gpu=gpu,
        vram_gib={"L4": 22.5, "A100": 38.5, "T4": 14.2, "V6E1": 32.0}.get(gpu, 22.5),
        ram_gib={"L4": 53.0, "A100": 83.0, "T4": 12.7, "V6E1": 256.0}.get(gpu, 53.0),
        fits_vram=fits_vram,
        suggested_cpu_moe="16" if gpu == "T4" else "none",
        max_ctx_map={"q8_0": 131072 if gpu == "A100" else 32768, "q4_0": 262144 if gpu == "A100" else 65536, "k8v4": 65536, "f16": 32768},
        train_ctx=262144,
        meta={"tpu_model_id": "org/Qwen4-35B-A3B"} if gpu == "V6E1" else {},
    )


def test_fallback_picker_switches_l4_to_a100_strata():
    cfg = AppConfig(gpu="L4", backend="auto")
    cur_plan = _make_plan("L4", engine="strata")
    err = ColabAllocationError("HTTP 503", gpu="L4", status_code=503, retryable_switch=True)
    a100_plan = _make_plan("A100", engine="strata")

    with patch("colab_api.cli.typer.confirm", return_value=True), patch(
        "colab_api.cli.typer.prompt",
        side_effect=["A100", "1", "131072"],
    ), patch("colab_api.cli.analyze_model", return_value=a100_plan):
        upd = _prompt_fallback_gpu_and_reconfigure(
            err,
            {("L4", False)},
            cfg=cfg,
            current_plan=cur_plan,
            raw_url="https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
            url_file=None,
            cur_ctx=65536,
            cur_kv="q8_0",
            cur_preferred_file="Qwen4-IQ3_S-00001-of-00002.gguf",
            cur_alias="qwen4",
            cur_backend="strata",
            eff_ngram="",
            eff_llm_url="",
            eff_vae_url="",
            eff_type="auto",
            cli_kv=None,
            cli_ctx=None,
            cli_alias=None,
            extra_meta=None,
        )
    assert upd is not None
    assert upd.plan.gpu == "A100"
    assert upd.plan.engine == "strata"
    assert upd.ctx_size == 131072
    assert upd.kv_cache == "q8_0"


def test_fallback_picker_switches_strata_to_t4_llama():
    cfg = AppConfig(gpu="L4", backend="strata")
    cur_plan = _make_plan("L4", engine="strata")
    err = ColabAllocationError("HTTP 503", gpu="L4", status_code=503, retryable_switch=True)
    t4_plan = _make_plan("T4", engine="llama", fits_vram=False)

    # Confirm switch -> pick T4 -> decline re-picking quant -> pick KV q4_0 (3) -> ctx 16384
    with patch("colab_api.cli.typer.confirm", side_effect=[True, False]), patch(
        "colab_api.cli.typer.prompt",
        side_effect=["T4", "3", "16384"],
    ), patch("colab_api.cli.fetch_repo_info"), patch(
        "colab_api.cli.list_quantizations", return_value=[]
    ), patch("colab_api.cli.analyze_model", return_value=t4_plan):
        upd = _prompt_fallback_gpu_and_reconfigure(
            err,
            {("L4", False)},
            cfg=cfg,
            current_plan=cur_plan,
            raw_url="https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
            url_file=None,
            cur_ctx=65536,
            cur_kv="q8_0",
            cur_preferred_file="Qwen4-IQ3_S-00001-of-00002.gguf",
            cur_alias="qwen4",
            cur_backend="strata",
            eff_ngram="",
            eff_llm_url="",
            eff_vae_url="",
            eff_type="auto",
            cli_kv=None,
            cli_ctx=None,
            cli_alias=None,
            extra_meta=None,
        )
    assert upd is not None
    assert upd.plan.gpu == "T4"
    assert upd.plan.engine == "llama"
    assert upd.backend_override == "auto"
    assert upd.kv_cache == "q4_0"
    assert upd.ctx_size == 16384


def test_fallback_picker_switches_to_v6e1_tpu_preserves_user_model():
    cfg = AppConfig(gpu="L4", backend="strata")
    cur_plan = _make_plan("L4", engine="strata")
    err = ColabAllocationError("HTTP 503", gpu="L4", status_code=503, retryable_switch=True)
    # 1) User's GGUF model stays their exact GGUF model via llama.cpp on TPU VM RAM (no forced Qwen2.5 swap)
    v6_gguf_plan = _make_plan("V6E1", engine="llama", fits_vram=False)
    v6_gguf_plan.meta = {}

    with patch("colab_api.cli.typer.confirm", side_effect=[True, False]), patch(
        "colab_api.cli.typer.prompt",
        side_effect=["V6E1", "1", "65536"],
    ), patch("colab_api.cli.fetch_repo_info"), patch(
        "colab_api.cli.list_quantizations", return_value=[]
    ), patch("colab_api.cli.analyze_model", return_value=v6_gguf_plan):
        upd = _prompt_fallback_gpu_and_reconfigure(
            err,
            {("L4", False)},
            cfg=cfg,
            current_plan=cur_plan,
            raw_url="https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
            url_file=None,
            cur_ctx=65536,
            cur_kv="q8_0",
            cur_preferred_file="Qwen4-IQ3_S-00001-of-00002.gguf",
            cur_alias="qwen4",
            cur_backend="strata",
            eff_ngram="",
            eff_llm_url="",
            eff_vae_url="",
            eff_type="auto",
            cli_kv=None,
            cli_ctx=None,
            cli_alias=None,
            extra_meta=None,
        )
    assert upd is not None
    assert upd.plan.gpu == "V6E1"
    assert upd.plan.engine == "llama"
    assert upd.plan.repo == "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"
    assert upd.tpu_model is None
    assert upd.ctx_size == 65536

    # 2) If user switches from GGUF to the model's own safetensors upstream on TPU -> vLLM-TPU with KV fp8 & ctx
    v6_gguf_with_cand = _make_plan("V6E1", engine="llama", fits_vram=False)
    v6_gguf_with_cand.meta = {"tpu_safetensors_candidate": "org/Qwen4-35B-A3B"}
    v6_st_plan = _make_plan("V6E1", engine="tpu")
    v6_st_plan.repo = "org/Qwen4-35B-A3B"
    v6_st_plan.first_file = ""
    v6_st_plan.meta = {"tpu_model_id": "org/Qwen4-35B-A3B"}

    with patch("colab_api.cli.typer.confirm", return_value=True), patch(
        "colab_api.cli.typer.prompt",
        side_effect=["V6E1", "2", "2", "32768"],
    ), patch("colab_api.cli.analyze_model", side_effect=[v6_gguf_with_cand, v6_st_plan, v6_st_plan]):
        upd2 = _prompt_fallback_gpu_and_reconfigure(
            err,
            {("L4", False)},
            cfg=cfg,
            current_plan=cur_plan,
            raw_url="https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
            url_file=None,
            cur_ctx=65536,
            cur_kv="q8_0",
            cur_preferred_file="Qwen4-IQ3_S-00001-of-00002.gguf",
            cur_alias="qwen4",
            cur_backend="strata",
            eff_ngram="",
            eff_llm_url="",
            eff_vae_url="",
            eff_type="auto",
            cli_kv=None,
            cli_ctx=None,
            cli_alias=None,
            extra_meta=None,
        )
    assert upd2 is not None
    assert upd2.plan.gpu == "V6E1"
    assert upd2.plan.engine == "tpu"
    assert upd2.tpu_model == "org/Qwen4-35B-A3B"
    assert upd2.kv_cache == "fp8"
    assert upd2.ctx_size == 32768


def test_fallback_picker_decline_and_media_filters_tpu():
    cfg = AppConfig(gpu="L4", backend="auto")
    cur_plan = _make_plan("L4", engine="strata")
    err = ColabAllocationError("HTTP 503", gpu="L4", status_code=503, retryable_switch=True)

    with patch("colab_api.cli.typer.confirm", return_value=False):
        assert _prompt_fallback_gpu_and_reconfigure(
            err,
            {("L4", False)},
            cfg=cfg,
            current_plan=cur_plan,
            raw_url="org/qwen4",
            url_file=None,
            cur_ctx=32768,
            cur_kv="q8_0",
            cur_preferred_file="",
            cur_alias="qwen4",
            cur_backend="strata",
            eff_ngram="",
            eff_llm_url="",
            eff_vae_url="",
            eff_type="auto",
            cli_kv=None,
            cli_ctx=None,
            cli_alias=None,
            extra_meta=None,
        ) is None

    # Media model rejects V6E1/CPU and filters them out from the table; selecting A100 succeeds
    media_l4 = _make_plan("L4", engine="sdcpp", category="image")
    media_a100 = _make_plan("A100", engine="sdcpp", category="image")
    with patch("colab_api.cli.typer.confirm", return_value=True), patch(
        "colab_api.cli.typer.prompt",
        side_effect=["V6E1", "A100"],
    ), patch("colab_api.cli.analyze_model", return_value=media_a100):
        upd = _prompt_fallback_gpu_and_reconfigure(
            err,
            {("L4", False)},
            cfg=cfg,
            current_plan=media_l4,
            raw_url="AtomicChat/Qwen-Image-2.1-Turbo-GGUF",
            url_file=None,
            cur_ctx=4096,
            cur_kv="q8_0",
            cur_preferred_file="",
            cur_alias="qwen-image",
            cur_backend="sdcpp",
            eff_ngram="",
            eff_llm_url="",
            eff_vae_url="",
            eff_type="image",
            cli_kv=None,
            cli_ctx=None,
            cli_alias=None,
            extra_meta=None,
        )
    assert upd is not None
    assert upd.plan.gpu == "A100"
    assert upd.plan.engine == "sdcpp"


def test_reconcile_backend_for_accel():
    assert _reconcile_backend_for_accel("strata", "A100") == ("strata", None)
    b_t4, n_t4 = _reconcile_backend_for_accel("strata", "T4")
    assert b_t4 == "auto" and n_t4 is not None and "llama.cpp" in n_t4
    b_tpu, n_tpu = _reconcile_backend_for_accel("strata", "V6E1")
    assert b_tpu == "auto" and n_tpu is not None and "vLLM-TPU" in n_tpu
    b_cpu, n_cpu = _reconcile_backend_for_accel("strata", "CPU")
    assert b_cpu == "auto" and n_cpu is not None
    b_cuda, n_cuda = _reconcile_backend_for_accel("tpu", "A100")
    assert b_cuda == "auto" and n_cuda is not None


def test_interactive_pick_gpu_choices_and_restrictions():
    cfg = AppConfig(gpu="L4", high_mem=False)

    # Numeric selection: 3 -> A100 High-RAM
    with patch("colab_api.cli.typer.prompt", return_value="3"):
        assert _interactive_pick_gpu(cfg) == ("A100", True)

    # Name alias selection: t4-high -> T4 High-RAM
    with patch("colab_api.cli.typer.prompt", return_value="t4-high"):
        assert _interactive_pick_gpu(cfg) == ("T4", True)

    # Default selection uses cfg.gpu / cfg.high_mem
    cfg_a100 = AppConfig(gpu="A100", high_mem=True)
    with patch("colab_api.cli.typer.prompt", side_effect=lambda _txt, default="1": default):
        assert _interactive_pick_gpu(cfg_a100) == ("A100", True)

    # allow_tpu_cpu=False rejects V6E1 and accepts A100
    with patch("colab_api.cli.typer.prompt", side_effect=["V6E1", "a100"]):
        assert _interactive_pick_gpu(cfg, allow_tpu_cpu=False) == ("A100", False)


def test_interactive_pick_model_never_injects_extra_models_on_tpu(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
    cfg = AppConfig(gpu="V6E1", high_mem=False)
    expected = all_models()
    with patch("colab_api.cli.typer.prompt", return_value="1"):
        url, entry = _interactive_pick_model(cfg)
    assert entry is not None
    assert entry.name == expected[0].name
    assert url == expected[0].url
    assert entry.name == "qwen4-35b-uncensored"


def test_run_start_flow_picks_gpu_first_cuda_and_tpu(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))

    # 1) Interactive start without --gpu picks A100 from GPU menu, then preset 1 (qwen4-35b-uncensored), KV=1, ctx=131072, agent=5, schema=1
    a100_plan = _make_plan("A100", engine="strata")
    captured_start: dict = {}

    def fake_start_server(cfg, plan, **kwargs):
        captured_start["cfg_gpu"] = cfg.gpu
        captured_start["cfg_high_mem"] = cfg.high_mem
        captured_start["cfg_backend"] = cfg.backend
        captured_start["plan"] = plan
        captured_start["ctx_size"] = kwargs["ctx_size"]
        captured_start["kv_cache"] = kwargs["kv_cache"]
        return 0

    with patch("colab_api.cli.ensure_logged_in", return_value=True), patch(
        "colab_api.cli.typer.prompt",
        side_effect=["A100", "1", "1", "131072", "5", "1"],
    ), patch("colab_api.cli.analyze_model", return_value=a100_plan) as mock_analyze, patch(
        "colab_api.cli.start_server", side_effect=fake_start_server
    ):
        with pytest.raises(typer.Exit) as exc:
            _run_start_flow(None)
        assert exc.value.exit_code == 0

    assert mock_analyze.call_args.kwargs["gpu"] == "A100"
    assert captured_start["cfg_gpu"] == "A100"
    assert captured_start["plan"].engine == "strata"
    assert captured_start["ctx_size"] == 131072

    # 2a) Interactive start picks V6E1 (TPU) + preset 1 (qwen4-35b-uncensored GGUF) -> keeps qwen4-35b-uncensored!
    v6_gguf_plan = _make_plan("V6E1", engine="llama", fits_vram=False)
    v6_gguf_plan.meta = {}
    captured_tpu_gguf: dict = {}

    def fake_start_tpu_gguf(cfg, plan, **kwargs):
        captured_tpu_gguf["cfg_gpu"] = cfg.gpu
        captured_tpu_gguf["plan"] = plan
        captured_tpu_gguf["ctx_size"] = kwargs["ctx_size"]
        captured_tpu_gguf["kv_cache"] = kwargs["kv_cache"]
        return 0

    with patch("colab_api.cli.ensure_logged_in", return_value=True), patch(
        "colab_api.cli.typer.prompt",
        side_effect=["V6E1", "1", "1", "65536", "5", "1"],
    ), patch("colab_api.cli.typer.confirm", return_value=False), patch(
        "colab_api.cli.analyze_model", return_value=v6_gguf_plan
    ), patch("colab_api.cli.start_server", side_effect=fake_start_tpu_gguf):
        with pytest.raises(typer.Exit) as exc:
            _run_start_flow(None)
        assert exc.value.exit_code == 0

    assert captured_tpu_gguf["cfg_gpu"] == "V6E1"
    assert captured_tpu_gguf["plan"].repo == "alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF"
    assert captured_tpu_gguf["plan"].engine == "llama"
    assert captured_tpu_gguf["ctx_size"] == 65536

    # 2b) Interactive start picks V6E1 (TPU) + safetensors repo -> runs that exact repo on vLLM-TPU (skips GGUF quant)
    st_repo_info = RepoInfo(
        repo="org/Qwen4-35B-A3B",
        rev="main",
        pipeline_tag="text-generation",
        tags=["transformers", "safetensors"],
        files={"config.json": 1024, "model.safetensors": 20 * 1024**3},
    )
    v6_st_plan = _make_plan("V6E1", engine="tpu")
    v6_st_plan.repo = "org/Qwen4-35B-A3B"
    v6_st_plan.first_file = ""
    v6_st_plan.meta = {"tpu_model_id": "org/Qwen4-35B-A3B"}
    captured_tpu_st: dict = {}

    def fake_start_tpu_st(cfg, plan, **kwargs):
        captured_tpu_st["cfg_gpu"] = cfg.gpu
        captured_tpu_st["cfg_tpu_model"] = cfg.tpu_model
        captured_tpu_st["plan"] = plan
        captured_tpu_st["ctx_size"] = kwargs["ctx_size"]
        captured_tpu_st["kv_cache"] = kwargs["kv_cache"]
        captured_tpu_st["served_alias"] = kwargs["served_alias"]
        return 0

    with patch("colab_api.cli.ensure_logged_in", return_value=True), patch(
        "colab_api.cli.typer.prompt",
        side_effect=["V6E1", "2", "32768", "5", "1"],
    ), patch("colab_api.cli.typer.confirm", return_value=False), patch(
        "colab_api.cli.fetch_repo_info", return_value=st_repo_info
    ), patch("colab_api.cli.analyze_model", return_value=v6_st_plan), patch(
        "colab_api.cli._interactive_pick_quant"
    ) as mock_pick_quant, patch(
        "colab_api.cli.start_server", side_effect=fake_start_tpu_st
    ):
        with pytest.raises(typer.Exit) as exc:
            _run_start_flow("org/Qwen4-35B-A3B")
        assert exc.value.exit_code == 0

    assert mock_pick_quant.call_count == 0
    assert captured_tpu_st["cfg_gpu"] == "V6E1"
    assert captured_tpu_st["cfg_tpu_model"] == "org/Qwen4-35B-A3B"
    assert captured_tpu_st["plan"].engine == "tpu"
    assert captured_tpu_st["kv_cache"] == "fp8"
    assert captured_tpu_st["ctx_size"] == 32768
    assert captured_tpu_st["served_alias"] == "Qwen4-35B-A3B"

    # 3) Explicit --gpu L4 skips _interactive_pick_gpu; --yes skips _interactive_pick_gpu too
    l4_plan = _make_plan("L4", engine="strata")
    with patch("colab_api.cli.ensure_logged_in", return_value=True), patch(
        "colab_api.cli._interactive_pick_gpu"
    ) as mock_gpu_menu, patch(
        "colab_api.cli.typer.prompt",
        side_effect=["1", "65536", "5", "1"],
    ), patch("colab_api.cli.analyze_model", return_value=l4_plan), patch(
        "colab_api.cli.start_server", return_value=0
    ):
        with pytest.raises(typer.Exit) as exc:
            _run_start_flow("qwen4-35b-uncensored", gpu="L4")
        assert exc.value.exit_code == 0
    assert mock_gpu_menu.call_count == 0

    with patch("colab_api.cli.ensure_logged_in", return_value=True), patch(
        "colab_api.cli._interactive_pick_gpu"
    ) as mock_gpu_menu2, patch("colab_api.cli.analyze_model", return_value=l4_plan), patch(
        "colab_api.cli.start_server", return_value=0
    ):
        with pytest.raises(typer.Exit) as exc:
            _run_start_flow("qwen4-35b-uncensored", yes=True)
        assert exc.value.exit_code == 0
    assert mock_gpu_menu2.call_count == 0
