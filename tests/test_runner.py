"""Tests for runner.py: remote payload construction, auto-stop on agent exit, and network-resilient stop."""

from __future__ import annotations

import subprocess
from unittest.mock import MagicMock, patch

from rich.console import Console

from colab_api.config import AppConfig
from colab_api.preflight import ModelPlan
from colab_api.runner import (
    ColabAllocationError,
    LaunchUpdate,
    _build_remote_payload,
    _classify_colab_new_failure,
    _ensure_colab_session,
    _load_remote_script,
    _session_exists,
    resolve_effective_backend,
    start_server,
    stop_server,
)


def test_session_exists_matches_bracketed_colab_cli_output():
    out = "[model-api] gpu-l4-s-ass1b0-3srzco54brswq | Hardware: L4 | Shape: Standard | Variant: GPU\n"
    assert _session_exists(out, "model-api") is True
    assert _session_exists(out, "other-session") is False


def test_build_remote_payload_defaults():
    cfg = AppConfig()
    assert cfg.strata_ple_io == "mmap"

    plan_strata = ModelPlan(
        category="llm",
        engine="strata",
        repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        rev="main",
        name="Qwen4-Uncensored",
        slug="alesha-pro__Qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"],
        first_file="Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        weights_gib=15.5,
        ngram_repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        ngram_file="ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        ngram_gib=38.1,
        gpu="L4",
        ram_gib=53.0,
    )
    script, env = _build_remote_payload(
        cfg,
        plan_strata,
        "strata",
        "qwen4",
        262144,
        "q8_0",
        "auto",
        "",
        extra_meta={"default_cvec": True},
    )
    assert script == "strata.sh"
    assert env["STRATA_PLE_IO"] == "mmap"
    assert env["EXPERT_CACHE_MB"] == "auto"
    assert env["STRATA_ENABLE_CVEC"] == "1"

    rendered = _load_remote_script(script, env)
    assert "/content/strata-engine.log" in rendered
    assert "POSIX_FADV_DONTNEED" in rendered

    # Even if user config explicitly has `strata_ple_io = "ram"`, L4 (53 GiB RAM) cannot hold
    # 38.1 GiB n-gram + 15.5 GiB expert arena + 8 GiB headroom (61.6 GiB > 53.0 GiB), so guard selects mmap.
    cfg_ram = AppConfig(strata_ple_io="ram")
    _, env_l4_ram = _build_remote_payload(cfg_ram, plan_strata, "strata", "qwen4", 262144, "q8_0", "auto", "")
    assert env_l4_ram["STRATA_PLE_IO"] == "mmap"

    # A100 (83 GiB RAM) fits 38.1 + 15.5 + 8.0 = 61.6 <= 83.0: explicit `ram` is preserved, default stays `mmap`.
    plan_a100 = ModelPlan(
        category="llm",
        engine="strata",
        repo=plan_strata.repo,
        rev="main",
        name=plan_strata.name,
        slug=plan_strata.slug,
        model_type="moe+ngram",
        arch="qwen4exp",
        files=plan_strata.files,
        first_file=plan_strata.first_file,
        weights_gib=15.5,
        ngram_repo=plan_strata.ngram_repo,
        ngram_file=plan_strata.ngram_file,
        ngram_gib=38.1,
        gpu="A100",
        ram_gib=83.0,
    )
    _, env_a100_ram = _build_remote_payload(cfg_ram, plan_a100, "strata", "qwen4", 262144, "q8_0", "auto", "")
    assert env_a100_ram["STRATA_PLE_IO"] == "ram"
    _, env_a100_default = _build_remote_payload(cfg, plan_a100, "strata", "qwen4", 262144, "q8_0", "auto", "")
    assert env_a100_default["STRATA_PLE_IO"] == "mmap"

    # `auto` resolves to `mmap`
    _, env_auto = _build_remote_payload(AppConfig(strata_ple_io="auto"), plan_a100, "strata", "qwen4", 262144, "q8_0", "auto", "")
    assert env_auto["STRATA_PLE_IO"] == "mmap"

    # T4 (12.7 GiB RAM) with `ram` config downgrades to mmap
    plan_small_ram = ModelPlan(
        category="llm",
        engine="strata",
        repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        rev="main",
        name="Qwen4-Uncensored",
        slug="alesha-pro__Qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"],
        first_file="Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        weights_gib=15.5,
        ngram_repo="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        ngram_file="ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        ngram_gib=38.1,
        gpu="T4",
        ram_gib=12.7,
    )
    _, env_t4 = _build_remote_payload(cfg_ram, plan_small_ram, "strata", "qwen4", 32768, "q8_0", "auto", "")
    assert env_t4["STRATA_PLE_IO"] == "mmap"

    plan_sd = ModelPlan(
        category="image",
        engine="sdcpp",
        repo="AtomicChat/Qwen-Image-2.1-Turbo-GGUF",
        rev="main",
        name="Qwen-Image",
        slug="img",
        model_type="image-gguf",
        files=["model.gguf"],
        first_file="model.gguf",
        gpu="L4",
    )
    cfg.sdcpp_prebuilt_url = "https://example.com/sd-cli.tar.gz"
    script2, env2 = _build_remote_payload(cfg, plan_sd, "sdcpp", "img", 4096, "q8_0", "auto", "")
    assert script2 == "media_sdcpp.sh"
    assert env2["SDCPP_PREBUILT_URL"] == "https://example.com/sd-cli.tar.gz"


def test_stop_server_retries_and_handles_network_unreachable(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
    cfg = AppConfig()
    console = Console(record=True)

    fail_proc = subprocess.CompletedProcess(
        args=["colab", "stop"],
        returncode=1,
        stdout="",
        stderr="Traceback...\nConnectionError: Network is unreachable\n",
    )
    with patch("colab_api.runner.colab_cli_path", return_value="/usr/bin/colab"), patch(
        "colab_api.runner.subprocess.run", return_value=fail_proc
    ) as mock_run, patch("colab_api.runner.time.sleep"):
        rc = stop_server(cfg=cfg, console=console)
        assert rc == 1
        assert mock_run.call_count == 3
        out = console.export_text()
        assert "Network is unreachable" in out
        assert "Traceback" not in out


def test_start_server_auto_stops_when_agent_exits(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
    cfg = AppConfig(local_port=18901, tunnel_port=18902)
    console = Console(record=True)
    plan = ModelPlan(
        category="llm",
        engine="llama",
        repo="org/model",
        rev="main",
        name="model",
        slug="org__model",
        model_type="dense",
        files=["m.gguf"],
        first_file="m.gguf",
        weights_gib=5.0,
        gpu="L4",
    )

    mock_tunnel = MagicMock()
    mock_tunnel.pid = 999991
    mock_tunnel.poll.return_value = None
    mock_proxy = MagicMock()
    mock_proxy.pid = 999992
    mock_proxy.poll.return_value = None

    ok_resp = MagicMock()
    ok_resp.status_code = 200

    with patch("colab_api.runner.colab_cli_path", return_value="/usr/bin/colab"), patch(
        "colab_api.runner._ensure_colab_session"
    ), patch(
        "colab_api.runner.subprocess.run",
        return_value=subprocess.CompletedProcess(["colab"], 0),
    ), patch(
        "colab_api.runner.subprocess.Popen",
        side_effect=[mock_tunnel, mock_proxy],
    ), patch(
        "colab_api.runner.httpx.get",
        return_value=ok_resp,
    ), patch(
        "colab_api.runner.launch_agent",
        return_value=0,
    ), patch(
        "colab_api.runner.stop_server",
        return_value=0,
    ) as mock_stop:
        rc = start_server(
            cfg,
            plan,
            served_alias="m",
            ctx_size=8192,
            kv_cache="q8_0",
            api_schema="anthropic",
            launch_target="claude",
            keep_alive=False,
            console=console,
        )
        assert rc == 0
        assert mock_stop.call_count == 1


def test_classify_colab_new_failure_and_ensure_session_503():
    retryable, code = _classify_colab_new_failure(
        "[colab] Backend returned HTTP 503 while allocating L4. capacity for this runtime may be temporarily unavailable; try another accelerator"
    )
    assert retryable is True
    assert code == 503

    assert _classify_colab_new_failure("[colab] Backend returned HTTP 502 while allocating A100.") == (True, 502)
    assert _classify_colab_new_failure("[colab] Backend returned HTTP 504 while allocating L4.") == (True, 504)
    assert _classify_colab_new_failure("[colab] Backend rejected accelerator 'H100'.") == (True, None)
    assert _classify_colab_new_failure("[colab] Allocation refused (precondition failed).") == (True, None)
    assert _classify_colab_new_failure("SyntaxError: invalid command line flag") == (False, None)

    console = Console(record=True)
    sessions_ok = subprocess.CompletedProcess(["colab", "sessions"], 0, stdout="", stderr="")
    new_503 = subprocess.CompletedProcess(
        ["colab", "new", "-s", "model-api", "--gpu", "L4"],
        1,
        stdout="",
        stderr="[colab] Backend returned HTTP 503 while allocating L4.",
    )
    with patch("colab_api.runner.subprocess.run", side_effect=[sessions_ok, new_503]):
        try:
            _ensure_colab_session("/usr/bin/colab", "model-api", "L4", False, 60, console)
            assert False, "Expected ColabAllocationError"
        except ColabAllocationError as exc:
            assert exc.gpu == "L4"
            assert exc.high_mem is False
            assert exc.status_code == 503
            assert exc.retryable_switch is True


def test_resolve_effective_backend_transitions():
    cfg_tpu = AppConfig(backend="tpu")
    plan_cuda = ModelPlan(
        category="llm",
        engine="strata",
        repo="org/qwen4",
        rev="main",
        name="qwen4",
        slug="org__qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        gpu="A100",
    )
    assert resolve_effective_backend(cfg_tpu, plan_cuda) == "strata"

    cfg_strata = AppConfig(backend="strata")
    plan_cpu = ModelPlan(
        category="llm",
        engine="llama",
        repo="org/qwen4",
        rev="main",
        name="qwen4",
        slug="org__qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        gpu="CPU",
    )
    assert resolve_effective_backend(cfg_strata, plan_cpu) == "llama"


def _run_start_with_503_sequence(tmp_path, monkeypatch, *, initial_plan, updates, new_side_effects):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
    cfg = AppConfig(local_port=18911, tunnel_port=18912, gpu=initial_plan.gpu, high_mem=initial_plan.high_mem)
    console = Console(record=True)

    mock_tunnel = MagicMock()
    mock_tunnel.pid = 888991
    mock_tunnel.poll.return_value = None
    mock_proxy = MagicMock()
    mock_proxy.pid = 888992
    mock_proxy.poll.return_value = None
    mock_proxy.wait.return_value = 0

    ok_resp = MagicMock()
    ok_resp.status_code = 200

    captured_cmds: list[list[str]] = []
    captured_inputs: list[str] = []
    captured_proxy_envs: list[dict[str, str]] = []

    def fake_run(cmd, **kwargs):
        captured_cmds.append(list(cmd))
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[1] == "new":
            return next(new_side_effects)
        if cmd[1] == "ssh":
            captured_inputs.append(kwargs.get("input", ""))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def fake_popen(cmd, **kwargs):
        if "colab_api.tunnel" in cmd:
            return mock_tunnel
        captured_proxy_envs.append(dict(kwargs.get("env", {})))
        return mock_proxy

    callback_calls: list[tuple[str, int | None, set[tuple[str, bool]]]] = []
    upd_iter = iter(updates)

    def on_unavail(err, failed):
        callback_calls.append((err.gpu, err.status_code, set(failed)))
        return next(upd_iter)

    with patch("colab_api.runner.colab_cli_path", return_value="/usr/bin/colab"), patch(
        "colab_api.runner.subprocess.run", side_effect=fake_run
    ), patch("colab_api.runner.subprocess.Popen", side_effect=fake_popen), patch(
        "colab_api.runner.httpx.get", return_value=ok_resp
    ):
        rc = start_server(
            cfg,
            initial_plan,
            served_alias="qwen4",
            ctx_size=32768,
            kv_cache="q8_0",
            api_schema="openai-chat",
            daemon=True,
            on_gpu_unavailable=on_unavail,
            console=console,
        )
    return rc, callback_calls, captured_cmds, captured_inputs, captured_proxy_envs


def test_start_server_503_switch_l4_to_a100_strata(tmp_path, monkeypatch):
    plan_l4 = ModelPlan(
        category="llm",
        engine="strata",
        repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        rev="main",
        name="Qwen4",
        slug="qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["m-00001-of-00002.gguf"],
        first_file="m-00001-of-00002.gguf",
        weights_gib=15.5,
        ngram_file="ngram.gguf",
        ngram_gib=23.0,
        gpu="L4",
        vram_gib=22.5,
        ram_gib=53.0,
    )
    plan_a100 = ModelPlan(
        category="llm",
        engine="strata",
        repo=plan_l4.repo,
        rev="main",
        name="Qwen4",
        slug="qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["m-00001-of-00002.gguf"],
        first_file="m-00001-of-00002.gguf",
        weights_gib=15.5,
        ngram_file="ngram.gguf",
        ngram_gib=23.0,
        gpu="A100",
        vram_gib=38.5,
        ram_gib=83.0,
    )
    effects = iter([
        subprocess.CompletedProcess(["colab", "new"], 1, stdout="", stderr="HTTP 503 Service Unavailable"),
        subprocess.CompletedProcess(["colab", "new"], 0, stdout="", stderr=""),
    ])
    upd = LaunchUpdate(plan=plan_a100, served_alias="qwen4", ctx_size=131072, kv_cache="q8_0", moe_offload="auto")
    rc, calls, cmds, inputs, proxy_envs = _run_start_with_503_sequence(
        tmp_path, monkeypatch, initial_plan=plan_l4, updates=[upd], new_side_effects=effects
    )
    assert rc == 0
    assert calls == [("L4", 503, {("L4", False)})]
    assert any("--gpu" in c and "A100" in c for c in cmds)
    assert "export VRAM_RESERVE_MIB=256" in inputs[0]
    assert "export CTX_SIZE=131072" in inputs[0]
    assert proxy_envs[0]["COLAB_API_GPU"] == "A100"
    assert proxy_envs[0]["COLAB_API_BACKEND"] == "strata"


def test_start_server_503_switch_l4_to_t4_llama_and_chained_to_v6e1_tpu(tmp_path, monkeypatch):
    plan_l4 = ModelPlan(
        category="llm",
        engine="strata",
        repo="org/qwen4",
        rev="main",
        name="Qwen4",
        slug="qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["m-00001-of-00002.gguf"],
        first_file="m-00001-of-00002.gguf",
        weights_gib=15.5,
        gpu="L4",
    )
    plan_t4 = ModelPlan(
        category="llm",
        engine="llama",
        repo="org/qwen4",
        rev="main",
        name="Qwen4",
        slug="qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["m-00001-of-00002.gguf"],
        first_file="m-00001-of-00002.gguf",
        weights_gib=15.5,
        gpu="T4",
        fits_vram=False,
        suggested_cpu_moe="16",
        use_cpu_offload=True,
    )
    plan_tpu = ModelPlan(
        category="llm",
        engine="tpu",
        repo="org/Qwen4-35B-A3B",
        rev="main",
        name="Qwen4-35B-A3B",
        slug="org__Qwen4-35B-A3B",
        model_type="moe",
        arch="qwen3_moe",
        gpu="V6E1",
        meta={"tpu_model_id": "org/Qwen4-35B-A3B"},
    )
    effects = iter([
        subprocess.CompletedProcess(["colab", "new"], 1, stdout="", stderr="HTTP 503 on L4"),
        subprocess.CompletedProcess(["colab", "new"], 1, stdout="", stderr="HTTP 503 on T4"),
        subprocess.CompletedProcess(["colab", "new"], 0, stdout="", stderr=""),
    ])
    upd1 = LaunchUpdate(
        plan=plan_t4,
        served_alias="qwen4",
        ctx_size=16384,
        kv_cache="q4_0",
        moe_offload="auto",
        backend_override="auto",
    )
    upd2 = LaunchUpdate(
        plan=plan_tpu,
        served_alias="Qwen4-35B-A3B",
        ctx_size=16384,
        kv_cache="fp8",
        moe_offload="auto",
        backend_override="auto",
        tpu_model="org/Qwen4-35B-A3B",
    )
    rc, calls, cmds, inputs, proxy_envs = _run_start_with_503_sequence(
        tmp_path, monkeypatch, initial_plan=plan_l4, updates=[upd1, upd2], new_side_effects=effects
    )
    assert rc == 0
    assert calls[0] == ("L4", 503, {("L4", False)})
    assert calls[1] == ("T4", 503, {("L4", False), ("T4", False)})
    assert any("--tpu" in c and "V6E1" in c for c in cmds)
    assert "export TPU_MODEL_ID=org/Qwen4-35B-A3B" in inputs[0]
    assert "export TPU_KV_CACHE_DTYPE=fp8" in inputs[0]
    assert proxy_envs[0]["COLAB_API_GPU"] == "V6E1"
    assert proxy_envs[0]["COLAB_API_BACKEND"] == "tpu"


def test_start_server_503_switch_gguf_on_tpu_runs_llama_ngl0(tmp_path, monkeypatch):
    plan_l4 = ModelPlan(
        category="llm",
        engine="strata",
        repo="alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF",
        rev="main",
        name="Qwen4",
        slug="qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["m-00001-of-00002.gguf"],
        first_file="m-00001-of-00002.gguf",
        weights_gib=15.5,
        gpu="L4",
    )
    plan_v6_gguf = ModelPlan(
        category="llm",
        engine="llama",
        repo=plan_l4.repo,
        rev="main",
        name="Qwen4",
        slug="qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["m-00001-of-00002.gguf"],
        first_file="m-00001-of-00002.gguf",
        weights_gib=15.5,
        gpu="V6E1",
        fits_vram=False,
        suggested_ngl=0,
        suggested_cpu_moe="none",
    )
    effects = iter([
        subprocess.CompletedProcess(["colab", "new"], 1, stdout="", stderr="HTTP 503 on L4"),
        subprocess.CompletedProcess(["colab", "new"], 0, stdout="", stderr=""),
    ])
    upd = LaunchUpdate(
        plan=plan_v6_gguf,
        served_alias="qwen4",
        ctx_size=65536,
        kv_cache="q8_0",
        moe_offload="auto",
        backend_override="auto",
    )
    rc, calls, cmds, inputs, proxy_envs = _run_start_with_503_sequence(
        tmp_path, monkeypatch, initial_plan=plan_l4, updates=[upd], new_side_effects=effects
    )
    assert rc == 0
    assert calls == [("L4", 503, {("L4", False)})]
    assert any("--tpu" in c and "V6E1" in c for c in cmds)
    assert "export NGL=0" in inputs[0]
    assert "export MODEL_REPO=alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF" in inputs[0]
    assert proxy_envs[0]["COLAB_API_BACKEND"] == "llama"


def test_start_server_503_user_cancels(tmp_path, monkeypatch):
    plan_l4 = ModelPlan(
        category="llm",
        engine="strata",
        repo="org/qwen4",
        rev="main",
        name="Qwen4",
        slug="qwen4",
        model_type="moe",
        files=["m.gguf"],
        first_file="m.gguf",
        gpu="L4",
    )
    effects = iter([
        subprocess.CompletedProcess(["colab", "new"], 1, stdout="", stderr="HTTP 503"),
    ])
    rc, calls, cmds, _, _ = _run_start_with_503_sequence(
        tmp_path, monkeypatch, initial_plan=plan_l4, updates=[None], new_side_effects=effects
    )
    assert rc == 1
    assert len(calls) == 1
    assert not any(c[1] == "ssh" for c in cmds)


def test_build_remote_payload_comfyui():
    from colab_api.config import AppConfig
    from colab_api.runner import _build_remote_payload, resolve_effective_backend

    plan = ModelPlan(
        category="image",
        engine="comfyui",
        repo="Comfy-Org/MiniMax-H3-Image",
        rev="main",
        name="MiniMax-H3-Image",
        slug="Comfy-Org__MiniMax-H3-Image",
        model_type="image-comfyui",
        arch="minimax_h3",
        first_file="diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
        llm_repo="Comfy-Org/MiniMax-H3-Image",
        llm_rev="main",
        llm_file="text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        vae_repo="Comfy-Org/MiniMax-H3-Image",
        vae_rev="main",
        vae_file="vae/minimax_h3_image_vae_fp16.safetensors",
        gpu="A100",
        high_mem=True,
        vram_gib=78.0,
        ram_gib=167.0,
        use_cpu_offload=False,
        meta={"comfy_arch": "minimax_h3"},
    )
    cfg = AppConfig()
    backend = resolve_effective_backend(cfg, plan)
    assert backend == "comfyui"
    script, env = _build_remote_payload(cfg, plan, backend, "minimax", 65536, "q8_0", "auto", "")
    assert script == "media_comfyui.sh"
    assert env["DIFFUSION_FILE"] == "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"
    assert env["TEXT_ENCODER_FILE"] == "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    assert env["VAE_FILE"] == "vae/minimax_h3_image_vae_fp16.safetensors"
    assert env["COMFY_ARCH"] == "minimax_h3"


def test_ensure_session_replaces_unreachable_existing_and_404_new_runtimes(tmp_path, monkeypatch):
    import json

    sessions_file = tmp_path / "colab_sessions.json"
    sessions_file.write_text(
        json.dumps({"model-api": {"url": "https://dead-node.r.colab.dev", "token": "tok"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("COLAB_CLI_SESSIONS_PATH", str(sessions_file))

    console = Console(record=True)
    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(list(cmd))
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(
                cmd, 0, stdout="[model-api] gpu-l4-s-dead | Hardware: L4 | Shape: Standard | Variant: GPU\n", stderr=""
            )
        if cmd[1] in {"stop", "new"}:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    # Probe 1: existing session -> 404
    # Probe 2..5: first `colab new` runtime -> timeout then 404 across remaining readiness polls
    # Probe 6..7: second `colab new` runtime -> timeout once, then 200 (healthy)
    import httpx

    probe_responses = [
        MagicMock(status_code=404),
        httpx.ReadTimeout("timeout"),
        MagicMock(status_code=404),
        MagicMock(status_code=404),
        MagicMock(status_code=404),
        httpx.ReadTimeout("timeout"),
        MagicMock(status_code=200),
    ]

    with patch("colab_api.runner.subprocess.run", side_effect=fake_run), patch(
        "colab_api.runner.httpx.get", side_effect=probe_responses
    ), patch("colab_api.runner.time.sleep"):
        _ensure_colab_session("/usr/bin/colab", "model-api", "L4", False, 60, console)

    assert [c[1] for c in cmds] == ["sessions", "stop", "new", "stop", "new"]


def test_ensure_session_raises_allocation_error_after_repeated_404_runtimes(tmp_path, monkeypatch):
    import json

    sessions_file = tmp_path / "colab_sessions.json"
    sessions_file.write_text(
        json.dumps({"model-api": {"url": "https://dead-node.r.colab.dev", "token": "tok"}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("COLAB_CLI_SESSIONS_PATH", str(sessions_file))

    console = Console(record=True)
    cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        cmds.append(list(cmd))
        if cmd[1] == "sessions":
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("colab_api.runner.subprocess.run", side_effect=fake_run), patch(
        "colab_api.runner.httpx.get", return_value=MagicMock(status_code=404)
    ), patch("colab_api.runner.time.sleep"):
        try:
            _ensure_colab_session("/usr/bin/colab", "model-api", "L4", False, 60, console)
            assert False, "Expected ColabAllocationError"
        except ColabAllocationError as exc:
            assert exc.gpu == "L4"
            assert exc.status_code == 404
            assert exc.retryable_switch is True

    # 1 sessions + 4 (new + stop) pairs
    assert [c[1] for c in cmds] == ["sessions", "new", "stop", "new", "stop", "new", "stop", "new", "stop"]


def test_start_server_recovers_when_ssh_hits_404_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_API_HOME", str(tmp_path))
    cfg = AppConfig(local_port=18921, tunnel_port=18922, gpu="L4")
    console = Console(record=True)
    plan = ModelPlan(
        category="llm",
        engine="strata",
        repo="org/qwen4",
        rev="main",
        name="Qwen4",
        slug="org__qwen4",
        model_type="moe+ngram",
        arch="qwen4exp",
        files=["m.gguf"],
        first_file="m.gguf",
        weights_gib=15.5,
        gpu="L4",
    )

    mock_tunnel = MagicMock()
    mock_tunnel.pid = 777991
    mock_tunnel.poll.return_value = None
    mock_proxy = MagicMock()
    mock_proxy.pid = 777992
    mock_proxy.poll.return_value = None

    cmds: list[list[str]] = []
    ssh_call_count = 0

    def fake_run(cmd, **kwargs):
        nonlocal ssh_call_count
        cmds.append(list(cmd))
        if cmd[1] == "ssh":
            ssh_call_count += 1
            # First call fails with 255, second (after stop + re-allocate) succeeds.
            rc = 255 if ssh_call_count == 1 else 0
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with patch("colab_api.runner.colab_cli_path", return_value="/usr/bin/colab"), patch(
        "colab_api.runner._ensure_colab_session"
    ) as mock_ensure, patch(
        "colab_api.runner._probe_colab_runtime", return_value=404
    ), patch(
        "colab_api.runner.subprocess.run", side_effect=fake_run
    ), patch(
        "colab_api.runner.subprocess.Popen", side_effect=[mock_tunnel, mock_proxy]
    ), patch(
        "colab_api.runner.httpx.get", return_value=MagicMock(status_code=200)
    ), patch("colab_api.runner.time.sleep"):
        rc = start_server(
            cfg,
            plan,
            served_alias="qwen4",
            ctx_size=32768,
            kv_cache="k8v4",
            api_schema="openai-chat",
            daemon=True,
            console=console,
        )

    assert rc == 0
    assert mock_ensure.call_count == 2
    # Must stop broken session instead of running useless `--force`, then re-run `ssh`.
    assert [c[1] for c in cmds] == ["ssh", "stop", "ssh"]
    assert "--force" not in cmds[0]
    assert "--force" not in cmds[2]
