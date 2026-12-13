# AGENTS.md

Guidance for AI coding agents working in this repository.

## Overview

`colab-api` is a pure-CLI, open-source Python application (`Typer` + `Rich` + `FastAPI`) for running any Hugging Face **LLM** (Dense, MoE, 16-bit N-Gram via `llama.cpp`, `Strata`, or `vLLM-TPU`) or **Media** (`Image`, `Music`, `Video`) model on Google Colab as a local API (`http://127.0.0.1:8000`), with an idle auto-shutdown watchdog and native coding-agent launchers (`Claude Code`, `Codex CLI`, `OpenCode`, `Pi`).

```text
Client / Coding Agent (OpenAI Chat, Anthropic /v1/messages, OpenAI /v1/responses, Image/Music/Video)
  -> http://127.0.0.1:8000 (colab_api.proxy: translators + streaming + idle watchdog)
  -> http://127.0.0.1:18000 (colab_api.tunnel: isolated SSH tunnel via `colab ssh --proxy-mode`)
  -> Colab VM (`llama-server`, `Strata`, `vLLM`, `stable-diffusion.cpp`, or `diffusers`)
```

## Key Package Files (`src/colab_api/`)

- `config.py`: XDG config (`~/.config/colab-api/config.toml`), `0600` HF credentials (`credentials.json`), `GPU_INFO`, and `COLAB_API_HOME` test override.
- `models_store.py`: Built-in presets (`qwen4-35b-uncensored`, `qwen4-35b-base`, `qwen-image-2.1-turbo-uncensored`, etc.) and user-saved models (`models.json`).
- `auth.py`: Automatic Google Colab OAuth check/login (`colab usage`) and optional HF token verification (`/api/whoami-v2`).
- `preflight.py`: Zero-download HF repo & GGUF header analyzer (quantization fit list, 16-bit N-Gram preference, Hybrid/SWA/MLA/Qwen4 KV cache math, MoE `--n-cpu-moe`, Image/Music/Video VRAM fit).
- `lifecycle.py`: `fcntl.flock` lock, `state.json`, port checks, `stop_active_startup`, and `os.killpg` process-group cleanup.
- `tunnel.py` & `runner.py`: Isolated SSH tunnel supervisor and Colab start/stop orchestration.
- `translators/anthropic.py` & `translators/responses.py`: Streaming & tool-calling translators for Claude Code and Codex CLI.
- `proxy.py`: Async FastAPI reverse proxy with `/health`, non-resetting `/_watchdog`, active-job protection, and non-blocking async shutdown.
- `agents.py` & `cli.py`: `colab-api launch` provider writers and Typer CLI.
- `remote/*.sh`: Modular remote Colab VM setup scripts (`helpers.sh`, `llama.sh`, `strata.sh`, `tpu.sh`, `media_sdcpp.sh`, `media_image.sh`, `media_music.sh`, `media_video.sh`).

## Agent Rules & Gotchas

1. **Cost & Session Hygiene:** Colab sessions burn compute units while active. Always run `colab-api stop` (or `colab stop -s "$SESSION"`) after any live Colab test.
2. **Do Not Download Models Locally:** Never download multi-GB `.gguf` or `.safetensors` files to the local Mac.
3. **Prefer `colab ssh` Over `colab install`:** `colab install` uses Jupyter iopub and can drop on large/slow operations.
4. **Watchdog Timer:** `GET /_watchdog` and `GET /health` must never reset `last_activity` in `proxy.py`.
5. **Secrets:** Never commit `config.env`, `HF_TOKEN` values, `.pids/`, or `__pycache__/`.

## Verification Commands

- Shell syntax: `bash -n start.sh stop.sh src/colab_api/remote/*.sh`
- Python syntax: `python3 -m py_compile src/colab_api/*.py src/colab_api/translators/*.py`
- Unit & integration tests: `pytest -q` (or `python3 -m unittest discover -s tests`)
- CLI diagnostics: `colab-api doctor`
