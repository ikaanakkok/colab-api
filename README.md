# colab-api

**Turn Google Colab GPUs & TPUs into your personal OpenAI, Anthropic, Responses, and Media API — from one CLI command.**

`colab-api` is a pure-CLI, open-source Python tool that lets you paste **any Hugging Face model URL** (LLM or Media) and run it on Google Colab (`T4`, `L4`, `A100`, `G4`, `H100`, or `TPU`) behind a local `http://127.0.0.1:8000` API — complete with zero-download VRAM/RAM preflight checks, native **Claude Code / Codex CLI / OpenCode / Pi** launchers, a live `tok/s` & compute-unit dashboard, and automatic session shutdown so you never waste Colab credits.

---

## Key Features

- **Universal LLM Support (Dense, MoE, 16-bit N-Gram / PLE):**
  - **Dense & MoE GGUFs:** Powered by prebuilt CUDA [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`llama-server`) with automatic `--n-cpu-moe` / `--cpu-moe` expert offloading when a model exceeds VRAM, prompt prefix caching (`--cache-reuse`), and optional speculative draft models.
  - **16-bit N-Gram / PLE Models:** Automatically detects split n-gram repositories, always prioritizes **16-bit (`BF16`/`F16`)** n-gram tables (even cross-repo when community fine-tunes omit them), and accelerates Qwen4 models with [`Strata`](https://github.com/Niko1221/Strata) (`DFlash2` speculative decoding + optional control vector projection).
  - **TPU Support:** Runs Hugging Face Safetensors models on `V5E1` / `V6E1` TPUs via `vLLM-TPU`.
- **Architecture-Aware Preflight & Interactive Tuning:**
  - Inspects GGUF headers over HTTP range requests (zero local model downloads) to compute accurate KV cache sizes for **Standard GQA/MHA**, **Hybrid Attention / SSM**, **Sliding Window Attention (SWA)**, **DeepSeek MLA**, and **Qwen4**.
  - Lists all quantizations in a repo with GPU fit badges (`✓ Fits` / `⚠ Tight` / `✗ Too large`).
  - Warns you before spending Colab credits if a model won't fit on your active GPU and offers a one-key upgrade switch (e.g. `L4` → `A100`).
- **Image, Music & Video Models:**
  - **Image:** GGUF image pipelines via CUDA `stable-diffusion.cpp` (e.g. `Qwen-Image-2.1-Turbo-Uncensored` with uncensored Qwen3-VL encoder + VAE auto-pairing) and standard `diffusers` (`FLUX`, `SDXL`, `SD 3.5`, `SD-Turbo`) at OpenAI-compatible `POST /v1/images/generations`.
  - **Music:** `ACE-Step`, `MusicGen`, `Stable Audio` at `POST /v1/audio/generations`.
  - **Video:** `Wan 2.1/2.2`, `LTX-Video`, `CogVideoX` with automatic VAE tiling, CPU offload, and async jobs (`POST /v1/videos/generations` → `GET /v1/videos/{id}`).
- **One-Command Coding Agent Integration (`colab-api launch`):**
  - Built-in protocol translators let all 3 LLM APIs run simultaneously:
    - **Claude Code** (`POST /v1/messages` Anthropic Messages translator + `count_tokens`)
    - **Codex CLI** (`POST /v1/responses` OpenAI Responses translator with SSE & function calling)
    - **OpenCode & Pi** (`POST /v1/chat/completions`)
  - Auto-stops your Colab session as soon as the launched coding agent exits (unless `--keep-alive` is passed).
- **Live Terminal Dashboard & Cost Hygiene:**
  - `colab-api status` opens a real-time terminal dashboard showing uptime, estimated CU burn, watchdog countdown, **TTFT**, real **decode `tok/s`**, and live/recent API requests.
  - Race-condition-free lifecycle (`fcntl.flock` + `os.killpg` process-group cleanup + non-blocking async 15m idle watchdog).

---

## Prerequisites

- **Python 3.11+**
- **`ssh`** (pre-installed on macOS and most Linux distros)
- **Google Colab CLI (`colab`)** authenticated with your Google account (Colab Pro / Pay-As-You-Go compute units required for GPU/TPU runtimes)

---

## Installation

Install globally from GitHub with [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
# With uv (recommended)
uv tool install git+https://github.com/ikaanakkok/colab-api.git

# Or with pip
pip install git+https://github.com/ikaanakkok/colab-api.git
```

For local development:

```bash
git clone https://github.com/ikaanakkok/colab-api.git
cd colab-api
pip install -e .
```

Run diagnostics anytime to verify `colab`, `ssh`, ports, and installed coding agents:

```bash
colab-api doctor
```

---

## Quickstart

### 1. Run the interactive launcher
```bash
colab-api
```
- On first run, if you are not signed in to Google Colab, `colab-api` launches the Google Colab OAuth flow automatically and prompts for an **optional** Hugging Face token (only needed for gated/private repos; press `Enter` to skip for public models).
- Pick any saved model, a built-in preset, or paste **any Hugging Face URL** (`ORG/REPO`, repo URL, or direct `.gguf` link).
- Save custom models for instant one-click launches later (press `Enter` to name them after the model ID).

### 2. Launch any Hugging Face model directly
```bash
# Any LLM repo (auto-lists quantizations, checks VRAM, picks 16-bit N-Gram, prompts KV/Context)
colab-api start https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF

# MoE model with automatic CPU expert offloading if needed
colab-api start https://huggingface.co/unsloth/Qwen3-30B-A3B-GGUF --gpu L4

# Non-interactive launch straight into Claude Code (auto-stops Colab when you exit Claude Code)
colab-api start qwen4-35b-uncensored --gpu L4 --kv q8_0 --ctx 131072 --launch claude --yes

# Image, Music, or Video models
colab-api start qwen-image-2.1-turbo-uncensored --gpu L4
colab-api start https://huggingface.co/stabilityai/sd-turbo --type image --gpu L4
colab-api start music-ace-step --gpu T4
colab-api start video-wan21-1.3b --gpu L4
```

### 3. Monitor live speed & stop cleanly
```bash
# Real-time dashboard (uptime, est. CU burn, TTFT, decode tok/s, live API requests)
colab-api status

# Stream live API request logs
colab-api logs --proxy -f

# Stop proxy, SSH tunnel, and Colab VM
colab-api stop
```

---

## Built-in Presets

| Preset | Category | Details |
|---|---|---|
| `qwen4-35b-uncensored` | LLM (MoE + 16-bit N-Gram) | Qwen4-35B-A3B Uncensored (`IQ3_S`, `Strata` + `DFlash2` + `cvec project`) |
| `qwen4-35b-base` | LLM (MoE + 16-bit N-Gram) | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (pick any quant) |
| `dense-qwen25-coder-14b` | LLM (Dense) | Qwen2.5-Coder-14B Instruct |
| `moe-qwen3-30b-a3b` | LLM (MoE) | Qwen3-30B-A3B (auto `--n-cpu-moe` on L4 / full VRAM on A100) |
| `qwen-image-2.1-turbo-uncensored` | Image (`sdcpp`) | `AtomicChat/Qwen-Image-2.1-Turbo-GGUF` + uncensored Qwen3-VL encoder + VAE |
| `music-ace-step` | Music | `ACE-Step/ACE-Step-v1-3.5B` |
| `video-wan21-1.3b` | Video | `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` |

---

## Connecting Coding Agents & SDKs

All three LLM schemas are served simultaneously at `http://127.0.0.1:8000`:

| Tool / SDK | Endpoint | One-Command Setup & Launch |
|---|---|---|
| **Claude Code** | `POST /v1/messages` (Anthropic) | `colab-api launch claude` |
| **Codex CLI** | `POST /v1/responses` (OpenAI Responses) | `colab-api launch codex` |
| **OpenCode** | `POST /v1/chat/completions` | `colab-api launch opencode` |
| **Pi / OMP** | `POST /v1/chat/completions` | `colab-api launch pi` |
| **OpenAI Python SDK** | `http://127.0.0.1:8000/v1` | Standard `OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="colab")` |

Pass `--configure-only` to `colab-api launch <agent>` to write the provider config without launching the CLI.

---

## Media Generation CLI & Web Studio

Launch the local Web Studio (`http://127.0.0.1:8080`) anytime to compose prompts, generate Image/Music/Video, and browse/remix `./outputs/`:

```bash
colab-api ui       # or: colab-api studio
```

> Studio displays the active model and watchdog status read-only; starting and stopping Colab sessions stays in the CLI (`colab-api start` / `colab-api stop`).

```bash
# Image (OpenAI Images API: POST http://127.0.0.1:8000/v1/images/generations)
colab-api gen image "a red apple on a wooden table, studio lighting" --size 512x512 --steps 4 -o out.png

# Music (POST http://127.0.0.1:8000/v1/audio/generations)
colab-api gen music "uplifting lo-fi synthwave, 100 bpm" --duration 20 -o track.wav

# Video (Async job: POST /v1/videos/generations -> GET /v1/videos/{id})
colab-api gen video "golden hour ocean waves" --frames 49 --fps 16 -o clip.mp4

# Omit -o to save into ./outputs/ + ./outputs/manifest.json, then list saved outputs:
colab-api gen list
```

---

## Command Reference

| Command | Description |
|---|---|
| `colab-api` | Interactive model picker & launcher |
| `colab-api start [MODEL_OR_URL]` | Start a model (`--gpu`, `--high-mem`, `--backend`, `--ctx`, `--kv`, `--launch`, `--keep-alive`, `--daemon`, `--yes`) |
| `colab-api stop [--local-only] [--all]` | Stop proxy, SSH tunnel, and Colab session cleanly |
| `colab-api launch <claude\|codex\|opencode\|pi>` | Configure & launch a coding agent (`--configure-only`) |
| `colab-api gen <image\|music\|video> "<prompt>"` | Generate media from the active server (`gen list` shows saved `./outputs/`) |
| `colab-api ui` / `colab-api studio` | Launch local Web Studio UI (`http://127.0.0.1:8080`) |
| `colab-api models list\|add\|remove\|inspect` | Manage saved models & inspect Hugging Face repos without downloading |
| `colab-api login` / `auth colab\|hf\|status\|logout` | Manage Google Colab & Hugging Face auth (`0600` credentials) |
| `colab-api status [--once]` | Live terminal dashboard (uptime, est. CU burn, TTFT, decode `tok/s`, API requests) |
| `colab-api logs [--proxy\|--tunnel\|--backend] [-f]` | View or stream logs |
| `colab-api test [--prompt "..."]` | Quick streaming smoke test |
| `colab-api usage` / `doctor` / `config show\|set\|reset\|path` | Compute unit balance, diagnostics, and `~/.config/colab-api/config.toml` |

---

## Accelerator Reference (`--gpu`)

| GPU / TPU | Usable VRAM / HBM | System RAM | High-RAM Flag | Approx CU/hr |
|---|---|---|---|---|
| `T4` | 14.2 GiB | 12.7 / 51 GiB | `--high-mem` | ~1.1–3.0 |
| `L4` | 22.5 GiB | 53 GiB | Single profile | ~3.0–4.8 |
| `A100` | 38.5 / 78.0 GiB | 83 / 167 GiB | `--high-mem` | ~9.6–15.0 |
| `G4` | 93.0 GiB | 176 GiB | Single profile | ~9.0–11.0 |
| `H100` | 78.0 GiB | 200 GiB | Single profile | ~18.0+ |
| `V5E1` / `V6E1` | 16 / 32 GiB HBM | 128 / 256 GiB | TPU (`vLLM-TPU`) | Dynamic TPU |

---

## Architecture

```text
Client / Coding Agent (OpenAI Chat, Anthropic /v1/messages, OpenAI /v1/responses, Image/Music/Video)
  -> http://127.0.0.1:8000 (colab_api.proxy: protocol translators, live metrics, 15m idle watchdog)
  -> http://127.0.0.1:18000 (colab_api.tunnel: isolated auto-reconnecting SSH tunnel)
  -> Colab VM (llama-server CUDA, Strata CUDA, vLLM-TPU, stable-diffusion.cpp CUDA, or Diffusers)
```

---

## Contributing & License

Contributions, bug reports, and new presets are welcome!
Licensed under the [MIT License](LICENSE).
