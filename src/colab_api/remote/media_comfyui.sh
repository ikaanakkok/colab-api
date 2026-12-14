#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab-comfyui +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

COMFY_DIR="/content/ComfyUI"
COMFY_VENV="/content/comfyui-venv"

ensure_comfyui() {
  if [[ ! -d "${COMFY_DIR}/.git" ]]; then
    ts "Cloning ComfyUI..."
    rm -rf "${COMFY_DIR}"
    git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "${COMFY_DIR}"
  else
    ts "Updating ComfyUI checkout..."
    git -C "${COMFY_DIR}" pull --ff-only >/dev/null 2>&1 || true
  fi
  if ! "${COMFY_VENV}/bin/python" -c 'import torch, aiohttp, safetensors, fastapi, uvicorn, httpx' >/dev/null 2>&1; then
    ts "Installing ComfyUI + FastAPI dependencies into ${COMFY_VENV} (reusing Colab CUDA torch)..."
    command -v uv >/dev/null 2>&1 || pip install -q uv
    rm -rf "${COMFY_VENV}"
    uv venv -q --system-site-packages "${COMFY_VENV}"
    uv pip install -q --python "${COMFY_VENV}/bin/python" -r "${COMFY_DIR}/requirements.txt" fastapi uvicorn httpx
    vm_unshadow_torch "${COMFY_VENV}"
  fi
}

ensure_comfyui &
P1=$!
vm_ensure_hf_venv &
P2=$!
wait "${P1}" "${P2}"

export HF_XET_HIGH_PERFORMANCE=1
MODELS_DIR="${COMFY_DIR}/models"
mkdir -p "${MODELS_DIR}"

SAME_REPO_DL=()
[[ -n "${DIFFUSION_FILE:-}" && ! -f "${MODELS_DIR}/${DIFFUSION_FILE}" ]] && SAME_REPO_DL+=("${DIFFUSION_FILE}")
if [[ -n "${TEXT_ENCODER_FILE:-}" && "${TEXT_ENCODER_REPO:-${MODEL_REPO}}" == "${MODEL_REPO}" && ! -f "${MODELS_DIR}/${TEXT_ENCODER_FILE}" ]]; then
  SAME_REPO_DL+=("${TEXT_ENCODER_FILE}")
fi
if [[ -n "${VAE_FILE:-}" && "${VAE_REPO:-${MODEL_REPO}}" == "${MODEL_REPO}" && ! -f "${MODELS_DIR}/${VAE_FILE}" ]]; then
  SAME_REPO_DL+=("${VAE_FILE}")
fi

if [[ ${#SAME_REPO_DL[@]} -gt 0 ]]; then
  ts "Downloading selected ComfyUI model files from ${MODEL_REPO}..."
  hf_dl "${MODEL_REPO}" "${MODEL_REV}" "${MODELS_DIR}" "${SAME_REPO_DL[@]}"
fi

if [[ -n "${TEXT_ENCODER_FILE:-}" && -n "${TEXT_ENCODER_REPO:-}" && "${TEXT_ENCODER_REPO}" != "${MODEL_REPO}" && ! -f "${MODELS_DIR}/${TEXT_ENCODER_FILE}" ]]; then
  ts "Downloading text encoder ${TEXT_ENCODER_REPO}/${TEXT_ENCODER_FILE}..."
  hf_dl "${TEXT_ENCODER_REPO}" "${TEXT_ENCODER_REV:-main}" "${MODELS_DIR}" "${TEXT_ENCODER_FILE}"
fi

if [[ -n "${VAE_FILE:-}" && -n "${VAE_REPO:-}" && "${VAE_REPO}" != "${MODEL_REPO}" && ! -f "${MODELS_DIR}/${VAE_FILE}" ]]; then
  ts "Downloading VAE ${VAE_REPO}/${VAE_FILE}..."
  hf_dl "${VAE_REPO}" "${VAE_REV:-main}" "${MODELS_DIR}" "${VAE_FILE}"
fi

vm_stop_backends "${TUNNEL_PORT}"
pkill -f '/content/ComfyUI/[m]ain.py' || true
sleep 1

COMFY_PORT=18188
COMFY_FLAGS=(--listen 127.0.0.1 --port "${COMFY_PORT}" --disable-auto-launch)
if [[ "${USE_CPU_OFFLOAD:-0}" == "1" ]]; then
  COMFY_FLAGS+=(--lowvram)
fi

ts "Starting ComfyUI headless backend on port ${COMFY_PORT}..."
nohup "${COMFY_VENV}/bin/python" "${COMFY_DIR}/main.py" "${COMFY_FLAGS[@]}" < /dev/null > /content/comfyui.log 2>&1 &
for _i in $(seq 1 180); do
  if curl -sf -m 2 "http://127.0.0.1:${COMFY_PORT}/object_info" >/dev/null 2>&1; then
    break
  fi
  if ! pgrep -f '/content/ComfyUI/[m]ain.py' >/dev/null 2>&1; then
    echo "[colab] ERROR: ComfyUI exited unexpectedly. Last comfyui.log lines:" >&2
    tail -n 40 /content/comfyui.log >&2 || true
    exit 1
  fi
  sleep 2
done
curl -sf -m 3 "http://127.0.0.1:${COMFY_PORT}/object_info" >/dev/null 2>&1 || {
  echo "[colab] ERROR: ComfyUI did not become ready. Last comfyui.log lines:" >&2
  tail -n 40 /content/comfyui.log >&2 || true
  exit 1
}

cat > /content/colab_media_server.py <<'PY'
import base64
import os
import random
import threading
import time
import urllib.parse
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

COMFY_URL = os.environ["COMFY_URL"]
MODEL_REPO = os.environ["MODEL_REPO"]
DIFFUSION_FILE = os.environ["DIFFUSION_FILE"]
TEXT_ENCODER_FILE = os.environ.get("TEXT_ENCODER_FILE", "")
VAE_FILE = os.environ.get("VAE_FILE", "")
COMFY_ARCH = os.environ.get("COMFY_ARCH", "generic")

lock = threading.Lock()
app = FastAPI(title="colab-api ComfyUI Image server")


class ImageReq(BaseModel):
    model: str = "active-model"
    prompt: str
    negative_prompt: str = ""
    size: str = "1024x1024"
    steps: int = 0
    guidance_scale: float = 0.0
    cfg_scale: float | None = None
    seed: int = -1
    n: int = 1


def _get_object_info(client: httpx.Client) -> dict:
    r = client.get(f"{COMFY_URL}/object_info", timeout=30.0)
    r.raise_for_status()
    return r.json()


def _match_choice(rel_path: str, choices: list[str]) -> str:
    if not rel_path:
        return choices[0] if choices else ""
    base = os.path.basename(rel_path)
    for c in choices:
        if c == rel_path or c == base or c.endswith("/" + base):
            return c
    return base


def _round_mult(val: int, mult: int = 32, minimum: int = 512) -> int:
    val = max(minimum, val)
    return max(minimum, ((val + mult // 2) // mult) * mult)


def _build_prompt_graph(info: dict, req: ImageReq, width: int, height: int, seed: int) -> dict:
    w = _round_mult(width, 32 if COMFY_ARCH == "minimax_h3" else 16)
    h = _round_mult(height, 32 if COMFY_ARCH == "minimax_h3" else 16)

    if DIFFUSION_FILE.startswith("checkpoints/") and "CheckpointLoaderSimple" in info:
        ckpt_choices = info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0]
        ckpt_name = _match_choice(DIFFUSION_FILE, ckpt_choices)
        steps = req.steps if req.steps > 0 else 25
        req_cfg = req.guidance_scale if req.guidance_scale > 0 else (req.cfg_scale or 0.0)
        cfg = req_cfg if req_cfg > 0 else 5.0
        return {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": req.prompt}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": req.negative_prompt or ""}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
            "5": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["2", 0],
                    "negative": ["3", 0],
                    "latent_image": ["4", 0],
                    "seed": seed,
                    "steps": steps,
                    "cfg": cfg,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                },
            },
            "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
            "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "colab_api"}},
        }

    unet_choices = info.get("UNETLoader", {}).get("input", {}).get("required", {}).get("unet_name", [[]])[0]
    clip_choices = info.get("CLIPLoader", {}).get("input", {}).get("required", {}).get("clip_name", [[]])[0]
    clip_types = info.get("CLIPLoader", {}).get("input", {}).get("required", {}).get("type", [[]])[0]
    vae_choices = info.get("VAELoader", {}).get("input", {}).get("required", {}).get("vae_name", [[]])[0]

    unet_name = _match_choice(DIFFUSION_FILE, unet_choices)
    clip_name = _match_choice(TEXT_ENCODER_FILE, clip_choices)
    vae_name = _match_choice(VAE_FILE, vae_choices)

    if COMFY_ARCH == "minimax_h3" and "MiniMaxH3ImageConditioning" in info:
        clip_type = "minimax" if "minimax" in clip_types else (clip_types[0] if clip_types else "stable_diffusion")
        cond_node = info["MiniMaxH3ImageConditioning"]
        cond_req = cond_node.get("input", {}).get("required", {})
        cond_opt = cond_node.get("input", {}).get("optional", {})
        cond_inputs = {}
        for k in list(cond_req) + list(cond_opt):
            if k == "clip":
                cond_inputs["clip"] = ["2", 0]
            elif k in {"prompt", "text"}:
                cond_inputs[k] = req.prompt
            elif k == "width":
                cond_inputs["width"] = w
            elif k == "height":
                cond_inputs["height"] = h
        outputs = [str(o).upper() for o in cond_node.get("output", [])]
        graph = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
            "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": clip_type, "device": "default"}},
            "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
            "5": {"class_type": "MiniMaxH3ImageConditioning", "inputs": cond_inputs},
            "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        }
        if "LATENT" in outputs:
            latent_ref = ["5", outputs.index("LATENT")]
        else:
            latent_node = "EmptySD3LatentImage" if "EmptySD3LatentImage" in info else "EmptyLatentImage"
            graph["4"] = {"class_type": latent_node, "inputs": {"width": w, "height": h, "batch_size": 1}}
            latent_ref = ["4", 0]
        steps = req.steps if req.steps > 0 else 6
        req_cfg = req.guidance_scale if req.guidance_scale > 0 else (req.cfg_scale or 0.0)
        cfg = req_cfg if req_cfg > 0 else 1.0
        graph["7"] = {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["5", 0],
                "negative": ["6", 0],
                "latent_image": latent_ref,
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        }
        graph["8"] = {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}}
        graph["9"] = {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "colab_api"}}
        return graph

    # Generic split-component UNET + CLIP + VAE graph (Qwen-Image, Flux, SD3, etc.)
    if COMFY_ARCH == "qwen_image" and "qwen_image" in clip_types:
        clip_type = "qwen_image"
    elif COMFY_ARCH == "flux" and "flux" in clip_types:
        clip_type = "flux"
    elif COMFY_ARCH == "sd3" and "sd3" in clip_types:
        clip_type = "sd3"
    else:
        clip_type = clip_types[0] if clip_types else "stable_diffusion"

    latent_node = "EmptySD3LatentImage" if "EmptySD3LatentImage" in info else "EmptyLatentImage"
    steps = req.steps if req.steps > 0 else (8 if "turbo" in DIFFUSION_FILE.lower() else 20)
    req_cfg = req.guidance_scale if req.guidance_scale > 0 else (req.cfg_scale or 0.0)
    cfg = req_cfg if req_cfg > 0 else (1.0 if "turbo" in DIFFUSION_FILE.lower() else 4.0)
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet_name, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": clip_name, "type": clip_type, "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": req.prompt}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": req.negative_prompt or ""}},
        "6": {"class_type": latent_node, "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["4", 0],
                "negative": ["5", 0],
                "latent_image": ["6", 0],
                "seed": seed,
                "steps": steps,
                "cfg": cfg,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "colab_api"}},
    }


@app.get("/health")
def health():
    with httpx.Client(timeout=10.0) as client:
        r = client.get(f"{COMFY_URL}/system_stats")
        r.raise_for_status()
    return {"status": "ok", "engine": "comfyui", "arch": COMFY_ARCH, "model": MODEL_REPO}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "active-model", "object": "model"}]}


@app.post("/v1/images/generations")
def generate(req: ImageReq):
    try:
        w, h = [int(x) for x in req.size.lower().split("x")]
    except Exception:
        w, h = 1024, 1024

    results = []
    with lock, httpx.Client(timeout=600.0) as client:
        info = _get_object_info(client)
        for i in range(max(1, min(req.n, 4))):
            seed = (req.seed + i) if req.seed >= 0 else random.randint(1, 2**31 - 1)
            graph = _build_prompt_graph(info, req, w, h, seed)
            resp = client.post(f"{COMFY_URL}/prompt", json={"prompt": graph})
            if resp.status_code >= 400:
                raise HTTPException(status_code=500, detail=f"ComfyUI rejected prompt: {resp.text[:1000]}")
            prompt_id = resp.json()["prompt_id"]

            deadline = time.monotonic() + 900.0
            images_meta = []
            while time.monotonic() < deadline:
                hist_r = client.get(f"{COMFY_URL}/history/{prompt_id}")
                hist_r.raise_for_status()
                hist = hist_r.json()
                if prompt_id in hist:
                    entry = hist[prompt_id]
                    status_obj = entry.get("status") or {}
                    if status_obj.get("status_str") == "error":
                        raise HTTPException(status_code=500, detail=f"ComfyUI execution error: {status_obj}")
                    for node_out in (entry.get("outputs") or {}).values():
                        if "images" in node_out:
                            images_meta.extend(node_out["images"])
                    if images_meta:
                        break
                time.sleep(0.75)
            if not images_meta:
                raise HTTPException(status_code=504, detail="ComfyUI generation timed out")

            img_info = images_meta[0]
            qs = urllib.parse.urlencode(
                {
                    "filename": img_info["filename"],
                    "subfolder": img_info.get("subfolder", ""),
                    "type": img_info.get("type", "output"),
                }
            )
            img_r = client.get(f"{COMFY_URL}/view?{qs}")
            img_r.raise_for_status()
            results.append({"b64_json": base64.b64encode(img_r.content).decode("ascii")})
    return {"created": int(time.time()), "data": results}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["PORT"]), log_level="warning")
PY

ts "Starting ComfyUI OpenAI Images API bridge on port ${TUNNEL_PORT}..."
COMFY_URL="http://127.0.0.1:${COMFY_PORT}" \
MODEL_REPO="${MODEL_REPO}" \
DIFFUSION_FILE="${DIFFUSION_FILE}" \
TEXT_ENCODER_FILE="${TEXT_ENCODER_FILE:-}" \
VAE_FILE="${VAE_FILE:-}" \
COMFY_ARCH="${COMFY_ARCH:-generic}" \
PORT="${TUNNEL_PORT}" \
nohup "${COMFY_VENV}/bin/python" /content/colab_media_server.py < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "${NEED_GIB:-}" "/health"
