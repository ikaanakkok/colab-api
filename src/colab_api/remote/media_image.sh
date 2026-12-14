#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab-image +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

MEDIA_VENV="/content/media-venv"
if ! "${MEDIA_VENV}/bin/python" -c 'import diffusers, transformers, accelerate, fastapi, uvicorn, hf_xet' >/dev/null 2>&1; then
  ts "Installing diffusers + FastAPI into ${MEDIA_VENV} (reusing Colab CUDA torch)..."
  command -v uv >/dev/null 2>&1 || pip install -q uv
  [[ -x "${MEDIA_VENV}/bin/python" ]] || uv venv -q --system-site-packages "${MEDIA_VENV}"
  uv pip install -q --python "${MEDIA_VENV}/bin/python" diffusers transformers accelerate safetensors sentencepiece protobuf hf_xet fastapi uvicorn
  vm_unshadow_torch "${MEDIA_VENV}"
fi

export HF_HOME="/content/hf-cache"
export HF_XET_HIGH_PERFORMANCE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${HF_HOME}"

cat > /content/colab_media_server.py <<'PY'
import base64, inspect, io, os, threading
import torch
import uvicorn
from diffusers import DiffusionPipeline
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_REPO = os.environ["MODEL_REPO"]
OFFLOAD = os.environ.get("USE_CPU_OFFLOAD", "0") == "1"

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

pipe = DiffusionPipeline.from_pretrained(MODEL_REPO, torch_dtype=torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16)
if OFFLOAD:
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cuda")

lock = threading.Lock()
CALL_SIG = inspect.signature(pipe.__call__)
app = FastAPI(title="colab-api Diffusers Image server")

class ImageReq(BaseModel):
    model: str = "active-model"
    prompt: str
    negative_prompt: str | None = None
    size: str = "1024x1024"
    steps: int = 0
    guidance_scale: float = 0.0
    cfg_scale: float | None = None
    seed: int = -1
    n: int = 1

@app.get("/health")
def health():
    return {"status": "ok", "engine": "diffusers", "model": MODEL_REPO}

@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "active-model", "object": "model"}]}

@app.post("/v1/images/generations")
def generate(req: ImageReq):
    try:
        w, h = [int(x) for x in req.size.lower().split("x")]
    except Exception:
        w, h = 1024, 1024
    gen = torch.Generator(device="cuda").manual_seed(req.seed) if req.seed >= 0 else None
    steps = req.steps if req.steps > 0 else 28
    kwargs = {"prompt": req.prompt}
    if "width" in CALL_SIG.parameters:
        kwargs["width"] = w
    if "height" in CALL_SIG.parameters:
        kwargs["height"] = h
    if "num_inference_steps" in CALL_SIG.parameters:
        kwargs["num_inference_steps"] = steps
    if "num_images_per_prompt" in CALL_SIG.parameters:
        kwargs["num_images_per_prompt"] = max(1, min(req.n, 4))
    eff_guidance = req.guidance_scale if req.guidance_scale > 0 else (req.cfg_scale or 0.0)
    if eff_guidance > 0 and "guidance_scale" in CALL_SIG.parameters:
        kwargs["guidance_scale"] = eff_guidance
    if req.negative_prompt and "negative_prompt" in CALL_SIG.parameters:
        kwargs["negative_prompt"] = req.negative_prompt
    if gen is not None and "generator" in CALL_SIG.parameters:
        kwargs["generator"] = gen
    with lock, torch.inference_mode():
        out = pipe(**kwargs)
    items = []
    for img in out.images:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        items.append({"b64_json": base64.b64encode(buf.getvalue()).decode("ascii")})
    return {"created": 0, "data": items}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["PORT"]), log_level="warning")
PY

vm_stop_backends "${TUNNEL_PORT}"
ts "Loading ${MODEL_REPO} into GPU..."
MODEL_REPO="${MODEL_REPO}" USE_CPU_OFFLOAD="${USE_CPU_OFFLOAD:-0}" PORT="${TUNNEL_PORT}" \
nohup "${MEDIA_VENV}/bin/python" /content/colab_media_server.py < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "${NEED_GIB:-}" "/health"
