#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab-video +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

MEDIA_VENV="/content/media-venv"
if ! "${MEDIA_VENV}/bin/python" -c 'import diffusers, transformers, sentencepiece, imageio, fastapi, uvicorn, hf_xet' >/dev/null 2>&1; then
  ts "Installing video runtime (diffusers + imageio-ffmpeg) into ${MEDIA_VENV}..."
  command -v uv >/dev/null 2>&1 || pip install -q uv
  [[ -x "${MEDIA_VENV}/bin/python" ]] || uv venv -q --system-site-packages "${MEDIA_VENV}"
  uv pip install -q --python "${MEDIA_VENV}/bin/python" diffusers transformers accelerate safetensors sentencepiece protobuf "imageio[ffmpeg]" ftfy hf_xet fastapi uvicorn
  vm_unshadow_torch "${MEDIA_VENV}"
fi

export HF_HOME="/content/hf-cache"
export HF_XET_HIGH_PERFORMANCE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${HF_HOME}"

cat > /content/colab_media_server.py <<'PY'
import base64
import inspect
import os
import tempfile
import threading
import uuid
import torch
import uvicorn
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_REPO = os.environ["MODEL_REPO"]
OFFLOAD = os.environ.get("USE_CPU_OFFLOAD", "1") == "1"
DTYPE = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

is_wan = "wan" in MODEL_REPO.lower()
if is_wan:
    try:
        from diffusers import AutoencoderKLWan, WanPipeline

        vae = AutoencoderKLWan.from_pretrained(MODEL_REPO, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(MODEL_REPO, vae=vae, torch_dtype=DTYPE)
    except Exception:
        pipe = DiffusionPipeline.from_pretrained(MODEL_REPO, torch_dtype=DTYPE)
else:
    pipe = DiffusionPipeline.from_pretrained(MODEL_REPO, torch_dtype=DTYPE)

if hasattr(pipe, "vae"):
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
if OFFLOAD and hasattr(pipe, "enable_model_cpu_offload"):
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cuda")

CALL_SIG = inspect.signature(pipe.__call__)
lock = threading.Lock()
jobs: dict[str, dict] = {}
app = FastAPI(title="colab-api Video server")


class VideoReq(BaseModel):
    prompt: str
    negative_prompt: str = ""
    width: int = 832
    height: int = 480
    num_frames: int = 49
    fps: int = 16
    steps: int = 30
    guidance_scale: float | None = None
    seed: int = -1


def _run_job(jid: str, req: VideoReq) -> None:
    jobs[jid]["status"] = "running"
    try:
        gen = torch.Generator(device="cuda").manual_seed(req.seed) if req.seed >= 0 else None
        num_frames = req.num_frames
        if is_wan:
            num_frames = max(5, ((max(1, num_frames) - 1) // 4) * 4 + 1)
        kwargs = {
            "prompt": req.prompt,
            "width": req.width,
            "height": req.height,
            "num_frames": num_frames,
            "num_inference_steps": req.steps,
        }
        if "guidance_scale" in CALL_SIG.parameters:
            kwargs["guidance_scale"] = float(req.guidance_scale) if (req.guidance_scale is not None and req.guidance_scale > 0) else 5.0
        if req.negative_prompt and "negative_prompt" in CALL_SIG.parameters:
            kwargs["negative_prompt"] = req.negative_prompt
        if gen is not None and "generator" in CALL_SIG.parameters:
            kwargs["generator"] = gen
        with lock, torch.inference_mode():
            out = pipe(**kwargs)
        frames = out.frames[0]
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            out_path = tf.name
        export_to_video(frames, out_path, fps=req.fps)
        with open(out_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("ascii")
        os.unlink(out_path)
        jobs[jid]["status"] = "completed"
        jobs[jid]["b64_video"] = b64
    except Exception as exc:
        jobs[jid]["status"] = "failed"
        jobs[jid]["error"] = str(exc)


@app.get("/health")
def health():
    return {"status": "ok", "engine": "video", "model": MODEL_REPO}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "active-model", "object": "model"}]}


@app.post("/v1/videos/generations")
def create_job(req: VideoReq):
    jid = f"vid_{uuid.uuid4().hex[:12]}"
    jobs[jid] = {"id": jid, "status": "queued", "b64_video": None, "error": None}
    threading.Thread(target=_run_job, args=(jid, req), daemon=True).start()
    return {"id": jid, "status": "queued"}


@app.get("/v1/videos/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["PORT"]), log_level="warning")
PY

vm_stop_backends "${TUNNEL_PORT}"
ts "Loading video model ${MODEL_REPO}..."
MODEL_REPO="${MODEL_REPO}" USE_CPU_OFFLOAD="${USE_CPU_OFFLOAD:-1}" PORT="${TUNNEL_PORT}" \
nohup "${MEDIA_VENV}/bin/python" /content/colab_media_server.py < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "${NEED_GIB:-}" "/health"
