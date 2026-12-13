#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab-music +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

MEDIA_VENV="/content/media-venv"
if ! "${MEDIA_VENV}/bin/python" -c 'import transformers, diffusers, soundfile, fastapi, uvicorn' >/dev/null 2>&1; then
  ts "Installing audio/music runtime into ${MEDIA_VENV}..."
  command -v uv >/dev/null 2>&1 || pip install -q uv
  rm -rf "${MEDIA_VENV}"
  uv venv -q --system-site-packages "${MEDIA_VENV}"
  uv pip install -q --python "${MEDIA_VENV}/bin/python" diffusers transformers accelerate safetensors soundfile scipy fastapi uvicorn
fi

export HF_HOME="/content/hf-cache"
mkdir -p "${HF_HOME}"

cat > /content/colab_media_server.py <<'PY'
import base64, io, os, threading
import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_REPO = os.environ["MODEL_REPO"]
OFFLOAD = os.environ.get("USE_CPU_OFFLOAD", "0") == "1"

mode = "transformers"
pipe = None
try:
    from diffusers import DiffusionPipeline
    pipe = DiffusionPipeline.from_pretrained(MODEL_REPO, torch_dtype=torch.float16)
    if OFFLOAD and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    mode = "diffusers"
except Exception:
    from transformers import pipeline as hf_pipeline
    pipe = hf_pipeline("text-to-audio", model=MODEL_REPO, device=0 if torch.cuda.is_available() else -1)
    mode = "transformers"

lock = threading.Lock()
app = FastAPI(title="colab-api Music server")

class MusicReq(BaseModel):
    prompt: str
    duration: float = 15.0
    steps: int = 27
    seed: int = -1

@app.get("/health")
def health():
    return {"status": "ok", "engine": mode, "model": MODEL_REPO}

@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "active-model", "object": "model"}]}

@app.post("/v1/audio/generations")
def generate(req: MusicReq):
    with lock:
        if mode == "diffusers":
            kwargs = {"prompt": req.prompt, "num_inference_steps": req.steps}
            if req.duration:
                kwargs["audio_length_in_s"] = req.duration
            out = pipe(**kwargs)
            audio = out.audios[0]
            sr = getattr(pipe, "sampling_rate", 44100)
        else:
            out = pipe(req.prompt, forward_params={"do_sample": True})
            audio = out["audio"]
            sr = out["sampling_rate"]
    arr = np.asarray(audio)
    if arr.ndim > 1 and arr.shape[0] <= 2 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    buf = io.BytesIO()
    sf.write(buf, arr, int(sr), format="WAV")
    return {"format": "wav", "sample_rate": int(sr), "b64_audio": base64.b64encode(buf.getvalue()).decode("ascii")}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["PORT"]), log_level="warning")
PY

vm_stop_backends "${TUNNEL_PORT}"
ts "Loading music model ${MODEL_REPO}..."
MODEL_REPO="${MODEL_REPO}" USE_CPU_OFFLOAD="${USE_CPU_OFFLOAD:-0}" PORT="${TUNNEL_PORT}" \
nohup "${MEDIA_VENV}/bin/python" /content/colab_media_server.py < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "${NEED_GIB:-}" "/health"
