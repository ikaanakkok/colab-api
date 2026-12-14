#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab-music +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

MEDIA_VENV="/content/media-venv"
IS_ACESTEP=0
if [[ "${MODEL_REPO,,}" == *ace-step* || "${MODEL_REPO,,}" == *acestep* ]]; then
  IS_ACESTEP=1
fi

vm_unshadow_torch "${MEDIA_VENV}"

if ! "${MEDIA_VENV}/bin/python" -c 'import torch, torchaudio, transformers, diffusers, soundfile, fastapi, uvicorn, hf_xet' >/dev/null 2>&1; then
  ts "Installing audio/music runtime into ${MEDIA_VENV} (reusing Colab CUDA torch)..."
  command -v uv >/dev/null 2>&1 || pip install -q uv
  [[ -x "${MEDIA_VENV}/bin/python" ]] || uv venv -q --system-site-packages "${MEDIA_VENV}"
  uv pip install -q --python "${MEDIA_VENV}/bin/python" diffusers transformers accelerate safetensors soundfile scipy hf_xet fastapi uvicorn
  vm_unshadow_torch "${MEDIA_VENV}"
fi

if [[ "${IS_ACESTEP}" == "1" ]] && ! "${MEDIA_VENV}/bin/python" -c 'import torch, torchaudio, acestep, librosa, cutlet; from py3langid.langid import LanguageIdentifier; assert hasattr(LanguageIdentifier, "from_pickled_model")' >/dev/null 2>&1; then
  ts "Installing ACE-Step pipeline into ${MEDIA_VENV}..."
  uv pip install -q --python "${MEDIA_VENV}/bin/python" loguru "py3langid==0.3.0" pypinyin "hangul-romanize==0.1.0" num2words spacy matplotlib librosa cutlet "fugashi[unidic-lite]"
  uv pip install -q --python "${MEDIA_VENV}/bin/python" --no-deps "git+https://github.com/ace-step/ACE-Step.git"
  vm_unshadow_torch "${MEDIA_VENV}"
fi

export HF_HOME="/content/hf-cache"
export HF_XET_HIGH_PERFORMANCE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "${HF_HOME}"

cat > /content/colab_media_server.py <<'PY'
import base64
import inspect
import io
import os
import tempfile
import threading
import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_REPO = os.environ["MODEL_REPO"]
OFFLOAD = os.environ.get("USE_CPU_OFFLOAD", "0") == "1"
USE_BF16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
DTYPE = torch.bfloat16 if USE_BF16 else torch.float16

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

mode = "transformers"
pipe = None

if "ace-step" in MODEL_REPO.lower() or "acestep" in MODEL_REPO.lower():
    from acestep.pipeline_ace_step import ACEStepPipeline

    ckpt_dir = os.path.join(os.environ.get("HF_HOME", "/content/hf-cache"), "acestep")
    os.makedirs(ckpt_dir, exist_ok=True)
    sig = inspect.signature(ACEStepPipeline.__init__)
    init_kw = {}
    if "checkpoint_dir" in sig.parameters:
        init_kw["checkpoint_dir"] = ckpt_dir
    if "dtype" in sig.parameters:
        init_kw["dtype"] = "bfloat16" if USE_BF16 else "float32"
    if "cpu_offload" in sig.parameters:
        init_kw["cpu_offload"] = OFFLOAD or (not USE_BF16)
    if "torch_compile" in sig.parameters:
        init_kw["torch_compile"] = False
    pipe = ACEStepPipeline(**init_kw)
    if hasattr(pipe, "load_checkpoint"):
        pipe.load_checkpoint(ckpt_dir)
    mode = "acestep"
else:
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
    lyrics: str = "[instrumental]"
    duration: float = 15.0
    steps: int = 27
    guidance_scale: float | None = None
    seed: int = -1


@app.get("/health")
def health():
    return {"status": "ok", "engine": mode, "model": MODEL_REPO}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "active-model", "object": "model"}]}


@app.post("/v1/audio/generations")
def generate(req: MusicReq):
    with lock, torch.inference_mode():
        if mode == "acestep":
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                out_wav = tf.name
            call_sig = inspect.signature(pipe.__call__)
            kw = {}
            if "prompt" in call_sig.parameters:
                kw["prompt"] = req.prompt
            if "lyrics" in call_sig.parameters:
                kw["lyrics"] = req.lyrics or "[instrumental]"
            if "audio_duration" in call_sig.parameters:
                kw["audio_duration"] = float(req.duration or 15.0)
            if "infer_step" in call_sig.parameters:
                kw["infer_step"] = int(req.steps or 27)
            if "guidance_scale" in call_sig.parameters:
                kw["guidance_scale"] = float(req.guidance_scale) if (req.guidance_scale is not None and req.guidance_scale > 0) else 15.0
            if "manual_seeds" in call_sig.parameters and req.seed >= 0:
                kw["manual_seeds"] = str(req.seed)
            if "save_path" in call_sig.parameters:
                kw["save_path"] = out_wav
            res = pipe(**kw)
            wav_path = out_wav
            if not (os.path.exists(wav_path) and os.path.getsize(wav_path) > 0):
                if isinstance(res, (list, tuple)) and res and isinstance(res[0], str) and os.path.exists(res[0]):
                    wav_path = res[0]
            data_bytes = open(wav_path, "rb").read()
            if os.path.exists(out_wav):
                os.unlink(out_wav)
            arr, sr = sf.read(io.BytesIO(data_bytes))
            buf = io.BytesIO()
            sf.write(buf, arr, int(sr), format="WAV")
            return {"format": "wav", "sample_rate": int(sr), "b64_audio": base64.b64encode(buf.getvalue()).decode("ascii")}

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
