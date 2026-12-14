#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab-sdcpp +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

SD_BIN_DIR="/content/sdcpp-bin"
SD_REPO_DIR="/content/sdcpp-src"
SD_VENV="/content/media-venv"

sdcpp_runnable() {
  local dir="$1"
  [[ -x "${dir}/sd-cli" ]] && LD_LIBRARY_PATH="${dir}:${LD_LIBRARY_PATH:-}" "${dir}/sd-cli" --help >/dev/null 2>&1
}

ensure_sdcpp_bin() {
  if sdcpp_runnable "${SD_BIN_DIR}"; then
    ts "Reusing stable-diffusion.cpp binary."
    return 0
  fi
  if [[ -n "${SDCPP_PREBUILT_URL:-}" ]]; then
    ts "Downloading prebuilt CUDA sd-cli..."
    rm -rf "${SD_BIN_DIR}.tmp"
    mkdir -p "${SD_BIN_DIR}.tmp"
    if curl -fsSL "${SDCPP_PREBUILT_URL}" | tar -xz -C "${SD_BIN_DIR}.tmp" && [[ -x "${SD_BIN_DIR}.tmp/sd-cli" ]]; then
      if ! sdcpp_runnable "${SD_BIN_DIR}.tmp" && ldd "${SD_BIN_DIR}.tmp/sd-cli" 2>/dev/null | grep -qE 'libcu(dart|blas|blasLt)\.so\.12.*not found'; then
        ts "Fetching CUDA 12.8 runtime libraries for prebuilt sd-cli..."
        local cudart_tag="${LLAMA_CPP_TAG:-b13171}"
        local cudart_url="https://github.com/ggml-org/llama.cpp/releases/download/${cudart_tag}/cudart-llama-${cudart_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"
        curl -fsSL "${cudart_url}" | tar -xz -C "${SD_BIN_DIR}.tmp" --strip-components=1 || true
        find "${SD_BIN_DIR}.tmp" -mindepth 2 -type f -name '*.so*' -exec cp -Pn {} "${SD_BIN_DIR}.tmp/" \; 2>/dev/null || true
      fi
      if sdcpp_runnable "${SD_BIN_DIR}.tmp"; then
        rm -rf "${SD_BIN_DIR}"
        mv "${SD_BIN_DIR}.tmp" "${SD_BIN_DIR}"
        ts "Prebuilt CUDA sd-cli ready."
        return 0
      fi
    fi
    rm -rf "${SD_BIN_DIR}.tmp"
    ts "WARN: prebuilt sd-cli unavailable; falling back to source CUDA build."
  fi
  ts "Building stable-diffusion.cpp with CUDA support..."
  CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.' | tr -d '[:space:]')"
  rm -rf "${SD_REPO_DIR}" "${SD_BIN_DIR}.build"
  git clone --depth 1 --recursive https://github.com/leejet/stable-diffusion.cpp.git "${SD_REPO_DIR}"
  CMAKE_GEN=""
  command -v ninja >/dev/null 2>&1 && CMAKE_GEN="-G Ninja"
  cmake -S "${SD_REPO_DIR}" -B "${SD_BIN_DIR}.build" ${CMAKE_GEN} \
    -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}"
  cmake --build "${SD_BIN_DIR}.build" --target sd-cli -j"$(nproc)"
  mkdir -p "${SD_BIN_DIR}"
  cp -f "${SD_BIN_DIR}.build/bin/sd-cli" "${SD_BIN_DIR}/sd-cli"
  chmod +x "${SD_BIN_DIR}/sd-cli"
  rm -rf "${SD_BIN_DIR}.build" "${SD_REPO_DIR}"
}

ensure_media_venv() {
  if "${SD_VENV}/bin/python" -c 'import fastapi, uvicorn' >/dev/null 2>&1; then
    return 0
  fi
  ts "Installing FastAPI server deps into ${SD_VENV}..."
  command -v uv >/dev/null 2>&1 || pip install -q uv
  [[ -x "${SD_VENV}/bin/python" ]] || uv venv -q --system-site-packages "${SD_VENV}"
  uv pip install -q --python "${SD_VENV}/bin/python" fastapi uvicorn
}

ensure_sdcpp_bin &
P1=$!
vm_ensure_hf_venv &
P2=$!
ensure_media_venv &
P3=$!
wait "${P1}" "${P2}" "${P3}"

export HF_XET_HIGH_PERFORMANCE=1
DEST="${LOCAL_MODEL_ROOT}/image/${MODEL_SLUG}"
mkdir -p "${DEST}"

SAME_REPO_DL=()
for f in ${MODEL_FILES}; do
  [[ -f "${DEST}/${f}" ]] || SAME_REPO_DL+=("${f}")
done
if [[ -n "${VAE_FILE:-}" && "${VAE_REPO:-}" == "${MODEL_REPO}" && ! -f "${DEST}/${VAE_FILE}" ]]; then
  SAME_REPO_DL+=("${VAE_FILE}")
fi
if [[ ${#SAME_REPO_DL[@]} -gt 0 ]]; then
  ts "Downloading diffusion model ${MODEL_REPO}..."
  hf_dl "${MODEL_REPO}" "${MODEL_REV}" "${DEST}" "${SAME_REPO_DL[@]}"
fi

if [[ -n "${LLM_FILE:-}" && -n "${LLM_REPO:-}" ]]; then
  LLM_DEST="${DEST}/llm"
  mkdir -p "${LLM_DEST}"
  if [[ ! -f "${LLM_DEST}/${LLM_FILE}" ]]; then
    ts "Downloading text encoder ${LLM_REPO}/${LLM_FILE}..."
    hf_dl "${LLM_REPO}" "${LLM_REV:-main}" "${LLM_DEST}" "${LLM_FILE}"
  fi
  LLM_PATH="${LLM_DEST}/${LLM_FILE}"
else
  LLM_PATH=""
fi

VAE_PATH=""
if [[ -n "${VAE_FILE:-}" && -n "${VAE_REPO:-}" ]]; then
  if [[ "${VAE_REPO}" == "${MODEL_REPO}" ]]; then
    VAE_PATH="${DEST}/${VAE_FILE}"
  else
    VAE_DEST="${DEST}/vae"
    mkdir -p "${VAE_DEST}"
    [[ -f "${VAE_DEST}/${VAE_FILE}" ]] || hf_dl "${VAE_REPO}" "${VAE_REV:-main}" "${VAE_DEST}" "${VAE_FILE}"
    VAE_PATH="${VAE_DEST}/${VAE_FILE}"
  fi
fi

cat > /content/colab_media_server.py <<'PY'
import base64, os, subprocess, tempfile
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

SD_CLI = os.environ["SD_CLI"]
DIFFUSION_MODEL = os.environ["DIFFUSION_MODEL"]
LLM_PATH = os.environ.get("LLM_PATH", "")
VAE_PATH = os.environ.get("VAE_PATH", "")
OFFLOAD = os.environ.get("USE_CPU_OFFLOAD", "0") == "1"

app = FastAPI(title="colab-api sdcpp server")

class ImageGenReq(BaseModel):
    model: str = "active-model"
    prompt: str
    negative_prompt: str = ""
    size: str = "1024x1024"
    steps: int = 0
    cfg_scale: float = 2.5
    guidance_scale: float | None = None
    seed: int = -1
    n: int = 1

@app.get("/health")
def health():
    return {"status": "ok", "engine": "sdcpp", "model": os.path.basename(DIFFUSION_MODEL)}

@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "active-model", "object": "model"}]}

@app.post("/v1/images/generations")
def generate(req: ImageGenReq):
    try:
        w, h = [int(x) for x in req.size.lower().split("x")]
    except Exception:
        w, h = 1024, 1024
    is_qwen_turbo = "qwen-image-2.1-turbo" in DIFFUSION_MODEL.lower()
    steps = req.steps if req.steps > 0 else (8 if is_qwen_turbo else 20)
    results = []
    for i in range(max(1, min(req.n, 4))):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            out_path = tf.name
        cmd = [SD_CLI, "--diffusion-model", DIFFUSION_MODEL, "-p", req.prompt, "-W", str(w), "-H", str(h),
               "--steps", str(steps), "--sampling-method", "euler", "-o", out_path]
        if is_qwen_turbo:
            cmd += ["--cfg-scale", "1.0", "--diffusion-fa", "--sigmas", "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"]
        else:
            eff_cfg = req.guidance_scale if (req.guidance_scale is not None and req.guidance_scale > 0) else req.cfg_scale
            cmd += ["--cfg-scale", str(eff_cfg)]
        if req.negative_prompt:
            cmd += ["-n", req.negative_prompt]
        if req.seed >= 0:
            cmd += ["-s", str(req.seed + i)]
        if LLM_PATH:
            cmd += ["--llm", LLM_PATH]
        if VAE_PATH:
            cmd += ["--vae", VAE_PATH]
        if OFFLOAD:
            cmd += ["--offload-to-cpu"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not os.path.exists(out_path):
            raise HTTPException(status_code=500, detail=proc.stderr[-500:] or "sd-cli failed")
        with open(out_path, "rb") as fh:
            b64 = base64.b64encode(fh.read()).decode("ascii")
        os.unlink(out_path)
        results.append({"b64_json": b64})
    return {"created": 0, "data": results}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["PORT"]), log_level="warning")
PY

vm_stop_backends "${TUNNEL_PORT}"
ts "Starting stable-diffusion.cpp OpenAI Images API server on port ${TUNNEL_PORT}..."
LD_LIBRARY_PATH="${SD_BIN_DIR}:${LD_LIBRARY_PATH:-}" \
SD_CLI="${SD_BIN_DIR}/sd-cli" \
DIFFUSION_MODEL="${DEST}/${FIRST_FILE}" \
LLM_PATH="${LLM_PATH}" \
VAE_PATH="${VAE_PATH}" \
USE_CPU_OFFLOAD="${USE_CPU_OFFLOAD:-0}" \
PORT="${TUNNEL_PORT}" \
nohup "${SD_VENV}/bin/python" /content/colab_media_server.py < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "" "/health"
