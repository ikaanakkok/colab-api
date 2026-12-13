#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab-tpu +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

export HF_HOME="/content/hf-cache"
mkdir -p "${HF_HOME}"

if ! python3 -c "import vllm" 2>/dev/null; then
  ts "Installing vLLM TPU..."
  pip install -q vllm-tpu || pip install -q vllm
fi

vm_stop_backends "${TUNNEL_PORT}"
ts "Starting vLLM TPU server (${TPU_MODEL_ID}, CTX=${CTX_SIZE}, KV=${TPU_KV_CACHE_DTYPE:-auto})..."
VLLM_ARGS=(
  vllm serve "${TPU_MODEL_ID}"
  --host 127.0.0.1 --port "${TUNNEL_PORT}"
  --max-model-len "${CTX_SIZE}"
  --served-model-name "${SERVED_ALIAS}"
)
if [[ -n "${TPU_KV_CACHE_DTYPE:-}" && "${TPU_KV_CACHE_DTYPE}" != "auto" ]]; then
  VLLM_ARGS+=(--kv-cache-dtype "${TPU_KV_CACHE_DTYPE}")
fi
nohup "${VLLM_ARGS[@]}" \
  < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "" "/v1/models"
