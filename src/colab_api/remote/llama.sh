#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

# ---------- 1) Parallel prebuilt llama-server download + hf-venv preparation ----------
LLAMA_BIN_DIR=/content/llama-bin
SERVER_BIN=""
SERVER_LD_PATH="${LD_LIBRARY_PATH:-}"

prebuilt_ok() {
  [[ -x "${LLAMA_BIN_DIR}/llama-server" ]] && "${LLAMA_BIN_DIR}/llama-server" --list-devices 2>/dev/null | grep -q 'CUDA0'
}

fetch_llama_prebuilt() {
  if command -v nvidia-smi >/dev/null 2>&1 && [[ -n "${LLAMA_CPP_TAG}" ]]; then
    if prebuilt_ok; then
      ts "Reusing prebuilt llama.cpp in ${LLAMA_BIN_DIR}."
      return 0
    fi
    ts "Downloading prebuilt llama.cpp ${LLAMA_CPP_TAG} (CUDA ${LLAMA_CPP_CUDA})..."
    local rel="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_CPP_TAG}"
    local tmp_dir="${LLAMA_BIN_DIR}.tmp"
    rm -rf "${tmp_dir}"
    mkdir -p "${tmp_dir}"
    if curl -fsSL "${rel}/llama-${LLAMA_CPP_TAG}-bin-ubuntu-cuda-${LLAMA_CPP_CUDA}-x64.tar.gz" | tar -xz -C "${tmp_dir}" --strip-components=1 \
       && curl -fsSL "${rel}/cudart-llama-${LLAMA_CPP_TAG}-bin-ubuntu-cuda-${LLAMA_CPP_CUDA}-x64.tar.gz" | tar -xz -C "${tmp_dir}" --strip-components=1; then
      rm -rf "${LLAMA_BIN_DIR}"
      mv "${tmp_dir}" "${LLAMA_BIN_DIR}"
    else
      ts "WARN: prebuilt download failed."
      rm -rf "${tmp_dir}"
    fi
  fi
}

fetch_llama_prebuilt &
PID_BIN=$!
vm_ensure_hf_venv &
PID_VENV=$!
wait "${PID_BIN}" || true
wait "${PID_VENV}"

if prebuilt_ok; then
  SERVER_BIN="${LLAMA_BIN_DIR}/llama-server"
  ts "Prebuilt llama-server ready ($("${SERVER_BIN}" --list-devices 2>/dev/null | grep CUDA0 | sed 's/^ *//'))."
else
  ts "WARN: prebuilt llama-server unusable; checking cache or building from source..."
  if mountpoint -q /content/drive 2>/dev/null && [[ -d /content/drive/MyDrive ]]; then
    LLAMA_CACHE_BASE="${DRIVE_MODEL_DIR}/llama-cpp/cache"
  else
    LLAMA_CACHE_BASE="/content/llama-cpp-cache"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.' | tr -d '[:space:]')"
    CACHE_BIN="${LLAMA_CACHE_BASE}/llama-server-sm${CUDA_ARCH}"
    CMAKE_CUDA_FLAGS="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}"
  else
    CUDA_ARCH="cpu"
    CACHE_BIN="${LLAMA_CACHE_BASE}/llama-server-cpu"
    CMAKE_CUDA_FLAGS=""
  fi
  if [[ -f "${CACHE_BIN}" ]]; then
    cp -f "${CACHE_BIN}" /content/llama-server
  else
    LOCAL_SRC="/content/llama-src"
    LOCAL_BUILD="/content/llama-build-${CUDA_ARCH}"
    rm -rf "${LOCAL_BUILD}" "${LOCAL_SRC}"
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${LOCAL_SRC}"
    CMAKE_GEN=""
    command -v ninja >/dev/null 2>&1 && CMAKE_GEN="-G Ninja"
    cmake -S "${LOCAL_SRC}" -B "${LOCAL_BUILD}" ${CMAKE_GEN} ${CMAKE_CUDA_FLAGS} -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
    cmake --build "${LOCAL_BUILD}" --target llama-server -j"$(nproc)"
    mkdir -p "${LLAMA_CACHE_BASE}"
    cp -f "${LOCAL_BUILD}/bin/llama-server" "${CACHE_BIN}.tmp"
    mv -f "${CACHE_BIN}.tmp" "${CACHE_BIN}"
    cp -f "${LOCAL_BUILD}/bin/llama-server" /content/llama-server
    rm -rf "${LOCAL_BUILD}" "${LOCAL_SRC}"
  fi
  chmod +x /content/llama-server
  SERVER_BIN="/content/llama-server"
  SERVER_LD_PATH="/content:${LD_LIBRARY_PATH:-}"
fi

# ---------- 2) Download model shards + 16-bit n-gram in minimal HF calls ----------
export HF_XET_HIGH_PERFORMANCE=1
DEST="${LOCAL_MODEL_ROOT}/custom/${MODEL_SLUG}"
mkdir -p "${DEST}"
MODEL_PATH="${DEST}/${FIRST_FILE}"
NGRAM_PATH=""
if [[ -n "${NGRAM_FILE:-}" ]]; then
  NGRAM_PATH="${DEST}/${NGRAM_FILE}"
fi

MISSING_SAME_REPO=()
for f in ${MODEL_FILES}; do
  [[ -f "${DEST}/${f}" ]] || MISSING_SAME_REPO+=("${f}")
done
if [[ -n "${NGRAM_PATH}" && "${NGRAM_REPO:-}" == "${MODEL_REPO}" && ! -f "${NGRAM_PATH}" ]]; then
  MISSING_SAME_REPO+=("${NGRAM_FILE}")
fi

if [[ ${#MISSING_SAME_REPO[@]} -gt 0 ]]; then
  ts "Downloading ${MODEL_REPO} (${WEIGHTS_GIB} GiB) to local SSD..."
  hf_dl "${MODEL_REPO}" "${MODEL_REV}" "${DEST}" "${MISSING_SAME_REPO[@]}"
fi
if [[ -n "${NGRAM_PATH}" && "${NGRAM_REPO:-}" != "${MODEL_REPO}" && ! -f "${NGRAM_PATH}" ]]; then
  ts "Downloading 16-bit n-gram table ${NGRAM_REPO} (${NGRAM_FILE})..."
  hf_dl "${NGRAM_REPO}" "${NGRAM_REV}" "${DEST}" "${NGRAM_FILE}"
fi

[[ -f "${MODEL_PATH}" ]] || { echo "[colab] ERROR: model file not found: '${MODEL_PATH}'" >&2; exit 1; }

if [[ "${MODEL_PATH}" == *-00001-of-00002.gguf && -n "${NGRAM_PATH}" ]]; then
  SECOND="${MODEL_PATH%-00001-of-00002.gguf}-00002-of-00002.gguf"
  if [[ ! -e "${SECOND}" ]]; then
    [[ -f "${NGRAM_PATH}" ]] || { echo "[colab] ERROR: n-gram table missing: '${NGRAM_PATH}'" >&2; exit 1; }
    ln -sf "${NGRAM_PATH}" "${SECOND}"
    ts "Linked n-gram table as split 2/2 ($(basename "${SECOND}"))."
  fi
fi

DRAFT_ARG=()
if [[ -n "${DRAFT_REPO:-}" && -n "${DRAFT_FILE:-}" ]]; then
  DRAFT_DEST="${DEST}/draft"
  mkdir -p "${DRAFT_DEST}"
  if [[ ! -f "${DRAFT_DEST}/${DRAFT_FILE}" ]]; then
    ts "Downloading draft model ${DRAFT_REPO}/${DRAFT_FILE}..."
    hf_dl "${DRAFT_REPO}" "${DRAFT_REV:-main}" "${DRAFT_DEST}" "${DRAFT_FILE}"
  fi
  DRAFT_ARG=(--model-draft "${DRAFT_DEST}/${DRAFT_FILE}" --draft-max 16)
fi

# ---------- 3) Start llama-server ----------
vm_stop_backends "${TUNNEL_PORT}"

CMD=(
  "${SERVER_BIN}"
  -m "${MODEL_PATH}"
  --host 127.0.0.1 --port "${TUNNEL_PORT}"
  -ngl "${NGL}" -c "${CTX_SIZE}"
  -fa "${FLASH_ATTN}"
  -ctk "${LLAMA_CTK}" -ctv "${LLAMA_CTV}"
  -b "${BATCH_SIZE}" -ub "${UBATCH_SIZE}" -np "${PARALLEL_SLOTS}"
  --cache-reuse "${CACHE_REUSE}"
  --jinja --alias "${SERVED_ALIAS}"
)

if [[ "${CPU_MOE:-none}" == "all" ]]; then
  CMD+=(--cpu-moe)
elif [[ "${CPU_MOE:-none}" != "none" && "${CPU_MOE:-none}" != "" ]]; then
  CMD+=(--n-cpu-moe "${CPU_MOE}")
fi

if [[ "${USE_NO_MMAP:-0}" == "1" ]] && "${SERVER_BIN}" --help 2>&1 | grep -q -- '--no-mmap'; then
  CMD+=(--no-mmap)
fi

if [[ ${#DRAFT_ARG[@]} -gt 0 ]]; then
  CMD+=("${DRAFT_ARG[@]}")
fi

if [[ -n "${EXTRA_BACKEND_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_BACKEND_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

ts "Starting llama-server (NGL=${NGL}, CTX=${CTX_SIZE}, KV=${LLAMA_CTK}/${LLAMA_CTV}, CPU_MOE=${CPU_MOE:-none})..."
CUDA_CACHE_MAXSIZE=4294967296 CUDA_CACHE_PATH=/content/.nv-compute-cache \
LD_LIBRARY_PATH="${SERVER_LD_PATH}" \
nohup "${CMD[@]}" < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "${NEED_GIB:-}" "/v1/models"
