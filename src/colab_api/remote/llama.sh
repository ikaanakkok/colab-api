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

# ---------- 2) Download model shards, 16-bit n-gram, and optional addons ----------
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
if [[ -n "${MMPROJ_FILE:-}" && "${MMPROJ_REPO:-}" == "${MODEL_REPO}" && "${MMPROJ_REV:-${MODEL_REV}}" == "${MODEL_REV}" && ! -f "${DEST}/${MMPROJ_FILE}" ]]; then
  MISSING_SAME_REPO+=("${MMPROJ_FILE}")
fi
if [[ -n "${DRAFT_FILE:-}" && "${DRAFT_REPO:-}" == "${MODEL_REPO}" && "${DRAFT_REV:-${MODEL_REV}}" == "${MODEL_REV}" && ! -f "${DEST}/${DRAFT_FILE}" ]]; then
  MISSING_SAME_REPO+=("${DRAFT_FILE}")
fi
if [[ -n "${CHAT_TEMPLATE_FILE:-}" && "${CHAT_TEMPLATE_REPO:-}" == "${MODEL_REPO}" && "${CHAT_TEMPLATE_REV:-${MODEL_REV}}" == "${MODEL_REV}" && ! -f "${DEST}/${CHAT_TEMPLATE_FILE}" ]]; then
  MISSING_SAME_REPO+=("${CHAT_TEMPLATE_FILE}")
fi

if [[ -n "${CVEC_SPECS:-}" ]]; then
  while IFS='|' read -r _r _rev _f; do
    [[ -n "${_f:-}" ]] || continue
    if [[ "${_r}" == "${MODEL_REPO}" && "${_rev:-${MODEL_REV}}" == "${MODEL_REV}" && ! -f "${DEST}/${_f}" ]]; then
      MISSING_SAME_REPO+=("${_f}")
    fi
  done <<< "${CVEC_SPECS}"
fi

if [[ -n "${LORA_SPECS:-}" ]]; then
  while IFS='|' read -r _r _rev _f; do
    [[ -n "${_f:-}" ]] || continue
    if [[ "${_r}" == "${MODEL_REPO}" && "${_rev:-${MODEL_REV}}" == "${MODEL_REV}" && ! -f "${DEST}/${_f}" ]]; then
      MISSING_SAME_REPO+=("${_f}")
    fi
  done <<< "${LORA_SPECS}"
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

MMPROJ_PATH=""
if [[ -n "${MMPROJ_REPO:-}" && -n "${MMPROJ_FILE:-}" ]]; then
  if [[ "${MMPROJ_REPO}" == "${MODEL_REPO}" && "${MMPROJ_REV:-${MODEL_REV}}" == "${MODEL_REV}" ]]; then
    MMPROJ_PATH="${DEST}/${MMPROJ_FILE}"
  else
    MMPROJ_DEST="${DEST}/addons/mmproj"
    mkdir -p "${MMPROJ_DEST}"
    if [[ ! -f "${MMPROJ_DEST}/${MMPROJ_FILE}" ]]; then
      ts "Downloading mmproj ${MMPROJ_REPO}/${MMPROJ_FILE}..."
      hf_dl "${MMPROJ_REPO}" "${MMPROJ_REV:-main}" "${MMPROJ_DEST}" "${MMPROJ_FILE}"
    fi
    MMPROJ_PATH="${MMPROJ_DEST}/${MMPROJ_FILE}"
  fi
fi

DRAFT_PATH=""
if [[ -n "${DRAFT_REPO:-}" && -n "${DRAFT_FILE:-}" ]]; then
  if [[ "${DRAFT_REPO}" == "${MODEL_REPO}" && "${DRAFT_REV:-${MODEL_REV}}" == "${MODEL_REV}" ]]; then
    DRAFT_PATH="${DEST}/${DRAFT_FILE}"
  else
    DRAFT_DEST="${DEST}/addons/draft"
    mkdir -p "${DRAFT_DEST}"
    if [[ ! -f "${DRAFT_DEST}/${DRAFT_FILE}" ]]; then
      ts "Downloading draft model ${DRAFT_REPO}/${DRAFT_FILE}..."
      hf_dl "${DRAFT_REPO}" "${DRAFT_REV:-main}" "${DRAFT_DEST}" "${DRAFT_FILE}"
    fi
    DRAFT_PATH="${DRAFT_DEST}/${DRAFT_FILE}"
  fi
fi

CHAT_TEMPLATE_PATH=""
if [[ -n "${CHAT_TEMPLATE_REPO:-}" && -n "${CHAT_TEMPLATE_FILE:-}" ]]; then
  if [[ "${CHAT_TEMPLATE_REPO}" == "${MODEL_REPO}" && "${CHAT_TEMPLATE_REV:-${MODEL_REV}}" == "${MODEL_REV}" ]]; then
    CHAT_TEMPLATE_PATH="${DEST}/${CHAT_TEMPLATE_FILE}"
  else
    TPL_DEST="${DEST}/addons/chat_template"
    mkdir -p "${TPL_DEST}"
    if [[ ! -f "${TPL_DEST}/${CHAT_TEMPLATE_FILE}" ]]; then
      ts "Downloading chat template ${CHAT_TEMPLATE_REPO}/${CHAT_TEMPLATE_FILE}..."
      hf_dl "${CHAT_TEMPLATE_REPO}" "${CHAT_TEMPLATE_REV:-main}" "${TPL_DEST}" "${CHAT_TEMPLATE_FILE}"
    fi
    CHAT_TEMPLATE_PATH="${TPL_DEST}/${CHAT_TEMPLATE_FILE}"
  fi
fi

CVEC_PATHS=()
if [[ -n "${CVEC_SPECS:-}" ]]; then
  while IFS='|' read -r _r _rev _f; do
    [[ -n "${_r:-}" && -n "${_f:-}" ]] || continue
    if [[ "${_r}" == "${MODEL_REPO}" && "${_rev:-${MODEL_REV}}" == "${MODEL_REV}" ]]; then
      CVEC_PATHS+=("${DEST}/${_f}")
    else
      _cdest="${DEST}/addons/cvec"
      mkdir -p "${_cdest}"
      if [[ ! -f "${_cdest}/${_f}" ]]; then
        ts "Downloading control vector ${_r}/${_f}..."
        hf_dl "${_r}" "${_rev:-main}" "${_cdest}" "${_f}"
      fi
      CVEC_PATHS+=("${_cdest}/${_f}")
    fi
  done <<< "${CVEC_SPECS}"
fi

LORA_PATHS=()
if [[ -n "${LORA_SPECS:-}" ]]; then
  while IFS='|' read -r _r _rev _f; do
    [[ -n "${_r:-}" && -n "${_f:-}" ]] || continue
    if [[ "${_r}" == "${MODEL_REPO}" && "${_rev:-${MODEL_REV}}" == "${MODEL_REV}" ]]; then
      LORA_PATHS+=("${DEST}/${_f}")
    else
      _ldest="${DEST}/addons/lora"
      mkdir -p "${_ldest}"
      if [[ ! -f "${_ldest}/${_f}" ]]; then
        ts "Downloading LoRA adapter ${_r}/${_f}..."
        hf_dl "${_r}" "${_rev:-main}" "${_ldest}" "${_f}"
      fi
      LORA_PATHS+=("${_ldest}/${_f}")
    fi
  done <<< "${LORA_SPECS}"
fi

# ---------- 3) Start llama-server ----------
vm_stop_backends "${TUNNEL_PORT}"

LLAMA_HELP="$("${SERVER_BIN}" --help 2>&1 || true)"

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

if [[ "${USE_NO_MMAP:-0}" == "1" ]] && grep -q -- '--no-mmap' <<< "${LLAMA_HELP}"; then
  CMD+=(--no-mmap)
fi

if [[ -n "${MMPROJ_PATH}" && -f "${MMPROJ_PATH}" ]]; then
  CMD+=(--mmproj "${MMPROJ_PATH}")
fi

if [[ -n "${DRAFT_PATH}" && -f "${DRAFT_PATH}" ]]; then
  CMD+=(--model-draft "${DRAFT_PATH}")
fi

if [[ -n "${SPEC_TYPE:-}" ]]; then
  if grep -q -- '--spec-type' <<< "${LLAMA_HELP}"; then
    CMD+=(--spec-type "${SPEC_TYPE}")
  else
    ts "WARN: llama-server (${LLAMA_CPP_TAG:-custom}) does not support --spec-type ${SPEC_TYPE}; skipping."
  fi
fi

if [[ -n "${DRAFT_MAX:-}" && ( -n "${DRAFT_PATH}" || -n "${SPEC_TYPE:-}" ) ]]; then
  if grep -q -- '--spec-draft-n-max' <<< "${LLAMA_HELP}"; then
    CMD+=(--spec-draft-n-max "${DRAFT_MAX}")
  elif grep -q -- '--draft-max' <<< "${LLAMA_HELP}"; then
    CMD+=(--draft-max "${DRAFT_MAX}")
  fi
fi

if [[ ${#CVEC_PATHS[@]} -gt 0 ]]; then
  for cvec_p in "${CVEC_PATHS[@]}"; do
    [[ -f "${cvec_p}" ]] || continue
    if grep -q -- '--control-vector-scaled' <<< "${LLAMA_HELP}"; then
      CMD+=(--control-vector-scaled "${cvec_p}:1.0")
    elif grep -q -- '--control-vector' <<< "${LLAMA_HELP}"; then
      CMD+=(--control-vector "${cvec_p}")
    fi
  done
fi

if [[ ${#LORA_PATHS[@]} -gt 0 ]]; then
  for lora_p in "${LORA_PATHS[@]}"; do
    [[ -f "${lora_p}" ]] || continue
    CMD+=(--lora "${lora_p}")
  done
fi

if [[ -n "${CHAT_TEMPLATE_PATH}" && -f "${CHAT_TEMPLATE_PATH}" ]]; then
  CMD+=(--chat-template-file "${CHAT_TEMPLATE_PATH}")
fi

if [[ -n "${EXTRA_BACKEND_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_BACKEND_ARGS})
  CMD+=("${EXTRA_ARR[@]}")
fi

ts "Starting llama-server (NGL=${NGL}, CTX=${CTX_SIZE}, KV=${LLAMA_CTK}/${LLAMA_CTV}, CPU_MOE=${CPU_MOE:-none}, SPEC=${SPEC_TYPE:-none}, MMPROJ=${MMPROJ_FILE:-none})..."
CUDA_CACHE_MAXSIZE=4294967296 CUDA_CACHE_PATH=/content/.nv-compute-cache \
LD_LIBRARY_PATH="${SERVER_LD_PATH}" \
nohup "${CMD[@]}" < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "${NEED_GIB:-}" "/v1/models"
