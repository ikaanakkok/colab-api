#!/usr/bin/env bash
set -euo pipefail
T0=$(date +%s)
ts() { echo "[colab +$(( $(date +%s) - T0 ))s] $*"; }
${HF_TOKEN:+export HF_TOKEN="${HF_TOKEN}"}

__HELPERS__

STRATA_SRC=/content/strata-repo
STRATA_BIN_DIR=/content/strata-bin
STRATA_VENV=/content/strata-venv

prepare_strata_repo_and_bin() {
  if [[ "$(cat "${STRATA_SRC}/.colab-ref" 2>/dev/null || true)" != "${STRATA_REF}" ]]; then
    ts "Fetching Strata ${STRATA_REF} (shallow)..."
    rm -rf "${STRATA_SRC}.tmp"
    mkdir -p "${STRATA_SRC}.tmp"
    git -C "${STRATA_SRC}.tmp" init -q
    git -C "${STRATA_SRC}.tmp" remote add origin "${STRATA_REPO_URL}"
    git -C "${STRATA_SRC}.tmp" fetch -q --depth 1 origin "${STRATA_REF}"
    git -C "${STRATA_SRC}.tmp" checkout -q FETCH_HEAD
    echo "${STRATA_REF}" > "${STRATA_SRC}.tmp/.colab-ref"
    rm -rf "${STRATA_SRC}"
    mv "${STRATA_SRC}.tmp" "${STRATA_SRC}"
  fi

  if ! "${STRATA_VENV}/bin/python" -c 'import numpy, regex, jinja2, yaml, PIL, psutil, zstandard' >/dev/null 2>&1; then
    ts "Installing Strata Python deps..."
    command -v uv >/dev/null 2>&1 || pip install -q uv
    rm -rf "${STRATA_VENV}"
    uv venv -q "${STRATA_VENV}"
    uv pip install -q --python "${STRATA_VENV}/bin/python" -r "${STRATA_SRC}/terminal/requirements.txt"
    [[ -f "${STRATA_SRC}/terminal/requirements-monitor.txt" ]] && uv pip install -q --python "${STRATA_VENV}/bin/python" -r "${STRATA_SRC}/terminal/requirements-monitor.txt" || true
  fi
}

find_exe() { find "$1" -maxdepth 3 -type f -name strata -perm -u+x 2>/dev/null | head -n 1 || true; }
exe_ok() { [[ -n "$1" && -x "$1" ]] && [[ "$("$1" --geometry 2>/dev/null | head -n 1)" == "q4_lite" ]]; }

fetch_strata_bin() {
  if [[ -n "${STRATA_PREBUILT_TAG}" ]]; then
    local cand
    cand="$(find_exe "${STRATA_BIN_DIR}")"
    if ! exe_ok "${cand}"; then
      ts "Downloading prebuilt Strata ${STRATA_PREBUILT_TAG}..."
      rm -rf "${STRATA_BIN_DIR}.tmp"
      mkdir -p "${STRATA_BIN_DIR}.tmp"
      if curl -fsSL "https://github.com/Niko1221/Strata/releases/download/${STRATA_PREBUILT_TAG}/${STRATA_PREBUILT_ASSET}" | tar -xz -C "${STRATA_BIN_DIR}.tmp"; then
        rm -rf "${STRATA_BIN_DIR}"
        mv "${STRATA_BIN_DIR}.tmp" "${STRATA_BIN_DIR}"
      else
        rm -rf "${STRATA_BIN_DIR}.tmp"
      fi
    fi
  fi
}

prepare_strata_repo_and_bin &
P1=$!
fetch_strata_bin &
P2=$!
vm_ensure_hf_venv &
P3=$!
wait "${P1}" "${P2}" "${P3}"

STRATA_EXE="$(find_exe "${STRATA_BIN_DIR}")"
if ! exe_ok "${STRATA_EXE}"; then
  CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.' | tr -d '[:space:]')"
  STRATA_CACHE="/content/strata-cache"
  CACHE_EXE="${STRATA_CACHE}/${STRATA_REF}/strata-sm${CUDA_ARCH}"
  if [[ ! -x "${CACHE_EXE}" ]]; then
    ts "Building Strata from source for sm_${CUDA_ARCH}..."
    LOCAL_BUILD="/content/strata-build-${CUDA_ARCH}"
    rm -rf "${LOCAL_BUILD}"
    CMAKE_GEN=""
    command -v ninja >/dev/null 2>&1 && CMAKE_GEN="-G Ninja"
    cmake -S "${STRATA_SRC}/engine" -B "${LOCAL_BUILD}" ${CMAKE_GEN} -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64
    cmake --build "${LOCAL_BUILD}" --target strata -j"$(nproc)"
    mkdir -p "$(dirname "${CACHE_EXE}")"
    cp -f "${LOCAL_BUILD}/strata" "${CACHE_EXE}"
    rm -rf "${LOCAL_BUILD}"
  fi
  STRATA_EXE="${CACHE_EXE}"
fi
ts "Strata engine ready: ${STRATA_EXE}"

export HF_XET_HIGH_PERFORMANCE=1
DEST="${LOCAL_MODEL_ROOT}/strata/${MODEL_SLUG}"
PACK="${LOCAL_MODEL_ROOT}/packs/strata-${MODEL_SLUG}"
mkdir -p "${DEST}"

CVEC_REPO="${STRATA_CVEC_REPO:-${STRATA_AUX_REPO:-}}"
CVEC_REV="${STRATA_CVEC_REV:-main}"
DRAFT_REPO="${STRATA_DRAFT_REPO:-${STRATA_AUX_REPO:-}}"
DRAFT_REV="${STRATA_DRAFT_REV:-main}"
PROFILE_REPO="${STRATA_PROFILE_REPO:-${STRATA_AUX_REPO:-}}"
PROFILE_REV="${STRATA_PROFILE_REV:-main}"

SAME_REPO_DL=()
for f in ${MODEL_FILES}; do
  [[ -f "${DEST}/${f}" ]] || SAME_REPO_DL+=("${f}")
done
if [[ -n "${NGRAM_FILE:-}" && "${NGRAM_REPO:-}" == "${MODEL_REPO}" && ! -f "${DEST}/${NGRAM_FILE}" ]]; then
  SAME_REPO_DL+=("${NGRAM_FILE}")
fi
if [[ "${STRATA_ENABLE_CVEC}" == "1" && -n "${STRATA_CVEC_FILE:-}" && "${CVEC_REPO}" == "${MODEL_REPO}" && "${CVEC_REV}" == "${MODEL_REV}" && ! -f "${DEST}/${STRATA_CVEC_FILE}" ]]; then
  SAME_REPO_DL+=("${STRATA_CVEC_FILE}")
fi
if [[ "${STRATA_ENABLE_DRAFT}" == "1" && -n "${STRATA_DRAFT_FILE:-}" && "${DRAFT_REPO}" == "${MODEL_REPO}" && "${DRAFT_REV}" == "${MODEL_REV}" && ! -f "${DEST}/${STRATA_DRAFT_FILE}" ]]; then
  SAME_REPO_DL+=("${STRATA_DRAFT_FILE}")
fi
if [[ -n "${STRATA_EXPERT_PROFILE_FILE:-}" && "${PROFILE_REPO}" == "${MODEL_REPO}" && "${PROFILE_REV}" == "${MODEL_REV}" && ! -f "${DEST}/${STRATA_EXPERT_PROFILE_FILE}" ]]; then
  SAME_REPO_DL+=("${STRATA_EXPERT_PROFILE_FILE}")
fi

if [[ ${#SAME_REPO_DL[@]} -gt 0 ]]; then
  ts "Downloading ${MODEL_REPO} files to local SSD..."
  hf_dl "${MODEL_REPO}" "${MODEL_REV}" "${DEST}" "${SAME_REPO_DL[@]}"
fi

if [[ -n "${NGRAM_FILE:-}" && "${NGRAM_REPO:-}" != "${MODEL_REPO}" && ! -f "${DEST}/${NGRAM_FILE}" ]]; then
  hf_dl "${NGRAM_REPO}" "${NGRAM_REV}" "${DEST}" "${NGRAM_FILE}"
fi

if [[ "${STRATA_ENABLE_CVEC}" == "1" && -n "${STRATA_CVEC_FILE:-}" && -n "${CVEC_REPO}" && ( "${CVEC_REPO}" != "${MODEL_REPO}" || "${CVEC_REV}" != "${MODEL_REV}" ) && ! -f "${DEST}/${STRATA_CVEC_FILE}" ]]; then
  hf_dl "${CVEC_REPO}" "${CVEC_REV}" "${DEST}" "${STRATA_CVEC_FILE}"
fi
if [[ "${STRATA_ENABLE_DRAFT}" == "1" && -n "${STRATA_DRAFT_FILE:-}" && -n "${DRAFT_REPO}" && ( "${DRAFT_REPO}" != "${MODEL_REPO}" || "${DRAFT_REV}" != "${MODEL_REV}" ) && ! -f "${DEST}/${STRATA_DRAFT_FILE}" ]]; then
  hf_dl "${DRAFT_REPO}" "${DRAFT_REV}" "${DEST}" "${STRATA_DRAFT_FILE}"
fi
if [[ -n "${STRATA_EXPERT_PROFILE_FILE:-}" && -n "${PROFILE_REPO}" && ( "${PROFILE_REPO}" != "${MODEL_REPO}" || "${PROFILE_REV}" != "${MODEL_REV}" ) && ! -f "${DEST}/${STRATA_EXPERT_PROFILE_FILE}" ]]; then
  hf_dl "${PROFILE_REPO}" "${PROFILE_REV}" "${DEST}" "${STRATA_EXPERT_PROFILE_FILE}"
fi

SPLIT1="${DEST}/${FIRST_FILE}"
NGRAM="${DEST}/${NGRAM_FILE}"
SECOND="${SPLIT1%-00001-of-00002.gguf}-00002-of-00002.gguf"
[[ -e "${SECOND}" ]] || ln -sf "${NGRAM}" "${SECOND}"

TRUNK="${SPLIT1%-00001-of-00002.gguf}-trunk40.gguf"
if [[ ! -f "${TRUNK}" ]]; then
  ts "Preparing Strata trunk GGUF..."
  rm -rf "${PACK}"
  "${STRATA_VENV}/bin/python" "${STRATA_SRC}/terminal/tools/qwen4_split_gguf.py" --gguf "${SPLIT1}" --out "${TRUNK%.gguf}.tmp.gguf"
  mv -f "${TRUNK%.gguf}.tmp.gguf" "${TRUNK}"
fi
if [[ ! -f "${PACK}/native_experts.txt" || ! -f "${PACK}/tokenizer/vocab.json" ]]; then
  ts "Building Strata pack (${PACK})..."
  rm -rf "${PACK}"
  "${STRATA_VENV}/bin/python" "${STRATA_SRC}/terminal/tools/iq_pack.py" --gguf "${TRUNK}" --out "${PACK}" --compat-bf16
fi

"${STRATA_VENV}/bin/python" - <<PY
import json
args = [
    "--pack", "${PACK}",
    "--native", "${TRUNK}",
    "--ple-gguf", "${NGRAM}",
    "--ple-io", "${STRATA_PLE_IO}",
    "--kv", "${STRATA_KV}",
    "--max-context", "${CTX_SIZE}",
    "--vram-reserve-mib", "${VRAM_RESERVE_MIB}",
    "--expert-cache", "${EXPERT_CACHE_MB}",
    "--lookup-max-t", "64",
    "--lookup-sizes", "16,32,48,64",
    "--prefill", "512",
]
if "${STRATA_EXPERT_PROFILE_FILE}" and __import__("os").path.exists("${DEST}/${STRATA_EXPERT_PROFILE_FILE}"):
    args += ["--expert-profile", "${DEST}/${STRATA_EXPERT_PROFILE_FILE}"]
if "${STRATA_ENABLE_DRAFT}" == "1" and "${STRATA_DRAFT_FILE}" and __import__("os").path.exists("${DEST}/${STRATA_DRAFT_FILE}"):
    args += [
        "--draft", "dflash2",
        "--draft-model", "${DEST}/${STRATA_DRAFT_FILE}",
        "--draft-tap", "block-input",
        "--draft-conf", "0.35",
        "--mtp-draft-vocab", "terminal/data/draft_vocab.bin",
        "--spec", "8",
        "--draft-cap", "64",
    ]
if "${STRATA_ENABLE_CVEC}" == "1" and "${STRATA_CVEC_FILE}" and __import__("os").path.exists("${DEST}/${STRATA_CVEC_FILE}"):
    args += [
        "--control-vector-scaled", "${DEST}/${STRATA_CVEC_FILE}:1.0",
        "--cvec-mode", "project",
        "--control-vector-layer-range", "1", "39",
    ]
profile = {
    "exe": "${STRATA_EXE}",
    "cwd": "${STRATA_SRC}",
    "tokenizer": "${PACK}/tokenizer",
    "model_name": "${SERVED_ALIAS}",
    "aliases": ["qwen4-35b-a3b", "${SERVED_ALIAS}"],
    "host": "127.0.0.1",
    "port": int("${TUNNEL_PORT}"),
    "log": "/content/strata-engine.log",
    "args": args,
}
with open("/content/strata-profile.json", "w") as fh:
    json.dump(profile, fh, indent=2)
PY

if [[ -f "${SPLIT1}" && "${SPLIT1}" != "${TRUNK}" ]]; then
  "${STRATA_VENV}/bin/python" - <<PY || true
import os
try:
    fd = os.open("${SPLIT1}", os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, getattr(os, "POSIX_FADV_DONTNEED", 4))
    finally:
        os.close(fd)
except Exception:
    pass
PY
fi

vm_stop_backends "${TUNNEL_PORT}"
cd "${STRATA_SRC}"
ts "Starting Strata server (CTX=${CTX_SIZE}, KV=${STRATA_KV}, EXPERT_CACHE=${EXPERT_CACHE_MB}, PLE_IO=${STRATA_PLE_IO})..."
STRATA_NO_ARENA_THP=1 STRATA_GDN_SPLIT=16 STRATA_MOE_SH9=0 \
nohup "${STRATA_VENV}/bin/python" -m terminal.serve.server --engine strata --config /content/strata-profile.json --port "${TUNNEL_PORT}" --no-api-key < /dev/null > /content/backend.log 2>&1 &
sleep 1
vm_wait_ready "${TUNNEL_PORT}" "${NEED_GIB:-}" "/v1/models"
