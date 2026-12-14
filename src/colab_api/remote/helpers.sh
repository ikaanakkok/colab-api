# Shared helper functions embedded into remote Colab VM bash scripts.

_rxbytes() { awk -F'[: ]+' '/:/ && $2!="lo" {s+=$3} END{print s+0}' /proc/net/dev 2>/dev/null || echo 0; }

_dl_line() {
  awk -v total="$1" -v got="$2" -v rate="$3" -v el="$4" 'BEGIN{
    g=got/1073741824; r=rate/1048576;
    if (total>0) {
      pct=got*100/total; if (pct>100) pct=100; n=int(pct*24/100); bar="";
      for (i=0;i<24;i++) bar=bar (i<n ? "#" : "-");
      if (rate>=1048576 && total>got) { eta=int((total-got)/rate); etas=sprintf("eta ~%dm%02ds", int(eta/60), eta%60) } else etas="eta --";
      printf "[colab] [%s] %3d%%  %.1f/%.1f GiB  %d MB/s  %s\n", bar, pct, g, total/1073741824, r, etas
    } else printf "[colab] downloading: %.1f GiB  %d MB/s  (%ds)\n", g, r, el
  }'
}

vm_ensure_hf_venv() {
  local hf_venv="/content/hf-venv"
  if "${hf_venv}/bin/python" -c 'import huggingface_hub, hf_xet' >/dev/null 2>&1; then
    return 0
  fi
  echo "[colab] Installing huggingface_hub + hf_xet into ${hf_venv}..."
  command -v uv >/dev/null 2>&1 || pip install -q uv
  rm -rf "${hf_venv}"
  uv venv -q "${hf_venv}"
  uv pip install -q --python "${hf_venv}/bin/python" huggingface_hub hf_xet
}

hf_dl() {
  local repo="$1" rev="$2" dest="$3"; shift 3
  local hf_venv="/content/hf-venv"
  local -a args=()
  local p
  for p in "$@"; do
    [[ -n "$p" ]] && args+=(--include "$p")
  done
  if [[ -n "$rev" ]]; then
    args+=(--revision "$rev")
  fi
  local total base last rx0 rxl rx rxd t0 lastt now cur got dt rate errf pid rc=0
  total=$("${hf_venv}/bin/python" - "$repo" "$rev" "$@" 2>/dev/null <<'PY' || true
import fnmatch, sys
from huggingface_hub import HfApi
repo, rev, pats = sys.argv[1], sys.argv[2] or None, [p for p in sys.argv[3:] if p]
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
if not pats:
    print(sum((s.size or 0) for s in info.siblings))
else:
    print(sum((s.size or 0) for s in info.siblings if any(fnmatch.fnmatch(s.rfilename, q) for q in pats)))
PY
)
  total=${total:-0}
  mkdir -p "$dest"
  base=$(du -sk "$dest" 2>/dev/null | cut -f1 || true); base=${base:-0}; last=$base
  rx0=$(_rxbytes); rxl=$rx0; t0=$(date +%s); lastt=$t0
  errf=$(mktemp)
  HF_XET_HIGH_PERFORMANCE=1 "${hf_venv}/bin/hf" download "$repo" "${args[@]}" --local-dir "$dest" >/dev/null 2>"$errf" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    sleep 3
    now=$(date +%s); cur=$(du -sk "$dest" 2>/dev/null | cut -f1 || true); cur=${cur:-$last}; rx=$(_rxbytes)
    dt=$(( now - lastt )); if [[ $dt -lt 1 ]]; then dt=1; fi
    got=$(( (cur - base) * 1024 )); rxd=$(( rx - rx0 ))
    if [[ $got -gt $(( rxd * 3 + 67108864 )) ]]; then got=$rxd; fi
    rate=$(( (rx - rxl) / dt )); if [[ $rate -le 0 ]]; then rate=$(( (cur - last) * 1024 / dt )); fi
    _dl_line "$total" "$got" "$rate" $(( now - t0 ))
    last=$cur; rxl=$rx; lastt=$now
  done
  wait "$pid" || rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "[colab] ERROR: hf download failed (exit $rc):" >&2; tail -n 10 "$errf" >&2; rm -f "$errf"; return "$rc"
  fi
  rm -f "$errf"
  now=$(date +%s); dt=$(( now - t0 )); if [[ $dt -lt 1 ]]; then dt=1; fi
  if [[ $total -gt 0 ]]; then
    _dl_line "$total" "$total" $(( total / dt )) "$dt"
    echo "[colab] download finished: ${dt}s (avg $(( total / dt / 1048576 )) MB/s)"
  else
    echo "[colab] download finished: ${dt}s"
  fi
}

vm_unshadow_torch() {
  local venv="$1"
  rm -rf "${venv}"/lib/python*/site-packages/torch \
         "${venv}"/lib/python*/site-packages/torch-*.dist-info \
         "${venv}"/lib/python*/site-packages/torchgen \
         "${venv}"/lib/python*/site-packages/torchvision \
         "${venv}"/lib/python*/site-packages/torchvision-*.dist-info \
         "${venv}"/lib/python*/site-packages/torchaudio \
         "${venv}"/lib/python*/site-packages/torchaudio-*.dist-info \
         "${venv}"/lib/python*/site-packages/nvidia \
         "${venv}"/lib/python*/site-packages/nvidia_*.dist-info \
         "${venv}"/lib/python*/site-packages/triton \
         "${venv}"/lib/python*/site-packages/triton-*.dist-info
}

vm_stop_backends() {
  local port="$1"
  pkill -f '[l]lama-server' || true
  pkill -f '[t]erminal.serve.server' || true
  pkill -f '[s]trata-bin/.*strata' || true
  pkill -f '/content/[s]trata ' || true
  pkill -f '[v]llm serve' || true
  pkill -f '[c]olab_media_server' || true
  pkill -f '/content/ComfyUI/[m]ain.py' || true
  pkill -f '[s]d-server' || true
  rm -f /content/strata-engine.log
  local port_free=false _w
  for _w in $(seq 1 40); do
    if python3 -c "import socket; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('127.0.0.1', ${port}))" 2>/dev/null; then
      port_free=true
      break
    fi
    if [[ ${_w} == 20 ]]; then
      pkill -9 -f '[l]lama-server' || true
      pkill -9 -f '[t]erminal.serve.server' || true
      pkill -9 -f '[s]trata-bin/.*strata' || true
      pkill -9 -f '/content/[s]trata ' || true
      pkill -9 -f '[v]llm serve' || true
      pkill -9 -f '[c]olab_media_server' || true
      pkill -9 -f '/content/ComfyUI/[m]ain.py' || true
      pkill -9 -f '[s]d-server' || true
    fi
    sleep 0.5
  done
  [[ "${port_free}" == true ]] || { echo "[colab] ERROR: port ${port} is still in use." >&2; exit 1; }
}

vm_wait_ready() {
  local port="$1" need_gib="${2:-}" health_path="${3:-/v1/models}"
  local t0 now i raw used total target prev=0 prevt dt rate last_blog="" last_elog="" blog elog
  t0=$(date +%s); prevt=$t0
  for i in $(seq 1 300); do
    if curl -sf -m 3 "http://127.0.0.1:${port}${health_path}" >/dev/null 2>&1; then
      echo "[colab] server READY ($(( $(date +%s) - t0 ))s)"
      return 0
    fi
    if ! pgrep -f '[l]lama-server|[t]erminal.serve.server|[s]trata-bin/.*strata|/content/[s]trata |[v]llm serve|[c]olab_media_server' >/dev/null 2>&1; then
      echo "[colab] ERROR: server process exited unexpectedly. Last backend.log lines:" >&2
      tail -n 30 /content/backend.log >&2 || true
      if [[ -s /content/strata-engine.log ]]; then
        echo "[colab] Last strata-engine.log lines:" >&2
        tail -n 25 /content/strata-engine.log >&2 || true
      fi
      return 1
    fi
    sleep 2
    if [[ $(( i % 3 )) -eq 0 ]]; then
      raw=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)
      if [[ "$raw" =~ ^[0-9]+,\ *[0-9]+$ ]]; then
        used=${raw%%,*}; total=${raw##*,}; total=${total// /}; target=$total
        if [[ -n "$need_gib" ]]; then
          target=$(awk -v g="$need_gib" -v t="$total" 'BEGIN{x=int(g*1024); if (x>t) x=t; print x}')
        fi
        now=$(date +%s); dt=$(( now - prevt )); if [[ $dt -lt 1 ]]; then dt=1; fi
        rate=$(( (used - prev) / dt )); if [[ $rate -lt 0 ]]; then rate=0; fi
        prev=$used; prevt=$now
        awk -v u="$used" -v t="$target" -v tot="$total" -v r="$rate" -v el="$(( now - t0 ))" 'BEGIN{
          pct=(t>0)?u*100/t:0; if (pct>100) pct=100; n=int(pct*24/100); bar="";
          for (k=0;k<24;k++) bar=bar (k<n ? "#" : "-");
          printf "[colab] GPU VRAM [%s] %3d%%  %.1f/%.1f GiB  +%d MB/s  (%ds)%s\n", bar, pct, u/1024, t/1024, r, el, (t<tot)?"":"  (% = total VRAM)"
        }'
      fi
    fi
    if [[ $(( i % 6 )) -eq 0 ]]; then
      if [[ -s /content/strata-engine.log ]]; then
        elog=$(grep -v '^[[:space:]]*$' /content/strata-engine.log 2>/dev/null | tail -n 1 | cut -c1-120 || true)
        if [[ -n "$elog" && "$elog" != "$last_elog" ]]; then
          echo "[colab] engine: $elog"
          last_elog="$elog"
        fi
      fi
      if [[ -s /content/backend.log ]]; then
        blog=$(grep -v '^[[:space:]]*$' /content/backend.log 2>/dev/null | tail -n 1 | cut -c1-120 || true)
        if [[ -n "$blog" && "$blog" != "$last_blog" ]]; then
          echo "[colab] backend.log: $blog"
          last_blog="$blog"
        fi
      fi
    fi
  done
  echo "[colab] ERROR: server did not become ready within 10 minutes. Last backend.log lines:" >&2
  tail -n 30 /content/backend.log >&2 || true
  if [[ -s /content/strata-engine.log ]]; then
    echo "[colab] Last strata-engine.log lines:" >&2
    tail -n 25 /content/strata-engine.log >&2 || true
  fi
  return 1
}
