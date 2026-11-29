#!/usr/bin/env bash
# Size grid (docs/DESIGN-v3-size-grid-2026-11-29.md) on H100 nodes. The same command on every node:
#   bash scripts/grid/run.sh            setup (once, shared) -> GPU check -> smoke (once) -> workers -> analysis
#   bash scripts/grid/run.sh status [--watch]  progress, ETA, every node's workers and tasks, failures, recent tasks,
#                                       interim accuracies, this node's GPUs
#   bash scripts/grid/run.sh smoke      the smoke queue only (real models, 3 units, few updates; not results)
#   bash scripts/grid/run.sh workers    the real queue only
#   bash scripts/grid/run.sh analyze    runs-grid/analysis/grid.json (cells, Q1-Q3, Holm)
#   bash scripts/grid/run.sh report     analyze + status + dry-run totals in one file (logs/grid-report-<host>.txt);
#                                       sent with `tailscale file cp` when OPD_REPORT_TO names a tailnet device
#   bash scripts/grid/run.sh retry-failed | stop
# Workers: GPU pairs for the 2-GPU tasks (large student + 30B-A3B teacher) and single-GPU workers on the rest.
# PAIRS (default 1 per node) = how many GPU pairs; a pair worker takes 2-GPU tasks first and single tasks when none
# is ready. Storage: code here, everything else under $OPD_WORK (default /group-volume/<cluster user>/opd-grid).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
[ -f "$REPO/.cluster_env.local.sh" ] && . "$REPO/.cluster_env.local.sh"
ACTION=${1:-all}
GV=${GROUP_VOLUME:-/group-volume}
if [ -z "${OPD_USER:-}" ]; then
  OPD_USER=$(id -un)
  if [ ! -d "$GV/$OPD_USER" ]; then
    own=$(find "$GV" -mindepth 1 -maxdepth 1 -type d -user "$(id -u)" 2>/dev/null | head -1)
    [ -n "$own" ] && OPD_USER=$(basename "$own")
  fi
fi
WORK=${OPD_WORK:-$GV/$OPD_USER/opd-grid}
case "$WORK" in
  "$GV"/*) ;;
  *) [ "${OPD_ALLOW_ANY_WORK:-0}" = 1 ] || { echo "refusing OPD_WORK=$WORK: outputs must live under $GV" >&2; exit 2; } ;;
esac
OLD_WORK=$GV/$OPD_USER/opd-multilingual-acl2027
HOST=$(hostname -s)
RT=$WORK/runtime/$(id -un)/$HOST
mkdir -p "$WORK/runs-grid" "$WORK/smoke-runs-grid" "$WORK/logs" "$WORK/assets" "$WORK/hf" "$WORK/pylib" "$RT/home" "$RT/tmp" "$RT/cache"
export HOME=$RT/home TMPDIR=$RT/tmp XDG_CACHE_HOME=$RT/cache PIP_CACHE_DIR=$RT/cache/pip
export HF_HOME=$WORK/hf HF_HUB_CACHE=$WORK/hf/hub HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export MLOPD_LID_MODEL=$WORK/assets/lid.176.bin
export MCOPD_CODE_PYTHONPATH=${MCOPD_CODE_PYTHONPATH:-$WORK/pylib}
export PYTHONPATH=$REPO/src:$WORK/pylib${PYTHONPATH:+:$PYTHONPATH}
PINS=$WORK/model-revisions.json
[ -f "$PINS" ] || echo '{"model_revisions": {}}' > "$PINS"  # filled by the first model download
CONFIG=configs/grid.json,configs/grid-h100.json,$PINS
SMOKE_CONFIG=$CONFIG,configs/grid-smoke.json
LID_SHA=7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e
log() { echo "$(date +%H:%M:%S) [$HOST] $*"; }

for name in runs-grid smoke-runs-grid; do
  if [ -L "$name" ]; then
    [ "$(readlink -f "$name")" = "$(readlink -f "$WORK/$name")" ] || ln -sfn "$WORK/$name" "$name"
  elif [ -e "$name" ]; then
    echo "$REPO/$name is a real directory; move it into $WORK/$name and rerun" >&2; exit 2
  else
    ln -s "$WORK/$name" "$name"
  fi
done

python_path() {
  if [ -n "${OPD_PYTHON:-}" ]; then echo "$OPD_PYTHON"; elif [ -f "$WORK/.python" ]; then cat "$WORK/.python";
  elif [ -f "$OLD_WORK/.python" ]; then cat "$OLD_WORK/.python"; fi
}

code_pytest() {
  "$1" -I -c "import sys; sys.path[:0] = [p for p in sys.argv[1].split(':') if p]; import pytest" "$MCOPD_CODE_PYTHONPATH" 2>/dev/null
}

setup_python() {
  local py venv=$WORK/.venv-cu126
  py=$(python_path)
  if [ -z "$py" ] || ! "$py" -c "import torch, transformers, numpy, fasttext" 2>/dev/null; then
    [ -x "$venv/bin/python" ] || "${BASE_PYTHON:-python3}" -m venv "$venv"
    "$venv/bin/pip" install -q --upgrade pip
    "$venv/bin/pip" install -q -c constraints/h100-cu126.txt torch --index-url https://download.pytorch.org/whl/cu126 \
        --extra-index-url https://pypi.org/simple
    "$venv/bin/pip" install -q -c constraints/h100-cu126.txt transformers numpy huggingface-hub safetensors \
        tokenizers fasttext-wheel pytest
    py=$venv/bin/python
  fi
  code_pytest "$py" || "$py" -m pip install -q --target "$WORK/pylib" pytest
  code_pytest "$py" || { echo "pytest is not importable by $py -I (needed by the code executor)" >&2; exit 1; }
  "$py" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  echo "$py" > "$WORK/.python"
}

fetch_lid() {
  local target=$MLOPD_LID_MODEL
  if [ -f "$target" ] && echo "$LID_SHA  $target" | sha256sum -c --quiet 2>/dev/null; then return; fi
  if [ -f "$OLD_WORK/assets/lid.176.bin" ]; then cp "$OLD_WORK/assets/lid.176.bin" "$target.part"; mv "$target.part" "$target"; fi
  if [ -f "$target" ] && echo "$LID_SHA  $target" | sha256sum -c --quiet 2>/dev/null; then return; fi
  for url in https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin \
             "$HF_ENDPOINT/julien-c/fasttext-language-id/resolve/9f2e94d2fd6b2615d26f5ec5b34cf7e2f38cb86e/lid.176.bin"; do
    if curl -fsSL --retry 3 --max-time 900 -o "$target.part" "$url" && echo "$LID_SHA  $target.part" | sha256sum -c --quiet; then
      mv "$target.part" "$target"; return
    fi
  done
  echo "could not fetch lid.176.bin; copy it to $target" >&2; exit 1
}

fetch_models() {
  local py=$1 endpoint
  for endpoint in "$HF_ENDPOINT" https://huggingface.co; do
    if HF_ENDPOINT=$endpoint "$py" scripts/grid/prefetch_models.py --config configs/grid.json,configs/grid-h100.json --pins "$PINS"; then return; fi
    log "model download via $endpoint failed"
  done
  echo "model download failed; copy the snapshots into $HF_HUB_CACHE" >&2; exit 1
}

check_data() {
  "$1" - <<'PY'
import hashlib, json
for root in ("", "mathcode/"):
    m = json.load(open(root + "data/processed/manifest.json"))
    h = hashlib.sha256(open(root + "data/processed/processed.json", "rb").read()).hexdigest()
    assert h == m["processed_sha256"], (root, h, m["processed_sha256"])
    print("data:", root or "./", "processed.json matches manifest", h[:16])
PY
}

setup() {
  local stamp=$WORK/.setup.done lock=$WORK/.setup.lock
  if [ -f "$stamp" ]; then log "setup already done ($(cat "$stamp"))"; return; fi
  if ! mkdir "$lock" 2>/dev/null; then
    log "another node is running setup; waiting"
    while [ ! -f "$stamp" ]; do
      [ -d "$lock" ] || { setup; return; }
      [ -n "$(find "$lock" -maxdepth 0 -mmin +180 2>/dev/null)" ] && rmdir "$lock" 2>/dev/null || true
      sleep 30
    done
    return
  fi
  trap 'rmdir "'"$lock"'" 2>/dev/null || true' EXIT
  setup_python
  local py; py=$(python_path)
  fetch_lid
  fetch_models "$py"
  check_data "$py"
  log "CPU tests (tests_grid)"
  if ! nice -n 10 "$py" -m pytest -q -p no:cacheprovider -o addopts="" tests_grid > "$WORK/logs/cpu-tests-$HOST.log" 2>&1; then
    tail -30 "$WORK/logs/cpu-tests-$HOST.log"; echo "CPU tests failed (log above)" >&2; exit 1
  fi
  tail -1 "$WORK/logs/cpu-tests-$HOST.log"
  echo "$(date -Iseconds) $HOST $py" > "$stamp"
  rmdir "$lock" 2>/dev/null || true
  trap - EXIT
}

gpus() {
  if [ -n "${GPUS:-}" ]; then echo "$GPUS" | tr ',' ' '; return; fi
  nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' '
}

queue_cmd() { local config=$1; shift; "$(python_path)" -m opdgrid --config "$config" queue "$@"; }

PIDS=()
stop_workers() {
  trap - INT TERM
  log "stopping workers on this node"
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
  exit 130
}

# The first 2*PAIRS GPUs form pair workers, the rest single workers. Raw log lines on screen with a [gpu..] prefix and
# in $WORK/logs/<name>-<host>-gpu<ids>.log.
run_workers() {
  local config=$1 name=$2 py all pairs=${PAIRS:-1} k=0 ids
  py=$(python_path)
  read -r -a all <<< "$(gpus)"
  PIDS=()
  trap stop_workers INT TERM
  while [ $k -lt ${#all[@]} ]; do
    if [ $pairs -gt 0 ] && [ $((k + 1)) -lt ${#all[@]} ]; then
      ids="${all[$k]},${all[$((k + 1))]}"; k=$((k + 2)); pairs=$((pairs - 1))
    else
      ids="${all[$k]}"; k=$((k + 1))
    fi
    local logf=$WORK/logs/$name-$HOST-gpu${ids/,/-}.log
    ( CUDA_VISIBLE_DEVICES=$ids exec nice -n 5 "$py" -m opdgrid --config "$config" queue worker --wait 2>&1 ) \
      > >(tee -a "$logf" | sed -u "s/^/[gpu$ids] /") &
    PIDS+=($!)
    sleep 20
  done
  log "${#PIDS[@]} workers started ($name); logs: $WORK/logs/$name-$HOST-*"
  local rc=0
  for pid in "${PIDS[@]}"; do wait "$pid" || rc=$?; done
  trap - INT TERM
  return $rc
}

unfinished() {
  "$(python_path)" -c "from opdgrid.grid import Context, load_config, build_queue
c = Context(load_config('$1'))
print(sum(not c.done(t) for t in build_queue(c)) or '')"
}

smoke() {
  local stamp=$WORK/.smoke.done
  if [ -f "$stamp" ] && [ "$ACTION" != smoke ]; then log "smoke already passed ($(cat "$stamp"))"; return; fi
  queue_cmd "$SMOKE_CONFIG" retry-failed >/dev/null
  log "smoke: real models, 2 students, 2 teachers, 3 units, 1 seed (outputs in smoke-runs-grid, not results)"
  run_workers "$SMOKE_CONFIG" smoke || true
  queue_cmd "$SMOKE_CONFIG" status | tee "$WORK/logs/smoke-status-$HOST.txt"
  [ -z "$(unfinished "$SMOKE_CONFIG")" ] || { echo "smoke did not finish every task (smoke-runs-grid/.failures/)" >&2; exit 1; }
  echo "$(date -Iseconds) $HOST" > "$stamp"
}

analyze() { "$(python_path)" -m opdgrid --config "$CONFIG" analyze; }

case "$ACTION" in
  status)
    if [ -f "$WORK/.smoke.done" ]; then echo "스모크 통과: $(cat "$WORK/.smoke.done")"
    else echo "스모크 아직 안 끝남 (스모크 현황: $WORK/logs/smoke-status-*.txt)"; fi
    [ -f runs-grid/STOP ] && echo "STOP 파일 있음: 작업자들이 지금 작업 끝나면 멈춤 (다시 시작하면 지워짐)"
    OPDGRID_LOG_DIR=$WORK/logs queue_cmd "$CONFIG" status "${@:2}"
    if command -v nvidia-smi >/dev/null 2>&1; then
      echo; echo "이 노드($HOST) GPU  번호, 사용률 %, 메모리 사용/전체 MiB, 온도"
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader \
        | sed 's/^/  gpu/'
    fi ;;
  retry-failed) queue_cmd "$CONFIG" retry-failed ;;
  stop) touch runs-grid/STOP; log "runs-grid/STOP created; workers stop after their current task" ;;
  analyze) analyze ;;
  report)
    OUT="$WORK/logs/grid-report-$HOST.txt"
    { echo "== grid report $(date -u +%FT%TZ) $HOST code $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
      echo; echo "== analysis"; analyze 2>&1
      echo; echo "== status"; OPDGRID_LOG_DIR=$WORK/logs queue_cmd "$CONFIG" status 2>&1
      echo; echo "== measured hours"; cat runs-grid/queue.log 2>/dev/null | tail -c 200000
      echo; echo "== grid.json"; cat runs-grid/analysis/grid.json 2>/dev/null | head -c 400000
    } > "$OUT"
    log "report written: $OUT"
    if [ -n "${OPD_REPORT_TO:-}" ]; then
      tailscale file cp "$OUT" "$OPD_REPORT_TO:" 2>/dev/null || sudo -n tailscale file cp "$OUT" "$OPD_REPORT_TO:" \
        || log "could not send with tailscale; the file is at $OUT"
    fi ;;
  smoke|workers|all)
    rm -f runs-grid/STOP smoke-runs-grid/STOP
    setup
    PY=$(python_path)
    if [ "$ACTION" != workers ] && [ "${SKIP_SMOKE:-0}" != 1 ]; then smoke; fi
    [ "$ACTION" = smoke ] && exit 0
    log "real queue (config $CONFIG)"
    run_workers "$CONFIG" queue || true
    queue_cmd "$CONFIG" status
    if [ -z "$(unfinished "$CONFIG")" ]; then log "queue finished; analysis"; analyze
    else log "queue not finished on this node's view; see status above"; fi ;;
  *) sed -n '2,14p' "$0"; exit 2 ;;
esac
