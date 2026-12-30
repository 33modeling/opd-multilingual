#!/usr/bin/env bash
# OPD math + code experiments on H100 nodes. The same command on every node, no arguments:
#   bash scripts/h100/run.sh            setup (once, shared) -> GPU check -> smoke (once) -> workers -> analysis
#   bash scripts/h100/run.sh status [--full]   stage table and LEFT/RUNNING/DONE/FAILED/WAITING box last; --full adds details
#   bash scripts/h100/run.sh smoke      the smoke queue only (real models, few items, loose gates; not results)
#   bash scripts/h100/run.sh workers    the real queue only (skips setup checks that already passed)
#   bash scripts/h100/run.sh analyze    runs/analysis/verdicts.json from the finished runs
#   bash scripts/h100/run.sh report     reports/<UTC date>/report-<host>.txt (verdicts, status, rl-check, gates); OPD_REPORT_TO=<tailnet host> also sends it
#   bash scripts/h100/run.sh rl-check       RL diagnosis per run (start -> end accuracy, reward groups, truncation)
#   bash scripts/h100/run.sh retry-failed   clear failure records (a task is skipped after 2 failures)
#   bash scripts/h100/run.sh stop       every worker on every node stops after its current task
# Storage: code here (user-volume), everything else under $OPD_WORK (default /group-volume/<cluster user>/opd-math-code-acl2027).
# Each GPU runs $WORKERS_PER_GPU worker processes (default 2; the models are 0.6B-1.7B). Workers take tasks under
# leases in runs/.leases, so any number of nodes can join; a finished task is skipped and a stopped training run
# resumes from its latest.pt. Ctrl-C stops this node's workers and frees the GPUs.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
[ -f "$REPO/.cluster_env.local.sh" ] && . "$REPO/.cluster_env.local.sh"
ACTION=${1:-all}
GV=${GROUP_VOLUME:-/group-volume}
# The group-volume folder is named after the cluster user; if no folder has that name, use the one this user owns.
if [ -z "${OPD_USER:-}" ]; then
  OPD_USER=$(id -un)
  if [ ! -d "$GV/$OPD_USER" ]; then
    own=$(find "$GV" -mindepth 1 -maxdepth 1 -type d -user "$(id -u)" 2>/dev/null | head -1)
    [ -n "$own" ] && OPD_USER=$(basename "$own")
  fi
fi
# WORK is decided here only. OPD_WORK is an explicit override: it must name an existing folder (a value left in the
# shell from an older session cannot silently create a new tree), and the line below always says where WORK came from.
if [ -n "${OPD_WORK:-}" ]; then
  [ -d "$OPD_WORK" ] || { echo "refusing OPD_WORK=$OPD_WORK: no such folder (unset OPD_WORK to use $GV/$OPD_USER/opd-math-code-acl2027)" >&2; exit 2; }
  WORK=$OPD_WORK; WORK_FROM=OPD_WORK
else
  WORK=$GV/$OPD_USER/opd-math-code-acl2027; WORK_FROM=default
fi
echo "WORK=$WORK (from $WORK_FROM)" >&2
case "$WORK" in
  "$GV"/*) ;;
  *) [ "${OPD_ALLOW_ANY_WORK:-0}" = 1 ] || { echo "refusing OPD_WORK=$WORK: outputs must live under $GV" >&2; exit 2; } ;;
esac
HOST=$(hostname -s)
RT=$WORK/runtime/$(id -un)/$HOST
mkdir -p "$WORK/runs" "$WORK/smoke-runs" "$WORK/logs" "$WORK/assets" "$WORK/hf" "$RT/home" "$RT/tmp" "$RT/cache"
export HOME=$RT/home TMPDIR=$RT/tmp XDG_CACHE_HOME=$RT/cache PIP_CACHE_DIR=$RT/cache/pip
export HF_HOME=$WORK/hf HF_HUB_CACHE=$WORK/hf/hub HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export PYTHONPATH=$REPO/src:$WORK/pylib${PYTHONPATH:+:$PYTHONPATH}
# the code executor's extra import path (pytest next to the venv): $WORK/pylib unless MCOPD_CODE_PYTHONPATH names
# existing folders (':'-separated); printed at start like WORK
if [ -n "${MCOPD_CODE_PYTHONPATH:-}" ]; then
  IFS=: read -r -a _cpp <<< "$MCOPD_CODE_PYTHONPATH"
  for _d in "${_cpp[@]}"; do
    [ -z "$_d" ] || [ -d "$_d" ] || { echo "refusing MCOPD_CODE_PYTHONPATH=$MCOPD_CODE_PYTHONPATH: no folder $_d" >&2; exit 2; }
  done
  echo "MCOPD_CODE_PYTHONPATH=$MCOPD_CODE_PYTHONPATH (from MCOPD_CODE_PYTHONPATH)" >&2
else
  MCOPD_CODE_PYTHONPATH=$WORK/pylib
fi
export MCOPD_CODE_PYTHONPATH
CONFIG=configs/h100.json
SMOKE_CONFIG=configs/h100.json,configs/h100-smoke.json
SETUP_VERSION=1
log() { echo "$(date +%H:%M:%S) [$HOST] $*"; }

# runs/ and smoke-runs/ in the checkout must be links into $WORK (a real directory here would put outputs on
# the user volume).
for name in runs smoke-runs; do
  if [ -L "$name" ]; then
    [ "$(readlink -f "$name")" = "$(readlink -f "$WORK/$name")" ] || ln -sfn "$WORK/$name" "$name"
  elif [ -e "$name" ]; then
    echo "$REPO/$name is a real directory; move it into $WORK/$name and rerun" >&2; exit 2
  else
    ln -s "$WORK/$name" "$name"
  fi
done

python_path() {
  if [ -n "${OPD_PYTHON:-}" ]; then echo "$OPD_PYTHON"; elif [ -f "$WORK/.python" ]; then cat "$WORK/.python"; fi
}

setup_python() {
  local py venv=$WORK/.venv-cu126
  py=$(python_path)
  if [ -n "$py" ] && "$py" -c "import torch, transformers, numpy" 2>/dev/null && code_pytest "$py"; then
    log "python: $py"; return
  fi
  if [ ! -x "$venv/bin/python" ]; then
    log "creating $venv"
    "${BASE_PYTHON:-python3}" -m venv "$venv"
  fi
  if "$venv/bin/pip" install -q --upgrade pip &&
     "$venv/bin/pip" install -q -c constraints/h100-cu126.txt torch --index-url https://download.pytorch.org/whl/cu126 \
        --extra-index-url https://pypi.org/simple &&
     "$venv/bin/pip" install -q -c constraints/h100-cu126.txt transformers numpy huggingface-hub safetensors \
        tokenizers pytest; then
    py=$venv/bin/python
  else
    # No package index from this node: reuse the existing cu126 venv of the offpolicy project (read only) and
    # put pytest next to it (the code executor runs KodCode tests with pytest; MCOPD_CODE_PYTHONPATH makes
    # $WORK/pylib visible to the isolated `python -I` children).
    py=${FALLBACK_PYTHON:-$GV/$OPD_USER/offpolicy-misranking/.venv-cu126/bin/python}
    log "pip failed; using $py"
    code_pytest "$py" || "$py" -m pip install -q --target "$WORK/pylib" pytest
  fi
  "$py" -c "import torch, transformers, numpy; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'numpy', numpy.__version__)"
  code_pytest "$py" || { echo "pytest is not importable by $py -I (needed by the code executor)" >&2; exit 1; }
  echo "$py" > "$WORK/.python"
}

# True when the isolated code executor (python -I, plus MCOPD_CODE_PYTHONPATH) can import pytest.
code_pytest() {
  "$1" -I -c "import sys; sys.path[:0] = [p for p in sys.argv[1].split(':') if p]; import pytest" "$MCOPD_CODE_PYTHONPATH" 2>/dev/null
}

fetch_models() {
  local py=$1 endpoint
  for endpoint in "$HF_ENDPOINT" https://huggingface.co; do
    if HF_ENDPOINT=$endpoint "$py" scripts/prefetch_models.py --config "$CONFIG" main x; then return; fi
    log "model download via $endpoint failed"
  done
  echo "model download failed; copy the snapshots into $HF_HUB_CACHE" >&2; exit 1
}

check_data() {
  "$1" - <<'PY'
import hashlib, json
m = json.load(open("data/processed/manifest.json"))
h = hashlib.sha256(open("data/processed/processed.json", "rb").read()).hexdigest()
assert h == m["processed_sha256"], (h, m["processed_sha256"])
print("data: processed.json matches manifest", h[:16])
PY
}

# runs/ holds results of one processed.json. When the data changes (a new commit), the old results are moved
# aside to $WORK/runs-data-<old sha> (kept, not deleted) and the queue starts again on the new data.
# A non-empty runs/ without a stamp is moved aside the same way (runs-data-unstamped).
data_guard() {
  local py=$1 cur old stamp=$WORK/runs/.data-sha256
  check_data "$py" >/dev/null
  cur=$(sha256sum data/processed/processed.json | cut -c1-64)
  if [ -f "$stamp" ]; then old=$(cat "$stamp"); else old=; fi
  [ "$old" = "$cur" ] && return
  if [ -z "$old" ] && [ -z "$(ls -A "$WORK/runs" 2>/dev/null)" ]; then echo "$cur" > "$stamp"; return; fi
  if [ -n "$(find "$WORK/runs/.leases" -name owner.json -mmin -10 2>/dev/null | head -1)" ]; then
    echo "data changed, but workers still hold leases in $WORK/runs/.leases (another node?); stop them first" >&2
    exit 1
  fi
  local dest=$WORK/runs-data-${old:0:12}
  [ -n "$old" ] || dest=$WORK/runs-data-unstamped
  [ -e "$dest" ] && dest=$dest-$(date +%Y%m%d%H%M%S)
  mv "$WORK/runs" "$dest"
  mkdir -p "$WORK/runs"
  echo "$cur" > "$stamp"
  log "data changed (processed.json ${cur:0:12}); earlier results moved to $dest, queue starts again"
}

setup() {
  local stamp=$WORK/.setup-v$SETUP_VERSION.done lock=$WORK/.setup.lock
  if [ -f "$stamp" ]; then log "setup already done ($(cat "$stamp"))"; return; fi
  if ! mkdir "$lock" 2>/dev/null; then
    log "another node is running setup ($lock); waiting"
    while [ ! -f "$stamp" ]; do
      [ -d "$lock" ] || { log "setup lock gone without stamp; retrying"; setup; return; }
      if [ -n "$(find "$lock" -maxdepth 0 -mmin +180 2>/dev/null)" ]; then
        log "setup lock older than 3 h (its node died); removing it"; rmdir "$lock" 2>/dev/null || true
      fi
      sleep 30
    done
    return
  fi
  trap 'rmdir "'"$lock"'" 2>/dev/null || true' EXIT
  setup_python
  local py; py=$(python_path)
  fetch_models "$py"
  check_data "$py"
  log "CPU tests"
  if ! nice -n 10 "$py" -m pytest -q -p no:cacheprovider -p no:logging tests > "$WORK/logs/cpu-tests-$HOST.log" 2>&1; then
    tail -30 "$WORK/logs/cpu-tests-$HOST.log"; echo "CPU tests failed (log above)" >&2; exit 1
  fi
  tail -1 "$WORK/logs/cpu-tests-$HOST.log"
  echo "$(date -Iseconds) $HOST $py" > "$stamp"
  rmdir "$lock" 2>/dev/null || true
  trap - EXIT
}

gpus() {
  if [ -n "${GPUS:-}" ]; then echo "$GPUS" | tr ',' ' '; return; fi
  # does not hang or fail when nvidia-smi does (one lost GPU can cause that)
  "$(python_path)" -m mcopd.gpu_check --list || true
}

# Tests every GPU with a calculation under a time limit before a task is taken. Broken GPUs, and GPUs another program
# holds, get no worker; the others go on. No good GPU: exit code 5.
GPU_BROKEN=5
GOOD_GPUS=
gpu_check() {
  local py=$1 ids out= rc=0
  ids=$(gpus | tr '\n' ' ')
  if [ -z "${ids// /}" ]; then rc=4; else
    log "checking GPU $ids"
    out=$("$py" -m mcopd.gpu_check --idle --ids "$ids") || rc=$?
  fi
  case "$rc:$out" in
    4:) log "NODE BROKEN: no GPU of $HOST passed the check; no task was started. Use another node." >&2; exit $GPU_BROKEN ;;
    [03]:?*) GOOD_GPUS=${out//,/ } ;;
    *) log "the GPU check itself failed (exit $rc); using GPU $ids" >&2; GOOD_GPUS=$ids ;;   # says nothing about them
  esac
}

PIDS=()
# RL dynamic sampling (kept from the multilingual study's change of 2026-11-27): this study uses it from the start,
# so on a fresh $WORK the guard only writes its stamp. If RL results without the stamp exist (made by an older
# checkout), they are moved once to runs-rl-before-dynamic (same layout) and run again: S0-d and grid RL runs
# (main, x), block A, washout RL runs, the gates computed from them (b, m3-pilot, m5, m6) and the analysis.
rl_guard() {
  local stamp=$WORK/runs/.rl-dynamic-sampling R=$WORK/runs dest=$WORK/runs-rl-before-dynamic p rel moved=0
  [ -f "$stamp" ] && return
  if [ -n "$(find "$R/.leases" -name owner.json -mmin -10 2>/dev/null | head -1)" ]; then
    echo "RL results must be moved, but workers still hold leases in $R/.leases (another node?); stop them first" >&2
    exit 1
  fi
  shopt -s nullglob
  for p in "$R"/main/s0d/rl-* "$R"/main/g/rl-* "$R"/x/g/rl-* "$R"/main/a "$R"/main/w/rl-* \
           "$R"/main/gates/b "$R"/main/gates/m3-pilot "$R"/main/gates/m5 "$R"/main/gates/m6 "$R"/analysis; do
    [ -e "$p" ] || continue
    rel=${p#"$R"/}
    mkdir -p "$dest/$(dirname "$rel")"
    mv "$p" "$dest/$rel"
    moved=$((moved + 1))
  done
  shopt -u nullglob
  mkdir -p "$R"
  date -Iseconds > "$stamp"
  [ "$moved" -gt 0 ] && log "RL dynamic sampling: $moved earlier RL result folders moved to $dest; those runs start again"
  return 0
}

# A task that failed twice is skipped until its failure record is deleted. When the code changed since the last start
# (a fix was pulled), the old failures may be the bug that was fixed, so they are cleared and those tasks run again.
code_guard() {
  local cur old stamp=$WORK/runs/.code-sha256
  cur=$(cat src/mcopd/*.py | sha256sum | cut -c1-64)
  if [ -f "$stamp" ]; then old=$(cat "$stamp"); else old=; fi
  [ "$old" = "$cur" ] && return
  if [ -n "$(ls -A "$WORK/runs/.failures" 2>/dev/null)" ]; then
    queue_cmd "$CONFIG" retry-failed >/dev/null
    log "code changed since the last start; failure records cleared, failed tasks run again"
  fi
  echo "$cur" > "$stamp"
}

stop_workers() {
  trap - INT TERM
  log "stopping workers on this node"
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true; done
  wait 2>/dev/null || true
  exit 130
}

# Run the queue of config $1 with $WORKERS_PER_GPU workers per GPU, in the foreground; raw lines on screen with a
# [gpu.k] prefix and in $WORK/logs/<name>-<host>-gpu<g>.<k>.log.
run_workers() {
  local config=$1 name=$2 py g k per=${WORKERS_PER_GPU:-2}
  py=$(python_path)
  PIDS=()
  trap stop_workers INT TERM
  for g in $GOOD_GPUS; do
    for k in $(seq 1 "$per"); do
      local logf=$WORK/logs/$name-$HOST-gpu$g.$k.log
      ( CUDA_VISIBLE_DEVICES=$g exec nice -n 5 "$py" -m mcopd --config "$config" queue worker --wait \
          --stop-file runs/STOP 2>&1 ) > >(tee -a "$logf" | sed -u "s/^/[gpu$g.$k] /") &
      PIDS+=($!)
      sleep 20  # staggered start: model loading and lease checks do not all hit the volume at once
    done
  done
  log "${#PIDS[@]} workers started ($name); logs: $WORK/logs/$name-$HOST-*"
  local rc=0
  for pid in "${PIDS[@]}"; do wait "$pid" || rc=$?; done
  trap - INT TERM
  return $rc
}

queue_cmd() {
  local config=$1; shift
  "$(python_path)" -m mcopd --config "$config" queue "$@"
}

smoke() {
  local stamp=$WORK/.smoke.done
  if [ -f "$stamp" ] && [ "$ACTION" != smoke ]; then log "smoke already passed ($(cat "$stamp"))"; return; fi
  queue_cmd "$SMOKE_CONFIG" retry-failed >/dev/null
  log "smoke: real models, 4 units, few items (outputs in $WORK/smoke-runs, not results)"
  local rc=0 left
  run_workers "$SMOKE_CONFIG" smoke || rc=$?
  queue_cmd "$SMOKE_CONFIG" status --stop-file runs/STOP | tee "$WORK/logs/smoke-status-$HOST.txt" || { err=$?; exit "$((rc ? rc : err))"; }
  [ "$rc" -eq 0 ] || exit "$rc"
  left=$(unfinished "$SMOKE_CONFIG")
  [ -z "$left" ] || { echo "INCOMPLETE: smoke did not finish $left task(s)" >&2; exit 3; }
  "$(python_path)" - <<'PY'
import json, collections
rows = [json.loads(l) for l in open("smoke-runs/queue.log")]
peak = max((r.get("peak_gpu_gb") or 0) for r in rows)
by = collections.defaultdict(float)
for r in rows:
    by[r["task"].split("/")[0]] += r["hours"]
print(f"smoke: {len(rows)} tasks, peak GPU memory {peak} GB per worker; hours by prefix:",
      ", ".join(f"{k} {v:.2f}" for k, v in sorted(by.items())))
PY
  echo "$(date -Iseconds) $HOST" > "$stamp"
}

# Prints the number of unfinished tasks of config $1, or nothing when every listed task is done.
unfinished() {
  "$(python_path)" -c "from mcopd.experiment import Context, load_config, build_queue
c = Context(load_config('$1'))
print(sum(not c.done(t) for t in build_queue(c)) or '')"
}

analyze() {
  "$(python_path)" -m mcopd --config "$CONFIG" analyze
}

# Second scoring of the saved responses with the corrected scorers (src/opdgrid/rescore.py of this repository) and the
# registered and corrected results side by side (runs/analysis/rescore-v2.json). CPU only, registered files unchanged;
# up to $OPD_RESCORE_MINUTES minutes (default 20) per call, the next call continues.
corrected() {
  local cores; cores=$(nproc --all)   # plain nproc answers OMP_NUM_THREADS
  PYTHONPATH=$REPO/../src:$PYTHONPATH CUDA_VISIBLE_DEVICES= nice -n 10 "$(python_path)" -m opdgrid.rescore --study mcopd \
    --config "$CONFIG" run --minutes "${OPD_RESCORE_MINUTES:-20}" --workers "$(( cores > 32 ? 16 : (cores + 1) / 2 ))" \
    >> "$WORK/logs/rescore-$HOST.log" 2>&1 || echo "(second scoring failed, rc $?; see $WORK/logs/rescore-$HOST.log)"
  PYTHONPATH=$REPO/../src:$PYTHONPATH "$(python_path)" -m opdgrid.rescore --study mcopd --config "$CONFIG" compare
}

case "$ACTION" in
  status) queue_cmd "$CONFIG" status "${@:2}" ;;
  retry-failed) queue_cmd "$CONFIG" retry-failed ;;
  rl-check) "$(python_path)" scripts/h100/rl_check.py "$CONFIG" | tee "$WORK/logs/rl-check-$HOST.txt" ;;
  stop) touch runs/STOP; log "runs/STOP created; workers stop after their current task (delete it to run again)" ;;
  analyze) data_guard "$(python_path)"; analyze ;;
  report)
    data_guard "$(python_path)"
    REPORT_DIR=$WORK/reports/$(date -u +%F)
    mkdir -p "$REPORT_DIR"
    OUT="$REPORT_DIR/report-$HOST.txt"
    { echo "== report $(date -u +%FT%TZ) $HOST code $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
      echo; echo "== verdicts"; analyze 2>&1
      echo; corrected 2>&1 || echo "(corrected scorer failed, rc $?)"
      echo; echo "== status"; queue_cmd "$CONFIG" status --full 2>&1
      echo; echo "== rl-check"; "$(python_path)" scripts/h100/rl_check.py "$CONFIG" 2>&1
      echo; echo "== gates"; "$(python_path)" -m mcopd --config "$CONFIG" gates 2>&1 | head -c 200000
      echo; echo "== verdicts.json"; cat runs/analysis/verdicts.json 2>/dev/null | head -c 300000
    } > "$OUT"
    log "report written: $OUT ($(wc -c < "$OUT") bytes)"
    if [ -n "${OPD_REPORT_TO:-}" ]; then
      if tailscale file cp "$OUT" "$OPD_REPORT_TO:" 2>/dev/null || sudo -n tailscale file cp "$OUT" "$OPD_REPORT_TO:"; then
        log "report sent to $OPD_REPORT_TO"
      else
        log "could not send with tailscale; the file is at $OUT"
      fi
    fi ;;
  smoke|workers|all)
    rm -f runs/STOP
    setup
    PY=$(python_path)
    gpu_check "$PY"
    if [ "$ACTION" != workers ] && [ "${SKIP_SMOKE:-0}" != 1 ]; then smoke; fi
    [ "$ACTION" = smoke ] && exit 0
    data_guard "$PY"
    rl_guard
    code_guard
    queue_cmd "$CONFIG" restart-failed || log "could not restart the stopped tasks"
    log "real queue (config $CONFIG)"
    worker_rc=0
    run_workers "$CONFIG" queue || worker_rc=$?
    queue_cmd "$CONFIG" status || { err=$?; exit "$((worker_rc ? worker_rc : err))"; }
    left=$(unfinished "$CONFIG") || { err=$?; exit "$((worker_rc ? worker_rc : err))"; }
    if [ -z "$left" ]; then
      log "queue finished; analysis"
      analyze || { err=$?; exit "$((worker_rc ? worker_rc : err))"; }
      corrected || true
    else
      log "INCOMPLETE: $left task(s) unfinished; worker exit $worker_rc. See status above."
      if [ "$worker_rc" -eq 0 ]; then worker_rc=3; fi
    fi
    exit "$worker_rc"
    ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
