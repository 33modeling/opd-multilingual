#!/usr/bin/env bash
# Size grid (docs/DESIGN-v3-size-grid-2026-11-29.md) on H100 nodes. The same command on every node:
#   bash scripts/grid/run.sh            setup (once, shared, minutes) -> workers at once (models download in the
#                                       background and on demand) -> analysis; SMOKE=1 runs the smoke first
#   bash scripts/grid/run.sh status [--full] [--watch [s]] [--all-nodes]   stage table and summary box last (short);
#                                       --full: time left basis, every unfinished task, grid cells, nodes, health
#   bash scripts/grid/run.sh smoke      the smoke queue only (real models, 3 units, few updates; not results)
#   bash scripts/grid/run.sh workers    the real queue only
#   bash scripts/grid/run.sh analyze    runs-grid/analysis/grid.json (cells, Q1-Q3, Holm)
#   bash scripts/grid/run.sh diagnose   exploratory: why OPD falls below the start and RL (also in report)
#   bash scripts/grid/run.sh report     analyze + status + dry-run totals in a new file every time, the paired
#                                       differences by task and by domain (exploratory, opdgrid domains), and the values
#                                       of the multilingual study the paper still shows as pending ($OPD_MLOPD_RUNS)
#                                       (reports/<UTC date>/grid-report-<host>-<UTC time>.txt, reports/grid-report-latest.txt points to it);
#                                       sent with `tailscale file cp` when OPD_REPORT_TO names a tailnet device
#   bash scripts/grid/run.sh retry-failed | stop
#   bash scripts/grid/run.sh records    design v6-v16 and v18-v29 intermediate records: export runs-grid/analysis/v6-records.jsonl,
#                                       v7- to v16-records.jsonl and verify them (every update, adapters and
#                                       held-out points every <= 25 updates; v8/v9 MGSM runs: r in every measured point)
#   bash scripts/grid/run.sh existing   design v8 step 1 (exploratory): target-language ratio r before / after stage 2
#                                       in runs that already exist (grid v3-v5 and the multilingual study under
#                                       $OPD_MLOPD_RUNS, default $GROUP_VOLUME/<user>/opd-multilingual-acl2027/runs)
# Designs v4 (reverse KL, LoRA r32, lr check, configs/v4.json), v5 (reverse KL in the other 13 cells, configs/v5.json),
# v6 (RL at 128 updates, new-seed replication, 2048 responses, configs/v6.json) and v7 (rollout cap = evaluation cap,
# reverse KL + strict reward, lr chosen on S0 and tested on new seeds, configs/v7.json) and v8 (which stage sets the
# reasoning language: rKL OPD with the T-en teacher, SFT on T-en targets then RL, configs/v8.json) and v9 (OLMo 3 as a
# second model family, new lr seeds, size trend of the reverse-KL language transfer, RL after an English-only T-en SFT
# behind a gate, RL on th/sw, configs/v9.json; OLMo models download on demand) and v10 (RLVR trained for the reverse-KL
# run's training GPU-seconds, evaluated on the full set, configs/v10.json) and v11 (thinking mode with long responses,
# the 0.6B student on new seeds, Qwen2.5 small students, configs/v11.json; Qwen2.5 models download on demand, pinned
# in that file) and v12 (two training stages in relay, stage 1 = the finished grid runs, configs/v12.json; its tasks
# run before the v11 tasks) and v13 (teacher-only evaluations, decoding probes of finished adapters, RLVR with the
# last-number reward, rollout cap 2048 on the language units, the relay for the 1.7B student, and analyses of stored
# evaluation responses, configs/v13.json; its tasks run after v12 and before v11) and v14 (out-of-sample test of the
# prescription: reverse-KL OPD and RLVR that stops at the reverse-KL run's GPU time on nine units no grid run
# trained on, OPD then RLVR on th and sw at equal GPU time, the teacher on those units, configs/v14.json; its tasks run
# after v13 and before v11) and v15 (domain teacher: the 8B teacher trained by RLVR on bn, algebra and mbpp, reverse-KL
# OPD from it and from the base teacher, RLVR stopped at the student's and at the student's plus the teacher's
# GPU time, new seeds 661-731, configs/v15.json; its tasks run after v14 and before v11) and v16 (RLVR with the
# language-checking reward on bn, the grid end points of bn at a 2048-token evaluation limit, code properties of stored
# responses, RLVR started from forward-KL OPD, from reverse-KL OPD with the 8B teacher and from a second SFT stage,
# the confirmation of the order contrast at seeds 581-651 from the handoffs of the v14 seed setup, configs/v16.json; its tasks run after v13 and before v14) and the order stage of v17 (both orders of reverse-KL OPD
# and RLVR on bn evaluated again at 2048 tokens, 32 evaluations of finished adapters, no training,
# configs/v17.json + configs/v17-order.json), v18 (12 conditions x 4 seeds), v19 (both training orders on zh and es, and with OLMo 3 on bn), v20 (both orders on ja, th, ru, fr, sw) v21 (docs/v21.md), v22 (docs/v22.md), v23 (docs/v23.md), v24 (docs/v24.md), v25 (docs/v25.md) and v26 (docs/v26.md) are part of the same queue:
# the plain commands above run, show and analyse it; the finished v3 runs are its controls. Models are checked before any GPU work.
# Workers: GPU pairs for the 2-GPU tasks (large student + 30B-A3B teacher) and single-GPU workers on the rest.
# PAIRS (default 1 per node) = how many GPU pairs; a pair worker takes 2-GPU tasks first and single tasks when none
# is ready. Every GPU is tested first; a broken one gets no worker (src/opdgrid/gpu_check.py), and a node without a
# good GPU takes no task (exit code 5). Storage: code here, everything else under $OPD_WORK (default /group-volume/<cluster user>/opd-grid).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
[ -f "$REPO/.cluster_env.local.sh" ] && . "$REPO/.cluster_env.local.sh"
ACTION=${1:-all}
GV=${GROUP_VOLUME:-/group-volume}
if [ -z "${OPD_USER:-}" ]; then
  OPD_USER=$(id -un)
  if [ -d "$GV" ] && [ ! -d "$GV/$OPD_USER" ]; then
    own=$(find "$GV" -mindepth 1 -maxdepth 1 -type d -user "$(id -u)" -print -quit 2>/dev/null || true)
    [ -n "$own" ] && OPD_USER=$(basename "$own")
  fi
fi
# WORK is decided here only. OPD_WORK is an explicit override: it must name an existing folder (a value left in the
# shell from an older session cannot silently create a new tree), and the line below always says where WORK came from.
if [ -n "${OPD_WORK:-}" ]; then
  [ -d "$OPD_WORK" ] || { echo "refusing OPD_WORK=$OPD_WORK: no such folder (unset OPD_WORK to use $GV/$OPD_USER/opd-grid)" >&2; exit 2; }
  WORK=$OPD_WORK; WORK_FROM=OPD_WORK
else
  WORK=$GV/$OPD_USER/opd-grid; WORK_FROM=default
fi
echo "WORK=$WORK (from $WORK_FROM)" >&2
case "$WORK" in
  "$GV"/*) ;;
  *) [ "${OPD_ALLOW_ANY_WORK:-0}" = 1 ] || { echo "refusing OPD_WORK=$WORK: outputs must live under $GV" >&2; exit 2; } ;;
esac
OLD_WORK=$GV/$OPD_USER/opd-multilingual-acl2027
export OPDGRID_OPS_WORK="$WORK"
HOST=$(hostname -s)
RT=$WORK/runtime/$(id -un)/$HOST
mkdir -p "$WORK/runs-grid" "$WORK/smoke-runs-grid" "$WORK/logs" "$WORK/assets" "$WORK/hf" "$WORK/pylib" "$RT/home" "$RT/tmp" "$RT/cache"
export HOME=$RT/home TMPDIR=$RT/tmp XDG_CACHE_HOME=$RT/cache PIP_CACHE_DIR=$RT/cache/pip
export HF_HOME=$WORK/hf HF_HUB_CACHE=$WORK/hf/hub HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export OPDGRID_FETCH=1   # a task downloads a missing model itself (src/opdgrid/models.py); setup does not wait for all
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export MLOPD_LID_MODEL=$WORK/assets/lid.176.bin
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
export PYTHONPATH=$REPO/src:$WORK/pylib${PYTHONPATH:+:$PYTHONPATH}
PINS=$WORK/model-revisions.json
[ -f "$PINS" ] || echo '{"model_revisions": {}}' > "$PINS"  # filled by the first model download
CONFIG=configs/grid.json,configs/grid-h100.json,$PINS
SMOKE_CONFIG=$CONFIG,configs/grid-smoke.json
CONFIG=$CONFIG,configs/v4.json   # design v4 arms join the same queue (the finished v3 grid runs are their controls)
CONFIG=$CONFIG,configs/v5.json   # design v5: reverse KL in the other 13 T-def cells, same queue (v3 runs are its controls)
CONFIG=$CONFIG,configs/v6.json   # design v6: RL at 128 updates, new-seed replication, 2048-response curves
CONFIG=$CONFIG,configs/v7.json   # design v7: rollout length, answer-line reward term, lr chosen on S0 (after v6)
CONFIG=$CONFIG,configs/v8.json   # design v8: which stage sets the reasoning language (after v7)
CONFIG=$CONFIG,configs/v9.json   # design v9: OLMo family, new seeds, size trend, English-only SFT gate, th/sw (after v8)
CONFIG=$CONFIG,configs/v10.json  # design v10: RLVR at the reverse-KL run's training GPU-seconds, full evaluation (after v9)
CONFIG=$CONFIG,configs/v11.json  # design v11: thinking mode, 0.6B student on new seeds, Qwen2.5 small students (after v10)
CONFIG=$CONFIG,configs/v12.json  # design v12: relay of two training stages from the finished grid runs (queued after v10, before v11)
CONFIG=$CONFIG,configs/v13.json  # design v13: teacher evaluations, decoding probes, last-number reward, long rollout cap, 1.7B relay (after v12, before v11)
CONFIG=$CONFIG,configs/v14.json  # design v14: out-of-sample test of the prescription on nine new units (after v13, before v11)
CONFIG=$CONFIG,configs/v15.json  # design v15: domain teacher (teacher RLVR, OPD from it, RLVR at student / total GPU time; after v14, before v11)
CONFIG=$CONFIG,configs/v16.json  # design v16: language-checking reward, 2048-token evaluation limit on bn, code properties, RLVR after another stage (after v13, before v14)
CONFIG=$CONFIG,configs/v17.json,configs/v17-order.json  # design v17, order stage only: 32 evaluations of finished adapters at 2048 tokens; the full stage is not in this queue
CONFIG=$CONFIG,configs/v18-grid.json  # all 12 v18 conditions in the ordinary leased worker queue
CONFIG=$CONFIG,configs/v19.json  # design v19: both training orders on zh and es (Qwen3) and on bn (OLMo 3), after v18
CONFIG=$CONFIG,configs/v20.json  # design v20: both training orders on ja, th, ru, fr and sw (Qwen3), after v19
CONFIG=$CONFIG,configs/v21.json  # design v21: new seeds, first-stage content, matched starts, instructions, reward rules, 2048 responses, cost
CONFIG=$CONFIG,configs/v24.json  # design v24: RLVR reward for answer and question language, OLMo 3 and Qwen3 on bn (queued before v22)
CONFIG=$CONFIG,configs/v25.json  # design v25: supplement of v24 (zh, es; scheduled language reward; 2,048 responses), before v22
CONFIG=$CONFIG,configs/v22.json  # design v22: one student for eight languages (one, group or language teachers, GRPO and RLOO, shared or routed adapters)
CONFIG=$CONFIG,configs/v23.json  # design v23: both training orders, six more model pairs (OLMo 3, Gemma 4, Llama 3, Qwen2.5, Granite 4.1, Qwen3 8B) x nine languages
CONFIG=$CONFIG,configs/v26.json  # design v26: matched Bengali and German reward attribution and rollout caps
CONFIG=$CONFIG,configs/v27.json  # small-data OPD strength after RLVR (bn, sw, ru, de)
CONFIG=$CONFIG,configs/v28.json  # persistence, transfer and response diagnostics
CONFIG=$CONFIG,configs/v29.json  # explicit instruction at SFT, paired with v27 controls
# OPD_EXTRA_CONFIG: one more JSON merged last (CPU end-to-end check of this script with tiny models; not for runs)
CONFIG=$CONFIG${OPD_EXTRA_CONFIG:+,$OPD_EXTRA_CONFIG}
export OPD_MLOPD_RUNS=${OPD_MLOPD_RUNS:-$OLD_WORK/runs}   # multilingual study runs, read by "v8 --existing" only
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
  log "setup: python environment"
  py=$(python_path)
  if [ -z "$py" ] || ! "$py" -c "import torch, transformers, numpy, fasttext, transformers.models.gemma4" 2>/dev/null; then
    [ -x "$venv/bin/python" ] || "${BASE_PYTHON:-python3}" -m venv "$venv"
    "$venv/bin/pip" install -q --timeout 60 --retries 5 --upgrade pip
    "$venv/bin/pip" install -q --timeout 60 --retries 5 -c constraints/h100-cu126.txt torch --index-url https://download.pytorch.org/whl/cu126 \
        --extra-index-url https://pypi.org/simple
    "$venv/bin/pip" install -q --timeout 60 --retries 5 -c constraints/h100-cu126.txt transformers numpy huggingface-hub safetensors \
        tokenizers fasttext-wheel pytest
    py=$venv/bin/python
  fi
  code_pytest "$py" || "$py" -m pip install -q --target "$WORK/pylib" pytest
  code_pytest "$py" || { echo "pytest is not importable by $py -I (needed by the code executor)" >&2; exit 1; }
  "$py" -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  SETUP_PYTHON=$py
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

# Pin the directory we inspected. Reusing the lock name on another node must not redirect
# a heartbeat, a stale-lock cleanup or an EXIT trap to the new owner's files.
setup_owner() {
  [ "$1" -ef "$WORK/.setup.lock" ] && [ "$(cat "$1/owner" 2>/dev/null)" = "$2" ]
}

drop_setup_lock() {
  local dir=$1 owner=$2
  setup_owner "$dir" "$owner" || return 0
  rm -f "$dir/python.next" "$dir/stamp.next" "$dir/owner"
  if [ "$dir" -ef "$WORK/.setup.lock" ]; then rmdir "$WORK/.setup.lock" 2>/dev/null || true; fi
}

reap_setup_lock() {
  local fd dir owner pid modified lock=$WORK/.setup.lock
  exec {fd}<"$lock" || return 0
  dir=/proc/$$/fd/$fd
  if [ ! -e "$dir/owner" ]; then
    # A node may have died between mkdir and creating owner. Never recursively delete this path.
    modified=$(stat -Lc %Y "$dir" 2>/dev/null || date +%s)
    if (( $(date +%s) - modified > 300 )) && [ "$dir" -ef "$lock" ]; then
      rmdir "$lock" 2>/dev/null || true
    fi
  elif owner=$(cat "$dir/owner" 2>/dev/null); then
    pid=${owner##* }
    modified=$(stat -c %Y "$dir/owner" 2>/dev/null || date +%s)
    if { [[ ${owner%% *} = "$HOST" && "$pid" =~ ^[1-9][0-9]*$ ]] && ! kill -0 "$pid" 2>/dev/null; } ||
       (( $(date +%s) - modified > 300 )); then
      drop_setup_lock "$dir" "$owner"
    fi
  fi
  exec {fd}<&-
}

release_setup() {
  if [ -n "${SETUP_BEAT:-}" ]; then
    kill "$SETUP_BEAT" 2>/dev/null || true
    wait "$SETUP_BEAT" 2>/dev/null || true
  fi
  drop_setup_lock "$SETUP_DIR" "$SETUP_TOKEN"
  exec {SETUP_FD}<&-
}

setup() {
  local stamp=$WORK/.setup.done lock=$WORK/.setup.lock
  while :; do
    if [ -f "$stamp" ]; then log "setup already done ($(cat "$stamp"))"; return; fi
    if mkdir "$lock" 2>/dev/null; then break; fi
    [ -d "$lock" ] || { log "cannot create setup lock $lock" >&2; return 1; }
    reap_setup_lock
    if [ ! -d "$lock" ]; then continue; fi
    log "setup is running on $(cut -d' ' -f1 "$lock/owner" 2>/dev/null || echo '?'); waiting"
    sleep 15
  done
  exec {SETUP_FD}<"$lock"
  SETUP_DIR=/proc/$$/fd/$SETUP_FD
  SETUP_TOKEN="$HOST $(cat /proc/sys/kernel/random/uuid) $$"
  ( set -C; echo "$SETUP_TOKEN" > "$SETUP_DIR/owner" )
  SETUP_BEAT=
  trap release_setup EXIT
  (
    while kill -0 "$$" 2>/dev/null && setup_owner "$SETUP_DIR" "$SETUP_TOKEN"; do
      touch -c "$SETUP_DIR/owner" || exit 1
      sleep 30
    done
  ) </dev/null >/dev/null 2>&1 &
  SETUP_BEAT=$!
  if [ -f "$stamp" ]; then release_setup; trap - EXIT; return; fi
  setup_python
  log "setup: language identifier"
  fetch_lid
  log "setup: data check"
  check_data "$SETUP_PYTHON"
  if ! setup_owner "$SETUP_DIR" "$SETUP_TOKEN"; then
    log "setup ownership changed; refusing to publish" >&2
    return 1
  fi
  echo "$SETUP_PYTHON" > "$SETUP_DIR/python.next"
  echo "$(date -Iseconds) $HOST $SETUP_PYTHON" > "$SETUP_DIR/stamp.next"
  mv -f "$SETUP_DIR/python.next" "$WORK/.python"
  mv -f "$SETUP_DIR/stamp.next" "$stamp"
  release_setup
  trap - EXIT
}

gpus() {
  if [ -n "${GPUS:-}" ]; then echo "$GPUS" | tr ',' ' '; return; fi
  if ! declare -F good_gpus >/dev/null; then
    "$(python_path)" "$REPO/scripts/h100/gpu_check.py" --list
    return $?
  fi
  # does not hang or fail when nvidia-smi does (one lost GPU can cause that)
  "$(python_path)" -m opdgrid.gpu_check --list || true
}

good_gpus() {   # <ids>: those that really compute and are free now (src/opdgrid/gpu_check.py); names the broken ones
  local out rc=0
  out=$("$(python_path)" -m opdgrid.gpu_check --idle --ids "$*") || rc=$?
  case "$rc:$out" in
    4:) ;;                              # none
    [03]:?*) echo "${out//,/ }" ;;
    *) log "the GPU check itself failed (exit $rc); using GPU $*" >&2; echo "$*" ;;   # says nothing about the GPUs
  esac
}

pair_ok() {   # <a,b>: a 2-GPU task moves tensors between the two, so they must work together too
  local rc=0
  "$(python_path)" -m opdgrid.gpu_check --group copy --ids "$1" >/dev/null || rc=$?
  [ "$rc" != 3 ] && [ "$rc" != 4 ]      # any other code: the check itself failed
}

# Background download on each node: the handoff teacher (30B-A3B, needed by the first tasks) first, then smallest
# first; a model another node is downloading is skipped and
# checked again later, so nodes split the downloads. Workers start at once and take tasks whose models are ready
# (a task whose model is missing downloads it itself). Log: $WORK/logs/prefetch-<host>.log
PREFETCH=
prefetch() {
  local models
  models=$("$(python_path)" -c "from opdgrid.grid import load_config
g = load_config('$CONFIG')['grid']
order = ['0.6B', '1.7B', '4B', '8B', '14B', '30B-A3B']
m = set(g['students']) | set(g['teachers']) | {g['handoff_teacher']} | ({g['t_en']['teacher']} if g.get('t_en') else set())
first = [g['handoff_teacher']]   # every task waits on its targets, so the handoff teacher comes first
print(' '.join(first + sorted(m - set(first), key=lambda r: next((i for i, o in enumerate(order) if r.endswith('-' + o)), 99))))")
  local logf=$WORK/logs/prefetch-$HOST.log
  log_start "$logf"
  ( exec setsid nice -n 10 ionice -c3 "$(python_path)" -m opdgrid.models $models ) >> "$logf" 2>&1 &
  PREFETCH=$!
  follow "$logf" "$PREFETCH" download
}

# Background programs (workers, download, second scoring) write to their log file themselves; the screen only follows
# the file. A closed terminal or a lost connection ends this script and the screen, not the programs (before
# 2026-12-25 they wrote through a pipe that died with the terminal, and each worker stopped after its task).
LOG_FROM=1
log_start() { touch "$1"; LOG_FROM=$(( $(stat -c %s "$1") + 1 )); }   # byte the next follow starts at
follow() {   # <log file> <pid> <name on the screen>
  ( trap '' INT; exec tail -c "+$LOG_FROM" --pid="$2" -f "$1" 2>/dev/null ) | ( trap '' INT; exec sed -u "s/^/[$3] /" ) &
}

# A program of an earlier start of this script that is still running on this node: <pid file> <words of its command>
running_pid() {
  local pid words
  pid=$(cat "$1" 2>/dev/null) || return 1
  [ -n "$pid" ] && words=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || return 1
  case "$words" in *"$2"*) echo "$pid" ;; *) return 1 ;; esac
}

# A program started before a `git pull` that added a design keeps the config list of its start and never sees the new
# tasks. It is stopped here and started again with the present list; the task it ran goes on from its last checkpoint.
code_of_checkout() { git -c safe.directory='*' -C "$REPO" log -1 --format=%h -- src configs 2>/dev/null || true; }
stop_older() {   # <pid> <config list of this start> <name> [file with its code version]; false when list and code are the same
  local k words now=""
  [ -z "${4:-}" ] || now=$(code_of_checkout)
  words=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null) || return 0
  case "$words" in *"--config $2 "*) [ -n "$now" ] && [ "$(cat "$4" 2>/dev/null)" != "$now" ] || return 1 ;; esac
  log "$3 $1 was started with an older queue or older code; replacing it"
  kill -TERM -- "-$1" 2>/dev/null || kill -TERM "$1" 2>/dev/null || true
  for ((k = 0; k < 120; k++)); do kill -0 "$1" 2>/dev/null || return 0; sleep 1; done
  kill -KILL -- "-$1" 2>/dev/null || kill -KILL "$1" 2>/dev/null || true   # its lease is seen as dead on this node
  sleep 2
}

FOLLOWED=()
wait_pid() {   # a child of this shell, or a worker of an earlier start
  local rc=0
  wait "$1" 2>/dev/null || rc=$?
  # wait also returns 127 for a child that really exited with that code.
  if [[ "$rc" == 127 && " ${FOLLOWED[*]} " == *" $1 "* ]]; then
    rc=0
    while kill -0 "$1" 2>/dev/null; do sleep 2; done
  fi
  return "$rc"
}

# Second scoring of the saved responses with the corrected scorers (src/opdgrid/rescore.py): CPU only, lowest
# priority, few processes, so the GPU workers keep the node; continues where any node stopped.
RESCORE=
rescore_start() {
  local logf=$WORK/logs/rescore-$HOST.log pidf=$RT/rescore.pid
  if RESCORE=$(running_pid "$pidf" "opdgrid.rescore") && ! stop_older "$RESCORE" "$CONFIG" "second scoring" "$RT/rescore.code"; then
    FOLLOWED+=("$RESCORE")
    log "second scoring is already running (pid $RESCORE)"
    return
  fi
  log_start "$logf"
  ( exec setsid env CUDA_VISIBLE_DEVICES= nice -n 19 ionice -c3 "$(python_path)" -m opdgrid.rescore --config "$CONFIG" run ) \
    >> "$logf" 2>&1 &
  RESCORE=$!
  echo "$RESCORE" > "$pidf"; code_of_checkout > "$RT/rescore.code"
  follow "$logf" "$RESCORE" rescore
}

queue_cmd() { local config=$1; shift; "$(python_path)" -m opdgrid --config "$config" queue "$@"; }

PIDS=()
stop_workers() {
  trap - INT TERM
  log "stopping workers on this node"
  for pid in "${PIDS[@]:-}" $PREFETCH; do [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true; done
  [ -n "$RESCORE" ] && kill -TERM -- "-$RESCORE" 2>/dev/null || true   # its session: the scoring processes too
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && wait_pid "$pid" || true; done
  wait 2>/dev/null || true
  exit 130
}

worker_on() {   # <ids>: pid of a running worker that uses one of these GPUs
  local pidf g
  for pidf in "$RT"/worker-gpu*.pid; do
    g=${pidf##*/worker-gpu}; g=${g%.pid}
    for g in ${g//-/ }; do
      case ",$1," in *",$g,"*) running_pid "$pidf" "queue worker" && return 0 ;; esac
    done
  done
  return 1
}

# Decides which GPUs get a worker, before any task is taken: SETS = one entry per new worker ("0,1" = a pair).
# Broken GPUs are left out first, then the first 2*PAIRS good GPUs form pair workers and the rest single workers (with an
# odd number left the last one is a single worker). No good GPU and no running worker: exit code 5.
GPU_BROKEN=5   # the same number when a worker ends because of its GPU
SETS=()
TAKEN=         # the config the present SETS were made for
take_gpus() {
  local config=$1 all pairs=${PAIRS:-1} k=0 ids pid pidf logf free g failed=0
  read -r -a all <<< "$(gpus | tr '\n' ' ')"
  PIDS=()
  SETS=()
  trap stop_workers INT TERM
  # workers of an earlier start (its terminal was closed) keep their GPUs: they are followed, not started twice
  for pidf in "$RT"/worker-gpu*.pid; do
    pid=$(running_pid "$pidf" "queue worker") || continue
    ids=${pidf##*/worker-gpu}; ids=${ids%.pid}
    free=()
    for g in "${all[@]}"; do case "-$ids-" in *"-$g-"*) ;; *) free+=("$g") ;; esac; done
    [ -z "${GPUS:-}" ] || [ ${#free[@]} -lt ${#all[@]} ] || continue   # not on the GPUs of this start (GPUS=...): left alone
    if stop_older "$pid" "$config" "GPU $ids: worker" "${pidf%.pid}.code"; then continue; fi
    all=("${free[@]}")
    case "$ids" in *-*) pairs=$((pairs - 1)) ;; esac
    PIDS+=("$pid")
    FOLLOWED+=("$pid")
    logf=$(ls -t "$WORK"/logs/*-"$HOST-gpu$ids.log" 2>/dev/null | head -1 || true)
    log "GPU $ids: worker $pid of an earlier start is still running; following it"
    if [ -n "$logf" ]; then log_start "$logf"; follow "$logf" "$pid" "gpu$ids"; fi
  done
  if [ ${#all[@]} -gt 0 ]; then
    log "checking GPU ${all[*]}"
    read -r -a all <<< "$(good_gpus "${all[@]}")"
  fi
  if [ ${#all[@]} -eq 0 ] && [ ${#PIDS[@]} -eq 0 ]; then
    log "NODE BROKEN: no GPU of $HOST passed the check; no task was started. Use another node."
    trap - INT TERM
    return $GPU_BROKEN
  fi
  while [ $k -lt ${#all[@]} ]; do
    if [ $pairs -gt 0 ] && [ $((k + 1)) -lt ${#all[@]} ]; then
      ids="${all[$k]},${all[$((k + 1))]}"
      if pair_ok "$ids"; then SETS+=("$ids"); k=$((k + 2)); pairs=$((pairs - 1)); continue; fi
      log "GPU $ids do not work together; no 2-GPU worker on them"
      failed=$((failed + 1))
      if [ $failed -ge 3 ]; then log "no 2-GPU worker on this node"; pairs=0; fi
    fi
    SETS+=("${all[$k]}"); k=$((k + 1))
  done
  TAKEN=$config
}

# Starts one worker per entry of SETS. Raw log lines on screen with a [gpu..] prefix and in
# $WORK/logs/<name>-<host>-gpu<ids>.log.
run_workers() {
  local config=$1 name=$2 py ids pid logf
  py=$(python_path)
  if [ "$TAKEN" != "$config" ]; then take_gpus "$config" || return $?; fi
  TAKEN=
  for ids in "${SETS[@]}"; do
    if pid=$(worker_on "$ids"); then   # another run.sh of this node started it while this one tested the GPUs
      log "GPU $ids: worker $pid of another start is running there; following it"
      PIDS+=("$pid"); FOLLOWED+=("$pid")
      continue
    fi
    logf=$WORK/logs/$name-$HOST-gpu${ids/,/-}.log
    log_start "$logf"
    # own session: Ctrl-C in the terminal reaches only this script, which then sends each worker one TERM (a
    # worker hit by SIGINT and TERM at once could leave its task lease behind); follow ignores Ctrl-C so the workers'
    # last lines are shown
    ( if ! declare -F good_gpus >/dev/null; then export OPDGRID_WORKER_PROBE=1; fi
      CUDA_VISIBLE_DEVICES=$ids exec setsid nice -n 5 "$py" -m opdgrid --config "$config" queue worker --wait ) \
      >> "$logf" 2>&1 &
    pid=$!
    PIDS+=("$pid")
    echo "$pid" > "$RT/worker-gpu${ids/,/-}.pid"
    code_of_checkout > "$RT/worker-gpu${ids/,/-}.code"
    follow "$logf" "$pid" "gpu$ids"
    sleep 3   # was 20 s per worker (2+ minutes before the last GPU of a node started)
  done
  log "${#PIDS[@]} workers started ($name); logs: $WORK/logs/$name-$HOST-*"
  if [ "${#PIDS[@]}" -eq 0 ]; then
    trap - INT TERM
    log "no GPUs were available for worker startup"
    return 5
  fi
  local rc=0
  for pid in "${PIDS[@]}"; do wait_pid "$pid" || rc=$?; done
  trap - INT TERM
  [ $rc != $GPU_BROKEN ] || log "a GPU of $HOST broke during the run (NODE FAULT above); its task goes on elsewhere"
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
  log "smoke: real models, 3 students (4B x 30B-A3B on 2 GPUs), 2 teachers, 3 units, 1 seed (outputs in smoke-runs-grid, not results)"
  local rc=0 left
  run_workers "$SMOKE_CONFIG" smoke || rc=$?
  queue_cmd "$SMOKE_CONFIG" status | tee "$WORK/logs/smoke-status-$HOST.txt" || { err=$?; exit "$((rc ? rc : err))"; }
  [ "$rc" -eq 0 ] || exit "$rc"
  left=$(unfinished "$SMOKE_CONFIG")
  [ -z "$left" ] || { echo "INCOMPLETE: smoke did not finish $left task(s)" >&2; exit 3; }
  echo "$(date -Iseconds) $HOST" > "$stamp"
}

# Every analysis runs even if an earlier one exits non-zero (e.g. a v6 records PROBLEM); the first non-zero code is
# returned at the end.
analyze() {
  local rc=0 py
  py=$(python_path)
  "$py" -m opdgrid --config "$CONFIG" analyze || rc=$?
  echo; "$py" -m opdgrid --config "$CONFIG" v4 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v5 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v6 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v7 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v8 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v9 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v10 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v11 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v12 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v13 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v14 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v15 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v16 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v17 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v18 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v19 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v20 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v21 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v24 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v25 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v26 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v27 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v28 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v29 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v22 || { [ "$rc" != 0 ] || rc=$?; }
  echo; "$py" -m opdgrid --config "$CONFIG" v23 || { [ "$rc" != 0 ] || rc=$?; }
  return "$rc"
}

# registered and corrected results side by side (runs-grid/analysis/rescore-v2.json)
corrected() { "$(python_path)" -m opdgrid.rescore --config "$CONFIG" compare; }

# every model the queue needs is checked (and fetched if missing) before any GPU work starts; the v3 grid already put
# all of them in $HF_HUB_CACHE, so this normally takes seconds
fetch_first() {
  local models
  models=$("$(python_path)" -c "from opdgrid.grid import load_config
g = load_config('$CONFIG')['grid']
print(' '.join(sorted(set(g['students']) | set(g['teachers']) | {g['handoff_teacher']})))")
  log "models: $models"
  nice -n 10 "$(python_path)" -m opdgrid.models $models 2>&1 | sed -u "s/^/[download] /" \
    || { echo "a model could not be fetched; see above" >&2; exit 1; }
  log "all models present"
}

case "$ACTION" in
  status) OPDGRID_LOG_DIR=$WORK/logs queue_cmd "$CONFIG" status "${@:2}" ;;
  retry-failed) queue_cmd "$CONFIG" retry-failed ;;
  stop) touch runs-grid/STOP smoke-runs-grid/STOP
        log "STOP created (runs-grid, smoke-runs-grid): every worker on every node stops after its current task" ;;
  analyze) analyze ;;
  diagnose) "$(python_path)" -m opdgrid --config "$CONFIG" diagnose ;;
  records) rc=0; "$(python_path)" -m opdgrid --config "$CONFIG" v6 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v7 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v8 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v9 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v10 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v11 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v12 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v13 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v14 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v15 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v16 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v18 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v19 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v20 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v21 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v24 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v25 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v26 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v27 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v28 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v29 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v22 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v23 --records || rc=$?; exit $rc ;;
  existing) "$(python_path)" -m opdgrid --config "$CONFIG" v8 --existing ;;
  report)
    # A new file per report (UTC time in the name): with one fixed name per host an old report could be sent again
    # when the new one was not written; the first line printed below shows the report time.
    read -r DAY STAMP < <(date -u '+%F %Y%m%dT%H%M%SZ')
    REPORT_DIR=$WORK/reports
    if ! mkdir -p "$REPORT_DIR/$DAY" || [ ! -w "$REPORT_DIR/$DAY" ]; then
      REPORT_DIR=$RT/reports
      log "shared reports unavailable; writing the report to $REPORT_DIR/$DAY"
      mkdir -p "$REPORT_DIR/$DAY"
    fi
    OUT="$REPORT_DIR/$DAY/grid-report-$HOST-$STAMP.txt"
    log "report: registered analyses, then up to ${OPD_RESCORE_MINUTES:-20} min of second scoring where it is not finished"
    { echo "== grid report $(date -u +%FT%TZ) $HOST code $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
      if "$(python_path)" -c 'import sys; from opdgrid.ops_audit import fresh_queue; sys.exit(0 if fresh_queue(*sys.argv[1:]) else 1)' runs-grid "$OPD_MLOPD_RUNS"; then
        echo; echo "== analysis"
        echo "No task artifacts yet. Registered analyses, second scoring and intermediate measurements are pending."
        echo "WARNING no results in $WORK/runs-grid (WORK from $WORK_FROM). Folders that hold results:"
        found=$(ls -d "$GV"/*/opd-grid/runs-grid/v* "$GV"/*/opd-grid/runs-grid/analysis 2>/dev/null | sed 's|/runs-grid/.*||' | sort -u || true)
        echo "${found:-  none under $GV/*/opd-grid}"
        echo; echo "== status"
        OPDGRID_STATUS_RESULTS=1 OPDGRID_LOG_DIR=$WORK/logs queue_cmd "$CONFIG" status --full 2>&1 || exit $?
        echo; echo "== measured hours"; echo "(no finished task yet)"
      else
      echo; echo "== analysis"; analyze 2>&1 || echo "(analysis failed, rc $?)"
      echo; echo "== diagnosis"; "$(python_path)" -m opdgrid --config "$CONFIG" diagnose 2>&1 || echo "(diagnosis failed, rc $?)"
      echo; "$(python_path)" -m opdgrid --config "$CONFIG" domains 2>&1 || echo "(by task and domain failed, rc $?)"
      # up to 20 minutes of the second scoring (it continues at the next start or report), then the comparison
      cores=$(nproc --all)   # plain nproc answers OMP_NUM_THREADS
      nice -n 10 "$(python_path)" -m opdgrid.rescore --config "$CONFIG" run --minutes "${OPD_RESCORE_MINUTES:-20}" \
        --workers "$(( cores > 32 ? 16 : (cores + 1) / 2 ))" >> "$WORK/logs/rescore-$HOST.log" 2>&1 \
        || echo "(second scoring failed, rc $?; see $WORK/logs/rescore-$HOST.log)"
      echo; corrected 2>&1 || echo "(corrected scorer failed, rc $?)"
      echo; echo "== status"; OPDGRID_STATUS_RESULTS=1 OPDGRID_LOG_DIR=$WORK/logs queue_cmd "$CONFIG" status --full 2>&1 || echo "(status failed, rc $?)"
      echo; echo "== measured hours"
      if ls runs-grid/queue-logs/*.jsonl >/dev/null 2>&1 || [ -f runs-grid/queue.log ]; then
        cat runs-grid/queue.log runs-grid/queue-logs/*.jsonl 2>/dev/null | tail -c 200000 || true
      else echo "(no finished task yet)"; fi
      echo; echo "== grid.json"
      echo; echo "== v6 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v6 --records 2>&1 | tail -20 || true
      echo; echo "== v7 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v7 --records 2>&1 | tail -20 || true
      echo; echo "== v8 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v8 --records 2>&1 | tail -20 || true
      echo; echo "== v9 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v9 --records 2>&1 | tail -20 || true
      echo; echo "== v10 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v10 --records 2>&1 | tail -20 || true
      echo; echo "== v11 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v11 --records 2>&1 | tail -20 || true
      echo; echo "== v12 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v12 --records 2>&1 | tail -20 || true
      echo; echo "== v13 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v13 --records 2>&1 | tail -20 || true
      echo; echo "== v14 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v14 --records 2>&1 | tail -20 || true
      echo; echo "== v15 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v15 --records 2>&1 | tail -20 || true
      echo; echo "== v16 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v16 --records 2>&1 | tail -20 || true
      echo; echo "== v18 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v18 --records 2>&1 || echo "v18 record verification failed"
      echo; echo "== v19 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v19 --records 2>&1 | tail -20 || true
      echo; echo "== v20 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v20 --records 2>&1 | tail -20 || true
      echo; echo "== v21 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v21 --records 2>&1 | tail -20 || true
      echo; echo "== v24 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v24 --records 2>&1 | tail -20 || true
      echo; echo "== v25 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v25 --records 2>&1 | tail -20 || true
      echo; echo "== v26 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v26 --records 2>&1 | tail -20 || true
      echo; echo "== v27 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v27 --records 2>&1 | tail -20 || true
      echo; echo "== v28 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v28 --records 2>&1 | tail -20 || true
      echo; echo "== v29 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v29 --records 2>&1 | tail -20 || true
      echo; echo "== v22 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v22 --records 2>&1 | tail -20 || true
      echo; echo "== v23 intermediate records"; "$(python_path)" -m opdgrid --config "$CONFIG" v23 --records 2>&1 | tail -20 || true
      echo; echo "== pending paper values (multilingual study, mlopd export of $OPD_MLOPD_RUNS)"
      if [ -d "$OPD_MLOPD_RUNS" ]; then
        "$(python_path)" -m mlopd --config configs/h100.json export --runs "$OPD_MLOPD_RUNS" \
          --workers-per-gpu 2 2>&1 || echo "(export failed, rc $?)"
      else echo "(no runs folder at $OPD_MLOPD_RUNS)"; fi
      for J in runs-grid/analysis/v29.json runs-grid/analysis/v28.json runs-grid/analysis/v27.json runs-grid/analysis/v26.json runs-grid/analysis/v25.json runs-grid/analysis/v24.json runs-grid/analysis/v23.json runs-grid/analysis/v22.json runs-grid/analysis/v21.json runs-grid/analysis/v20.json runs-grid/analysis/v19.json runs-grid/analysis/v18.json runs-grid/analysis/domains.json runs-grid/analysis/v17.json runs-grid/analysis/v16.json runs-grid/analysis/v15.json runs-grid/analysis/v14.json runs-grid/analysis/v13.json runs-grid/analysis/v13-lid-sheet.json runs-grid/analysis/v13-lid-sheet-key.json runs-grid/analysis/v12.json runs-grid/analysis/v11.json runs-grid/analysis/v10.json runs-grid/analysis/v9.json runs-grid/analysis/v8.json runs-grid/analysis/v7.json runs-grid/analysis/v6.json runs-grid/analysis/v5.json runs-grid/analysis/v4.json runs-grid/analysis/grid.json; do
        echo "-- $J"
        if [ ! -f "$J" ]; then echo "(none)"
        elif [ "$J" = runs-grid/analysis/v28.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v28 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v29.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v29 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v27.json ]; then cat "$J"
        else head -c 300000 "$J"; fi
      done
      fi
    } > "$OUT.part" || { echo "report could not be written to $OUT.part" >&2; exit 1; }
    mv "$OUT.part" "$OUT"
    ln -sfnT "$DAY/$(basename "$OUT")" "$REPORT_DIR/grid-report-latest.txt" || log "cannot update latest report link"
    log "report written: $OUT ($(wc -c < "$OUT") bytes)"
    log "first line: $(head -1 "$OUT")"
    log "$("$(python_path)" "$REPO/scripts/short_report.py" "$OUT" || echo "(no short copy; the full file is complete)")"
    if [ -n "${OPD_REPORT_TO:-}" ]; then
      tailscale file cp "$OUT" "$OPD_REPORT_TO:" 2>/dev/null || sudo -n tailscale file cp "$OUT" "$OPD_REPORT_TO:" \
        || log "could not send with tailscale; the file is at $OUT"
    fi ;;
  smoke|workers|all)
    rm -f runs-grid/STOP smoke-runs-grid/STOP
    setup
    PY=$(python_path)
    fetch_first
    # the smoke is opt-in (bash scripts/grid/run.sh smoke or SMOKE=1): it needed the 4B and 30B-A3B downloads before
    # any real task could start; a broken cell now only stops its own tasks (2 failures each), the rest keeps running
    if [ "$ACTION" = smoke ] || [ "${SMOKE:-0}" = 1 ]; then smoke; fi
    [ "$ACTION" = smoke ] && exit 0
    log "real queue including v18 (config $CONFIG)"
    # before anything else touches the queue: a node without a good GPU must not use up a restart of STOPPED tasks
    take_gpus "$CONFIG" || exit $?
    queue_cmd "$CONFIG" restart-failed || log "could not restart the STOPPED tasks"
    rescore_start
    worker_rc=0
    run_workers "$CONFIG" queue || worker_rc=$?
    [ -n "$PREFETCH" ] && kill -TERM "$PREFETCH" 2>/dev/null || true
    if [ -e runs-grid/STOP ]; then kill -TERM -- "-$RESCORE" 2>/dev/null || true; fi   # a stop asks for the whole node
    queue_cmd "$CONFIG" status || { err=$?; exit "$((worker_rc ? worker_rc : err))"; }
    left=$(unfinished "$CONFIG") || { err=$?; exit "$((worker_rc ? worker_rc : err))"; }
    if [ -z "$left" ]; then log "queue finished; analysis"
    else
      log "INCOMPLETE: $left task(s) unfinished; worker exit $worker_rc. The next start resumes on shared storage."
      if [ "$worker_rc" -eq 0 ]; then worker_rc=3; fi
    fi
    analyze || true
    if kill -0 "$RESCORE" 2>/dev/null; then
      log "second scoring of saved responses goes on (CPU only; Ctrl-C stops it, the next start or report continues)"
      trap stop_workers INT TERM
      wait_pid "$RESCORE" || true
      trap - INT TERM
    fi
    corrected || true
    exit "$worker_rc" ;;
  *) sed -n '2,24p' "$0"; exit 2 ;;
esac
