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
#   bash scripts/grid/run.sh records    design v6-v16 and v18-v40 intermediate records: export runs-grid/analysis/v6-records.jsonl,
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
# is ready; its other GPU then runs single tasks too, in a second worker process (src/opdgrid/second.py). Every GPU is tested first; a broken one gets no worker (src/opdgrid/gpu_check.py), and a node without a
# good GPU takes no task (exit code 5). Storage: code here, everything else under $OPD_WORK (default /group-volume/<cluster user>/opd-grid).
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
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
if [ "$ACTION" = status ] && [ -d "$WORK/runs-grid" ] && [ ! -w "$WORK" ]; then   # an account that may only read
  RT=$(mktemp -d); trap 'rm -rf "$RT"' EXIT
  mkdir -p "$RT/home" "$RT/tmp" "$RT/cache"
else
mkdir -p "$WORK/runs-grid" "$WORK/smoke-runs-grid" "$WORK/logs" "$WORK/assets" "$WORK/hf" "$WORK/pylib" "$RT/home" "$RT/tmp" "$RT/cache"
fi
export HOME=$RT/home TMPDIR=$RT/tmp XDG_CACHE_HOME=$RT/cache PIP_CACHE_DIR=$RT/cache/pip
export HF_HOME=$WORK/hf HF_HUB_CACHE=$WORK/hf/hub HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export OPDGRID_LOCAL_MODELS=$GV/models   # a copy of the pinned commit there is used in place of a download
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
[ -f "$PINS" ] || [ -w "$WORK" ] || PINS=$RT/model-revisions.json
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
CONFIG=$CONFIG,configs/v30.json  # design v30: OPD problems, English-only OPD, resumed RLVR on zh and es (workers take it after v25)
CONFIG=$CONFIG,configs/v31.json  # design v31: OPD in anchor languages after RLVR on eight languages (workers take it after v30)
CONFIG=$CONFIG,configs/v32.json  # design v32: opd-v30 on fr, ja and th (workers take it after v31)
CONFIG=$CONFIG,configs/v33.json  # design v33: eight-language RLVR across models, after existing studies
CONFIG=$CONFIG,configs/v34.json  # design v34: one OPD anchor per language group, four students (workers take it after v30)
CONFIG=$CONFIG,configs/v35.json  # design v35: OPD on 1, 2 and 4 problems, and one problem repeated (workers take it after v31)
CONFIG=$CONFIG,configs/v36.json  # design v36: OPD with matched loss token counts and 100 more RLVR updates
CONFIG=$CONFIG,configs/v37.json  # rank anchor languages on a fresh OPD grid
CONFIG=$CONFIG,configs/v38.json  # Bengali OPD: one measurement per problem, 0 through 25
CONFIG=$CONFIG,configs/v39.json  # design v39: shared RLVR with Gemma, Granite and Qwen2.5, Python tests of every shared student
CONFIG=$CONFIG,configs/v40.json  # design v40: reading, nine more languages, other recovery methods and prompts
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

PROBE="import torch, transformers, numpy, fasttext, transformers.models.gemma4"   # what the tasks import
REQ=$( { echo "$PROBE"; cat constraints/h100-cu126.txt 2>/dev/null || true; } | cksum | cut -d' ' -f1)   # in the setup stamp

setup_python() {
  local py venv=$WORK/.venv-cu126
  log "setup: python environment"
  py=$(python_path)
  if [ -z "$py" ] || ! "$py" -c "$PROBE" 2>/dev/null; then
    # an update of a finished setup gets a folder of its own: running workers keep the packages they started with
    [ ! -f "$WORK/.setup.done" ] || venv=$venv-$REQ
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

get_url() {   # <url> <file>; with python where the node image has no curl
  if command -v curl >/dev/null; then curl -fsSL --retry 3 --max-time 900 -o "$2" "$1"; return; fi
  "${SETUP_PYTHON:-$(python_path)}" - "$1" "$2" <<'PY'
import sys, time, urllib.request
end = time.monotonic() + 900
for attempt in range(4):
    try:
        with urllib.request.urlopen(sys.argv[1], timeout=60) as source, open(sys.argv[2], "wb") as target:
            while block := source.read(1 << 20):
                target.write(block)
                if time.monotonic() > end:
                    sys.exit(f"{sys.argv[1]}: not finished in 15 min")
        break
    except OSError as error:
        print(f"{sys.argv[1]}: {error}", file=sys.stderr)
        if attempt == 3:
            sys.exit(1)
        time.sleep(2 ** attempt)
PY
}

fetch_lid() {
  local target=$MLOPD_LID_MODEL
  if [ -f "$target" ] && echo "$LID_SHA  $target" | sha256sum -c --quiet 2>/dev/null; then return; fi
  if [ -f "$OLD_WORK/assets/lid.176.bin" ]; then cp "$OLD_WORK/assets/lid.176.bin" "$target.part"; mv "$target.part" "$target"; fi
  if [ -f "$target" ] && echo "$LID_SHA  $target" | sha256sum -c --quiet 2>/dev/null; then return; fi
  for url in https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin \
             "$HF_ENDPOINT/julien-c/fasttext-language-id/resolve/9f2e94d2fd6b2615d26f5ec5b34cf7e2f38cb86e/lid.176.bin"; do
    if get_url "$url" "$target.part" && echo "$LID_SHA  $target.part" | sha256sum -c --quiet; then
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

# Which process a pid names: only on the same boot and in the same pid namespace (as lease.node_id); host names repeat.
NODE_ID=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null)/$(readlink /proc/self/ns/pid 2>/dev/null) || true
started() { sed 's/^.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f20; }   # start time of a process, empty when it is gone
volume_age() {   # <file or folder>: seconds since its last change by the clock of the file server, not of this node
  local probe=$WORK/.clock-$HOST-$$ now changed
  { : > "$probe"; } 2>/dev/null || true
  now=$(stat -c %Y "$probe" 2>/dev/null || date +%s); rm -f "$probe"
  changed=$(stat -Lc %Y "$1" 2>/dev/null || echo "$now")
  echo $((now - changed))
}

reap_setup_lock() {
  local fd dir owner pid node start lock=$WORK/.setup.lock
  exec {fd}<"$lock" || return 0
  dir=/proc/$$/fd/$fd
  if [ ! -e "$dir/owner" ]; then
    # A node may have died between mkdir and creating owner. Never recursively delete this path.
    if (( $(volume_age "$dir") > 300 )) && [ "$dir" -ef "$lock" ]; then
      rmdir "$lock" 2>/dev/null || true
    fi
  elif owner=$(cat "$dir/owner" 2>/dev/null); then
    read -r _ _ node start pid <<< "$owner" || true   # an owner of older code has no node and start: only its age decides
    if { [[ -n "$pid" && "$node" = "$NODE_ID" ]] && [ "$(started "$pid")" != "$start" ]; } ||
       (( $(volume_age "$dir/owner") > 300 )); then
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

setup_ready() { [ -f "$WORK/.setup.done" ] && [ "$(sed -n 's/.* req=//p' "$WORK/.setup.done")" = "$REQ" ]; }

setup() {
  local stamp=$WORK/.setup.done lock=$WORK/.setup.lock
  while :; do
    if setup_ready; then log "setup already done ($(cat "$stamp"))"; return; fi
    if mkdir "$lock" 2>/dev/null; then break; fi
    [ -d "$lock" ] || { log "cannot create setup lock $lock" >&2; return 1; }
    reap_setup_lock
    if [ ! -d "$lock" ]; then continue; fi
    log "setup is running on $(cut -d' ' -f1 "$lock/owner" 2>/dev/null || echo '?'); waiting"
    sleep 15
  done
  exec {SETUP_FD}<"$lock"
  SETUP_DIR=/proc/$$/fd/$SETUP_FD
  SETUP_TOKEN="$HOST $(cat /proc/sys/kernel/random/uuid) $NODE_ID $(started $$) $$"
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
  if setup_ready; then release_setup; trap - EXIT; return; fi
  setup_python
  if [ ! -f "$stamp" ]; then   # else only the packages changed since that setup
    log "setup: language identifier"
    fetch_lid
    log "setup: data check"
    check_data "$SETUP_PYTHON"
  fi
  if ! setup_owner "$SETUP_DIR" "$SETUP_TOKEN"; then
    log "setup ownership changed; refusing to publish" >&2
    return 1
  fi
  echo "$SETUP_PYTHON" > "$SETUP_DIR/python.next"
  echo "$(date -Iseconds) $HOST $SETUP_PYTHON req=$REQ" > "$SETUP_DIR/stamp.next"
  mv -f "$SETUP_DIR/python.next" "$WORK/.python"
  mv -f "$SETUP_DIR/stamp.next" "$stamp"
  release_setup
  trap - EXIT
}

torch_ready() {   # every task needs it: without it each one would fail and be STOPPED (exit code 2, no task taken)
  local rc=0
  # --foreground: without it Ctrl-C does not reach the import, and bash then goes on as if nobody had pressed it
  timeout --foreground 900 "$(python_path)" -c "import sys, torch, transformers
if not torch.version.cuda and not '${OPD_EXTRA_CONFIG:-}': sys.exit(f'torch {torch.__version__} has no CUDA support')" || rc=$?
  [ "$rc" != 124 ] || { log "importing torch took over 15 min (slow shared volume); going on"; return 0; }
  [ "$rc" = 0 ] || { log "$(python_path) cannot run the tasks (see above); no task was started" >&2; exit 2; }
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
cfg = load_config('$CONFIG')
g, pins = cfg['grid'], cfg.get('model_revisions') or {}
order = ['0.6B', '1.7B', '4B', '8B', '14B', '30B-A3B']
m = set(g['students']) | set(g['teachers']) | {g['handoff_teacher']} | ({g['t_en']['teacher']} if g.get('t_en') else set())
first = [g['handoff_teacher']]   # every task waits on its targets, so the handoff teacher comes first
names = first + sorted(m - set(first), key=lambda r: next((i for i, o in enumerate(order) if r.endswith('-' + o)), 99))
print(' '.join(f'{r}={pins[r]}' if pins.get(r) else r for r in names))")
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
unlock_all() { local g; for g in "${!LOCKS[@]}"; do unlock_gpu "$g"; done; }   # in a child: only a worker keeps the GPU locks
log_start() { touch "$1"; LOG_FROM=$(( $(stat -c %s "$1") + 1 )); }   # byte the next follow starts at
follow() {   # <log file> <pid> <name on the screen>
  ( unlock_all; trap '' INT
    ( exec tail -c "+$LOG_FROM" --pid="$2" -f "$1" 2>/dev/null ) | ( exec sed -u "s/^/[$3] /" ) ) &
}

alive() {   # <pid>: kill -0 also finds a dead program of another start that the first process of the container never reaps
  local s
  kill -0 "$1" 2>/dev/null || return 1
  s=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  case "${s##*) }" in "Z $$ "*) return 0 ;; [ZX]*) return 1 ;; esac   # our own child: wait gives its exit code
}
# Told to stop: another start of this node that watches the same worker must not replace it or count a failure (ended).
asked() { { : > "$RT/asked-$1"; } 2>/dev/null || true; }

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
  asked "$1"
  kill -TERM -- "-$1" 2>/dev/null || kill -TERM "$1" 2>/dev/null || true
  for ((k = 0; k < 120; k++)); do alive "$1" || return 0; sleep 1; done
  end_hard "$1" "$2"
}
end_hard() {   # <pid> <config>: KILL, and give its task back without a failure: it had been asked to stop
  kill -KILL -- "-$1" 2>/dev/null || kill -KILL "$1" 2>/dev/null || true
  sleep 2
  timeout 300 "$(python_path)" -m opdgrid --config "$2" queue ended --pid "$1" --asked || true
}

FOLLOWED=()
wait_pid() {   # a child of this shell, or a worker of an earlier start
  local rc=0
  wait "$1" 2>/dev/null || rc=$?
  # wait also returns 127 for a child that really exited with that code.
  if [[ "$rc" == 127 && " ${FOLLOWED[*]} " == *" $1 "* ]]; then
    rc=0
    while alive "$1"; do sleep 2; done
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
  ( unlock_all; exec setsid env CUDA_VISIBLE_DEVICES= nice -n 19 ionice -c3 "$(python_path)" -m opdgrid.rescore --config "$CONFIG" run ) \
    >> "$logf" 2>&1 &
  RESCORE=$!
  echo "$RESCORE" > "$pidf"; code_of_checkout > "$RT/rescore.code"
  follow "$logf" "$RESCORE" rescore
}

queue_cmd() { local config=$1; shift; "$(python_path)" -m opdgrid --config "$config" queue "$@"; }

stop_workers() {
  local pid all=() left=() end=$((SECONDS + STOP_SECONDS))
  trap '' INT TERM   # a second Ctrl-C must not leave a hung worker behind with its GPU
  log "stopping workers on this node"
  all=("${ON[@]}" $PREFETCH $RESCORE)
  for pid in "${ON[@]}" $PREFETCH; do asked "$pid"; kill -TERM "$pid" 2>/dev/null || true; done
  [ -n "$RESCORE" ] && kill -TERM -- "-$RESCORE" 2>/dev/null || true   # its session: the scoring processes too
  while :; do
    left=()
    for pid in "${all[@]}"; do if alive "$pid"; then left+=("$pid"); fi; done
    if [ ${#left[@]} -eq 0 ] || [ "$SECONDS" -ge "$end" ]; then break; fi
    sleep 1
  done
  for pid in "${left[@]}"; do
    log "process $pid did not stop in $STOP_SECONDS s; killing it"
    end_hard "$pid" "$CONFIG"
  done
  sleep 2   # the last lines of the logs reach the screen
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
# One worker per GPU: a lock on a node-local file per GPU, taken before the GPU test, held by this script while it may
# start a worker there and by the worker for its whole life (it inherits the descriptor). The file holds the worker's pid.
# Node-local: host names can repeat, and the kernel drops the lock with the process.
LOCK_ROOT=/tmp                 # fixed: two starts must look in the same place; only the tests use another folder
if [ "${OPD_ALLOW_ANY_WORK:-}" = 1 ] && [ -n "${OPD_LOCK_ROOT:-}" ]; then LOCK_ROOT=$OPD_LOCK_ROOT; fi
LOCK_DIR=$LOCK_ROOT/opd-grid-$(id -u)-$(printf %s "$WORK" | cksum | cut -d' ' -f1)
LOCK_WAIT_SECONDS=2400         # another start of this node: its GPU test and the start of its worker
STOP_SECONDS=${OPD_STOP_SECONDS:-120}   # from TERM to KILL: a worker saves and gives its task back
MAX_RESTARTS=3                 # new workers per GPU set in place of ones that died, per start of this script
declare -A ON=() LOCKS=() DEATHS=()    # by GPU set: pid of its worker, number of replaced workers; by GPU: descriptor
CLAIM_END=0    # when claim gives up: one limit for all GPUs, they are waited for one after the other
BUSY=()        # GPUs whose lock another start of this node holds

lock_gpu() {   # <gpu>: false when another start or its worker has it
  local fd= rc=0
  [ -z "${LOCKS[$1]:-}" ] || return 0
  mkdir -p "$LOCK_DIR" 2>/dev/null || true
  if { exec {fd}<>"$LOCK_DIR/gpu$1.lock"; } 2>/dev/null; then flock -n -E 3 "$fd" 2>/dev/null || rc=$?; else rc=2; fi
  if [ "$rc" = 0 ]; then LOCKS[$1]=$fd; return 0; fi
  if [ -n "$fd" ]; then exec {fd}<&-; fi
  [ "$rc" != 3 ] || return 1
  log "GPU $1: cannot lock $LOCK_DIR/gpu$1.lock; going on without the lock, do not start run.sh twice at once"
}
unlock_gpu() { local fd=${LOCKS[$1]:-}; if [ -n "$fd" ]; then exec {fd}<&-; unset "LOCKS[$1]"; fi; }

# "<pid> <ids>" of every worker of an earlier or parallel start on this node, ids as in "0-1"
workers_here() {
  local f pid ids seen=" "
  for f in "$RT"/worker-gpu*.pid "$LOCK_DIR"/gpu*.lock; do
    [ -f "$f" ] && pid=$(running_pid "$f" "queue worker") || continue
    case "$seen" in *" $pid "*) continue ;; esac
    case "$f" in
      *.pid) ids=${f##*/worker-gpu}; ids=${ids%.pid} ;;
      *) ids=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | tr , -) ;;
    esac
    [ -n "$ids" ] || continue
    seen="$seen$pid "
    echo "$pid $ids"
  done
}
attach() {   # <pid> <ids "0-1">: follow a worker this start did not start
  local logf
  ON[${2/-/,}]=$1
  FOLLOWED+=("$1")
  logf=$(ls -t "$WORK"/logs/*-"$HOST-gpu$2.log" 2>/dev/null | head -1 || true)
  if [ -n "$logf" ]; then log_start "$logf"; follow "$logf" "$1" "gpu$2"; fi
}

take_gpus() {
  local config=$1 all pairs=${PAIRS:-1} k=0 ids pid free g failed=0 replaced=" " end
  read -r -a all <<< "$(gpus | tr '\n' ' ')"
  ON=()
  SETS=()
  BUSY=()
  trap stop_workers INT TERM
  # workers of an earlier start (its terminal was closed) keep their GPUs: they are followed, not started twice
  while read -r pid ids; do
    [ -n "$pid" ] || continue
    free=()
    for g in "${all[@]}"; do case "-$ids-" in *"-$g-"*) ;; *) free+=("$g") ;; esac; done
    [ -z "${GPUS:-}" ] || [ ${#free[@]} -lt ${#all[@]} ] || continue   # not on the GPUs of this start (GPUS=...): left alone
    if stop_older "$pid" "$config" "GPU $ids: worker" "$RT/worker-gpu$ids.code"; then replaced="$replaced${ids//-/ } "; continue; fi
    all=("${free[@]}")
    case "$ids" in *-*) pairs=$((pairs - 1)) ;; esac
    log "GPU $ids: worker $pid of an earlier start is still running; following it"
    attach "$pid" "$ids"
  done <<< "$(workers_here)"
  free=()
  end=$((SECONDS + 30))
  for g in "${all[@]}"; do
    # the start that watched a worker replaced above lets go of the lock a few seconds later; as BUSY its two GPUs
    # would get single workers and no 2-GPU task could run here
    while ! lock_gpu "$g"; do
      case "$replaced" in *" $g "*) if [ "$SECONDS" -lt "$end" ]; then sleep 1; continue; fi ;; esac
      BUSY+=("$g"); continue 2
    done
    free+=("$g")
  done
  all=("${free[@]}")
  if [ ${#all[@]} -gt 0 ]; then
    log "checking GPU ${all[*]}"
    read -r -a all <<< "$(good_gpus "${all[@]}")"
    for g in "${free[@]}"; do case " ${all[*]} " in *" $g "*) ;; *) unlock_gpu "$g" ;; esac; done
  fi
  if [ ${#all[@]} -eq 0 ] && [ ${#ON[@]} -eq 0 ] && [ ${#BUSY[@]} -eq 0 ]; then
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

start_worker() {   # <ids "0,1"> <config> <name>; the locks of its GPUs are held
  local ids=$1 config=$2 name=$3 py logf=$WORK/logs/$3-$HOST-gpu${1/,/-}.log
  py=$(python_path)
  log_start "$logf"
  # own session: Ctrl-C in the terminal reaches only this script, which then sends each worker one TERM (a
  # worker hit by SIGINT and TERM at once could leave its task lease behind); follow ignores Ctrl-C so the workers'
  # last lines are shown
  ( if ! declare -F good_gpus >/dev/null; then export OPDGRID_WORKER_PROBE=1; fi
    for g in "${!LOCKS[@]}"; do case ",$ids," in
      *",$g,"*) echo "$BASHPID" > "$LOCK_DIR/gpu$g.lock" ;;
      *) unlock_gpu "$g" ;;
    esac; done 2>/dev/null
    CUDA_VISIBLE_DEVICES=$ids exec setsid nice -n 5 "$py" -m opdgrid --config "$config" queue worker --wait ) \
    >> "$logf" 2>&1 &
  ON[$ids]=$!
  rm -f "$RT/asked-${ON[$ids]}"   # of an earlier process with this number
  echo "${ON[$ids]}" > "$RT/worker-gpu${ids/,/-}.pid"
  code_of_checkout > "$RT/worker-gpu${ids/,/-}.code"
  follow "$logf" "${ON[$ids]}" "gpu$ids"
}

# <gpu>: another start of this node has it. Follow the worker it starts; when it goes without one, test the GPU and
# start a worker here.
claim() {
  local g=$1 config=$2 name=$3 pid ids
  while :; do
    for ids in "${!ON[@]}"; do case ",$ids," in *",$g,"*) return 0 ;; esac; done
    while read -r pid ids; do
      case "-$ids-" in *"-$g-"*)
        log "GPU $ids: worker $pid of another start is running there; following it"
        attach "$pid" "$ids"; return 0 ;; esac
    done <<< "$(workers_here)"
    if lock_gpu "$g"; then
      if [ "$(good_gpus "$g" | tr -d ' ')" = "$g" ]; then start_worker "$g" "$config" "$name"; else unlock_gpu "$g"; fi
      return 0
    fi
    if [ "$SECONDS" -ge "$CLAIM_END" ]; then
      log "GPU $g: another process holds $LOCK_DIR/gpu$g.lock but no worker runs there; going on without this GPU"
      return 0
    fi
    sleep 1
  done
}

# <ids> <config> <name>: its worker is gone. One that died by itself costs its task one failure (Leases.worker_ended)
# and is replaced, up to MAX_RESTARTS times; before, a task that crashes the process emptied one GPU after the other.
ended() {
  local ids=$1 config=$2 name=$3 pid=${ON[$1]} code=0 ask= again= out held=yes args=() good=() g
  unset "ON[$ids]"
  wait_pid "$pid" || code=$?
  args=(--pid "$pid")
  case " ${FOLLOWED[*]:-} " in *" $pid "*) ask=yes ;; esac     # no exit code: the lease it left tells
  case "$code" in 132|134|135|136|137|139)                     # ILL ABRT BUS FPE KILL SEGV
    log "GPU $ids: worker $pid was killed by signal $((code - 128))"
    kill -KILL -- "-$pid" 2>/dev/null || true                  # what it started would keep the GPU
    args+=(--signal $((code - 128))); ask=yes; again=again ;; esac
  if [ -e "$RT/asked-$pid" ]; then rm -f "$RT/asked-$pid"; args+=(--asked); ask=yes; again=; fi
  if [ -n "$ask" ] && out=$(queue_cmd "$config" ended "${args[@]}"); then
    case "$out" in *again) again=again ;; *) again= ;; esac
  fi
  if [ "$again" = again ] && [ "${DEATHS[$ids]:-0}" -ge "$MAX_RESTARTS" ]; then
    log "GPU $ids: $MAX_RESTARTS workers were replaced already; no new one in this start"
  elif [ "$again" = again ]; then
    DEATHS[$ids]=$((${DEATHS[$ids]:-0} + 1))
    log "GPU $ids: a new worker takes over (${DEATHS[$ids]} of at most $MAX_RESTARTS)"
    for g in ${ids//,/ }; do lock_gpu "$g" || held=; done
    if [ -n "$held" ]; then
      read -r -a good <<< "$(good_gpus ${ids//,/ })"
      if [ "${good[*]}" = "${ids//,/ }" ] && { [ ${#good[@]} -eq 1 ] || pair_ok "$ids"; }; then
        start_worker "$ids" "$config" "$name"
        return 0
      fi
      for g in ${ids//,/ }; do case " ${good[*]} " in
        *" $g "*) start_worker "$g" "$config" "$name" ;;       # one GPU of a pair is left
        *) unlock_gpu "$g" ;;
      esac; done
      return 0
    fi
    CLAIM_END=$((SECONDS + LOCK_WAIT_SECONDS))
    for g in ${ids//,/ }; do unlock_gpu "$g"; claim "$g" "$config" "$name"; done
    return 0
  fi
  for g in ${ids//,/ }; do unlock_gpu "$g"; done
  if [ "$code" != 0 ]; then WORKERS_RC=$code; fi
}

# Starts one worker per entry of SETS and waits for all of them. Raw log lines on screen with a [gpu..] prefix and in
# $WORK/logs/<name>-<host>-gpu<ids>.log.
run_workers() {
  local config=$1 name=$2 ids pid g
  if [ "$TAKEN" != "$config" ]; then take_gpus "$config" || return $?; fi
  TAKEN=
  WORKERS_RC=0
  for ids in "${SETS[@]}"; do
    if pid=$(worker_on "$ids"); then   # a start of older code, which takes no lock, was faster
      log "GPU $ids: worker $pid of another start is running there; following it"
      ON[$ids]=$pid; FOLLOWED+=("$pid")
      for g in ${ids//,/ }; do unlock_gpu "$g"; done
      continue
    fi
    start_worker "$ids" "$config" "$name"
    sleep 3   # was 20 s per worker (2+ minutes before the last GPU of a node started)
  done
  if [ ${#BUSY[@]} -gt 0 ]; then log "GPU ${BUSY[*]}: another start on this node is testing them; waiting to follow its workers"; fi
  CLAIM_END=$((SECONDS + LOCK_WAIT_SECONDS))
  for g in "${BUSY[@]}"; do claim "$g" "$config" "$name"; done
  log "${#ON[@]} workers started ($name); logs: $WORK/logs/$name-$HOST-*"
  if [ "${#ON[@]}" -eq 0 ]; then
    trap - INT TERM
    log "no GPUs were available for worker startup"
    return 5
  fi
  while [ ${#ON[@]} -gt 0 ]; do
    for ids in "${!ON[@]}"; do
      if ! alive "${ON[$ids]}"; then ended "$ids" "$config" "$name"; fi
    done
    if [ ${#ON[@]} -gt 0 ]; then sleep 2; fi
  done
  trap - INT TERM
  [ $WORKERS_RC != $GPU_BROKEN ] || log "a GPU of $HOST broke during the run (NODE FAULT above); its task goes on elsewhere"
  return $WORKERS_RC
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
# One process reads the queue and the completion records once and forks the analyses (src/opdgrid/report_all.py).
analyze() (
  tmp=$(mktemp -d) || exit 1
  trap 'rm -rf "$tmp"' EXIT
  rc=0
  "$(python_path)" -m opdgrid.report_all --config "$CONFIG" --dir "$tmp" || rc=$?
  cat "$tmp/analysis.txt" || exit 1
  exit "$rc"
)

# registered and corrected results side by side (runs-grid/analysis/rescore-v2.json)
corrected() { "$(python_path)" -m opdgrid.rescore --config "$CONFIG" compare; }

# every model the queue needs is checked (and fetched if missing) before any GPU work starts; the v3 grid already put
# all of them in $HF_HUB_CACHE, so this normally takes seconds
fetch_first() {
  local models
  models=$("$(python_path)" -c "from opdgrid.grid import load_config
from opdgrid.models import wanted
cfg = load_config('$CONFIG')
print(' '.join(wanted(cfg)))")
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
           "$(python_path)" -m opdgrid --config "$CONFIG" v30 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v31 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v32 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v33 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v34 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v35 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v36 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v38 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v40 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v39 --records || rc=$?
           "$(python_path)" -m opdgrid --config "$CONFIG" v37 --records || rc=$?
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
    log "report: registered analyses, the short copy first"
    TITLE="== grid report $(date -u +%FT%TZ) $HOST code $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || true)"
    times() { echo; echo "== gpu time"; "$(python_path)" "$REPO/src/opdgrid/gpu_time.py" runs-grid/queue-logs || echo "(times failed)"; }
    FRESH=0
    if "$(python_path)" -c 'import sys; from opdgrid.ops_audit import fresh_queue; sys.exit(0 if fresh_queue(*sys.argv[1:]) else 1)' runs-grid "$OPD_MLOPD_RUNS"; then FRESH=1; fi
    # Results and status first: the short copy is ready before the long parts, and it stays when the rest is stopped.
    EARLY=$(mktemp -d); NAME=$(basename "$OUT")
    ALL_PID=
    trap '[ -z "$ALL_PID" ] || kill "$ALL_PID" 2>/dev/null || true; rm -rf "$EARLY"' EXIT
    if [ $FRESH = 0 ]; then
      # The command ends with the short copy, WITHIN seconds after its start at the latest; the rest goes on in the
      # background (a tool that runs this command may stop it after 15 minutes).
      WITHIN=${OPD_REPORT_WITHIN:-240} BEGAN=$SECONDS
      setsid "$(python_path)" -m opdgrid.report_all --config "$CONFIG" --dir "$EARLY/all" --records --within "$WITHIN" > "$EARLY/all.log" 2>&1 < /dev/null &
      ALL_PID=$!
      ( OPDGRID_AUDIT=0 OPDGRID_STATUS_RESULTS=1 OPDGRID_LOG_DIR=$WORK/logs queue_cmd "$CONFIG" status --full > "$EARLY/status.part" 2>&1 \
          || echo "(status failed, rc $?)" >> "$EARLY/status.part"
        mv "$EARLY/status.part" "$EARLY/status" 2>/dev/null ) &
      STATUS_PID=$!
      while [ ! -f "$EARLY/status" ] && kill -0 "$STATUS_PID" 2>/dev/null && [ $((SECONDS - BEGAN)) -lt $((WITHIN + 60)) ]; do sleep 0.2; done
      [ -f "$EARLY/status" ] || echo "(status was not ready in $((SECONDS - BEGAN)) s; it will be in the full report)" > "$EARLY/status.none"
      log "report time: status $((SECONDS - BEGAN))s"
      while [ ! -f "$EARLY/all/analysis.done" ] && kill -0 "$ALL_PID" 2>/dev/null; do sleep 0.2; done
      if [ ! -f "$EARLY/all/analysis.done" ]; then
        mkdir -p "$EARLY/all"; { echo "(analysis failed)"; cat "$EARLY/all.log"; } > "$EARLY/all/analysis.txt"
      fi
      { echo "$TITLE"; echo; echo "== analysis"; cat "$EARLY/all/analysis.txt"; echo; echo "== status"; cat "$EARLY/status" 2>/dev/null || cat "$EARLY/status.none"
        times
      } > "$EARLY/$NAME"
      if "$(python_path)" "$REPO/scripts/short_report.py" "$EARLY/$NAME" >/dev/null; then
        cp "$EARLY/${NAME%.txt}-short.txt" "${OUT%.txt}-short.txt"
        log "SHORT REPORT READY: ${OUT%.txt}-short.txt"
        log "report time: short copy after $((SECONDS - BEGAN))s"
      fi
    fi
    full_report() {
    { echo "$TITLE"
      if [ $FRESH = 1 ]; then
        echo; echo "== analysis"
        echo "No task artifacts yet. Registered analyses, second scoring and intermediate measurements are pending."
        echo "WARNING no results in $WORK/runs-grid (WORK from $WORK_FROM). Folders that hold results:"
        found=$(ls -d "$GV"/*/opd-grid/runs-grid/v* "$GV"/*/opd-grid/runs-grid/analysis 2>/dev/null | sed 's|/runs-grid/.*||' | sort -u || true)
        echo "${found:-  none under $GV/*/opd-grid}"
        echo; echo "== status"
        OPDGRID_STATUS_RESULTS=1 OPDGRID_LOG_DIR=$WORK/logs queue_cmd "$CONFIG" status --full 2>&1 || exit $?
        echo; echo "== measured hours"; echo "(no finished task yet)"
      else
      wait "$ALL_PID" 2>/dev/null || while alive "$ALL_PID"; do sleep 1; done
      ALL_PID=
      while [ ! -f "$EARLY/status" ] && alive "$STATUS_PID"; do sleep 1; done
      echo; echo "== analysis"; cat "$EARLY/all/analysis.txt"
      echo; echo "== diagnosis"; cat "$EARLY/all/diagnose.txt" 2>/dev/null || echo "(diagnosis failed)"
      echo; cat "$EARLY/all/domains.txt" 2>/dev/null || echo "(by task and domain failed)"
      # the second scoring goes on after the report (below); here are the files scored so far
      echo; corrected 2>&1 || echo "(corrected scorer failed, rc $?)"
      echo; echo "== status"; cat "$EARLY/status" 2>/dev/null || cat "$EARLY/status.none"
      times
      echo; echo "== report time"; grep '^report time' "$EARLY/all.log" || true
      echo; echo "== measured hours"
      if ls runs-grid/queue-logs/*.jsonl >/dev/null 2>&1 || [ -f runs-grid/queue.log ]; then
        cat runs-grid/queue.log runs-grid/queue-logs/*.jsonl 2>/dev/null | tail -c 200000 || true
      else echo "(no finished task yet)"; fi
      echo; echo "== grid.json"
      for v in v6 v7 v8 v9 v10 v11 v12 v13 v14 v15 v16 v18 v19 v20 v21 v24 v25 v26 v27 v28 v29 v30 v31 v32 v33 v34 v35 v36 v37 v38 v39 v40 v22 v23; do
        echo; echo "== $v intermediate records"
        if [ $v = v18 ]; then cat "$EARLY/all/$v-records.txt"; else tail -20 "$EARLY/all/$v-records.txt"; fi 2>/dev/null \
          || echo "($v records failed)"
      done
      echo; echo "== pending paper values (multilingual study, mlopd export of $OPD_MLOPD_RUNS)"
      if [ -d "$OPD_MLOPD_RUNS" ]; then
        "$(python_path)" -m mlopd --config configs/h100.json export --runs "$OPD_MLOPD_RUNS" \
          --workers-per-gpu 2 2>&1 || echo "(export failed, rc $?)"
      else echo "(no runs folder at $OPD_MLOPD_RUNS)"; fi
      for J in runs-grid/analysis/v40.json runs-grid/analysis/v39.json runs-grid/analysis/v38.json runs-grid/analysis/v37.json runs-grid/analysis/v36.json runs-grid/analysis/v35.json runs-grid/analysis/v34.json runs-grid/analysis/v33.json runs-grid/analysis/v32.json runs-grid/analysis/v31.json runs-grid/analysis/v30.json runs-grid/analysis/v29.json runs-grid/analysis/v28.json runs-grid/analysis/v27.json runs-grid/analysis/v26.json runs-grid/analysis/v25.json runs-grid/analysis/v24.json runs-grid/analysis/v23.json runs-grid/analysis/v22.json runs-grid/analysis/v21.json runs-grid/analysis/v20.json runs-grid/analysis/v19.json runs-grid/analysis/v18.json runs-grid/analysis/domains.json runs-grid/analysis/v17.json runs-grid/analysis/v16.json runs-grid/analysis/v15.json runs-grid/analysis/v14.json runs-grid/analysis/v13.json runs-grid/analysis/v13-lid-sheet.json runs-grid/analysis/v13-lid-sheet-key.json runs-grid/analysis/v12.json runs-grid/analysis/v11.json runs-grid/analysis/v10.json runs-grid/analysis/v9.json runs-grid/analysis/v8.json runs-grid/analysis/v7.json runs-grid/analysis/v6.json runs-grid/analysis/v5.json runs-grid/analysis/v4.json runs-grid/analysis/grid.json; do
        echo "-- $J"
        if [ ! -f "$J" ]; then echo "(none)"
        elif [ "$J" = runs-grid/analysis/v28.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v28 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v29.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v29 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v32.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v32 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v38.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v38 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v40.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v40 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v39.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v39 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v37.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v37 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v36.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v36 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v35.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v35 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v34.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v34 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v33.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v33 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v31.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v31 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
        elif [ "$J" = runs-grid/analysis/v30.json ]; then "$(python_path)" -c 'import json, sys; from opdgrid.v30 import report; print(report(json.load(open(sys.argv[1]))))' "$J"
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
    fi
    # saved answers that the second scoring has not read yet: one run in the background, for the next report
    if [ $FRESH = 0 ] && [ "${OPD_RESCORE_MINUTES:-20}" != 0 ]; then
      cores=$(nproc --all)   # plain nproc answers OMP_NUM_THREADS
      ( rc=0
        setsid nice -n 10 "$(python_path)" -m opdgrid.rescore --config "$CONFIG" run --minutes "${OPD_RESCORE_MINUTES:-20}" \
          --workers "$(( cores > 32 ? 16 : (cores + 1) / 2 ))" || rc=$?
        echo "second scoring after the report: exit $rc" ) >> "$WORK/logs/rescore-$HOST.log" 2>&1 < /dev/null &
    fi
    # every finished record read again and compared (ops_audit.publish): at most twice a day, for the next status
    if [ $FRESH = 0 ] && [ -z "$(find "$WORK/.h100-ops/audit.json" -mmin -720 2>/dev/null)" ]; then
      OPDGRID_AUDIT=1 nice -n 10 flock -n "$RT/audit.lock" "$(python_path)" -m opdgrid --config "$CONFIG" queue status > /dev/null || true
    fi
    }
    if [ $FRESH = 1 ] || [ "${OPD_REPORT_WAIT:-0}" = 1 ]; then full_report
    else
      trap - EXIT
      set -m       # a process group of its own: the end of the terminal or tool that ran this command does not reach it
      ( trap '' HUP INT; trap '[ -z "$ALL_PID" ] || kill "$ALL_PID" 2>/dev/null || true; rm -rf "$EARLY"' EXIT
        full_report ) >> "$WORK/logs/report-$HOST.log" 2>&1 < /dev/null &
      set +m
      log "the full report is being written in the background: $OUT (log: $WORK/logs/report-$HOST.log)"
    fi ;;
  smoke|workers|all)
    rm -f runs-grid/STOP smoke-runs-grid/STOP
    setup
    PY=$(python_path)
    torch_ready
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
    if alive "$RESCORE"; then
      log "second scoring of saved responses goes on (CPU only; Ctrl-C stops it, the next start or report continues)"
      trap stop_workers INT TERM
      wait_pid "$RESCORE" || true
      trap - INT TERM
    fi
    corrected || true
    exit "$worker_rc" ;;
  *) sed -n '2,24p' "$0"; exit 2 ;;
esac
