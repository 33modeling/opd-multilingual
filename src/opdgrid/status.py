"""`opdgrid queue status`: the size-grid queue on one screen, laid out like the V8 status screen
(offpolicy-misranking-v9/scripts/v8_status.py). Read-only: no lease, failure or queue writes.

Top to bottom: header and this node; (1) time left as a range with the KST clock; (2) per block "done N of M" with
how many are running / can start / restart by themselves / waiting / STOPPED; (3) every unfinished task grouped by
what happens next (STOPPED with the last error, running with node, progress and time left, restart, can start,
waiting for which earlier step); (4) the student x seed x method grid; (5) live nodes, what each does and why idle
ones are idle, and how many more nodes would finish sooner; (6) health: old code on a node, unreadable
records, disk, peak GPU memory, stuck tasks, failure history, throughput; (7) recently finished tasks, measured
against planned; (8) interim accuracies per student and arm. Every number is a count over one task model, and
check_screen() compares the stage lines, the list and the grid and prints a red line if they disagree.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import heapq
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import textwrap
import time
from .lease import Leases, gone, key_of

from . import gpu_check

COLOR = False   # set by the CLI only when stdout is a terminal (never in logs, pipes or tests)
STYLE = {"done": "34", "ok": "32", "run": "1;32", "bad": "1;31", "warn": "33", "dim": "2", "head": "1", "info": "36"}
STATES = ("done", "running", "ready", "retrying", "waiting", "person")
STATE_WORDS = (("running", "running"), ("ready", "can start"), ("retrying", "restart by themselves"),
               ("waiting", "waiting"), ("person", "STOPPED"))
BLOCKS = (("targets", "teacher targets", "sampling runs"), ("handoff", "handoff SFT", "SFT runs"),
          ("start", "start eval", "evaluations"), ("opd", "OPD T-def", "tasks (training + its evaluation)"),
          ("t-en", "OPD T-en", "tasks (training + its evaluation)"), ("rl", "RL (GRPO)", "tasks (training + its evaluation)"),
          ("opd-passk", "OPD pass@16", "evaluations"), ("t-en-passk", "T-en pass@16", "evaluations"),
          ("rl-passk", "RL pass@16", "evaluations"),
          ("v4-objective", "v4 reverse KL", "tasks (training + its evaluation)"),
          ("v4-capacity", "v4 LoRA r32", "tasks (training + its evaluation)"),
          ("v4-capacity-curve", "v4 r32 @128", "evaluations"),
          ("v4-lr", "v4 lr check", "tasks (training + its evaluation)"),
          ("v5-objective", "v5 rKL cells", "tasks (training + its evaluation)"),
          ("v6-setup", "v6 new-seed setup", "tasks (targets, handoff SFT, start evaluation)"),
          ("v6-updates", "v6 RL 128 updates", "tasks (training + its evaluation)"),
          ("v6-updates-curve", "v6 RL u128 curve", "held-out curves"),
          ("v6-replicate", "v6 new seeds", "tasks (training + its evaluation)"),
          ("v6-replicate-curve", "v6 new-seed curve", "held-out curves"),
          ("v6-long", "v6 2048 responses", "tasks (training + its evaluation)"),
          ("v6-long-curve", "v6 2048 curve", "held-out curves"),
          ("v7-repair", "v7 rKL + reward", "tasks (training + its evaluation)"),
          ("v7-repair-curve", "v7 repair curve", "held-out curves"),
          ("v7-length", "v7 rollout cap", "tasks (training + its evaluation)"),
          ("v7-length-curve", "v7 length curve", "held-out curves"),
          ("v7-lr-a", "v7 lr seeds A", "tasks (training + its evaluation)"),
          ("v7-lr-a-curve", "v7 lr-A curve", "held-out curves"),
          ("v7-lr-dev", "v7 S0 dev eval", "evaluations on S0"),
          ("v7-lr-select", "v7 lr choice", "selections (CPU)"),
          ("v7-setup", "v7 new-seed setup", "tasks (handoff SFT, start evaluation)"),
          ("v7-lr-b", "v7 lr* seeds B", "tasks (training + its evaluation)"),
          ("v7-lr-b-curve", "v7 lr-B curve", "held-out curves"),
          ("v8-setup", "v8 T-en SFT setup", "tasks (T-en targets, handoff SFT, start evaluation)"),
          ("v8-cross", "v8 rKL T-en", "tasks (training + its evaluation)"),
          ("v8-cross-curve", "v8 rKL T-en curve", "held-out curves"),
          ("v8-ten", "v8 RL after T-en SFT", "tasks (training + its evaluation)"),
          ("v8-ten-curve", "v8 RL T-en curve", "held-out curves"),
          ("v8-control", "v8 added controls", "tasks (training + its evaluation)"),
          ("v8-control-curve", "v8 control curve", "held-out curves"),
          ("v9-olmo-setup", "v9 OLMo setup", "tasks (OLMo 32B targets, handoff SFT, start evaluation)"),
          ("v9-olmo", "v9 OLMo arms", "tasks (training + its evaluation)"),
          ("v9-olmo-curve", "v9 OLMo curve", "held-out curves"),
          ("v9-lowres-setup", "v9 th/sw start", "evaluations"),
          ("v9-lowres", "v9 RL th/sw", "tasks (training + its evaluation)"),
          ("v9-lowres-curve", "v9 th/sw curve", "held-out curves"),
          ("v9-strong-setup", "v9 English SFT setup", "tasks (English-only T-en targets, handoff SFT, start evaluation)"),
          ("v9-strong-gate", "v9 SFT check", "gate (CPU; fails = RL skipped)"),
          ("v9-strong", "v9 RL after Eng SFT", "tasks (training + its evaluation)"),
          ("v9-strong-curve", "v9 Eng-SFT curve", "held-out curves"),
          ("v9-lr-setup", "v9 lr new-seed setup", "tasks (targets, handoff SFT, start evaluation)"),
          ("v9-lr", "v9 lr* new seeds", "tasks (training + its evaluation)"),
          ("v9-lr-curve", "v9 lr* curve", "held-out curves"),
          ("v9-size", "v9 rKL T-en sizes", "tasks (training + its evaluation)"),
          ("v9-size-curve", "v9 size curve", "held-out curves"),
          ("v10-gpu", "v10 RL equal GPU-h", "tasks (training + its evaluation)"),
          ("v10-gpu-curve", "v10 equal GPU-h curve", "held-out curves"),
          ("v12-relay", "v12 relay stage 2", "tasks (training + its evaluation)"),
          ("v12-relay-tail", "v12 RLVR tail", "evaluations"),
          ("v12-relay-curve", "v12 relay curve", "held-out curves"),
          ("v13-teacher", "v13 teacher eval", "evaluations"),
          ("v13-probe", "v13 decoding probe", "evaluations"),
          ("v13-reward", "v13 last-number reward", "tasks (training + its evaluation)"),
          ("v13-reward-curve", "v13 reward curve", "held-out curves"),
          ("v13-long", "v13 long rollout cap", "tasks (training + its evaluation)"),
          ("v13-long-curve", "v13 long cap curve", "held-out curves"),
          ("v13-relay", "v13 relay 1.7B", "tasks (training + its evaluation)"),
          ("v13-relay-curve", "v13 relay curve", "held-out curves"),
          ("v16-lang", "v16 language reward", "tasks (training + its evaluation)"),
          ("v16-evallong", "v16 long eval limit", "evaluations"),
          ("v16-order-sft-setup", "v16 second SFT stage", "tasks (SFT + its start evaluations)"),
          ("v16-order-usft-setup", "v16 unit-only SFT stage", "tasks (SFT + its start evaluation)"),
          ("v16-order-usft", "v16 RLVR after unit SFT", "tasks (training + its evaluation)"),
          ("v16-order-loss", "v16 RLVR after fkl", "tasks (training + its evaluation)"),
          ("v16-order-teacher", "v16 RLVR after rkl (8B)", "tasks (training + its evaluation)"),
          ("v16-order-sft", "v16 RLVR after more SFT", "tasks (training + its evaluation)"),
          ("v16-order-length", "v16 RLVR 2048 responses", "tasks (training + its evaluation)"),
          ("v16-order-length-curve", "v16 2048-response curves", "curve tasks"),
          ("v16-confirm-setup", "v16 confirmation starts", "evaluations"),
          ("v16-confirm-rl", "v16 confirmation RLVR", "tasks (training + its evaluation)"),
          ("v16-confirm-rkl", "v16 confirmation rKL", "tasks (training + its evaluation)"),
          ("v16-confirm-relay", "v16 confirmation 2 stages", "tasks (training + its evaluation)"),
          ("v14-seed-setup", "v14 new-seed setup", "tasks (30B-A3B targets, handoff SFT)"),
          ("v14-setup", "v14 new-unit starts", "evaluations"),
          ("v14-teacher", "v14 teacher eval", "evaluations"),
          ("v14-rkl", "v14 reverse-KL OPD", "tasks (training + its evaluation)"),
          ("v14-rkl-curve", "v14 reverse-KL curve", "held-out curves"),
          ("v14-gpu", "v14 RLVR equal GPU-h", "tasks (training + its evaluation)"),
          ("v14-gpu-curve", "v14 equal GPU-h curve", "held-out curves"),
          ("v14-relay", "v14 relay stage 2", "tasks (training + its evaluation)"),
          ("v14-relay-curve", "v14 relay curve", "held-out curves"),
          ("v14-temp", "v14 temperature probe", "evaluations"),
          ("v14-ten", "v14 rKL T-en teacher", "tasks (training + its evaluation)"),
          ("v14-long", "v14 long cap bn", "tasks (training + its evaluation)"),
          ("v15-seed-setup", "v15 new-seed setup", "tasks (30B-A3B targets, handoff SFT)"),
          ("v15-setup", "v15 starts", "evaluations"),
          ("v15-teacher-rl", "v15 teacher RLVR", "tasks (training of the domain teacher)"),
          ("v15-teacher", "v15 teacher eval", "evaluations"),
          ("v15-rkl", "v15 rKL base teacher", "tasks (training + its evaluation)"),
          ("v15-rkld", "v15 rKL domain teacher", "tasks (training + its evaluation)"),
          ("v15-rlgd", "v15 RLVR student GPU-h", "tasks (training + its evaluation)"),
          ("v15-rlgt", "v15 RLVR total GPU-h", "tasks (training + its evaluation)"),
          ("v15-decode", "v15 recommended decoding", "evaluations"),
          ("v15-contam", "v15 contamination probe", "evaluations"),
          ("v15-q-setup", "v15 new Qwen3 seeds", "tasks (30B-A3B targets, handoff SFT, start evaluation)"),
          ("v15-reward", "v15 random reward", "tasks (training + its evaluation)"),
          ("v15-tune-select", "v15 tuning search", "tasks (training + S0 evaluation, CPU choice)"),
          ("v15-tune", "v15 tuned vs default", "tasks (training + its evaluation)"),
          ("v15-family-setup", "v15 other families setup", "tasks (family targets, handoff SFT, start evaluation)"),
          ("v15-family", "v15 other families", "tasks (training + its evaluation)"),
          ("v15-long", "v15 long budget", "tasks (training + its evaluation)"),
          ("v15-long-curve", "v15 long budget curve", "held-out curves"),
          ("v11-think-setup", "v11 thinking setup", "tasks (thinking-mode targets, handoff SFT, start evaluation)"),
          ("v11-family-setup", "v11 Qwen2.5 setup", "tasks (Qwen2.5 7B targets, handoff SFT, start evaluation)"),
          ("v11-small-setup", "v11 0.6B start", "evaluations"),
          ("v11-think", "v11 thinking arms", "tasks (training + its evaluation)"),
          ("v11-think-curve", "v11 thinking curve", "held-out curves"),
          ("v11-small", "v11 0.6B new seeds", "tasks (training + its evaluation)"),
          ("v11-small-curve", "v11 0.6B curve", "held-out curves"),
          ("v11-family", "v11 Qwen2.5 arms", "tasks (training + its evaluation)"),
          ("v11-family-curve", "v11 Qwen2.5 curve", "held-out curves"),
          ("v17-eval", "v17 order, long limit", "evaluations"),
          ("v19-languages", "v19 orders zh, es", "tasks (training + its evaluation)"),
          ("v19-olmo", "v19 orders OLMo bn", "tasks (training + its evaluation)"),
          ("v20-languages", "v20 orders 5 langs", "tasks (training + its evaluation)"),
          ("v21-setup", "v21 setup", "tasks"), ("v21-teacher", "v21 teacher ru, fr", "evaluations"),
          ("v21-confirm", "v21 orders new seeds", "tasks (training + its evaluation)"),
          ("v21-source", "v21 first stage", "tasks (training + its evaluation)"),
          ("v21-step", "v21 one update", "probes"),
          ("v21-match", "v21 matched starts", "tasks (training + its evaluations)"),
          ("v21-long", "v21 2048 responses", "tasks (training + its evaluations)"),
          ("v21-cost", "v21 same method twice", "tasks (training + its evaluation)"),
          ("v21-credit", "v21 reward rules", "tasks (training + its evaluations)"),
          ("v21-prompt", "v21 prompts, limits", "evaluations"),
          ("v24-olmo", "v24 language reward, OLMo", "tasks (training + its evaluation)"),
          ("v24-qwen", "v24 language reward, Qwen3", "tasks (training + its evaluation)"),
          ("v24-curve", "v24 curves", "held-out curves"),
          ("v24-long", "v24 2048 tokens", "evaluations"),
          ("v25-languages", "v25 zh, es", "tasks (training + its evaluation)"),
          ("v25-schedule", "v25 scheduled reward", "tasks (training + its evaluations)"),
          ("v25-long", "v25 2048 responses", "tasks (training + its evaluation)"),
          ("v25-retain", "v25 2048 resp., OLMo", "tasks (training + its evaluation)"),
          ("v25-curve", "v25 curves", "held-out curves"),
          ("v26-credit", "v26 bn/de credit", "tasks (training + its evaluation)"),
          ("v26-curve", "v26 curves", "held-out curves"),
          ("v27-control", "v27 SFT dev and prompt", "evaluations"),
          ("v27-strength", "v27 OPD strength", "tasks (training and budget evaluations)"),
          ("v27-curve", "v27 development curves", "held-out curves"),
          ("v28-resume", "v28 RLVR after OPD", "training and evaluations"),
          ("v28-anchor", "v28 single-language OPD", "training and evaluations"),
          ("v28-curve", "v28 fixed evaluations", "held-out curves"),
          ("v28-transfer", "v28 transfer", "evaluations"),
          ("v28-external", "v28 Indic-MATH", "evaluations"),
          ("v29-prompt", "v29 explicit language at SFT", "evaluations"),
          ("v40-read", "v40 reading, 17 languages", "evaluations"),
          ("v40-math", "v40 math, nine more languages", "evaluations"),
          ("v40-train", "v40 RLVR and OPD on reading", "training and evaluations"),
          ("v40-curve", "v40 fixed reading evaluations", "held-out curves"),
          ("v40-recover", "v40 other recovery methods after RLVR", "training and evaluations"),
          ("v40-prompt", "v40 other instructions", "evaluations"),
          ("v39-start", "v39 shared baseline, three more families", "evaluations"),
          ("v39-rl", "v39 shared RLVR, three more families", "training and evaluations"),
          ("v39-curve", "v39 fixed evaluations", "held-out curves"),
          ("v39-code", "v39 Python tests before and after shared RLVR", "evaluations"),
          ("v38-opd", "v38 Bengali OPD, updates 1-25", "training"),
          ("v38-curve", "v38 Bengali evaluation after each update", "evaluations"),
          ("v37-start", "v37 baseline by target", "evaluations"),
          ("v37-opd", "v37 five anchors vs direct OPD", "training and evaluations"),
          ("v36-opd", "v36 OPD, matched loss token counts", "training and evaluations"),
          ("v36-resume", "v36 RLVR after OPD, 100 updates", "training and evaluations"),
          ("v35-opd", "v35 OPD on 1, 2, 4 problems", "training and evaluations"),
          ("v34-start", "v34 before OPD, 10 languages", "evaluations"),
          ("v34-opd", "v34 anchor per language group", "training and evaluations"),
          ("v33-start", "v33 shared baseline", "evaluations"),
          ("v33-rl", "v33 shared RLVR", "training and evaluations"),
          ("v33-curve", "v33 fixed evaluations", "held-out curves"),
          ("v32-opd", "v32 OPD on fr, ja, th", "training and evaluations"),
          ("v32-resume", "v32 RLVR after OPD", "training and evaluations"),
          ("v32-prompt", "v32 language instruction", "evaluations"),
          ("v32-curve", "v32 fixed evaluations", "held-out curves"),
          ("v31-opd", "v31 OPD in anchor languages", "training and evaluations"),
          ("v30-opd", "v30 OPD on zh, es", "training and evaluations"),
          ("v30-resume", "v30 RLVR after OPD", "training and evaluations"),
          ("v30-prompt", "v30 language instruction", "evaluations"),
          ("v30-curve", "v30 fixed evaluations", "held-out curves"),
          ("v22-start", "v22 starts", "evaluations"),
          ("v22-teacher", "v22 language teachers", "tasks (training + its evaluations)"),
          ("v22-opd", "v22 teachers, OPD, RL", "tasks (training + its evaluations)"),
          ("v22-algorithm", "v22 GRPO and RLOO", "tasks (training + its evaluations)"),
          ("v22-adapters", "v22 adapters", "tasks (training + its evaluations)"),
          ("v23-setup", "v23 teachers and SFT", "tasks (teacher targets and evaluations, SFT starts)"),
          ("v23-olmo3-7b", "v23 OLMo 3 7B", "tasks (training + its evaluation)"),
          ("v23-gemma4-e4b", "v23 Gemma 4 E4B", "tasks (training + its evaluation)"),
          ("v23-llama3-3b", "v23 Llama 3.2 3B", "tasks (training + its evaluation)"),
          ("v23-qwen2.5-1.5b", "v23 Qwen2.5 1.5B", "tasks (training + its evaluation)"),
          ("v23-granite4-3b", "v23 Granite 4.1 3B", "tasks (training + its evaluation)"),
          ("v23-qwen3-8b", "v23 Qwen3 8B", "tasks (training + its evaluation)"),
          ("v23-long", "v23 2048-token evals", "evaluations"),
          ("v18", "v18 language selection", "conditions"))
BLOCK_LABEL = {b: label for b, label, _ in BLOCKS}
BLOCK_UNIT = {b: unit for b, _, unit in BLOCKS}
ALIVE_SECONDS = 90     # workers rewrite their heartbeat every 15 s
SILENT_SECONDS = 300   # a task lease is rewritten every 60 s; silent this long = not confirmed
FRUITLESS_STARTS = 3   # this many starts of a task without more saved work: named under needs attention
QUIET_SECONDS = 1800   # running but no progress.json update this long: probably stuck (model load is minutes)
LOST_SECONDS = 900     # Leases.stale: after this the next free worker takes the task over (resumes latest.pt)
RETRY_COMMAND = "bash scripts/run.sh"
START_COMMAND = "bash scripts/run.sh"
REPORT_COMMAND = "bash scripts/run.sh report"
CELL_LEGEND = ("cells: done/total tasks of that student, seed and method (training + its evaluations) · ✓ all done · "
               "N▶ running · N○ can start · N↻ restart by themselves · N✗ STOPPED, needs you · · = waiting only · "
               "- = no such run")


def paint(text, style):
    return f"\033[{STYLE[style]}m{text}\033[0m" if COLOR and style and str(text).strip() else text


def strip(text):
    return re.sub(r"\033\[[0-9;]*m", "", text)


def clip(line, width):
    plain = strip(line)
    if len(plain) <= width:
        return line
    return plain[:max(10, width - 1)] + "…"


def wrap(text, width, indent="     "):
    return textwrap.wrap(text, max(60, width - 1), break_on_hyphens=False, break_long_words=False,
                         subsequent_indent=indent) or [""]


def span(seconds):
    seconds = max(0, int(seconds))
    if seconds < 3600:
        return f"{max(1, seconds // 60)}m"
    if seconds < 100 * 3600:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    return f"{seconds / 86400:.1f}d"


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 's'}"


def age_text(seconds):
    if seconds is None:
        return "?"
    return f"{seconds / 60:.0f} min" if seconds >= 120 else f"{max(0, seconds):.0f}s"


def kst(t):
    return time.strftime("%m-%d %H:%M", time.gmtime(t + 9 * 3600))


def natural(text):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(text))]


def size_key(tag):
    try:
        return float(str(tag).split("b")[0])
    except ValueError:
        return 1e9


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def together(function, paths):
    """function of every path, many at a time: one read after the other takes minutes on the network disk."""
    paths = list(paths)
    if len(paths) < 32:
        return [function(p) for p in paths]
    with ThreadPoolExecutor(32) as pool:
        return list(pool.map(function, paths))


def lines_of(path):
    try:
        return path.read_text().splitlines()
    except OSError:
        return []


def tail(path, size=16384):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - size))
            return handle.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def parse_time(text):
    try:
        return time.mktime(time.strptime(str(text)[:19], "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, ValueError):
        return None


def short_host(name):
    return str(name or "?").split(":")[0].split(".")[0]


def gpu_rows():
    """[(index, util %, MiB used)] from nvidia-smi, or None."""
    try:
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, text=True, start_new_session=True)
    except OSError:
        return None
    try:
        out = p.communicate(timeout=20)[0]
    except subprocess.TimeoutExpired:   # subprocess.run would wait for good when a lost GPU makes it unkillable
        gpu_check._kill(p)
        p.stdout.close()
        return None
    rows = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
            rows.append((parts[0], int(parts[1]), int(parts[2])))
    return rows


def code_version(root):
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "unknown code"
    except (OSError, subprocess.SubprocessError):
        return "unknown code"


def parts_of(t):
    """(student tag or None, seed, method column) of a task."""
    parts = t["id"].split("/")
    seed = next((int(x[1:]) for x in parts if re.fullmatch(r"s\d+", x)), t["params"].get("seed"))
    if parts[0].startswith("targets"):   # targets, targets+U (design v21)
        return None, seed, "targets"
    if parts[0] in ("v18", "v21", "v22", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40"):   # ids that name the arm first: one line per block
        return None, seed, "by block"
    if parts[0] == "v7":              # design v7 learning-rate selection (CPU): one line under the grid
        return None, None, "lr select"
    if parts[0] == "v15":             # design v15 configuration selection (CPU): one line under the grid
        return None, None, "config select"
    if parts[0] == "contam":          # design v15 contamination probe (base model): one line under the grid
        return None, None, "contam probe"
    if parts[0] == "v9":              # design v9 gate (CPU): one line under the grid
        return None, None, "gate"
    if parts[0] == "teacher":         # design v13 teacher-only evaluation: one line under the grid
        return None, None, "teacher eval"
    if parts[0].startswith("handoff"):   # handoff, handoff+ten (design v8: SFT on T-en targets)
        return parts[1], seed, "SFT" + parts[0][len("handoff"):]
    if parts[0].startswith("start"):
        return parts[1], seed, "start" + parts[0][len("start"):]
    if parts[0].startswith("rl"):   # rl, rl+r32, rl+lr3e-05 (design v4)
        return parts[1], seed, "RL" + parts[0][2:]
    if parts[3].startswith("T-en"):  # T-en (v3 forward KL), T-en+rkl_sample (design v8)
        return parts[1], seed, parts[3]
    return parts[1], seed, "T" + parts[2] + parts[3][len("T-def"):]


# ================================================================ model
def task_model(ctx, leases=None, *, now=None, log_dir=None):
    from .grid import build_queue, saved_amount
    # lease ages are measured with the clock of the file server (Leases.now), not with the one of this node
    server = now if now is not None else leases.now() if leases is not None else time.time()
    now = time.time() if now is None else now
    tasks = build_queue(ctx)
    by_id = {t["id"]: t for t in tasks}
    runs = ctx.runs
    max_failures = leases.max_failures if leases is not None else 2

    held = {}
    for path in sorted((runs / ".leases").iterdir()) if (runs / ".leases").exists() else []:
        if path.name.startswith("."):
            continue
        owner = read(path / "owner.json") or {}
        try:
            age = server - (path / "owner.json").stat().st_mtime
        except OSError:
            try:
                age = server - path.stat().st_mtime
            except OSError:
                continue
        if owner.get("task"):
            held[owner["task"]] = {**owner, "age": age}
    failures = {}
    paths = sorted((runs / ".failures").glob("*.json"))
    for path, f in zip(paths, together(read, paths)):
        if f and f.get("task"):
            failures[f["task"]] = {**f, "path": str(path)}

    measured = []
    logs = [runs / "queue.log"] + sorted((runs / "queue-logs").glob("*.jsonl"))   # old single log + per worker
    lines = [line for part in together(lines_of, logs) for line in part]
    for line in lines:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        t = by_id.get(m.get("task"))
        if m.get("est_hours") is None and t is not None:
            m["est_hours"] = t["hours"]
        m["t"] = parse_time(m.get("finished"))
        m["host"] = short_host(m.get("worker"))
        m["group"] = speed_group(t) if t is not None else None
        measured.append(m)
    last_run = {}
    for m in measured:
        last_run[m.get("task")] = m

    try:
        starts = set(os.listdir(runs / ".starts"))
    except OSError:
        starts = set()
    records = []
    for t in tasks:
        student, seed, col = parts_of(t)
        r = {"id": t["id"], "task": t, "block": t["block"], "kind": t["kind"], "gpus": t["gpus"], "student": student,
             "seed": seed, "col": col, "est": t["hours"], "deps": t["deps"], "why": None, "lease": None,
             "progress": None, "frac": 0., "elapsed": None, "host": None, "worker": None}
        f = failures.get(t["id"])
        h = held.get(t["id"])
        if ctx.done(t):
            r["state"] = "done"
            m = last_run.get(t["id"])
            if m:
                r["took"], r["host"] = m["hours"] * 3600, m["host"]
        elif h is not None and h["age"] <= LOST_SECONDS:
            r["state"] = "running"
            r["lease"] = h
            r["host"], r["worker"] = short_host(h.get("worker")), h.get("worker")
            started = h.get("started_epoch") or parse_time(h.get("started"))
            r["elapsed"] = now - started if started else None
            r["silent"] = h["age"] if h["age"] > SILENT_SECONDS else None
            prog = read(ctx.dir(t) / "progress.json") or {}
            if prog.get("time") and started and prog["time"] < started - 5:
                prog = {}   # left by an earlier attempt
            r["progress"] = prog
            ref = prog.get("time") or started
            r["quiet"] = now - ref if ref else None
            if prog.get("gpu_target"):   # design v14: a run that stops at a GPU-time target
                r["frac"] = max(0., min(1., prog.get("gpu_spent", 0) / prog["gpu_target"]))
            elif prog.get("total"):
                r["frac"] = max(0., min(1., prog.get("done", 0) / prog["total"]))
        elif f is not None and f.get("count", 0) >= Leases.failure_limit(f, max_failures):
            r["state"] = "person"
            lines = [x.strip() for x in str(f.get("error", "")).splitlines() if x.strip()]
            used = int(f.get("resets") or 0)
            r["why"] = (f"failed {f.get('count')} times, restarted {used} of 2 times under this code · last error: "
                        f"{lines[-1][:200] if lines else '?'}")
            r["host"] = short_host(f.get("worker"))
        elif all(ctx.complete(d) is not None for d in t["deps"]):
            if h is not None:
                r["state"], r["why"] = "retrying", (f"its node went silent {age_text(h['age'])} ago; "
                                                     "the next free node resumes it from its last checkpoint")
                r["host"] = short_host(h.get("worker"))
            elif f is not None:
                lines = [x.strip() for x in str(f.get("error", "")).splitlines() if x.strip()]
                again = f"its GPU broke, not counted ({f.get('count')} of {max_failures} failures)" if f.get("node_fault") \
                    else f"restarted {f['resets']} of 2 times under this code" if f.get("resets") and not f.get("count") \
                    else f"failed {f.get('count')} of {Leases.failure_limit(f, max_failures)} so far"
                r["state"], r["why"] = "retrying", (f"{again} · last error: "
                                                     f"{lines[-1][:200] if lines else '?'}")
                r["host"] = short_host(f.get("worker"))
            else:
                r["state"] = "ready"
        else:
            r["state"] = "waiting"
        if r["state"] != "done" and f"{key_of(t)}.jsonl" in starts:
            r["loop"] = fruitless_starts(runs / ".starts" / f"{key_of(t)}.jsonl", saved_amount(ctx.dir(t)))
        records.append(r)
    index = {r["id"]: r for r in records}
    dependents = {}
    for r in records:
        for d in r["deps"]:
            dependents.setdefault(d, []).append(r["id"])

    # speed: measured / planned per group (median = low, slowest quarter = high)
    speed = {}
    for g in ("targets", "train", "eval"):
        ratios = sorted(m["hours"] / m["est_hours"] for m in measured
                        if m.get("group") == g and m.get("est_hours") and m.get("hours") is not None)
        speed[g] = (quantile(ratios, .5), quantile(ratios, .75), len(ratios)) if ratios else None
    every = sorted(m["hours"] / m["est_hours"] for m in measured if m.get("est_hours") and m.get("hours") is not None)
    overall = (quantile(every, .5), quantile(every, .75), len(every)) if every else None

    workers = []
    for w in together(read, sorted((runs / ".workers").glob("*.json"))):
        if not w:
            continue
        age = now - float(w.get("time", 0))
        if gone(w) and w.get("state") != "stopped":
            w = {**w, "state": "stopped"}   # this node: the process is gone (killed without a last heartbeat)
            age = max(age, ALIVE_SECONDS + 1)
        mine = [r for r in records if r["state"] == "running" and r["worker"] == w.get("worker")]
        if mine:
            state = "running"
        elif age > ALIVE_SECONDS:
            state = "finished" if w.get("state") in ("stopped",) and w.get("reason") == "queue complete" else "gone"
        elif w.get("state") == "starting":
            state = "starting"
        elif w.get("state") == "stopped":
            state = "gone"
        elif w.get("state") == "running":
            state = "busy"   # between a finished task and the next claim
        else:
            state = "idle"
        workers.append({**w, "host": short_host(w.get("host") or w.get("worker")), "age": age, "state": state,
                        "tasks": [r["id"] for r in mine], "gpus": int(w.get("gpus") or 1),
                        "other": w.get("task") if state == "busy" and w.get("task") not in by_id else None})
    # a lease held by a worker without a heartbeat file (older code) still counts as a working node
    known = {w.get("worker") for w in workers}
    for r in records:
        if r["state"] == "running" and r["worker"] not in known:
            known.add(r["worker"])
            workers.append({"worker": r["worker"], "host": r["host"], "age": r["lease"]["age"], "state": "running",
                            "tasks": [r["id"]], "gpus": r["gpus"], "visible": None})
    # a live lease on a task this checkout does not list: that worker runs another code version, it is not idle
    for task, h in held.items():
        if task not in by_id and h["age"] <= LOST_SECONDS:
            w = next((w for w in workers if w.get("worker") == h.get("worker")), None)
            if w is None:
                workers.append({"worker": h.get("worker"), "host": short_host(h.get("worker")), "age": h["age"],
                                "state": "busy", "tasks": [], "gpus": 1, "visible": None, "other": task})
            elif w["state"] == "busy":
                w["other"] = task

    model = {"now": now, "runs": runs, "records": records, "index": index, "dependents": dependents,
             "speed": speed, "overall": overall, "measured": measured, "workers": workers,
             "max_failures": max_failures, "log_dir": Path(log_dir) if log_dir else None}
    for r in records:
        r["dur_low"], r["dur_high"] = durations(r, model)
        r["left_s"] = left_seconds(r) if r["state"] == "running" else None
    model["eta"] = eta(model)
    return model


def fruitless_starts(path, saved):
    """(number, time of the first) of the latest starts of a task that all began with the same saved amount, when it
    has not saved more since; None below FRUITLESS_STARTS."""
    try:
        starts = [json.loads(x) for x in path.read_text().splitlines()]
        same = []
        for s in reversed(starts):
            if s["saved"] != starts[-1]["saved"]:
                break
            same.append(float(s["time"]))
        if len(same) >= FRUITLESS_STARTS and not saved > starts[-1]["saved"]:
            return len(same), same[-1]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        pass
    return None


def speed_group(t):
    return "targets" if t["kind"] == "teacher_targets" else t["kind"]


def quantile(values, q):
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def durations(r, model):
    """(low, high) seconds of one task from its planning estimate and the measured/planned ratio of its group."""
    sp = model["speed"].get(speed_group(r["task"])) or model["overall"]
    lo, hi = (sp[0], sp[1]) if sp else (1.0, 2.0)   # nothing measured yet: the design's calendar factor 1-2x
    return r["est"] * 3600 * lo, r["est"] * 3600 * max(lo, hi)


def left_seconds(r):
    p = r.get("progress") or {}
    first = p.get("from")
    if isinstance(first, dict) and p.get("time"):      # the rate since this attempt began; None until it has moved
        key, total = ("gpu_spent", p["gpu_target"]) if p.get("gpu_target") else ("done", p.get("total") or 0)
        moved, seconds = p.get(key, 0) - first.get(key, 0), p["time"] - first.get("time", p["time"])
        return max(0., total - p.get(key, 0)) * seconds / moved if moved > 0 and seconds > 0 else None
    if r["elapsed"] is not None and r["frac"] >= 0.05:
        return r["elapsed"] * (1 - r["frac"]) / r["frac"]
    return max(60., r["dur_low"] - (r["elapsed"] or 0.))


# ================================================================ time left
def eta(model):
    """Time left as (low, high) seconds: a longest-chain-first schedule of all unfinished work on the live workers
    (2-GPU tasks only on 2-GPU workers), at the median (low) and slowest-quarter (high) measured speed, never below
    the total work / GPUs nor the longest dependency chain. None when no live worker serves the queue."""
    slots = [w["gpus"] for w in model["workers"] if w["state"] in ("running", "idle", "busy", "starting")]
    if not slots:
        return None
    pairs = sum(max(w["gpus"], int(w.get("max_gpus") or 0)) >= 2 for w in model["workers"]
                if w["state"] in ("running", "idle", "busy", "starting"))
    out = {"slots": len(slots), "gpus": sum(slots)}
    for scenario in ("low", "high"):
        ends = {}
        out[scenario] = schedule(model, slots, scenario, ends, pairs)
        out[scenario + "_ends"] = ends
    out["high"] = max(out["high"], out["low"])
    return out


def schedule(model, slots, scenario, ends=None, pairs=None):
    """pairs: how many workers can join two GPUs; such a worker runs two one-GPU tasks when no 2-GPU task is ready."""
    pairs = sum(g >= 2 for g in slots) if pairs is None else pairs
    records, index, dependents = model["records"], model["index"], model["dependents"]
    todo = [r for r in records if r["state"] != "done"]
    if not todo:
        return 0.
    dur = {}
    for r in todo:
        d = r["dur_low"] if scenario == "low" else r["dur_high"]
        if r["state"] == "running":
            d = (r["dur_low"] * (1 - r["frac"]) if r["left_s"] is None else r["left_s"]) * (1 if scenario == "low" else max(1., r["dur_high"] / max(1., r["dur_low"])))
        dur[r["id"]] = d
    chain = {}

    def tail_len(i):
        if i in chain:
            return chain[i]
        best = 0.
        for j in dependents.get(i, ()):
            if j in dur:
                best = max(best, tail_len(j))
        chain[i] = dur.get(i, 0.) + best
        return chain[i]
    for r in todo:
        tail_len(r["id"])
    longest = max(chain.values(), default=0.)
    work = sum(dur[i] * index[i]["gpus"] for i in dur)
    pending = {i: sum(1 for d in index[i]["deps"] if d in dur) for i in dur}
    ready = {1: [], 2: []}
    clock, events = 0., []
    free = sorted(slots, reverse=True)
    for r in todo:
        if r["state"] == "running":
            g = r["gpus"]
            if g in free:
                free.remove(g)
            elif free:
                free += [1] * (free.pop(0) - 1)
            heapq.heappush(events, (dur[r["id"]], r["id"], g))
    for i, n in pending.items():
        if n == 0 and index[i]["state"] != "running":
            heapq.heappush(ready[min(2, index[i]["gpus"])], (-chain[i], i))
    finish = 0.
    guard = 0
    while (events or ready[1] or ready[2]) and guard < 10 * len(dur) + 100:
        guard += 1
        started = True
        while started:
            started = False
            if ready[2] and 2 not in free and free.count(1) >= 2 and sum(e[2] == 2 for e in events) < pairs:
                free.remove(1)
                free.remove(1)
                free.insert(0, 2)
            elif not ready[2] and ready[1] and 2 in free:
                free.remove(2)
                free += [1, 1]
            for k, g in enumerate(list(free)):
                heap = ready[2] if g >= 2 and ready[2] else ready[1] if ready[1] else None
                if heap is None:
                    continue
                _, i = heapq.heappop(heap)
                free.remove(g)
                heapq.heappush(events, (clock + dur[i], i, g))
                started = True
                break
        if not events:
            break   # remaining tasks need a 2-GPU worker that does not exist
        clock, i, g = heapq.heappop(events)
        finish = max(finish, clock)
        if ends is not None:
            ends[i] = clock
        free.append(g)
        free.sort(reverse=True)
        for j in dependents.get(i, ()):
            if j in pending:
                pending[j] -= 1
                if pending[j] == 0 and index[j]["state"] != "running":
                    heapq.heappush(ready[min(2, index[j]["gpus"])], (-chain[j], j))
    if ready[2] and not pairs:
        return math.inf
    return max(finish, work / max(1, sum(slots)), longest)


def range_text(lo, hi, now):
    if math.isinf(hi):
        return "never (2-GPU tasks left but no 2-GPU worker)", "2-GPU tasks are left but no worker has 2 GPUs: run with PAIRS=1"
    short = "about " + span(lo) + ("" if span(lo) == span(hi) else "–" + span(hi))
    a, b = kst(now + lo), kst(now + hi)
    when = a if a == b else f"{a} – {b[6:] if a[:5] == b[:5] else b}"
    return short, f"{short} left, done around {when} KST"


# ================================================================ words
def tname(r):
    return r["id"]


def progress_words(r):
    p = r.get("progress") or {}
    if p.get("stage") == "train":
        text = f"update {p['done']} of {p['total']}"
        if p.get("gpu_target"):
            text = f"update {p['done']}, GPU-s {p.get('gpu_spent', 0):.0f} of {p['gpu_target']:.0f}"
        if p.get("budget"):
            text += f", responses {p.get('responses', 0)} of {p['budget']}"
        return text
    if p.get("stage") == "sampling":
        return f"answered {p['done']} of {p['total']}"
    if p.get("stage") == "loading":
        return "loading models"
    return "starting"


def left_words(r):
    if r.get("left_s") is None:
        return "time left unknown"
    return "<1m left" if r["left_s"] < 60 else f"~{span(r['left_s'])} left"


def state_phrase(r):
    st = r["state"]
    if st == "running":
        return f"running on {r['host']}, {left_words(r)}"
    return {"ready": "can start now", "retrying": "will restart by itself",
            "person": "STOPPED, needs you: these wait for a restart or a fix", "waiting": "itself waiting",
            "done": "done; picked up at the next queue scan"}[st]


def blocker(r, model):
    """The earliest unfinished input of a waiting task (by the queue's dependency lists)."""
    index = model["index"]
    for d in r["deps"]:
        b = index.get(d)
        if b is not None and b["state"] != "done":
            return b
    return None


def group_names(items, b):
    """'eval, passk' for the evaluations of one run; '9 start eval, 40 OPD T-def, 9 RL (GRPO)' for a handoff."""
    if b is not None and all(i["id"].startswith(b["id"] + "/") for i in items):
        return ", ".join(i["id"][len(b["id"]) + 1:] for i in items)
    if len(items) <= 4:
        return ", ".join(i["id"] for i in items)
    counts = {}
    for i in items:
        counts[i["block"]] = counts.get(i["block"], 0) + 1
    return ", ".join(f"{n} {BLOCK_LABEL.get(k, k)}" for k, n in sorted(counts.items(), key=lambda x: -x[1]))


def stage_counts(model):
    out = {}
    for b, _, _ in BLOCKS:
        out[b] = {s: 0 for s in (*STATES, "total")}
    for r in model["records"]:
        c = out.setdefault(r["block"], {s: 0 for s in (*STATES, "total")})
        c[r["state"]] += 1
        c["total"] += 1
    return out


def stage_line(model, block, c):
    text = f"     {BLOCK_LABEL.get(block, block):<15} done {c['done']} of {c['total']} {BLOCK_UNIT.get(block, 'tasks')}"
    parts = [f"{c[s]} {w}" for s, w in STATE_WORDS if c[s]]
    if parts:
        text += " · " + " · ".join(parts)
    left = [r for r in model["records"] if r["block"] == block and r["state"] != "done"]
    e = model.get("eta")
    if left and e and e.get("low_ends") and e.get("high_ends"):
        lo = max((e["low_ends"].get(r["id"], 0.) for r in left), default=0.)
        hi = max((e["high_ends"].get(r["id"], 0.) for r in left), default=0.)
        if lo > 0:
            text += f" · ~{span(lo)}" + ("" if span(lo) == span(max(lo, hi)) else f"–{span(max(lo, hi))}") + " left"
    if 0 < len(left) <= 4:
        text += " → not done: " + "; ".join(f"{r['id']} ({state_phrase(r)})" for r in left)
    return text


STAGE_RE = re.compile(r"^     (.+?) +done (\d+) of (\d+) ")


def read_stage_line(line):
    m = STAGE_RE.match(strip(line))
    if not m:
        return None
    c = {s: 0 for s in (*STATES, "total")}
    c["done"], c["total"] = int(m.group(2)), int(m.group(3))
    body = strip(line).split(" → not done: ")[0]
    for s, w in STATE_WORDS:
        k = re.search(r" · (\d+) " + re.escape(w) + r"(?= ·| \(|$)", body)
        c[s] = int(k.group(1)) if k else 0
    return c


# ================================================================ sections
def unfinished_lines(model, width, idle_nodes, live_nodes=1):
    todo = [r for r in model["records"] if r["state"] != "done"]
    listed = {s: 0 for s in STATES}
    out = [paint(f" not finished {len(todo)} of {len(model['records'])}", "head")]
    if not todo:
        return out + ["   everything is done"], listed
    by = {s: [r for r in todo if r["state"] == s] for s in STATES}

    def head(text, style):
        out.append(paint("   " + text, style))
    if by["person"]:
        listed["person"] = len(by["person"])
        head(f"STOPPED — needs you ({len(by['person'])}):", "bad")
        for r in by["person"][:12]:
            for part in wrap(f"     {r['id']} [{r['host']}]: {r['why']}", width, "       "):
                out.append(paint(part, "bad"))
        if len(by["person"]) > 12:
            out.append(paint(f"     … {len(by['person']) - 12} more: " + ", ".join(r["id"] for r in by["person"][12:18]),
                             "bad"))
        out.append(paint(f"     → a start of `{RETRY_COMMAND}` tries them again: always after a code change, else at most 2 times"
                         " (failure records: runs-grid/.failures/)", "bad"))
    if by["running"]:
        listed["running"] = len(by["running"])
        head(f"running now ({len(by['running'])}):", "run")
        rows = []
        for r in sorted(by["running"], key=lambda r: (natural(r["host"]), r["id"])):
            ran = f"ran {span(r['elapsed'])}" if r["elapsed"] is not None else ""
            note = f" · no lease beat {age_text(r['silent'])}" if r.get("silent") else ""
            if (r.get("quiet") or 0) > QUIET_SECONDS:
                note += f" · no progress record for {age_text(r['quiet'])}"
            rows.append((r["id"], f"on {r['host']} ({r['gpus']} GPU)", progress_words(r), left_words(r) + note, ran))
        w = [max(len(x[i]) for x in rows) for i in range(4)]
        for x in rows[:24]:
            out.append(clip(f"     {x[0]:<{w[0]}}  {x[1]:<{w[1]}}  {x[2]:<{w[2]}}  {x[3]:<{w[3]}}  {x[4]}", width))
        if len(rows) > 24:
            out.append(f"     … {len(rows) - 24} more")
    if by["retrying"]:
        listed["retrying"] = len(by["retrying"])
        head(f"will restart by itself on the next free node, from its last checkpoint ({len(by['retrying'])}):", "warn")
        for r in by["retrying"][:6]:
            for part in wrap(f"     {r['id']}: {r['why']}", width, "       ")[:3]:
                out.append(paint(part, "warn"))
        if len(by["retrying"]) > 6:
            out.append(paint(f"     … {len(by['retrying']) - 6} more", "warn"))
    if by["ready"]:
        listed["ready"] = len(by["ready"])
        two = sum(r["gpus"] == 2 for r in by["ready"])
        why = (f"{idle_nodes} node{'s are' if idle_nodes != 1 else ' is'} idle — see nodes below for why" if idle_nodes
               else "every live node is busy" if live_nodes else "no node is running")
        head(f"can start now, waiting for a free node ({len(by['ready'])}, {two} need 2 GPUs; {why}):", "info")
        names = [r["id"] for r in by["ready"]]
        for part in wrap("     " + ", ".join(names[:8]) + (f", … {len(names) - 8} more" if len(names) > 8 else ""),
                         width, "       "):
            out.append(part)
    if by["waiting"]:
        listed["waiting"] = len(by["waiting"])
        head(f"waiting for an earlier step ({len(by['waiting'])}):", "dim")
        groups = {}
        for r in by["waiting"]:
            b = blocker(r, model)
            groups.setdefault(b["id"] if b else None, (b, []))[1].append(r)
        lines = []
        merged = {}
        for key, (b, items) in groups.items():
            if b is not None and b["state"] == "running":
                lines.append((b.get("left_s") or 0, f"after {b['id']} ({state_phrase(b)}): {group_names(items, b)}", None))
            else:
                merged.setdefault(b["state"] if b else "none", []).append((b, items))
        lines.sort(key=lambda x: x[0])
        shown = [(text, style) for _, text, style in lines[:6]]
        if len(lines) > 6:
            rest = lines[6:]
            shown.append((f"after {len(rest)} more running steps: " + "; ".join(t.split(" (")[0][6:] for _, t, _ in rest[:6])
                          + (" …" if len(rest) > 6 else ""), None))
        words = (("person", "a STOPPED step — they wait for a restart or a fix", "bad"),
                 ("retrying", "a step that restarts by itself", "warn"), ("ready", "a step that can start now", None),
                 ("waiting", "a step that is itself waiting", "dim"), ("done", "a finished step", "dim"))
        for st, text, style in words:
            part = merged.get(st)
            if part:
                n = sum(len(items) for _, items in part)
                shown.append((f"after {text} ({n}): " + "; ".join(f"{b['id']} → {group_names(items, b)}"
                                                                    for b, items in part[:4])
                              + (f"; … {len(part) - 4} more steps" if len(part) > 4 else ""), style))
        for text, style in shown:
            parts = wrap("     " + text, width, "       ")
            if len(parts) > 3:
                parts = parts[:3]
                parts[2] = clip(parts[2] + " …", width)
            for part in parts:
                out.append(paint(part, style) if style else part)
    return out, listed


COLUMNS_FIXED = ("SFT", "start", "RL")


def grid_cell(items):
    if not items:
        return "-", None
    n = {s: sum(r["state"] == s for r in items) for s in STATES}
    total = len(items)
    if n["done"] == total:
        return f"{total}✓", "done"
    text = f"{n['done']}/{total}"
    marks = [(n["running"], "▶"), (n["ready"], "○"), (n["retrying"], "↻"), (n["person"], "✗")]
    text += "".join(f" {k}{m}" for k, m in marks if k)
    style = ("bad" if n["person"] else "run" if n["running"] else "warn" if n["retrying"] else
             "info" if n["ready"] else "dim")
    return text, style


def cell_counts(text):
    c = {s: 0 for s in (*STATES, "total")}
    if text == "-":
        return c
    m = re.match(r"(\d+)✓$", text)
    if m:
        c["done"] = c["total"] = int(m.group(1))
        return c
    m = re.match(r"(\d+)/(\d+)", text)
    c["done"], c["total"] = int(m.group(1)), int(m.group(2))
    for k, mark in (("running", "▶"), ("ready", "○"), ("retrying", "↻"), ("person", "✗")):
        x = re.search(r" (\d+)" + mark, text)
        c[k] = int(x.group(1)) if x else 0
    c["waiting"] = c["total"] - sum(c[s] for s in ("done", "running", "ready", "retrying", "person"))
    return c


def grid_lines(model, width):
    records = model["records"]
    drawn = {s: 0 for s in (*STATES, "total")}
    lines = [paint(" by student, seed and method", "head")]
    targets = [r for r in records if r["col"] == "targets"]
    if targets:
        text, style = grid_cell(targets)
        lines.append("   30B-A3B teacher targets  " + paint(text, style))
        for k, v in cell_counts(text).items():
            drawn[k] += v
    select = [r for r in records if r["col"] == "lr select"]
    if select:
        text, style = grid_cell(select)
        lines.append("   v7 learning-rate choice on S0  " + paint(text, style))
        for k, v in cell_counts(text).items():
            drawn[k] += v
    for col, label in (("config select", "v15 tuning: configuration choice on S0"),
                       ("contam probe", "v15 contamination probe (base students)")):
        alone = [r for r in records if r["col"] == col]
        if alone:
            text, style = grid_cell(alone)
            lines.append(f"   {label}  " + paint(text, style))
            for k, v in cell_counts(text).items():
                drawn[k] += v
    gate = [r for r in records if r["col"] == "gate"]
    if gate:
        text, style = grid_cell(gate)
        lines.append("   v9 English-SFT check (gate)  " + paint(text, style))
        for k, v in cell_counts(text).items():
            drawn[k] += v
    for block in dict.fromkeys(r["block"] for r in records if r["col"] == "by block"):
        text, style = grid_cell([r for r in records if r["col"] == "by block" and r["block"] == block])
        lines.append(f"   {BLOCK_LABEL.get(block, block)}  " + paint(text, style))
        for k, v in cell_counts(text).items():
            drawn[k] += v
    # teacher-only evaluations, one line per design
    for design in dict.fromkeys(r["block"].split("-")[0] for r in records if r["col"] == "teacher eval"):
        alone = [r for r in records if r["col"] == "teacher eval" and r["block"].split("-")[0] == design]
        if alone:
            text, style = grid_cell(alone)
            lines.append(f"   {design} teachers evaluated on E_u  " + paint(text, style))
            for k, v in cell_counts(text).items():
                drawn[k] += v
    students = sorted({r["student"] for r in records if r["student"]}, key=size_key)
    seeds = sorted({r["seed"] for r in records if r["seed"] is not None})
    cols = list(COLUMNS_FIXED)
    cols += sorted({r["col"] for r in records if r["col"].startswith(("SFT+", "start+"))})   # design v8 T-en SFT
    cols += sorted({r["col"] for r in records if r["col"].startswith("RL+")})   # design v4 RL arms (rl+r32, rl+lr...)
    teachers = sorted({r["col"] for r in records if r["col"].startswith("T") and not r["col"].startswith("T-en")},
                      key=lambda c: size_key(c[1:]))
    cols += teachers + sorted({r["col"] for r in records if r["col"].startswith("T-en")})
    place = {}
    for r in records:
        if r["student"]:
            place.setdefault((r["student"], r["seed"], r["col"]), []).append(r)
    table = {(s, e, c): grid_cell(place.get((s, e, c), [])) for s in students for e in seeds for c in cols}
    for (text, _style) in table.values():
        for k, v in cell_counts(text).items():
            drawn[k] += v
    header = {c: ("teacher " + c[1:] if c.startswith("T") and not c.startswith("T-en") else c) for c in cols}
    widths = {c: max(len(header[c]), *(len(table[(s, e, c)][0]) for s in students for e in seeds)) for c in cols}
    first = 12
    chunks, chunk, used = [], [], first
    for c in cols:
        if chunk and used + 2 + widths[c] > width:
            chunks.append(chunk)
            chunk, used = [], first
        chunk.append(c)
        used += 2 + widths[c]
    chunks.append(chunk)
    for part in chunks:
        lines.append(paint("  ".join([f"{'   student':<{first}}", *(f"{header[c]:<{widths[c]}}" for c in part)]).rstrip(),
                           "dim"))
        for s in students:
            for e in seeds:
                if not any((s, e, c) in place for c in part):
                    continue
                cells = [paint(f"{table[(s, e, c)][0]:<{widths[c]}}", table[(s, e, c)][1]) for c in part]
                lines.append("  ".join([f"{'   ' + s + ' s' + str(e):<{first}}", *cells]).rstrip())
    for part in wrap("   " + CELL_LEGEND, width, "     "):
        lines.append(paint(part, "dim"))
    return lines, drawn


def worker_log_line(model, w):
    if model["log_dir"] is None or not w.get("visible"):
        return None
    ids = str(w["visible"]).replace(",", "-")
    # The launcher names each file with hostname -s. A prefix glob can also pick up node10 for node1.
    path = model["log_dir"] / f"queue-{w['host']}-gpu{ids}.log"
    return next((line.strip()[:160] for line in reversed(tail(path)) if line.strip()), None)


def node_lines(model, width, wanted, all_nodes=False):
    workers = model["workers"]
    if not workers:
        return [paint(" nodes", "head") + ": no worker has started yet" +
                (f" · {wanted} tasks could start now" if wanted else "")]
    live = [w for w in workers if w["state"] in ("running", "busy", "starting", "idle")]
    hosts = sorted({w["host"] for w in live}, key=natural)
    count = lambda k: sum(w["state"] == k for w in workers)   # noqa: E731
    parts = [f"{count('running')} working"] + [f"{count(k)} {k}" for k in ("busy", "starting") if count(k)]
    if count("idle"):
        from collections import Counter
        why = Counter(w.get("reason") or "waiting for work" for w in workers if w["state"] == "idle")
        parts.append(f"{count('idle')} idle — why: " + "; ".join(x for x, _ in why.most_common(3)))
    head = (paint(f" nodes: {len(hosts)} live ({', '.join(hosts) or '-'}) · {len(live)} workers · "
                  f"{sum(w['gpus'] for w in live)} GPUs", "head") + " — " + ", ".join(parts))
    out = wrap(head, width + len(head) - len(strip(head)), "   ")
    index = model["index"]
    word = {"running": "working", "busy": "busy", "starting": "starting", "idle": "idle", "gone": "gone",
            "finished": "finished"}
    shown = workers if all_nodes else live
    per_host = {}
    for m in model["measured"]:
        h = per_host.setdefault(m["host"], [0, 0.])
        h[0] += 1
        h[1] += m["hours"] * m.get("gpus", 1)
    for host in sorted({w["host"] for w in shown} | ({w["host"] for w in workers} if all_nodes else set()), key=natural):
        mine = [w for w in shown if w["host"] == host]
        done, gpu_h = per_host.get(host, [0, 0.])
        out.append(paint(f"   {host}", "head") + paint(f" · {plural(len([w for w in mine if w in live]), 'worker')}, "
                                                       f"{plural(sum(w['gpus'] for w in mine if w in live), 'GPU')} · finished "
                                                       f"{done} tasks ({gpu_h:.1f} GPU-h) so far", "dim"))
        for w in sorted(mine, key=lambda w: natural(w.get("visible") or "")):
            gpu = f"GPU {w.get('visible') or '?'}"
            if w["state"] == "running":
                r = index[w["tasks"][0]]
                text = (f"     {gpu:<9} {word['running']:<8} {r['id']}  {progress_words(r)}  {left_words(r)}  "
                        f"ran {span(r['elapsed'] or 0)}")
                line = worker_log_line(model, w)
                out.append(clip(text, width))
                if line:
                    out.append(paint(clip(f"               log: {line}", width), "dim"))
                continue
            what = {"busy": f"runs {w['other']} of another code version" if w.get("other") else "finished a task, claiming the next", "starting": "loading / checking the node",
                    "gone": f"no heartbeat {age_text(w['age'])}: stopped, crashed or removed; nothing waits for it",
                    "finished": "queue complete"}.get(w["state"], w.get("reason") or "waiting for work")
            out.append(paint(clip(f"     {gpu:<9} {word[w['state']]:<8} {what} · seen {age_text(w['age'])} ago", width),
                             {"busy": "warn", "starting": "info", "idle": "dim", "gone": "dim"}.get(w["state"])))
    slots = len(live)
    more = max(0, wanted - slots)
    out.append(paint(f"   {wanted} task{'s' if wanted != 1 else ''} could run now (running + can start + will restart) "
                     f"on {slots} live worker{'s' if slots != 1 else ''}", "dim") +
               (paint(f" → {more} more worker{'s' if more != 1 else ''} (GPU or GPU pair) would finish sooner", "info")
                if more else ""))
    ready2 = sum(r["state"] in ("ready", "retrying") and r["gpus"] == 2 for r in model["records"])
    if ready2 and not any(w["gpus"] >= 2 or (w.get("max_gpus") or 1) >= 2 for w in live):
        out.append(paint(f"   {ready2} task(s) need 2 GPUs but no live worker has 2: start nodes with PAIRS=1 (default)",
                         "bad"))
    hidden = [f"{count(k)} {k}" for k in ("gone", "finished") if count(k)]
    if hidden and not all_nodes:
        out.append(paint(f"   ({', '.join(hidden)} not shown; --all-nodes)", "dim"))
    return out


def recent_lines(model, width, n=8):
    """The last finished tasks with their measured and planned time (from runs-grid/queue-logs/)."""
    done = sorted((m for m in model["measured"] if m["t"]), key=lambda m: m["t"])[-n:]
    if not done:
        return []
    out = [paint(" recently finished (measured / planned)", "head")]
    for m in reversed(done):
        est = m.get("est_hours")
        slow = est and m["hours"] > 2 * est
        line = (f"   {kst(m['t'])}  {m['host']:<12} {m['task']}  {span(m['hours'] * 3600)} / "
                f"{span(est * 3600) if est else '?'}" + ("  (over 2x planned)" if slow else ""))
        out.append(paint(clip(line, width), "warn" if slow else None))
    return out


def results_lines(model, ctx, width):
    """Interim lenient pass@1 means per student and arm from the finished evaluations (preview, not a result)."""
    table = {}
    for r in model["records"]:
        if r["kind"] != "eval" or r["state"] != "done" or r["id"].endswith(("/passk", "/dev")) \
                or r["student"] is None:   # design v13 teacher-only evaluations: opdgrid.v13
            continue
        c = ctx.complete(r["id"]) or {}
        if c.get("acc") is None:
            continue
        table.setdefault(r["student"], {}).setdefault(r["col"], []).append(float(c["acc"]))
    if not table:
        return []
    out = [paint(" interim accuracy (lenient pass@1, mean over finished evaluations; units and seeds mixed, "
                 "a preview, not the analysis)", "head")]
    for s in sorted(table, key=size_key):
        arms = table[s]
        order = sorted(arms, key=lambda a: (a != "start", a != "RL", a == "T-en", size_key(a[1:]) if a[:1] == "T" else 0))
        cells = [f"{('teacher ' + a[1:]) if a[:1] == 'T' and a != 'T-en' else a} {100 * sum(v) / len(v):.1f}% (n {len(v)})"
                 for a, v in ((a, arms[a]) for a in order)]
        for part in wrap(f"   {s:<6} " + " · ".join(cells), width, "          "):
            out.append(part)
    out.append(paint("   full analysis (cells, Q1-Q3, Holm): bash scripts/run.sh analyze", "dim"))
    return out


def health_lines(model, width, root):
    """Things that stop or slow the run before they show up as failures: old code on a node, unreadable queue
    records, little disk left, GPU memory close to 80 GB, tasks without progress, repeated failures."""
    out, runs, now = [], Path(model["runs"]), model["now"]
    current = code_version(root)
    for w in model["workers"]:
        if w["state"] in ("running", "busy", "starting", "idle") and w.get("code") and w["code"] != current:
            out.append(("warn", f"{w['host']} GPU {w.get('visible') or '?'} runs code {w['code']}, this checkout is "
                                f"{current}: git pull there, stop it (bash scripts/run.sh stop) and start it again"))
    for name in ("", ".leases", ".failures", ".workers", "grid"):
        path = runs / name
        if path.exists() and not os.access(path, os.R_OK | os.X_OK):
            out.append(("bad", f"cannot read {path} as {os.environ.get('USER', '?')}: counts above are incomplete; run "
                               "status as the account that runs the workers"))
    try:
        import shutil
        free = shutil.disk_usage(runs.resolve()).free / 2 ** 30
        style = "bad" if free < 100 else "warn" if free < 300 else None
        out.append((style, f"disk free under {runs.resolve().parent}: {free:,.0f} GB"
                           + (" — tasks refuse to start below 30 GB" if style else "")))
    except OSError:
        pass
    peaks = {}
    for m in model["measured"]:
        peak = m.get("peak_gpu_gb")
        if isinstance(peak, list) and peak:
            key = ("train" if m.get("group") == "train" else m.get("group") or "?", int(m.get("gpus", 1)))
            peaks[key] = max(peaks.get(key, 0.), max(peak))
    if peaks:
        text = ", ".join(f"{k} {g}-GPU {v:.1f} GB" for (k, g), v in sorted(peaks.items()))
        top = max(peaks.values())
        out.append(("bad" if top > 76 else "warn" if top > 70 else None,
                    f"peak GPU memory so far (of 80 GB): {text}"))
    quiet = [r for r in model["records"] if r["state"] == "running" and (r.get("quiet") or 0) > QUIET_SECONDS]
    for r in quiet[:4]:
        out.append(("bad", f"{r['id']} on {r['host']}: no progress record for {age_text(r['quiet'])} "
                           "(stuck? its worker restarts itself after 2 h without a sign of life and the task is taken again)"))
    failures = [x for x in together(read, sorted((runs / ".failures").glob("*.json"))) if x]
    recovered = [f for f in failures if model["index"].get(f.get("task"), {}).get("state") == "done"]
    if failures:
        from collections import Counter
        kinds = Counter((str(f.get("error", "")).strip().splitlines() or ["?"])[-1].split(":")[0][:40] for f in failures)
        out.append(("warn" if len(failures) > len(recovered) else None,
                    f"{len(failures)} task(s) failed at least once, {len(recovered)} of them later finished · "
                    "errors: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common(4))))
    rates = []
    for hours in (1, 6, 24):
        got = [m for m in model["measured"] if m["t"] and now - m["t"] <= hours * 3600]
        rates.append(f"last {hours}h {len(got)} tasks ({sum(m['hours'] * m.get('gpus', 1) for m in got):.1f} GPU-h)")
    out.append((None, "finished: " + " · ".join(rates)))
    lines = [paint(" health", "head")]
    for style, text in out:
        for part in wrap("   " + text, width, "     "):
            lines.append(paint(part, style))
    return lines


def check_screen(model, top, listed, drawn):
    """The stage lines, the not-finished list and the grid must give the same counts."""
    out = []
    a = {s: sum(c.get(s, 0) for c in top.values()) for s in (*STATES, "total")}
    if (a["done"], a["total"]) != (drawn["done"], drawn["total"]):
        out.append(f"stage lines {a['done']} of {a['total']} done but grid {drawn['done']} of {drawn['total']}")
    for st, word in STATE_WORDS:
        if not a[st] == drawn[st] == listed.get(st, 0):
            out.append(f"{word}: stage lines {a[st]}, grid {drawn[st]}, list {listed.get(st, 0)}")
    working = {i for w in model["workers"] if w["state"] == "running" for i in w["tasks"]}
    running = {r["id"] for r in model["records"] if r["state"] == "running"}
    if working != running:
        out.append(f"running tasks not in the node list: {sorted(running - working)[:4]}")
    return out


# ================================================================ common top (summary box + stage table)
def box_counts(model):
    """The summary box numbers: FAILED = STOPPED + restarting after a failure or a lost node; WAITING = can start +
    waiting for an earlier step."""
    from . import statusbox as sb
    n = {s: 0 for s in STATES}
    for r in model["records"]:
        n[r["state"]] += 1
    return sb.counts(len(model["records"]), n["done"], n["running"], n["person"] + n["retrying"])


def finish_of(model):
    """(low, high) seconds from now, a text when it cannot end, or None when nothing is measured yet."""
    e = model.get("eta")
    if e is None or model.get("overall") is None:
        return None
    if math.isinf(e["high"]) or math.isinf(e["low"]):
        return "never (2-GPU tasks left but no 2-GPU worker: run with PAIRS=1)"
    return e["low"], e["high"]


def stage_rows(model):
    from . import statusbox as sb
    counts = stage_counts(model)
    e, now = model.get("eta"), model["now"]
    fin = finish_of(model)
    rows = []
    for b in [b for b, _, _ in BLOCKS] + sorted(k for k in counts if k not in BLOCK_LABEL):
        c = counts.get(b)
        if not c or not c["total"]:
            continue
        left = [r for r in model["records"] if r["block"] == b and r["state"] != "done"]
        if not left:
            when = "done"
        elif all(r["state"] == "person" for r in left):
            when = "stopped (needs you)"
        elif isinstance(fin, tuple) and e.get("low_ends") and e.get("high_ends"):
            lo = max((e["low_ends"].get(r["id"], 0.) for r in left), default=0.)
            hi = max((e["high_ends"].get(r["id"], 0.) for r in left), default=0.)
            when = (lo, max(lo, hi), now) if lo > 0 else "unknown"
        elif isinstance(fin, str):
            when = "never"
        else:
            when = "unknown"
        rows.append(sb.stage_row(BLOCK_LABEL.get(b, b), c["done"], c["total"], c["running"],
                                 c["person"] + c["retrying"], when))
    return rows


def last_error(r):
    why = str(r.get("why") or "")
    return why.split("last error: ", 1)[1] if "last error: " in why else (why or "?")


def attention_items(model):
    """(id, node, problem) of every task in the box's FAILED count (STOPPED, restarting) and of hung running tasks."""
    items = []
    for r in model["records"]:
        if r["state"] == "person":
            items.append((r["id"], r["host"], "STOPPED: " + last_error(r)))
        elif r.get("loop"):
            n, since = r["loop"]
            items.append((r["id"], r["host"], f"starts again and again: {n} starts since {kst(since)} KST and nothing "
                                              "more saved since the first of them"))
        elif r["state"] == "retrying":
            items.append((r["id"], r["host"], ("restarting: " + last_error(r)) if "last error: " in str(r.get("why"))
                          else "restarting: its node went silent"))
        elif r["state"] == "running" and (r.get("quiet") or 0) > QUIET_SECONDS:
            items.append((r["id"], r["host"], "hung? no progress record for over 30 min"))
    return items


def node_summary(model):
    """(working hosts, idle hosts, silent hosts): silent = no live worker and its last heartbeat 30 min to 6 h ago."""
    live = {"running", "busy", "starting", "idle"}
    working = {w["host"] for w in model["workers"] if w["state"] == "running" or w.get("other")}
    alive = {w["host"] for w in model["workers"] if w["state"] in live}
    silent = {w["host"] for w in model["workers"] if w["state"] == "gone" and 1800 < w["age"] < 6 * 3600} - alive
    return working, alive - working, silent


def summary_screen(model, *, root=None, now=None, details=(), problems=(), full=False):
    """The common screen (statusbox.screen): title → details (--full) → needs attention → nodes → stage table →
    summary box as the last two lines."""
    from . import statusbox as sb
    now = model["now"] if now is None else now
    c = box_counts(model)
    live = [w for w in model["workers"] if w["state"] in ("running", "busy", "starting", "idle")]
    fin = finish_of(model)
    if c["left"] == 0:
        total_finish = "done"
    elif isinstance(fin, tuple):
        total_finish = (fin[0], fin[1], now)
    else:
        total_finish = "never" if isinstance(fin, str) else "unknown"
    last = max((m["t"] for m in model["measured"] if m.get("t")), default=None)
    working, idle, silent = node_summary(model)
    nodes_text = sb.nodes_line(len(working), idle, silent, COLOR) if (working or idle or silent) else None
    if nodes_text:
        nodes_text = "\n".join([nodes_text] + sb.node_cells(
            [(r.get("host"), BLOCK_LABEL.get(r["block"], r["block"])) for r in model["records"] if r["state"] == "running"],
            idle, color=COLOR))
    attention = sb.attention(attention_items(model), COLOR) + [paint(x, "bad") for x in problems]
    return sb.screen("opd-multilingual-acl2027/grid", code_version(root or Path(__file__).resolve().parents[2]), now, c,
                     stage_rows(model), finish=fin, total_finish=total_finish, start_cmd=START_COMMAND,
                     report_cmd=REPORT_COMMAND, nodes=len({w["host"] for w in live}),
                     gpus=sum(w["gpus"] for w in live), last_finished=last, details=details,
                     attention_lines=attention, nodes_text=nodes_text, max_rows=None if full else 10, color=COLOR)


# ================================================================ compact screen (default)
def _version(block):
    v = block.split("-")[0]
    return v if re.fullmatch(r"v\d+", v) else "v3"


def experiments(recs):
    """One experiment = one training run (student x teacher or method x language x seed x setting) with its
    evaluations (eval, pass@16, dev, held-out curve). Teacher targets, handoff SFT, start evaluations and selections
    are shared preparation. Design v13: every task of an evaluation-only block (SOLO_BLOCKS: the teacher itself on
    E_u, the decoding probe of a finished adapter) is one experiment of its own block, so a probe never reopens the
    finished run it reads. Returns (experiment rows, preparation records)."""
    trains = {r["id"]: r for r in recs if r.get("kind") == "train" and "setup" not in r["block"]
              and r["block"] != "handoff"}
    own, prep = {t: [] for t in trains}, []
    solo = [r for r in recs if r["block"] in SOLO_BLOCKS]
    for r in recs:
        if r["block"] in SOLO_BLOCKS:
            continue
        tid, owner = r["id"], None
        for _ in range(4):
            if tid in trains:
                owner = tid
                break
            if "/" not in tid:
                break
            tid = tid.rsplit("/", 1)[0]
        (own[owner] if owner else prep).append(r)
    rows = []
    for tid, rs in own.items():
        states = {r["state"] for r in rs}
        open_ = [r for r in rs if r["state"] != "done"]
        state = ("done" if not open_ else "failed" if "person" in states else
                 "running" if "running" in states else "waiting")     # retrying: nobody works on it now
        steps = {"training" if r["id"] == tid else "curve" if r["id"].endswith("/curve") else "evaluation"
                 for r in open_}
        step = next((s for s in ("training", "evaluation", "curve") if s in steps), "")
        rows.append({"id": tid, "block": trains[tid]["block"], "state": state, "step": step, "tasks": rs})
    for r in solo:   # design v13: an evaluation that belongs to no training run of its own design
        state = {"done": "done", "person": "failed", "running": "running"}.get(r["state"], "waiting")
        rows.append({"id": r["id"], "block": r["block"], "state": state,
                     "step": "" if state == "done" else "evaluation", "tasks": [r], "solo": True})
    return rows, prep


UNIT = "one experiment run"
SOLO_BLOCKS = ("v40-read", "v40-math", "v40-prompt", "v39-start", "v39-code", "v37-start", "v34-start", "v33-start", "v32-prompt", "v30-prompt", "v29-prompt", "v28-external", "v28-transfer", "v18", "v21-step", "v21-prompt", "v21-teacher", "v17-eval", "v13-teacher", "v13-probe", "v14-teacher", "v14-temp", "v15-teacher", "v15-decode", "v15-contam",
               "v16-evallong")   # evaluation-only blocks (grid.V13_SOLO, V14_SOLO, V15_SOLO, V16_SOLO)


def forecast(model, box, finish, working, idle, silent, color=False):
    """The ANSWER lines of the common screen: progress, nodes, finish, recent speed, and what 1/2/4/8 nodes would do."""
    from . import status_box as sb
    now, recs = model["now"], model["records"]
    left = [r for r in recs if r["state"] != "done"]
    weigh = lambda r: r["est"] * r["gpus"]   # noqa: E731
    remain = sum(weigh(r) * (1 - r["frac"] if r["state"] == "running" else 1) for r in left)
    size, index = {}, model["index"]
    for m in model.get("measured") or []:
        r = index.get(m.get("task"))
        if r is not None and r["state"] == "done" and m.get("t"):
            size[r["id"]] = (m["t"], weigh(r))   # a task counts once, at its last finish
    ratio = (model.get("overall") or (1.,))[0]
    lo, hi = finish if isinstance(finish, tuple) else (None, None)
    live = [w for w in model["workers"] if w["state"] in ("running", "busy", "starting", "idle")]
    note = finish if isinstance(finish, str) else "" if model.get("overall") else "no measured run yet"
    if left and all(r["state"] == "person" for r in left):
        note = "every task left is STOPPED"
    return sb.answer_lines(
        box, now, work_done=sum(weigh(r) for r in recs) - remain, work_left=remain, hours=remain * ratio,
        lo=lo, hi=hi, working=working, idle=idle, silent=silent, gpus=sum(w["gpus"] for w in live),
        recent=sb.pace(size.values(), remain, now), plans=what_if(model) if left and model.get("overall") else (),
        note=note, start=START_COMMAND, color=color)


def what_if(model, counts=None):
    """(nodes, seconds): the later end of the same schedule on that many empty 4-GPU nodes (one GPU pair + two single
    GPUs each, as run.sh starts them); running tasks continue from where they are."""
    from . import status_box as sb
    records = []
    for r in model["records"]:
        if r["state"] == "running":
            low = r["dur_low"] * (1 - r["frac"]) if r["left_s"] is None else r["left_s"]
            r = dict(r, state="ready", dur_low=low, dur_high=low * max(1., r["dur_high"] / max(1., r["dur_low"])))
        records.append(r)
    m = dict(model, records=records, index={r["id"]: r for r in records})
    pair = NODE_SLOTS if any(r["gpus"] >= 2 for r in records if r["state"] != "done") else [1] * sum(NODE_SLOTS)
    return [(n, schedule(m, pair * n, "high")) for n in (counts or sb.PLAN_NODES)]


NODE_SLOTS = [2, 1, 1]   # the workers of one 4-GPU node


def compact(model, *, root=None, width=None):
    """Default screen: the common layout of all three repos (status_box.screen, same as switch and diffusion),
    counted in experiments (one training run with its evaluations). Title, unit, preparation (while open), needs
    attention, nodes and what each one runs, experiments per block, LEFT/RUNNING/DONE/FAILED/WAITING box last."""
    from . import status_box as sb
    now = model["now"]
    recs = model["records"]
    exps, prep = experiments(recs)
    groups = {}
    for x in exps:
        groups.setdefault(x["block"], []).append(x)
    order = [b for b, _, _ in BLOCKS if b in groups] + sorted(b for b in groups if b not in BLOCK_LABEL)
    e = model.get("eta") or {}
    rows = []
    for b in order:
        xs = groups[b]
        open_ids = [r["id"] for x in xs for r in x["tasks"] if r["state"] != "done"]
        lo = max((e.get("low_ends", {}).get(i, 0.) for i in open_ids), default=0.)
        hi = max((e.get("high_ends", {}).get(i, 0.) for i in open_ids), default=0.)
        rows.append(dict(name=BLOCK_LABEL.get(b, b), total=len(xs), done=sum(x["state"] == "done" for x in xs),
                         running=sum(x["state"] == "running" for x in xs),
                         failed=sum(x["state"] == "failed" for x in xs),
                         lo=lo if lo > 0 else None, hi=max(lo, hi) if lo > 0 else None))
    box = sb.counts(len(exps), sum(x["state"] == "done" for x in exps), sum(x["state"] == "running" for x in exps),
                    sum(x["state"] == "failed" for x in exps))
    fin = finish_of(model)
    lo, hi = fin if isinstance(fin, tuple) and box["left"] else (None, None)
    owner = {r["id"]: x for x in exps for r in x["tasks"]}
    running = [r for r in recs if r["state"] == "running"]
    holding = []
    for r in running:
        x = owner.get(r["id"])
        if x:
            step = "evaluation" if x.get("solo") else "training" if r["id"] == x["id"] else \
                "curve" if r["id"].endswith("/curve") else "evaluation"
            holding.append((r.get("host"), BLOCK_LABEL.get(x["block"], x["block"]), step))
        else:
            holding.append((r.get("host"), "preparation", BLOCK_LABEL.get(r["block"], r["block"])))
    working, idle, silent = node_summary(model)
    working = set(working) | {r.get("host") for r in running}
    live = [w for w in model["workers"] if w["state"] in ("running", "busy", "starting", "idle")]
    attention = [(tid, node, *(why.split(": ", 1) if ": " in why else ("problem", why)))
                 for tid, node, why in attention_items(model)]
    pdone = sum(r["state"] == "done" for r in prep)
    prun = sum(r["state"] == "running" for r in prep)
    box["prep"] = prun
    notes = [f"preparation (shared tasks, not experiments): {pdone:,} of {len(prep):,} done, {prun:,} running"] if pdone < len(prep) else []
    others = [f"{w['other']} on {w['host']}" for w in live if w.get("other")]
    if others:
        notes.append(f"other code version: {len(others)} task{'s' if len(others) != 1 else ''} running that this checkout "
                     f"does not list ({', '.join(others[:2])}{', …' if len(others) > 2 else ''})")
    if (Path(model["runs"]) / "STOP").exists():
        notes.append("STOP REQUESTED: workers stop after their current task")
    # Keep stopped, retrying and quiet tasks visible even when many designs
    # share the queue. The full screen still lists every stage and seed.
    rows = sb.table_rows(rows)
    if len(rows) > 12:
        ranked = sorted(rows, key=lambda r: (not r["failed"], not r["running"], r["done"] == r["total"]))
        rest = ranked[11:]
        rows = ranked[:11] + [dict(name=f"other ({len(rest)} stages, --full)",
                                   **{k: sum(r[k] for r in rest) for k in ("total", "done", "running", "failed")})]
    last = max((m["t"] for m in model.get("measured") or [] if m.get("t")), default=None)
    model["answer"] = sb.answer_or_reason(forecast, model, box, fin, working, idle, silent, COLOR)
    lines = sb.screen("opd-multilingual", code_version(root or Path(__file__).resolve().parents[2]), now, rows, box,
                      lo=lo, hi=hi, gpus=sum(w["gpus"] for w in live if w["host"] in working) or None,
                      start=START_COMMAND + " on every node", report=REPORT_COMMAND, last_done=last, color=COLOR,
                      unit=UNIT, notes=notes, attention=attention, working=working, idle=idle, silent=silent,
                      holding=holding, unknown_why="no measured run yet" if not isinstance(fin, str) else fin,
                      answer=model["answer"])
    if exps and not box["left"] and pdone < len(prep):   # ALL DONE would end the nodes with shared tasks left
        lines[-1] = "┃ " + paint(f"NOT FINISHED: every experiment is done, preparation {pdone:,} of {len(prep):,}"
                                 + ("" if working else f" · no node is working · start: {START_COMMAND}"), "bad")
    return "\n".join(lines) + "\n"


def with_answer(text, model, root=None):
    """The ANSWER lines of the short screen, put above the last two lines (the box) of the full one."""
    try:
        if model.get("answer") is None:
            compact(model, root=root)
        lines = text.rstrip("\n").split("\n")
        return "\n".join(lines[:-2] + list(model.get("answer") or ()) + lines[-2:]) + "\n"
    except Exception:  # noqa: BLE001 - an aid only
        return text


def render(model, *, width=None, gpus=None, host=None, all_nodes=False, root=None, ctx=None, full=False):
    """Default: the short common screen (≤ ~30 lines for any number of nodes). full: every detail section first."""
    import shutil
    if not full:
        return compact(model, root=root, width=width)
    now = model["now"]
    width = width or max(80, min(shutil.get_terminal_size((120, 40)).columns, 170))
    host = short_host(host or socket.gethostname())
    gpus = gpu_rows() if gpus is None else gpus
    records = model["records"]
    runs = Path(model["runs"])
    work = runs.resolve().parent
    mine = [r for r in records if r["state"] == "running" and r["host"] == host]
    gpu_line = " ".join(f"{i}:{u}%/{m / 1024:.0f}G" for i, u, m in gpus) if gpus else "unknown"
    out = [paint(str(runs.resolve()), "dim"),
           f"this node ({host}): " + (paint(f"{len(mine)} task(s): " + "; ".join(
               f"{r['id']} · {progress_words(r)} · {left_words(r)}" for r in mine[:2]) +
               (" …" if len(mine) > 2 else ""), "run") if mine else "no grid task here") + f" · GPU util/memory {gpu_line}"]
    smoke = work / ".smoke.done"
    out.append(paint(f"smoke passed {smoke.read_text().strip()}", "dim") if smoke.exists()
               else paint("smoke not passed yet (bash scripts/run.sh runs it first)", "warn"))
    out.append("")

    # 1. time left
    left = [r for r in records if r["state"] != "done"]
    live = [w for w in model["workers"] if w["state"] in ("running", "busy", "starting", "idle")]
    hosts = sorted({w["host"] for w in live}, key=natural)
    est_done = sum(r["est"] * r["gpus"] for r in records if r["state"] == "done")
    est_all = sum(r["est"] * r["gpus"] for r in records)
    pct = int(100 * est_done / est_all) if est_all else 0
    out.append(paint(" time left", "head"))
    e = model["eta"]
    if not left:
        out.append("   finished")
    elif e is None:
        out.append(paint("   unknown — no live node is working on the queue (start: bash scripts/run.sh on each node)",
                         "warn"))
    else:
        out.append(f"   {range_text(e['low'], e['high'], now)[1]} "
                   f"({len(hosts)} node{'s' if len(hosts) != 1 else ''}, {e['slots']} workers, {e['gpus']} GPUs working on it)")
        measured = {g: v for g, v in model["speed"].items() if v}
        if measured:
            note = "measured/planned time: " + ", ".join(f"{g} ×{v[0]:.2f} (slowest quarter ×{v[1]:.2f}, n {v[2]})"
                                                         for g, v in measured.items())
        else:
            note = "nothing measured yet: planning estimates ×1–2 (design §9 calendar factor)"
        for part in wrap("     " + note + " · longer end if runs take as long as the slowest quarter", width, "       "):
            out.append(paint(part, "dim"))
    out.append(paint(f"   {len(hosts)} node{'s' if len(hosts) != 1 else ''} running "
                     f"({sum(w['gpus'] for w in live)} GPUs) · {len(left)} of {len(records)} tasks left", "head") +
               f" · {pct}% of the planned GPU-hours done · "
               f"{sum(m['hours'] * m.get('gpus', 1) for m in model['measured']):.0f} GPU-h measured so far")
    out.append("")

    # 2. stages
    out.append(paint(" stages", "head"))
    counts = stage_counts(model)
    top = {}
    for b, _, _ in BLOCKS:
        c = counts.get(b)
        if not c or not c["total"]:
            continue
        line = stage_line(model, b, c)
        top[b] = read_stage_line(line)
        style = ("bad" if c["person"] else "run" if c["running"] else "done" if c["done"] == c["total"] else None)
        for part in wrap(line, width, "         "):
            out.append(paint(part, style) if style in ("done",) else part)
    out.append("")

    # 3. unfinished
    idle_nodes = sum(w["state"] == "idle" for w in model["workers"])
    lines, listed = unfinished_lines(model, width, idle_nodes, len(live))
    out += lines + [""]

    # 4. grid
    lines, drawn = grid_lines(model, width)
    out += lines + [""]

    # 5. nodes
    wanted = sum(r["state"] in ("running", "ready", "retrying") for r in records)
    out += node_lines(model, width, wanted, all_nodes)
    try:
        from .models import downloads
        flying = downloads()
    except Exception:  # noqa: BLE001 - status never fails on this
        flying = []
    for d in flying:
        total = f"/{d['total_gb']:.0f}" if d.get("total_gb") else ""
        out.append(clip(paint(f"   download {d['repo']} on {d['host']}: {d['gb']:.1f}{total} GB", "warn"), width))

    out += [""] + health_lines(model, width, root or Path(__file__).resolve().parents[2])
    recent = recent_lines(model, width)
    if recent:
        out += [""] + recent
    if ctx is not None and os.environ.get("OPDGRID_STATUS_RESULTS") == "1":   # run.sh report only
        results = results_lines(model, ctx, width)
        if results:
            out += [""] + results
    elif any(r["state"] == "done" and r["kind"] == "eval" for r in records):
        out += ["", paint(f" results: {REPORT_COMMAND}", "dim")]

    problems = []   # red lines for real problems only, shown on the short screen too
    broken = check_screen(model, top, listed, drawn)
    if broken:
        problems.append(f" ✗ screen counts disagree ({len(broken)}): report this; the queue itself is not changed")
        problems += [clip("   " + x, width) for x in broken[:8]]
    idle = gpus is not None and len(gpus) > 0 and not any(u >= 10 for _, u, _ in gpus)
    for r in mine:
        p_age = now - r["progress"]["time"] if (r.get("progress") or {}).get("time") else None
        if idle and p_age is not None and p_age > 1800:
            problems.append(clip(f" WARNING {r['id']}: no progress record for {age_text(p_age)} and this node's GPUs "
                                 "are idle (hung? stop that worker and run the same command again)", width))
    if (runs / "STOP").exists():
        problems.append(" STOP REQUESTED: workers stop after their current task (starting run.sh again clears it)")
    return with_answer("\n".join(summary_screen(model, root=root, now=now, details=out if full else (), problems=problems,
                                                 full=full)) + "\n", model, root)


# ================================================================ progress record (scripts/progress.py)
def _progress_modules():
    """scripts/progress.py and its adapter; scripts/ is not a package of src/."""
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "scripts" / "progress.py"
    spec = importlib.util.spec_from_file_location("opd_progress", path)
    progress = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(progress)
    return progress, progress.adapter()


def write_progress(model):
    """Counts of this moment into runs-grid/progress/ (LIVE.md for the agent, history.jsonl for comparison). An aid
    only: no error here reaches the screen or the queue."""
    try:
        runs = Path(model["runs"])
        if not runs.is_dir():
            return False
        progress, plan = _progress_modules()
        attention = [f"{tid}: {why}" for tid, _, why in attention_items(model)]
        return progress.record_live(runs / "progress", code=code_version(Path(__file__).resolve().parents[2]),
                                    stages=plan.rows(model["records"]), attention=attention, now=model["now"],
                                    answer=model.get("answer") or ())
    except Exception:  # noqa: BLE001
        return False


def progress_lines(runs):
    try:
        return (Path(runs) / "progress" / "lines.txt").read_text(encoding="utf-8")
    except OSError:
        return "(no progress record)\n"
