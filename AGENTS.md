# AGENTS.md: operator guide for this checkout

You operate the experiment queue of this repository on H100 nodes. Run every command from the repository root.
When something you see is not described here, stop and report it to the human instead of guessing.

## 1. What is being run

**Current queue: the size grid, `scripts/grid/run.sh`, package `src/opdgrid`.** It is the queue under active
development (designs v3 to v15 are all part of this one queue) and the one whose `status` you watch.

Abbreviations, once:
- **SFT**: supervised fine-tuning on teacher-written target answers. The "handoff SFT" gives every student one common
  start checkpoint per seed.
- **OPD**: on-policy distillation. The student samples its own responses and a larger teacher model scores them.
  - **fkl**: forward KL(teacher || student) over the full vocabulary (the original OPD arm, design v3).
  - **rkl_sample**: sampled-token reverse KL (designs v4 and later); **rkl_full**: full-vocabulary reverse KL (v4).
- **RL**, also written **RLVR** (RL with verifiable rewards): GRPO, 4 samples per problem, reward = strict correctness.
- **T-def**: the teacher reads the student's prompt. **T-en** (MGSM only): the student's prompt plus a teacher-only
  system message.
- **LoRA**: the small trained adapter (rank 4 by default; `+r32` arms use rank 32).
- **Unit**: one task set. Nine units: `mgsm-en`, `mgsm-de`, `mgsm-ja`, `mgsm-bn` (MGSM in four languages), `gsm8k`,
  `algebra`, `number_theory` (math), `mbpp`, `kc-algorithm` (code).
- **Splits** of a unit: F (items for teacher targets), U (training items), E (evaluation items), S0 (development split).

Research question (design v3, `configs/prereg-grid.json`): after the same handoff SFT, how does OPD compare with RL
at an equal budget of 512 student responses, and how does the difference depend on student size and teacher size.
Students are Qwen3 0.6B, 1.7B, 4B, 8B, 14B; teachers are Qwen3 1.7B, 4B, 8B, 14B, 30B-A3B (a cell = one student with
a larger teacher, 15 OPD cells; the handoff teacher is 30B-A3B). Seeds 87, 97, 117, 127. Registered tests Q1 to Q3
with a Holm correction at alpha 0.05.

Later designs add arms to the same queue; finished earlier runs are their controls (`configs/v4.json` to `v15.json`,
each registered in `configs/prereg-v<N>.json`): v4 reverse KL, LoRA r32, learning-rate check; v5 reverse KL in all
15 cells; v6 RL with 128 updates, new seeds; v7 rollout length, reward term, chosen learning rate; v8 which stage
sets the reasoning language; v9 OLMo 3 as a second model family; v10 RLVR at the GPU time of the reverse-KL run;
v11 thinking mode with long responses, the 0.6B student on new seeds 501-531, Qwen2.5 small students;
v12 two training stages in relay (queued before v11); v13 (queued after v12 and before v11) the teachers
themselves on the evaluation sets, greedy / sampled decoding probes of finished adapters, RLVR with the
last-number reward, a 2048-token rollout cap on the language units, the relay for the 1.7B student, and analyses
of stored evaluation responses (where the reasoning goes, the check of the language measure); v14 (queued
after v13 and before v11) the out-of-sample test of the prescription on nine units no grid run trained on
(MGSM th, sw, es, zh; MATH prealgebra, counting_and_probability, geometry; KodCode leetcode, taco): start
evaluations, the teacher itself, reverse-KL OPD, RLVR that stops at the reverse-KL run's training GPU-seconds, and
OPD then RLVR on th and sw (both stages at equal GPU-seconds; th and sw at seeds 87-127 and 581-651), plus the
additions of the same day: new seeds 581-651 with their own targets and handoffs (block `v14-seed-setup`), temperature
probes of finished grid adapters (`v14-temp`, evaluations only), reverse-KL OPD with the English-reasoning teacher on
th (`v14-ten`) and RLVR with a 2048-token rollout cap on new mgsm-bn pairs (`v14-long`); v15 (newest, queued after
v14 and before v11) the domain-teacher test: the 8B teacher trained by RLVR on mgsm-bn, algebra and mbpp
(`v15-teacher-rl`, one per unit and seed, evaluated on E_u in `v15-teacher`), reverse-KL OPD of the 0.6B and 1.7B
students from the base and from that domain teacher (`v15-rkl`, `v15-rkld`), and RLVR stopped at the domain OPD run's
training GPU-seconds (`v15-rlgd`) and at that plus the teacher RLVR's (`v15-rlgt`), new seeds 661-731 with their own
targets and handoffs (`v15-seed-setup`); plus, as separate test families, the grid end points evaluated again with the
Qwen3 recommended decoding (`v15-decode`) and both scorers checked against a reference checker, tuning parity of the
two methods (`v15-tune-select`, `v15-tune`), RLVR with a random reward (`v15-reward`) and a contamination probe
(`v15-contam`), Qwen2.5 and OLMo pairs (`v15-family`) and a 2048-response budget with curves (`v15-long`).

What counts as the result: the registered analyses written by `report` / `analyze` into `runs-grid/analysis/`
(`grid.json`, `v4.json` ... `v15.json`). Primary metric: lenient pass@1 on E (4 samples per item), in percentage
points; secondary: strict pass@1 and pass@16. A status screen is not a result. Smoke outputs are not results.

Other experiment families in this checkout (earlier studies, kept unchanged to reproduce earlier results):
- Multilingual study, package `src/mlopd`: `bash scripts/h100/run.sh [status [--full] | workers | analyze | rl-check |
  retry-failed | report | stop]`. Outputs under `/group-volume/<user>/opd-multilingual-acl2027`, link `runs/`.
- Math and code study, package `mathcode/src/mcopd`: `cd mathcode && bash scripts/h100/run.sh ...` (same actions).
  Outputs under `/group-volume/<user>/opd-math-code-acl2027`.
Do not start or change these unless the human asks. The rest of this file is about the grid queue.

## 2. Commands

| Purpose | Command |
|---|---|
| Status (short screen) | `bash scripts/grid/run.sh status` |
| Status with every detail | `bash scripts/grid/run.sh status --full` (also `--all-nodes`: gone and finished workers) |
| Run on this node | `bash scripts/grid/run.sh` |
| Report file | `bash scripts/grid/run.sh report` |
| Clear failure records | `bash scripts/grid/run.sh retry-failed` |
| Ask all workers to stop | `bash scripts/grid/run.sh stop` |

- `status` only reads the queue. Do not use `--watch`: it repaints until Ctrl-C and never returns.
- `bash scripts/grid/run.sh` (no argument) runs in the foreground until this node's queue work ends: setup (once,
  shared), a CPU check of the recording code, a model check, then one worker per GPU or GPU pair on **every GPU of
  this node** (`GPUS=0,1` limits the GPUs, `PAIRS` = number of 2-GPU workers, default 1), then the analyses. It also
  deletes a pending STOP request. Ctrl-C (or TERM to the script) stops this node's workers and releases their tasks.
- `report` runs the analyses, `status --full` and the record checks and writes a new file
  `$OPD_WORK/logs/grid-report-<host>-<UTC time>.txt`; `grid-report-latest.txt` points to it. It rewrites the
  files in `runs-grid/analysis/`.
- `retry-failed` deletes **all** failure records, so every STOPPED task becomes startable again.
- `stop` creates `runs-grid/STOP`: every worker on every node stops after its current task.
- Other actions (`smoke`, `workers`, `analyze`, `diagnose`, `records`, `existing`): only when the human asks.

## 3. Reading the status screen

The short screen always has this order; the two `┃` lines are last. Example (numbers and names made up):

```
opd-multilingual status · code a7103c3 · 2026-12-15 21:40 KST
counts: one = one experiment run
preparation (shared tasks, not experiments): 150 of 224 done, 6 running

 needs attention (3 tasks)
   opd/0.6b/4b/T-def+rkl_sample/gsm8k/s501 · n03 · STOPPED · RuntimeError: <last error line>
   2 tasks restarting · its node went silent · n05

 nodes 2 working · 1 idle (n04) · 1 silent >30 min (n05)
   n01  3 tasks running: 2 v11 thinking arms (training), 1 preparation (v11 Qwen2.5 setup)
   n02  2 tasks running: v11 0.6B new seeds (evaluation, training)

 experiments           done/total   running    left  failed   finish (KST)
 finished (12 stages)   3200/3200         0       0       0   done
 v11 thinking arms         20/108         2      88       0   12-16 03:10–09:40
 v11 0.6B new seeds        50/204         2     154       1   12-16 01:00–04:00
 total                  3270/3512         4     242       1   12-16 03:10–09:40

┃ LEFT 242 of 3,512   RUNNING 4 + 6 preparation tasks   DONE 3,270   FAILED 1   WAITING 237
┃ finish 12-16 03:10–09:40 KST (in 6–12 h) · 2 nodes, 16 GPUs working
```

Line by line:
- **Title**: code version of this checkout and the time in KST.
- **counts: one = one experiment run**: every number in the table and the box counts *experiments*. One experiment =
  one training run together with its evaluations (final evaluation, pass@16, held-out curve).
- **preparation ...**: shared tasks that are not experiments (teacher targets, handoff SFT, start evaluations,
  selections). Shown only while some are unfinished. Experiments wait until their preparation is done.
- **STOP REQUESTED: workers stop after their current task**: appears here when `runs-grid/STOP` exists.
- **needs attention (N tasks)**: one line per task, `<task id> · <node> · <kind> · <error>`, or one line for
  several tasks with the same error. Kinds:
  - `STOPPED`: the task failed 2 times and no worker will take it again until `retry-failed`.
  - `restarting`: the task failed once, or its node went silent; the next free worker takes it by itself.
  - `problem · hung? no progress record for over 30 min`: a running task wrote no progress for 30 minutes.
  - a line starting with `✗`: the screen's own numbers do not add up.
  - `+N more (M tasks) · status --full`: the list was cut.
- **nodes**: `working` = nodes with a task on a GPU; `idle` = live worker but no task; `silent >30 min` = no live
  worker and the last heartbeat was 30 minutes to 6 hours ago. Below it, one line per working node with what it runs.
- **Table**: one row per block of experiments, a `finished (N stages)` row for blocks that are complete, and a
  `total` row equal to the box. `finish (KST)` is a time range, `done`, or `unknown`.
- **Box, first line**. `LEFT` = total − DONE. `LEFT = RUNNING + FAILED + WAITING` always.
  - `RUNNING`: experiments with one of their own tasks on a GPU or restarting. `+ N preparation tasks` = shared
    preparation tasks running now (not included in the experiment count).
  - `DONE`: experiments whose tasks are all finished.
  - `FAILED`: experiments with at least one STOPPED task. They do not continue without action.
  - `WAITING`: everything else that is left (could start, or waits for an earlier step). Normal; needs no action.
- **Box, second line**: `finish <range> KST (in ...) · N nodes, G GPUs working` (running); `finish unknown (no
  measured run yet)` (running, nothing finished to estimate from); `no node is working · start: ...`;
  `no task found (queue empty or not readable here)`; or `ALL DONE n of N · ... · results: ...`. See section 6.

`status --full` adds detail sections above the bottom part: time left, per-block lines, every unfinished task
(`STOPPED — needs you`, `running now`, `will restart by itself`, `can start now`, `waiting for an earlier step`), the
grid, every node with each GPU's worker and its last log line, and `health` (other code version on a node, disk
free, peak GPU memory, stuck tasks, failure history). **In `--full` the table and box count tasks, not experiments,
and FAILED there also includes restarting tasks**, so the numbers differ from the short screen. Say which you quote.

## 4. Where things are

`$OPD_WORK` is `/group-volume/<user>/opd-grid` unless `.cluster_env.local.sh` in the checkout sets it. `runs-grid`
and `smoke-runs-grid` in the checkout are links into it.

| Path | Content |
|---|---|
| `runs-grid/grid/<task id>/` | one task: `task.json`, `progress.json`, `COMPLETE.json` (exists = finished); training runs also `plan.json`, `updates.jsonl`, `latest.pt` + `latest.json` (resume point), `adapter.pt`, `adapter@u<N>.pt`; a running evaluation `<name>.partial.jsonl` (finished responses, saved about once an hour: `OPDGRID_SAVE_SECONDS`; another node continues from them) |
| `runs-grid/.failures/<key>.json` | failure count, worker and traceback of a task (`<key>` = `grid__` + task id with `/` written as `~`) |
| `runs-grid/.leases/<key>/owner.json` | which worker holds a task now |
| `runs-grid/.workers/*.json` | heartbeat of each worker |
| `runs-grid/queue-logs/*.jsonl` | one line per finished task (hours, GPUs, peak memory) |
| `runs-grid/STOP` | stop request |
| `runs-grid/analysis/*.json`, `*-records.jsonl` | analysis outputs (results) |
| `$OPD_WORK/logs/queue-<host>-gpu<ids>.log` | worker log of one GPU or GPU pair (lines `start`, `done`, `FAIL`, `WAIT`) |
| `$OPD_WORK/logs/` other | `cpu-tests-<host>.log`, `v6-ready-<host>.log`, `prefetch-<host>.log`, `grid-report-*.txt` |
| `$OPD_WORK/hf`, `.venv-cu126`, `pylib`, `assets`, `model-revisions.json`, `.setup.done`, `.python` | model cache and environment |

Safe to read: everything above, plus `configs/`, `README.md`, `src/opdgrid/README.md`. Use `tail` or `head` on
large files; never open `*.pt` or `*.rows.jsonl.gz` files.

## 5. Rules

You may, without asking:
- run `status`, `status --full`, `report`;
- read the files listed in section 4;
- start `bash scripts/grid/run.sh` on **this node** when all of these hold: the box says `no node is working`, or
  this node is absent from the nodes list while tasks are left; `nvidia-smi` shows no process on the GPUs you will
  use; no `STOP REQUESTED` line is shown (a person asked for the stop); the last start on this node did not end with
  a setup or check error. The script stays in the foreground for hours or days and holds the shell it was started
  in: start it only in a terminal the human gave you for that (for example a tmux window), never in the shell you
  need for your next command;
- run `retry-failed` once for a STOPPED task whose cause is an outside condition that you checked is over (name the
  check in your report). The script's own instruction is "fix the cause, then run retry-failed"; without a removed
  cause, do not run it.

You must never:
- delete, move, rename, create or edit anything under `$OPD_WORK` by hand (run folders, `COMPLETE.json`,
  `latest.pt`, leases, failure records, worker files, analysis files, logs, model cache). Never mark a task done by
  hand. The only changes allowed are the ones the commands of section 2 make themselves;
- edit `configs/` (the `prereg-*.json` files hold hashes of the configs and analysis code), `src/`, `tests_grid/`,
  `data/`, `mathcode/`, or `scripts/`; never change seeds, margins, thresholds, learning settings or analysis code;
- commit, push, pull, install packages or download models by hand (the run script does its own setup);
- start workers on GPUs that already run something, or start a second `run.sh` on a node that has live workers;
- run `stop`, send signals to workers you did not start, or run `smoke` / `analyze` / `records` on your own;
- write a number you did not read from the status output or a file in this session. No averages, estimates or
  "about" figures of your own. Accuracy numbers come only from the report file or `runs-grid/analysis/`;
- judge a research outcome. You report queue state; the registered analysis decides results.

Stop and report, changing nothing, when: a task is STOPPED and you cannot show the cause is gone, or is STOPPED again
after one `retry-failed`; a worker log says `stopping this worker: N failures in a row`; `run.sh` ends with `CPU
tests failed`, `DIAGNOSIS: ... recording check failed twice` or `a model could not be fetched`; or the case is not
in section 6.

## 6. When status shows X, do Y

| Status shows | Meaning | Do |
|---|---|---|
| `finish ... · N nodes, G GPUs working`, FAILED 0, no attention block (WAITING may be large) | running normally | nothing; report counts when asked |
| attention: `restarting · ...` | failed once or node went silent; the next free worker resumes it: a training from its last saved update, an evaluation or teacher sampling from its saved responses (section 8.1) | nothing; note it; check again later |
| attention: `STOPPED · <error>` (FAILED ≥ 1) | failed 2 times; skipped by all workers; tasks that depend on it never start | read `runs-grid/.failures/<key>.json` and the worker log; apply the `retry-failed` rule of section 5, otherwise report |
| attention: `hung? no progress record for over 30 min` | task is probably stuck | read the last lines of that node's worker log and report; do not kill the worker |
| nodes: `silent >30 min (names)` | that node's workers are gone; its tasks are taken over by other workers after 15 minutes without a lease heartbeat | if it is this node, apply the start rule of section 5; otherwise report the node names |
| nodes: `idle (names)` while tasks are left | live workers found nothing they can take | `status --full` shows the reason per worker; report it |
| `STOP REQUESTED` | a stop was asked for; workers end after their current task | nothing; do not start `run.sh` (it would delete the request) |
| box: `no node is working · start: ...` | no worker anywhere, tasks left | apply the start rule of section 5 on this node; report other nodes to the human |
| `2-GPU tasks left but no 2-GPU worker`, or `--full`: `need 2 GPUs but no live worker has 2` | remaining tasks need a GPU pair | report; nodes must be started with `PAIRS=1` (the default) |
| `--full` health: `runs code X, this checkout is Y` | a node runs another code version | report (the fix involves `git pull`, not yours to do) |
| `--full` health: disk free with `tasks refuse to start below 30 GB`; worker log `WAIT only ... GB free` | low disk; workers wait and retry every 60 s, not counted as failures | report at once; delete nothing |
| worker log `WAIT <task>: ...` about a model | a model is still downloading or the download failed for now; the worker does other tasks first | nothing; report if it lasts |
| `✗ summary does not add up` / `✗ screen counts disagree` | status bug; the queue itself is unchanged | report the exact line |
| `no task found (queue empty or not readable here)` | queue not readable from this checkout or account | report |
| `ALL DONE n of N` | every experiment finished | run `report`, then report the file path |

## 7. Reporting to the human

Write short, in this order. Copy numbers and error text exactly as printed; give the file each one came from.
1. The title line (time, code version), then the two box lines as printed, and the preparation line if shown.
2. Nodes working / idle / silent, with names.
3. For every STOPPED, restarting or hung task: task id, node, kind, the last error line as printed, and the paths
   `runs-grid/.failures/<key>.json` and `$OPD_WORK/logs/queue-<host>-gpu<ids>.log`.
4. What you did since the last report: each command, node, time, and what the next status showed; or "nothing".
5. What needs a human decision, one line each, with the evidence.
6. Anything you could not read or did not understand. Say "not checked" instead of guessing.

## 8. Watching over hours (a monitor that checks again and again)

Live workers do not mean the run advances. On 12-16 a monitor reported another experiment "normal" for 21 hours
while one task was started over 30 times, and reported this kind of queue as stopped while preparation was
advancing. In this repository the same weakness existed (bug board OPD-RESUME-001): an evaluation or a teacher
sampling of several hours had no save point. Since commit `df79ca8` (2026-12-17) these tasks save and continue (8.1).
The rules of 8.2 to 8.5 stay in force: they are how the next case of this kind is caught on the first day.

### 8.1 What continues after a node stops

| Task | What is saved, and when | Where (in `runs-grid/grid/<task id>/`) | Lost at a stop |
|---|---|---|---|
| training | the state after every update: `latest.next.json` first, then `latest.pt`, then `latest.json` | `latest.pt` + `latest.json` | the update that was running; a kill between the files loses nothing |
| evaluation (every kind) | finished responses, about once an hour and at once on SIGTERM/SIGINT | `<name>.partial.jsonl` | nothing on a stop signal; up to one hour on a hard kill |
| teacher-target sampling (preparation) | the same | `<name>.partial.jsonl` | the same |

The partial file is removed by the task when its result is written, so a finished task has none. A start that
continues prints `sampling continues: N of M responses were saved before the restart` in the worker log
(`$OPD_WORK/logs/queue-<host>-gpu<ids>.log`). In `status --full` a running task shows `update N of M` or
`answered N of M`; after a continued start `answered` begins at the saved number, not at 0. A stored response is
used only when prompt, seed, sampler settings, network and adapter are the same, so a continued task gives the same
rows as an uninterrupted one. `OPDGRID_SAVE_SECONDS` is the save interval (3600); do not set it.

### 8.2 Before the first check

1. `git merge-base --is-ancestor df79ca8 HEAD; echo $?` in the checkout prints `0` when this code has the
   continue-after-stop change. Any other number: report "this checkout is older than df79ca8"; do not pull.
2. `status --full` health: `runs code X, this checkout is Y` names nodes on another commit. A node on code older
   than `df79ca8` starts a long evaluation or teacher sampling from its first response after every stop. Report those
   nodes at once; updating them is the human's step.

### 8.3 At every check

Check every 30 to 60 minutes with `bash scripts/grid/run.sh status`; use `status --full` when a rule below asks for
it. Read logs with `tail -n 50` or `grep`, never whole.

1. Write down the time, the box numbers (DONE, RUNNING, FAILED, WAITING) and the preparation line (`N of M done`).
   Compare them with the previous check. While preparation is unfinished, the preparation number is the one that
   moves; DONE may stay where it is.
2. Read `needs attention` every time and copy every line, also when nothing failed.
3. Nothing rose for 2 hours while tasks are running: do not report "normal" and do not report "stopped". Run
   `status --full`, read the progress of the running tasks and the last 50 lines of one running node's worker log.
   `done  <id>` lines or rising `update` / `answered` numbers: verdict `slow`, say how far.
4. Count restarts yourself; this screen has no line for them: `grep -h "start <task id> (" $OPD_WORK/logs/queue-*.log | wc -l`
   for a task that is running at two checks in a row on different nodes. Started 3 times or more without a `done`
   line: verdict `restarting`. Then look for `sampling continues: N of M` after its last `start`. N higher than at
   the earlier start: it keeps its work, nodes are only short-lived. No such line although the earlier start ran for
   over an hour, or the same N twice: the task does not keep its work. Report it as a finding with the task id, the
   start count and the log lines.
5. A training that restarts is normal when its `update N` rises between checks. The same update after two more
   starts: finding.
6. A report says what changed since the previous check, not only what the screen shows now.

### 8.4 The verdict of a check: one word, with its evidence

| Verdict | Evidence you must have read in this session |
|---|---|
| `advancing` | DONE (or the preparation number, or the saved responses of every restarted task) is higher than at the previous check |
| `slow` | DONE is the same for 2 hours or more, and the progress text of a running task rose; say from what to what |
| `restarting` | the same task id started again since the previous check; say how often and whether its saved amount rose |
| `stopped` | no node is working, or everything left is STOPPED or waits for a STOPPED task |
| `not checked` | you could not read the screen, the log or the file; say which |

Never write "normal", "fine" or "no problem" without the numbers of two checks next to it. One screen alone proves
nothing: the 12-16 screen looked the same at every check.

### 8.5 What a check report looks like

```
check <n> · <time KST> · code <commit> · previous check <time KST>
box now:      <first box line as printed>
box before:   DONE <n> RUNNING <n> FAILED <n> · preparation <n of m>
verdict:      <one word of 8.4> · <the evidence, with numbers>
attention:    <every line as printed, or "none">
restarts:     <task id · starts since the previous check · saved before -> now, or "none">
nodes:        <working / idle / silent names; nodes on another code version>
done by me:   <command, node, time; or "nothing">
for you:      <what needs a human, one line each; or "nothing">
```

Keep your own table of checks (time and box numbers) in your notes or in the reports themselves, never in a file
below the work directory.

## 9. Results report (you run it and send the numbers)

The human does not log in to read results. Producing the report file and sending its content is your task.

When:
- whenever the human asks for results or numbers;
- at a check where a block moved into `finished (N stages)` since your last results report, at most once every
  6 hours;
- at `ALL DONE`, once.

How (CPU only, starts nothing on GPUs, safe to repeat; never two at the same time; it may take several minutes):
1. `bash scripts/grid/run.sh report`. It runs the registered analyses, the diagnosis, the tables by task and domain,
   `status --full` and the record checks, rewrites `runs-grid/analysis/`, and writes a new file
   `$OPD_WORK/logs/grid-report-<host>-<UTC time>.txt` (`grid-report-latest.txt` points to it). Do not set
   `OPD_REPORT_TO` or any other variable.
2. List its parts: `grep -n "^== " <file>`. Read the parts you send with `sed -n '<from>,<to>p' <file>`; do not
   print the whole file.
3. Send, in this order: the first line of the file (time, host, code); the box lines of its `== status` part; from
   `== analysis` every registered hypothesis line with its estimate, interval or p-value and its verdict word, per
   design (v3 to v15) that has finished runs; the tables by task and by domain only when asked (they are marked
   exploratory in the file: keep that word).

Rules for the results you send:
- Copy numbers, test lines and verdict words exactly as the file prints them, with the file path next to them. Never
  compute a mean, a difference or a percentage yourself, and never round.
- A value the file prints as missing stays missing: write the word it prints (`incomplete`, `not run`, `-`). Do not fill it from the
  status screen, from an older report or from a log.
- Do not judge the outcome ("the method works", "the hypothesis failed"). The file states each registered test and
  its verdict; you pass them on.
- Lines the file marks `recorded`, `unadjusted`, `exploratory` or `no test` have no verdict. Send them under that
  word, after the hypothesis lines, and never write `supported` or `not supported` next to them.
- Say which runs the numbers cover: copy the done/total counts from the title or status part of the same file. A
  table from a half-finished stage is labelled as such.
- If the command fails or the file lacks the results part, copy the error lines and the command's last 20 lines.
  Do not rerun it more than once, and change nothing to make it pass.

What a results report looks like:

```
results <first line of the file> · file <path>
covers:   <box line of the status part, as printed>
<design>: <hypothesis line as printed, with its verdict>
...
missing:  <hypotheses printed as incomplete or not run, or "none">
errors:   <"(analysis failed, rc N)" lines and the like, or "none">
```

<!-- repo-navigation:begin -->
## 에이전트 작업 가이드 · opd-multilingual

OPD multilingual: experiment code.

- 위의 프로젝트별 규칙을 먼저 따른다. 아래 내용은 코드 탐색과 변경 검증을 위한 보충 지침이다.
- 작업 전 읽을 문서 · `README.md`.

### 변경 지점 찾기

- 환경·빌드 설정 · `pyproject.toml`, `mathcode/pyproject.toml`. 버전과 작업 디렉터리를 확인하고 기존 잠금 파일을 유지한다.
- 명령 진입 — `src/mlopd/cli.py` · `main`, `interrupt` · `argparse`, `json.dump`, `write_text`
- 학습 — `src/mlopd/train.py` · `step`, `save_adapter`, `load_adapter`, `start_adapter` · `torch`
- 명령 진입 — `src/opdgrid/cli.py` · `main`, `show`, `visible_gpus`, `interrupt` · `argparse`, `torch`, `json.dump`
- 학습 — `src/opdgrid/train.py` · `save_adapter`, `_check_guard`, `step`, `load_adapter` · `torch`
- `src/opdgrid/models.py` · `download`, `downloads`, `cache`, `_name` · `subprocess`, `json.dump`, `write_text`
- `scripts/grid/run.sh` · `setup`, `setup_python`, `fetch_lid`, `check_data` · `fetch`, `torch`, `pytest`
- `scripts/h100/run.sh` · `setup`, `setup_python`, `fetch_lid`, `fetch_models` · `torch`, `pytest`
- 명령 진입 — `mathcode/src/mcopd/cli.py` · `main`, `interrupt` · `argparse`, `json.dump`, `read_text`

### 함께 추적할 참조

- `src/mlopd/cli.py`에서 참조하는 경로 · `src/mlopd/experiment.py`, `src/mlopd/prompts.py`, `src/mlopd/data.py`, `src/mlopd/lease.py`.
- `src/mlopd/train.py`에서 참조하는 경로 · `src/mlopd/scoring.py`, `src/mlopd/targets.py`, `src/mlopd/util.py`.
- `src/opdgrid/cli.py`에서 참조하는 경로 · `src/opdgrid/grid.py`, `src/opdgrid/tasks/mc_prompts.py`, `src/opdgrid/tasks/mgsm_prompts.py`, `src/opdgrid/lease.py`.
- `src/opdgrid/train.py`에서 참조하는 경로 · `src/opdgrid/util.py`.
- 이름이나 형식을 바꾸기 전에 참조 측의 기본값과 경로 해석을 확인한다. 직접 적힌 참조만으로 동적 로딩이나 모든 호출 관계가 드러나지는 않는다.
- 작성 당시 변경 이력에서 함께 살펴볼 파일 · `src/opdgrid/grid.py`, `src/opdgrid/train.py`, `src/opdgrid/v15.py`. 작업 시점에는 `git log -5 --oneline -- .`에서 범위를 다시 확인한다.

### 작업 순서와 회귀 기준

- `src/mlopd/train.py`의 `summarize_updates` 본문에서 `_mean` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `src/opdgrid/cli.py`의 `main` 본문에서 `visible_gpus` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- `src/opdgrid/train.py`의 `summarize_updates` 본문에서 `_mean`, `_quarters` 호출을 확인한다. 반환 형식이나 예외 처리를 바꾸면 이 호출부의 분기도 검토한다.
- 작은 고정 입력으로 전처리 전후 표본 수, 분할 키, 텐서 모양과 누락 처리부터 확인한다. 지표 변경은 수작업으로 계산 가능한 예에서 분모와 집계 순서를 대조한다.
- 기준군과 변경군의 시드·설정·데이터 버전·평가 예산을 맞춘다. 기존 산출물을 덮지 않는다. 짧은 로컬 검증으로 전체 실험 결과를 추론하지 않고 유료 자원이나 장시간 학습을 시작하지 않는다.
- `scripts/grid/run.sh` · 느린 응답, 실패 응답, 이전 요청이 나중에 도착한 경우를 대역으로 확인한다. 외부 연결 없이 재현 가능하게 한다.
- `src/mlopd/cli.py` · 저장 직전 실패를 가정해 원본 보존 여부를 확인한다. 새 결과를 다시 읽어 키와 항목 수를 대조한다.
- `src/mlopd/train.py` · 장치와 자료형, 배치 축을 명시하고 작은 고정 예제에서 수치 허용 오차를 정한다.

### 검증과 인계

- `tests/test_data.py` 검토할 사례 · `test_stable_seed_matches_english_rule`, `test_parse_parallel_groups_and_gold`.
- `tests/test_export.py` 검토할 사례 · `test_export_every_section`, `test_export_cli_with_runs_folder`.
- `tests/test_runtime_train.py` 검토할 사례 · `test_answer_line_rewrite_and_segments`, `test_trainers_records_and_resume`.
- 빠른 구문 검사 · `python3 -m py_compile src/mlopd/cli.py`, `python3 -m py_compile src/mlopd/train.py`. 파싱 성공만으로 동작을 판정하지 않는다.
- 검사 후보 · `tests/test_data.py` — `test_stable_seed_matches_english_rule`, `test_parse_parallel_groups_and_gold`.
- 검사 후보 · `tests/test_export.py` — `test_export_every_section`, `test_export_cli_with_runs_folder`.
- 검사 후보 · `tests/test_runtime_train.py` — `setup`, `test_answer_line_rewrite_and_segments`.
- 검사 후보 · `tests_grid/v13_stored_fingerprint.py` — `_round4`, `predict`.
- 좁은 범위로 재현할 때는 테스트의 사전 조건과 외부 의존성을 먼저 읽고 `python3 -m pytest -q tests/test_runtime_train.py`, `python3 -m pytest -q tests/test_stats.py` 중 해당하는 명령을 선택한다.
- 작업 전후 `git status --short`로 기존 변경을 구분한다. `git diff --cached --check`와 `git diff --cached --stat`으로 커밋 범위를 확인한다. 실행한 검사와 미실행 사유를 구분하고 인증값과 개인 자료는 제외한다.
<!-- repo-navigation:end -->
