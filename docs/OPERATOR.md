# Operator guide

Reference for operating and changing this repository. `AGENTS.md` comes first: it holds the usual requests and the form of the answers. Where the two differ, `AGENTS.md` wins. "This guide" and "section N" mean this file.

You operate the experiment queue of this repository on H100 nodes. Run every command from the repository root.
For an unfamiliar failure, pause interventions, investigate read-only (section 6.1) and report the evidence.

## 0. Progress record: how many experiments are done and how many are left

User rule (2026-12-28): every push records the state of the experiments, so that an agent can answer "how far are we".

**More detail than the one-line answer of `AGENTS.md`** (only when the human asks for it):
- On a cluster node: run `bash scripts/run.sh status`, then read `runs-grid/progress/LIVE.md` (rewritten by every `status` and `report`:
  done, left, running and failed counts per stage, stopped tasks, difference to 1, 6 and 24 hours earlier).
  `history.jsonl` in the same folder keeps the older counts.
- Without the cluster: read `PROGRESS.md`. Give the time of the report its done counts come from.
- Say, in this order: total, done, left, failed; which stages are running or left; what is stopped and what it needs;
  what changed since the last record; the time of the numbers. Counts there are tasks, as in `status --full`; the short screen counts experiments (one training run with its evaluations). Name the unit. `?` means not known: never write 0 for it.

**Every push** (the hook `.githooks/pre-push` refuses a push without it):
1. A new cluster report arrived: `python3 scripts/progress.py import <report.txt>` (full file or short copy).
2. `python3 scripts/progress.py update --note "<what this push changes>"`, as the last step before the commit. Commit
   `PROGRESS.md` and `docs/progress/` together with the change. Do not edit these files by hand, except `todo` in
   `docs/progress/cluster.json` (what a human has to do next; an import clears it).
3. In a new clone turn the hook on once: `python3 scripts/progress.py hook`. Never push with `--no-verify`.
4. A new design needs one line in `GROUPS` of `scripts/progress_plan.py`. `scripts/progress.py` is the same file in opd-multilingual,
   offpolicy-misranking and tailsft-rebuttal: change all three together. Test: `test_progress.py`.

## 1. What is being run

**Current queue: the size grid, `scripts/grid/run.sh`, package `src/opdgrid`.** It is the queue under active
development (designs v3 to v16, the order stage of v17, the 48 v18 tasks, v19 to v32 share this queue) and the one whose `status` you watch.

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

Later designs add arms to the same queue; finished earlier runs are their controls (`configs/v4.json` to `v16.json`,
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
th (`v14-ten`) and RLVR with a 2048-token rollout cap on new mgsm-bn pairs (`v14-long`); v15 (queued after
v14 and before v11) the domain-teacher test: the 8B teacher trained by RLVR on mgsm-bn, algebra and mbpp
(`v15-teacher-rl`, one per unit and seed, evaluated on E_u in `v15-teacher`), reverse-KL OPD of the 0.6B and 1.7B
students from the base and from that domain teacher (`v15-rkl`, `v15-rkld`), and RLVR stopped at the domain OPD run's
training GPU-seconds (`v15-rlgd`) and at that plus the teacher RLVR's (`v15-rlgt`), new seeds 661-731 with their own
targets and handoffs (`v15-seed-setup`); plus, as separate test families, the grid end points evaluated again with the
Qwen3 recommended decoding (`v15-decode`) and both scorers checked against a reference checker, tuning parity of the
two methods (`v15-tune-select`, `v15-tune`), RLVR with a random reward (`v15-reward`) and a contamination probe
(`v15-contam`), Qwen2.5 and OLMo pairs (`v15-family`) and a 2048-response budget with curves (`v15-long`); v16
(queued after v13 and before v14) five separate test families, the first four on grid seeds 87-127: RLVR on
mgsm-bn whose reward also checks the reasoning language (`v16-lang`, reward `strict+lang`), the grid end points of
mgsm-bn evaluated again with a 2048-token limit (`v16-evallong`, evaluations only), code properties read from stored
evaluation responses (no task), and RLVR started from other checkpoints than the handoff on mgsm-bn and mgsm-de
(`v16-order-loss` after forward-KL OPD, `v16-order-teacher` after reverse-KL OPD with the 8B teacher, `v16-order-sft`
after a second SFT stage trained in `v16-order-sft-setup`, `v16-order-usft` after a second SFT stage on the run's own
unit alone trained in `v16-order-usft-setup`, `v16-order-length` with 2048 responses and curves), and
the registered confirmation of that order contrast for the 1.7B and 4B students at seeds 581-651 (`v16-confirm-rl`,
`v16-confirm-rkl`, `v16-confirm-relay`; they wait for the handoffs of `v14-seed-setup` and reuse the mgsm-bn RLVR
runs of `v14-long`); v17 order stage (`v17-eval`): the 32 final adapters of both training orders on
mgsm-bn (1.7B and 4B, seeds 581-651) evaluated again with a 2048-token limit, no training. The full v17 stage
(`configs/v17.json` without `v17-order.json`) is not in the queue.

The default `bash scripts/run.sh` also runs v18. Use the same command for future experiment additions.
Include new tasks in the default queue, status, records and report. Verify that reruns skip completed tasks.
For v18, the 12 conditions share a Qwen3-1.7B SFT start per seed (87, 97, 117, 127) and use a Qwen3-4B
teacher where applicable. See [v18](v18.md) for dependencies, metrics and records.
v19 (`v19-languages`, `v19-olmo`, 224 tasks after v18) trains both orders of reverse-KL OPD and RLVR on `mgsm-zh` and
`mgsm-es` (Qwen3 1.7B, 4B) and on `mgsm-bn` with OLMo 3 7B. It reuses finished v9 and v14 runs. See [v19](v19.md).
v20 (`v20-languages`, 624 tasks after v19) does the same with Qwen3 on `mgsm-ja`, `mgsm-th`, `mgsm-ru`, `mgsm-fr` and
`mgsm-sw`, so that every MGSM language of this study except English has both orders. See [v20](v20.md).
v21 (`v21-*`, 1,810 tasks after v20) holds the experiments that decide between explanations of the order result: both
orders at new seeds 661-731, what the first stage has to contain, RLVR from matched states, one-update probes, other
instructions and limits, reward rules, 2,048 responses and the same method twice. `v21-match` runs are recorded as skipped when no
pair of states lies within 1 point: this is a result, not a failure. `report` writes two blinded sheets for human
judgement to `runs-grid/analysis/v21-judge/`; people fill `sheet-1.csv` and `sheet-2.csv`, an agent never does. See
[v21](v21.md).
v24 (`v24-*`, 264 tasks, after v21 and before v22) trains RLVR with the reward `strict+lang` (right answer line and at least
half of the explanation in the question language) from the SFT start and after OPD, OLMo 3 7B and Qwen3 1.7B and 4B on
Bengali. The answer-only runs of the same cells are finished runs of earlier designs. See [v24](v24.md).
v25 (`v25-*`, 376 tasks, after v24 and before v22) supplements v24: the same reward on Chinese and Spanish, a scheduled
language reward, and 2,048 responses. See [v25](v25.md).
v22 (`v22-*`, 2,168 tasks after v25) trains one Qwen3 1.7B student on eight languages at once: OPD from one, group or
language teachers (Qwen3 8B after RLVR), GRPO against RLOO, one shared adapter against one per language group. One
teacher model stays loaded and its frozen adapter changes with the language of the question. See [v22](v22.md).
v23 (`v23-*`, 4,405 tasks after v22) runs both orders with six more model pairs (OLMo 3 7B, Gemma 4 E4B, Llama 3.2 3B,
Qwen2.5 1.5B, Granite 4.1 3B, Qwen3 8B) on the nine languages and eight seeds that Qwen3 1.7B and 4B finished. New models
download on demand (about 130 GB). OPD of OLMo, Gemma and Qwen3 8B needs two GPUs. See [v23](v23.md).
v26 (`v26-*`, 576 tasks, after v23) asks why Bengali declines more than German during answer-only RLVR: Qwen3 1.7B and 4B, three
advantage rules (`plain`, `within`, `scaled`) at training limits of 512 and 2,048 tokens. See [v26](v26.md).
v27 (`v27-*`, 3,392 tasks after v26) measures how much OPD after RLVR restores the question language on small budgets: Bengali,
Swahili, Russian and German, Qwen3 1.7B and 4B. See [v27](v27.md).
[v28](v28.md) tests recovery after RLVR resumes and transfer between languages.
[v30](v30.md) (`v30-*`, zh and es: OPD on 2 to 25 problems in the question language or in English, then RLVR again) is
taken by workers right after v25 (`run_order` in `src/opdgrid/grid.py`). [v31](v31.md) (`v31-opd`, OPD in one, four or
eight languages after the eight-language RLVR of v22) comes first with [v35](v35.md) (`v35-opd`, 1, 2 and 4 problems), then v30, [v34](v34.md) (`v34-*`, one anchor per
language group, with the v33 RLVR runs it starts from) and [v32](v32.md) (`v32-*`, v30 on fr, ja and th).
[v36](v36.md) adds matched loss budgets and 100 RLVR updates after the previous queue. The record audit also reads the single-language v31 controls.
[v39](v39.md) (`v39-*`, 720 tasks) adds three model families to the shared RLVR of v33 and runs MBPP and KodCode on every shared student. Its code evaluations need the v33 RLVR runs.
[v40](v40.md) (`v40-*`, 3,760 tasks, last) adds reading questions in 17 languages, math in nine more languages, other recovery methods and other instructions. Nodes download the two datasets at the revisions in `configs/v40-data.json`. If a digest differs, the task stops: report the line.
[v29](v29.md) adds 32 SFT prompt evaluations after v28. Use the paired counts in
`runs-grid/analysis/v29.json` to check whether all three older controls per evaluation are available.

What counts as the result: the registered analyses written by `report` / `analyze` into `runs-grid/analysis/`
(`grid.json`, `v4.json` ... `v32.json`). Primary metric: lenient pass@1 on E (4 samples per item), in percentage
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
| Status (short screen) | `bash scripts/run.sh status` |
| Status with every detail | `bash scripts/run.sh status --full` (also `--all-nodes`: gone and finished workers) |
| Run on this node | `bash scripts/run.sh` |
| Report file | `bash scripts/run.sh report` |
| Try STOPPED tasks again | `bash scripts/run.sh` on a node (automatic at every start; never tell the user to run `retry-failed`) |
| Ask all workers to stop | `bash scripts/run.sh stop` |

- `status` only reads the queue; it writes nothing but the counts in `runs-grid/progress/` (section 0). Do not use `--watch`: it repaints until Ctrl-C and never returns.
- `bash scripts/run.sh` (no argument) runs in the foreground until this node's queue work ends: setup (once,
  shared), a CPU check of the recording code, a model check, then one worker per GPU or GPU pair on **every GPU of
  this node** (`GPUS=0,1` limits the GPUs, `PAIRS` = number of 2-GPU workers, default 1; during one-GPU tasks its other GPU runs a second worker), then the analyses. It also
  deletes a pending STOP request. Ctrl-C (or TERM to the script) stops this node's workers and releases their tasks.
  A closed terminal does not stop them: the workers write to their log files and go on. The next `bash scripts/run.sh`
  on that node follows the running workers and starts only the missing ones; to free the GPUs, start it and press Ctrl-C.
  Next to the workers it scores the saved responses again with the corrected scorers (section 4.1), CPU only.
- `report` runs the analyses, `status --full` and the record checks and writes a new file
  `$OPD_WORK/reports/<UTC date>/grid-report-<host>-<UTC time>.txt`; `$OPD_WORK/reports/grid-report-latest.txt` points to it. It rewrites the
  files in `runs-grid/analysis/`. If the shared report folder is unavailable, use the printed path under the host runtime folder.
  The short copy is written first (`SHORT REPORT READY`), at most about 5 minutes after the start, and the command ends with it. A study that is not computed by then shows its text of the last report (`NOT NEW`) or `NOT READY`. The full report goes on in the background and then replaces the short copy (log: `$OPD_WORK/logs/report-<host>.log`, with the seconds of every study); the second scoring of saved responses (up to 20 minutes, section 4.1) runs in the background after the report.
- Every start of `run.sh` tries STOPPED tasks again: always after a code change, at most twice under the same code
  (`Leases.restart_failures`). `retry-failed` deletes **all** failure records; the user does not use it.
- `stop` creates `runs-grid/STOP`: every worker on every node stops after its current task.
- Other actions (`smoke`, `workers`, `analyze`, `diagnose`, `records`, `existing`): only when the human asks.

## 3. Reading the status screen

The short screen always has this order; the `┃ ANSWER` lines and the two-line `┃` box are last. Example (numbers and names made up):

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
  - `STOPPED`: the task failed 2 times and no worker takes it again until the code changes or `run.sh` starts again (same code: at most 2 restarts).
  - `restarting`: the task failed once, or its node went silent (section 5.1).
  - `problem · hung? no progress record for over 30 min`: a running task wrote no progress for 30 minutes (section 5.1).
  - a line starting with `✗`: the screen's own numbers do not add up.
  - `+N more (M tasks) · status --full`: the list was cut.
- **nodes**: `working` = nodes with a task on a GPU; `idle` = live worker but no task; `silent >30 min` = no live
  worker and the last heartbeat was 30 minutes to 6 hours ago. Below it, one line per working node with what it runs.
- **Table**: one row per block of experiments, a `finished (N stages)` row for blocks that are complete, and a
  `total` row equal to the box. `finish (KST)` is a time range, `done`, or `unknown`.
- **`ANSWER` lines** (right above the box, short and full screen; also in `report` and `LIVE.md` where the repo has it): what
  to repeat when a person asks how far the run is. `progress` (experiments, share of the GPU work, GPU-hours left),
  `nodes` (allocated = working + idle; silent ones are not counted), `finish` (median to slowest-quarter measured task
  time, if the nodes on now stay on), `recent speed` (work finished in the last 24 h, node stops included) and
  `if the number of 4-GPU nodes were` (later end with 1, 2, 4, 8 nodes). `finish not before` = some tasks have no
  measured time. Code: `answer_lines` and `pace` in `status_box.py` (the same file in all three repos), `forecast` in the
  status file. Test: `test_forecast.py`.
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
| `runs-grid/.incidents/<key>/<event_id>.json` | one recorded failure, kept across retries. A matching `<event_id>.gpu.json` records a GPU fault confirmed on restart. |
| `$OPD_WORK/.h100-ops/attempts/<prefix>/<digest>/<attempt>.json` | one monitored run. Siblings are attempts of the same project and task. |
| `runs-grid/.leases/<key>/owner.json` | which worker holds a task now |
| `runs-grid/.workers/*.json` | heartbeat of each worker |
| `runs-grid/queue-logs/*.jsonl` | one line per finished task (hours, GPUs, peak memory) |
| `runs-grid/STOP` | stop request |
| `runs-grid/analysis/*.json`, `*-records.jsonl` | analysis outputs (results) |
| `$OPD_WORK/logs/queue-<host>-gpu<ids>.log` | worker log of one GPU or GPU pair (lines `start`, `done`, `FAIL`, `WAIT`, `stopping this worker: ...`; section 5.1) |
| `$OPD_WORK/logs/` other | `prefetch-<host>.log` (`cpu-tests-<host>.log`, `v6-ready-<host>.log`: older runs; run.sh runs no CPU tests since 2026-12-20) |
| `$OPD_WORK/reports/YYYY-MM-DD/` | Full reports and their short copies, by UTC date. Old reports in `logs/` stay in place. |
| `$OPD_WORK/hf`, `.venv-cu126`, `pylib`, `assets`, `model-revisions.json`, `.setup.done`, `.python` | model cache and environment |

Safe to read: everything above, plus `configs/`, `README.md`, `src/opdgrid/README.md`. Use `tail` or `head` on
large files; never open `*.pt` or `*.rows.jsonl.gz` files.

### 4.1 Registered and corrected scorers

Five faults of the registered scorers were confirmed on 2026-12-25 (a formula at the end read as its last number, a bold
answer line, Indian digit grouping, unit exponents and `1{,}000`, code that ends before its tests). The registered
scorers, the training reward and every registered number stay as they are. The corrected scorers (version 2) score the
saved responses again, and their results stand in files of their own:

| Path | Content |
|---|---|
| `runs-grid/analysis/rescore-v2/<task id>/<name>.json` | one evaluation file scored again (corrected means, changed rows); a file that exists is finished |
| `runs-grid/analysis/rescore-v2/progress.json` | count shown on the second line of `status` |
| `runs-grid/analysis/rescore-v2.json` | accuracy per method and unit and every test, registered and corrected |

`report` prints them in the part `== corrected scorer v2`. `FLIP` = the verdict of that test changes with the corrected
scorer, `wait` = some of its evaluations are not scored again yet. These lines are not registered results: quote them with
the word `corrected`, next to the registered line, and never in its place.

## 5. Rules

You may, without asking:
- run `status`, `status --full`, `report`;
- read the files listed in section 4;
- start `bash scripts/run.sh` on **this node** when all of these hold: the box says `no node is working`, or
  this node is absent from the nodes list while tasks are left; `nvidia-smi` shows no process on the GPUs you will
  use; no `STOP REQUESTED` line is shown (a person asked for the stop); the last start on this node did not end with
  a setup or check error. The script stays in the foreground for hours or days and holds the shell it was started
  in: start it only in a terminal the human gave you for that (for example a tmux window), never in the shell you
  need for your next command;
- for a STOPPED task, diagnose it on the node (section 6.1). A confirmed code defect goes to the development
  checkout for reproduction, a regression test and a push (section 10). The next eligible start with the fix
  retries it automatically. Never run `retry-failed` or ask the user to.

You must never:
- delete, move, rename, create or edit anything under `$OPD_WORK` by hand (run folders, `COMPLETE.json`,
  `latest.pt`, leases, failure records, worker files, analysis files, logs, model cache). Never mark a task done by
  hand. The only changes allowed are the ones the commands of section 2 make themselves;
- edit `configs/` (the `prereg-*.json` files hold hashes of the configs and analysis code), `src/`, `tests_grid/`,
  `data/`, `mathcode/`, or `scripts/`; never change seeds, margins, thresholds, learning settings or analysis code;
- commit, push, install packages or download models by hand (the run script does its own setup);
- start workers on GPUs that already run something, or start a second `run.sh` on a node that has live workers;
- run `stop`, send signals to workers you did not start, or run `smoke` / `analyze` / `records` on your own;
- write a number you did not read from the status output or a file in this session. No averages, estimates or
  "about" figures of your own. Accuracy numbers come only from the report file or `runs-grid/analysis/`;
- judge a research outcome. You report queue state; the registered analysis decides results.

Stop interventions, check the evidence (section 6.1) and report when: a task is STOPPED again after its cause was fixed or after two restarts under the same code; a worker log says `stopping this worker: ...`; `run.sh` ends with `a model
could not be fetched`; or the case is not
in section 6.

### 5.1 What the queue handles by itself

| What happens | What the queue does | Log line |
|---|---|---|
| a task fails once | another live worker on other GPUs takes it, if one is large enough; this worker takes it again only after it has finished a task or when no other can. The second failure makes it STOPPED | `FAIL` |
| a GPU is broken when `run.sh` starts, or another program holds its memory | every GPU is tested with a calculation under a time limit before any task is taken; that GPU gets no worker, and the pair worker is made of good GPUs that also work together. No good GPU: no task is taken, exit code 5 | `BROKEN GPU ...`, `NODE BROKEN: ...` |
| a GPU breaks during a task | after an error or a hang the worker tests its GPU. If the GPU is at fault, the failure is recorded with `node_fault` and not counted against the task (faults on 3 different hosts count), and the worker ends with exit code 5; the task goes on elsewhere from what it saved | `NODE FAULT, stopping this worker: ...` |
| a node dies | its tasks are taken over after 15 minutes without a lease heartbeat (measured with the clock of the file server); nothing is counted | - |
| a worker is killed (crash in native code, out of memory) without being asked to stop | one failure of its task, counted once per death; that GPU is tested and gets a new worker, at most 3 times per `run.sh` start. The second death makes the task STOPPED | `worker N was killed by signal S`, `a new worker takes over` |
| `run.sh` is started twice at once on a node | each GPU gets one worker; the second start waits for it and follows it | `another start on this node is testing them`, `following it` |
| Ctrl-C while a worker hangs | after 120 s `run.sh` kills it and gives its task back without a failure | `did not stop in 120 s; killing it` |
| the environment cannot import torch with CUDA | `run.sh` ends with exit code 2 before any task is taken | `cannot run the tasks (see above)` |
| the packages the tasks need changed since the setup | `run.sh` checks the environment again; a missing package leads to a new environment folder, running workers keep theirs | `setup: python environment` |
| a model is in the shared model folder (`/group-volume/models`) as a complete copy of the pinned commit | it is linked into the model cache in place of a download; a copy that is incomplete or without a recorded commit is not used | `using the copy in ...`, `the copy in ... is not used: ...` |
| a task hangs (2 hours without a sign of life; `queue.stall_minutes`) | the worker writes the stacks to its log, records one failure and restarts itself, then tests its GPU before it takes work; the task continues from what it saved | `FAIL`, stacks |
| a GPU looks bad: 3 failures in a row in 3 different kinds of task, or stalls in a row in 2 kinds (3 when all are one kind) | its worker stops | `stopping this worker: ...` |
| under 30 GB free disk | it waits and tries again every 60 s; not a failure | `WAIT` |
| a node was frozen for over 15 minutes and another node took its task | it notices before it writes, leaves the other node's result alone and takes the next task; not a failure | `LOST` |
| the terminal of `run.sh` is closed | the workers go on; the next `run.sh` on that node follows them | - |
| a model is still downloading or cannot be downloaded for now | it does other tasks first; not a failure | `WAIT` |

## 6. When status shows X, do Y

| Status shows | Meaning | Do |
|---|---|---|
| `finish ... · N nodes, G GPUs working`, FAILED 0, no attention block (WAITING may be large) | running normally | nothing; report counts when asked |
| attention: `restarting · ...` | failed once or node went silent; a worker continues it from what it saved (sections 5.1 and 8.1) | nothing; note it; check again later |
| attention: `STOPPED · <error>` (FAILED ≥ 1) | failed 2 times; skipped by all workers; tasks that depend on it never start | trace the failing attempt (section 6.1) and follow the restart rules in section 5 |
| attention: `starts again and again: N starts since ... and nothing more saved` | the task is ended every time before its first save | read the end of the worker log of its last starts and report; do not stop anything |
| `other code version: N tasks running that this checkout does not list` | workers of another commit are busy with tasks of their own list; they count as working | report; do not start `run.sh` on their node |
| attention: `hung? no progress record for over 30 min` | task is probably stuck | read the last lines of that node's worker log and report; do not kill the worker (section 5.1) |
| nodes: `silent >30 min (names)` | that node's workers are gone; other workers take over its tasks (section 5.1) | if it is this node, apply the start rule of section 5; otherwise report the node names |
| nodes: `idle (names)` while tasks are left | live workers found nothing they can take | `status --full` shows the reason per worker; report it |
| `run.sh` or a worker log: `BROKEN GPU ...`, `NODE BROKEN: ...`, `NODE FAULT ...` | hardware of that node (section 5.1); no task is lost | report the node and the exact line; do not start `run.sh` there again before it is repaired |
| `STOP REQUESTED` | a stop was asked for; workers end after their current task | nothing; do not start `run.sh` (it would delete the request) |
| box: `no node is working · start: ...` | no worker anywhere, tasks left | apply the start rule of section 5 on this node; report other nodes to the human |
| `2-GPU tasks left but no 2-GPU worker`, or `--full`: `need 2 GPUs but no live worker has 2` | remaining tasks need a GPU pair | report; nodes must be started with `PAIRS=1` (the default) |
| `--full` health: `runs code X, this checkout is Y` | a node runs another code version | run `git pull --ff-only` on this checkout and report which nodes still run the older code |
| `--full` health: disk free with `tasks refuse to start below 30 GB`; worker log `WAIT only ... GB free` | low disk; workers wait (section 5.1) | report at once; delete nothing |
| worker log `WAIT <task>: ...` about a model | a model is not there yet (section 5.1) | nothing; report if it lasts |
| `✗ summary does not add up` / `✗ screen counts disagree` | status bug; the queue itself is unchanged | report the exact line |
| `no task found (queue empty or not readable here)` | queue not readable from this checkout or account | report |
| box: `NOT FINISHED: every experiment is done, preparation X of Y` | shared tasks are left or STOPPED | keep the nodes; treat a STOPPED one as above |
| `ALL DONE n of N` | every experiment finished | run `report`, then report the file path |

### 6.1 Trace a failure on the cluster

For `FAIL`, `STOPPED`, a stall, a silent worker or a GPU fault, investigate on the node with read access.
Use the current `bash scripts/run.sh status --full` output. Do not restart a task to collect evidence.

1. Match the task, code revision, timestamp and worker (host, GPUs, PID) to the worker log in section 4.
   Read the first error for that attempt and the final line. Check the lease and the next owner before
   attributing a later error to this worker.
2. Follow `event_id` from the failure counter to its incident. For earlier failures of that task, read the
   other incidents in that directory by `recorded_at`. Match the worker log's `INCIDENT` line by ID.
   The exception chain starts with the underlying exception.
   Cite its type, errno when present and last frame. Treat `hint` as a search aid. Match any GPU correction by
   event ID and worker, then check the probe output. A missing heartbeat or exit 137 alone cannot establish OOM.
3. When present, open `attempt_path` relative to `$OPD_WORK` and match `attempt` to its filename.
   Compare the last observed stage and step with the last saved stage and step. Verify recovery only when
   the next attempt advances past the saved point in that stage or the task completes with validated artifacts. A new PID alone proves only a restart.
4. Report the observed failure, evidence for any diagnosis, recovery outcome and missing evidence separately.
   If the process died before writing an incident, use the worker log, lease and monitor. If the cause remains
   unknown, name the missing record. Storage errors can prevent incident writes. Check the worker's
   `WAIT` line for errno, attempt and progress. A GPU correction with `counter_corrected=false` arrived
   after the retry counter was cleared. Keep raw logs on the cluster. Omit credentials and training examples.

## 7. Reporting to the human

Write short, in this order. Quote exact numbers and safe error excerpts with their source paths.
1. The title line (time, code version), then the two box lines as printed, and the preparation line if shown.
2. Nodes working / idle / silent, with names.
3. For each stopped, restarting or hung task, give the task ID, worker, revision, incident ID if recorded,
   first error, diagnosis and recovery evidence from section 6.1. Include the source paths.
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
| training | full adapter, optimizer, step and history at the plan interval or earlier at a safe update boundary | `latest.pt` + `latest.json` or matching `latest.next.json`, then verified `previous.pt` + `previous.json` | updates since the last valid save |
| evaluation (every kind) | finished batches at the save interval, on exit and on handled signals | `<name>.partial.jsonl` | unsaved batches and the batch in flight on a hard kill |
| teacher-target sampling (preparation) | the same | `<name>.partial.jsonl` | the same |

The partial file is removed by the task when its result is written, so a finished task has none. A start that
continues prints `sampling continues: N of M responses were saved before the restart` in the worker log
(`$OPD_WORK/logs/queue-<host>-gpu<ids>.log`). In `status --full` a running task shows `update N of M` or
`answered N of M`; after a continued start `answered` begins at the saved number, not at 0. A stored response is
used only when prompt, seed, sampler settings, network and adapter are the same, so a continued task gives the same
rows as an uninterrupted one. Leave `OPDGRID_SAVE_SECONDS` at its default ceiling of 3600 seconds. A scheduler
deadline can shorten the interval. Check `recovery.json` for the step restored from the previous generation.

For interrupted runs, read the H100 fleet section in the normal status or report. A missing heartbeat leaves the
exit cause unknown. Only count a completed queue after its artifacts pass the audit. Keep training rewards and
fixed evaluation scores separate. For scheduling, checkpoint or audit changes, run
`PYTHONPATH=src python -m pytest -q tests_grid/test_{ops_recovery,node_recovery,resilience}.py` from the root.
Resumed weights, random streams and history must match an uninterrupted CPU run. Check
`$OPD_WORK/.h100-ops/reproduction.json` after `bash scripts/run.sh report` for missing measurements or conflicting
outputs. Invalid generations or a lost lease must prevent publication.

### 8.2 Before the first check

1. `git merge-base --is-ancestor df79ca8 HEAD; echo $?` in the checkout prints `0` when this code has the
   continue-after-stop change. Any other number: run `git pull --ff-only` and check again; if it is still older, report "this checkout is older than df79ca8".
2. `status --full` health: `runs code X, this checkout is Y` names nodes on another commit. A node on code older
   than `df79ca8` starts a long evaluation or teacher sampling from its first response after every stop. Report those
   nodes at once; updating them is the human's step.

### 8.3 At every check

Check every 30 to 60 minutes with `bash scripts/run.sh status`; use `status --full` when a rule below asks for
it. Read logs with `tail -n 50` or `grep`, never whole.

1. Write down the time, the box numbers (DONE, RUNNING, FAILED, WAITING) and the preparation line (`N of M done`).
   Compare them with the previous check. While preparation is unfinished, the preparation number is the one that
   moves; DONE may stay where it is.
2. Read `needs attention` every time and copy every line, also when nothing failed.
3. Nothing rose for 2 hours while tasks are running: do not report "normal" and do not report "stopped". Run
   `status --full`, read the progress of the running tasks and the last 50 lines of one running node's worker log.
   `done  <id>` lines or rising `update` / `answered` numbers: verdict `slow`, say how far.
4. The screen names a task that started 3 times or more without saving more (`starts again and again`). For any other
   restart count yourself: `grep -h "start <task id> (" $OPD_WORK/logs/queue-*.log | wc -l`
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

When the human asks for the report file, follow `AGENTS.md` and answer with the progress line and the path only.
This section is for a request to write the numbers in the answer, and for a monitor.

When:
- whenever the human asks for results or numbers;
- at a check where a block moved into `finished (N stages)` since your last results report, at most once every
  6 hours;
- at `ALL DONE`, once.

**Short copy for Overleaf (user rule, 2026-12-24).** `report` also writes `<report name>-short.txt` next to the full
file: at most 60 KB, so the human can copy all of it and paste it into Overleaf. The last line that `report` prints
names it. When the human asks for the report, give this file. `scripts/short_report.py` makes it: it copies lines of
the full report unchanged (tests and verdicts, status box, failures and the newest study first) and says how many
lines each part left out. Values it leaves out are in the full file. A new report section must keep its test lines in
the short copy; the three paper repositories (opd-multilingual, sft-diffusion-rl, offpolicy-misranking) share this
script, so change all three together.

How (CPU only, starts nothing on GPUs, safe to repeat; never two at the same time; it may take several minutes):
1. `bash scripts/run.sh report`. It runs the registered analyses, the diagnosis, the tables by task and domain,
   `status --full` and the record checks, rewrites `runs-grid/analysis/`, and writes a new file
   `$OPD_WORK/reports/<UTC date>/grid-report-<host>-<UTC time>.txt` (`$OPD_WORK/reports/grid-report-latest.txt` points to it). Do not set
   `OPD_REPORT_TO` or any other variable.
2. List its parts: `grep -n "^== " <file>`. Read the parts you send with `sed -n '<from>,<to>p' <file>`; do not
   print the whole file.
3. Send, in this order: the first line of the file (time, host, code); the box lines of its `== status` part; from
   `== analysis` every registered hypothesis line with its estimate, interval or p-value and its verdict word, per
   design (v3 to v16) that has finished runs; the tables by task and by domain only when asked (they are marked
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

## 10. Changing the code (not for the operator on a node; section 5 forbids edits there)

| Part | Files | Tests |
|---|---|---|
| commands | `scripts/run.sh`, `scripts/grid/run.sh`, `src/opdgrid/cli.py` | `tests_grid/test_past_holes.py`, `test_restart_failed.py`, `test_node_recovery.py`, `test_setup_lock.py`, `test_grid.py` |
| queue, broken GPU, hangs, leases | `src/opdgrid/grid.py` (`_run_queue`, `next_task`, `failed_here`, `Health`), `lease.py`, `gpu_check.py` (the same file in every cluster project and in `mathcode/src/mcopd/`; change all together) | `tests_grid/test_gpu_faults.py`, `tests_grid/test_past_holes.py`, `tests_grid/test_grid.py` (`-k "stall or broken or worker"`) |
| status screen | `src/opdgrid/status.py`, `status_box.py` | `tests_grid/test_grid.py` (`-k status`), `tests/test_statusbox.py`, `test_forecast.py` |
| save and continue | `src/opdgrid/resume.py`, `train.py` | `tests_grid/test_resume.py` |
| model downloads | `src/opdgrid/models.py` | `tests_grid/test_grid.py` (`-k download`) |
| designs v4 to v14 | `src/opdgrid/v<N>.py`, `configs/v<N>.json` | `tests_grid/test_grid.py` (`-k v<N>`) |
| design v19 | `src/opdgrid/v19.py`, `configs/v19.json`, `configs/prereg-v19.json` | `tests_grid/test_v19.py` |
| design v20 | `src/opdgrid/v20.py`, `configs/v20.json`, `configs/prereg-v20.json` | `tests_grid/test_v20.py` |
| design v21 | `src/opdgrid/v21.py` (tasks, runners), `v21_report.py` (analysis), `configs/v21.json`, `configs/prereg-v21.json` | `tests_grid/test_v21.py` |
| design v24 | `src/opdgrid/v24.py`, `configs/v24.json`, `configs/prereg-v24.json` | `tests_grid/test_v24.py` |
| design v25 | `src/opdgrid/v25.py`, `configs/v25.json`, `configs/prereg-v25.json` | `tests_grid/test_v25.py` |
| design v22 | `src/opdgrid/v22.py`, `configs/v22.json`, `configs/prereg-v22.json` | `tests_grid/test_v22.py` |
| design v23 | `src/opdgrid/v23.py`, `configs/v23.json`, `configs/prereg-v23.json` | `tests_grid/test_v23.py` (also the logits rule, templates and vocabulary check of `runtime.py`) |
| design v26 | `src/opdgrid/v26.py`, `configs/v26.json`, `configs/prereg-v26.json` | `tests_grid/test_v26.py` |
| design v27 | `src/opdgrid/v27.py`, `configs/v27.json`, `configs/prereg-v27.json` | `tests_grid/test_v27.py` |
| design v29 | [SFT and RLVR language instructions](v29.md), `src/opdgrid/v29.py`, `configs/v29.json`, `configs/prereg-v29.json` | `python -m pytest -q tests_grid/test_v29.py` checks all 32 additions, control reuse and paired results |
| design v40 | [Reading, more languages, other recovery methods and prompts](v40.md), `src/opdgrid/v40.py`, `src/opdgrid/v40_data.py`, `configs/v40.json`, `configs/v40-data.json`, `configs/prereg-v40.json` | `python -m pytest -q tests_grid/test_v40.py` |
| design v39 | [Three more families, Python tests of every shared student](v39.md), `src/opdgrid/v39.py`, `configs/v39.json`, `configs/prereg-v39.json` | `python -m pytest -q tests_grid/test_v39.py` |
| design v36 | [Transfer and persistence](v36.md), `src/opdgrid/v36*.py`, `configs/v36.json`, `configs/prereg-v36.json` | `python -m pytest -q tests_grid/test_v36*.py` |
| design v35 | [OPD on 1, 2 and 4 problems, one problem repeated](v35.md), `src/opdgrid/v35.py`, `configs/v35.json`, `configs/prereg-v35.json` | `python -m pytest -q tests_grid/test_v35.py` |
| design v34 | [One anchor per language group, four students](v34.md), `src/opdgrid/v34.py`, `src/opdgrid/global_mgsm.py`, `configs/v34.json`, `configs/v34-data.json`, `configs/prereg-v34.json` | `python -m pytest -q tests_grid/test_v34.py` |
| design v33 | [Shared RLVR across models](v33.md), `src/opdgrid/v33.py`, `configs/v33.json`, `configs/prereg-v33.json` | `python -m pytest -q tests_grid/test_v33.py` |
| design v32 | [opd-v30 on French, Japanese and Thai](v32.md), `src/opdgrid/v32.py`, `configs/v32.json`, `configs/prereg-v32.json` | `python -m pytest -q tests_grid/test_v32.py` |
| design v31 | [OPD in anchor languages](v31.md), `src/opdgrid/v31.py`, `configs/v31.json`, `configs/prereg-v31.json` | `python -m pytest -q tests_grid/test_v31.py` |
| design v30 | [Chinese and Spanish: OPD problems and English-only OPD](v30.md), `src/opdgrid/v30.py`, `configs/v30.json`, `configs/prereg-v30.json` | `python -m pytest -q tests_grid/test_v30.py` |
| designs v15 to v17 | the same, `v17_report.py` | `tests_grid/test_v15.py`, `test_v15_fixes.py`, `test_v16.py`, `test_v17.py` |
| corrected scorers, second scoring | `src/opdgrid/rescore.py`, `src/opdgrid/tasks/*_v2.py` (all three studies); the registered `mc_scoring.py`, `mgsm_scoring.py`, `codeexec.py` and their copies are never changed | `tests_grid/test_rescore.py` |
| failure evidence and delayed GPU probes | `src/opdgrid/lease.py`, `grid.py`, `incidents.py`, `orchestrate.py` | `tests_grid/test_incident_evidence.py`, `tests_grid/test_gpu_faults.py` |
| both GPUs of a 2-GPU worker in use | `src/opdgrid/second.py`, `grid.py` (`_run_queue`, `next_task`), `lease.py` (`mark_worker`) | `tests_grid/test_second.py`, `tests_grid/test_gpu_faults.py`, `tests_grid/test_past_holes.py` |
| frozen worker, closed terminal | `lease.py` (`Lease.check`), `scripts/grid/run.sh` (`follow`, `running_pid`) | `tests_grid/test_rescore.py` |
| progress record | `scripts/progress.py`, `scripts/progress_plan.py`, `src/opdgrid/status.py` (`write_progress`) | `tests_grid/test_progress.py` |
| short report | `scripts/short_report.py` | `tests/test_short_report.py` |

The queue, plans and analysis of every earlier design are fingerprinted (`configs/prereg-v<N>.json`; tests
`-k prereg_fingerprint`). A new design leaves these fingerprints unchanged. Tests run on the CPU with tiny models;
they say nothing about results on H100.

