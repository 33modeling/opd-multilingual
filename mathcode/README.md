# OPD math and code (ACL 2027)

[실행 구조와 코드](../docs/archify/mcopd.md) · [전체 그림 목차](../docs/archify/README.md)

![수학과 Python · 기존 mcopd 실행 경로](../docs/archify/images/mcopd.svg)

Small-student staged post-training (SFT, on-policy distillation, RL with verifiable rewards) on ten task units, six
math (gsm8k and five MATH subjects) and four code (MBPP and three KodCode subsets): what each method imprints
(math answer-line format, code docstring/comment habits) and when each method helps (teacher gap, student solve
rate). Design: `docs/OPD-ACL-PAPER-DESIGN-MATH-CODE-v0.1.0.md`. English record the design builds on:
`docs/OPD-EXPERIMENTS-ALL-v1.0.0.md`.

| Folder | Contents |
|---|---|
| `src/mcopd/` | experiment code (data, math scoring, sandboxed code execution, SFT/OPD/RL, evaluation, stage 0, gates, analysis) |
| `configs/` | run settings and the pre-registration draft (`prereg-math-code.json`) |
| `data/processed/` | the built data (`processed.json`, `manifest.json`), committed so that the cluster never builds |
| `tests/` | CPU tests (tiny random models, no downloads) |
| `docs/` | design and English record |

## Running the experiments (`src/mcopd/`)

Python 3.10+, `torch`, `transformers`, `numpy`, `pytest` (the code executor runs KodCode tests with pytest; no
peft, no scipy, no sympy). `pyarrow` only for `data build`.

```bash
export PYTHONPATH=$PWD/src HF_ENDPOINT=https://hf-mirror.com
python -m mcopd data build              # pinned parquet files -> data/processed/{processed,manifest}.json (needs pyarrow)
python scripts/prefetch_models.py main  # model weights into the HF cache (x for block X)
python -m mcopd queue dry-run           # every task with its state and estimated GPU hours
scripts/run_queue.sh                    # run tasks one at a time (resumable; touch runs/STOP to stop)
python -m mcopd gates                   # stage-0 decisions (gates and unit selections, with file hashes)
python -m mcopd analyze                 # runs/analysis/verdicts.json
python -m mcopd prompts                 # every prompt text
python -m pytest tests                  # CPU tests on tiny random models, no downloads
```

`data build` downloads the pinned files (Hugging Face revisions and sha256 in `src/mcopd/data.py`), runs every code
reference solution through the executor and drops the items that fail or that import modules outside the standard
library (the dropped ids are listed in the manifest). The current build: pools gsm8k 1024, algebra 1024,
prealgebra 1024, number_theory 867, counting_and_probability 771, geometry 870, mbpp 474, kc-leetcode 733,
kc-algorithm 786, kc-taco 691; evaluation sets 500 / 500 / 500 / 500 / 474 / 479 / 500 / 250 / 250 / 250 and
HumanEval 164.

Code execution (`src/mcopd/codeexec.py`): a temporary folder per program, `python -I`, 10 s, RLIMIT_AS 1 GB,
bubblewrap without network when it works on the machine (else a plain subprocess), parallel workers
(`code.workers`, default min(8, CPUs)). `code.python` / `MCOPD_CODE_PYTHON` choose the interpreter,
`code.pythonpath` / `MCOPD_CODE_PYTHONPATH` add folders (for example a pytest installed next to a shared venv).

The queue starts with the scorer check and stage 0 (S0-a, S0-b, teacher targets on F, handoff SFT, start
evaluation, p-measurement, convention shift), computes the gates of design §6 from those files only, then S0-d, and
only then enumerates the grid blocks (G, G-ref, G-x, I, K) and the conditional blocks (A, W, B, X). Outputs go to
`runs/<pair>/<task id>/` with a `COMPLETE.json` per finished task. `src/mcopd/README.md` maps design sections to code.

## H100 nodes

This code lives in `mathcode/` of https://github.com/33modeling/opd-multilingual (the grid code imports it); the paper
is in a separate repository. Run its commands from `mathcode/`.

```bash
bash scripts/h100/run.sh          # same command on every node; Ctrl-C stops this node's workers
bash scripts/h100/run.sh status   # done / running / ready / waiting / failed per block, failure messages
```

- **Storage**: outputs, venv, model cache and logs live under `$OPD_WORK`
  (default `/group-volume/<cluster user>/opd-math-code-acl2027`; `OPD_USER` or `OPD_WORK` overrides it). `runs/` and
  `smoke-runs/` in the checkout are links into it, and the script refuses a real directory there. HOME, TMPDIR and
  caches go to `$OPD_WORK/runtime/<user>/<host>`.
- **Setup (once, shared by all nodes under a lock)**:
  - Python: `$OPD_WORK/.venv-cu126` with `constraints/h100-cu126.txt` (torch 2.7.1 cu126) and pytest. If pip has no
    index, the script uses the offpolicy cu126 venv instead and installs pytest into `$OPD_WORK/pylib`, which the
    code executor sees through `MCOPD_CODE_PYTHONPATH`.
  - Models are fetched at the commits in `configs/h100.json`, from `HF_ENDPOINT` (default hf-mirror.com) or
    huggingface.co.
  - The data needs no network: `data/processed/processed.json` is in git and checked against its manifest hash.
  - The CPU tests run before anything else.
- **GPU check**: before any task, every GPU does a calculation under a time limit (`gpu_check.py`). A GPU that is broken
  or held by another program gets no worker; with no good GPU `run.sh` ends with exit code 5. A worker whose task
  fails tests its GPU too: a GPU fault is not counted against the task, and that worker ends. `GPUS=0,1` limits the
  GPUs used.
- **Smoke (once)**: `configs/h100-smoke.json` runs real models and data with 4 units (gsm8k, algebra, mbpp,
  kc-leetcode), 16 items, 4 updates, a 16-item evaluation and loose gates. It goes through every task kind and both
  model pairs, and prints the peak GPU memory and the time per block. Its outputs are not results. `SKIP_SMOKE=1`
  skips it.
- **All blocks at once (`queue.parallel_blocks`, on in `configs/h100.json`)**: after stage 0, G (all handoff units,
  six seeds), G-x, G-ref, I, K, A, W, B and X are queued together. Gates are still computed from the same files and
  decide whether a result is a verdict or `record (gate no-go)`, so a failed gate never leaves GPUs idle. The M3
  pilot (`gates/m3-pilot`: highest-p and lowest-p units, two seeds, |ΔD| >= 4 pp) stops the rest of G only in
  sequential mode (`configs/default.json`).
- **Real queue (`configs/h100.json`)**: the default settings, except that the teacher stays on the GPU, generation
  batches hold 128 sequences, the vocabulary chunk is 512 and code runs on 8 executor workers per process. The
  learning settings, seeds, splits and gates are unchanged.
  - Each GPU runs `WORKERS_PER_GPU` workers (default 2). A worker takes a task under a lease in `runs/.leases`;
    a lease without a heartbeat for 15 minutes is taken over, and the task resumes from its `latest.pt`.
  - A task that fails twice is skipped (`run.sh retry-failed` clears this; a code change clears it by itself). A
    worker stops after 3 failures in a row.
  - `run.sh stop` stops all workers after their current task.
  - When nothing is left, `analyze` writes `runs/analysis/verdicts.json`.
- **Per-node overrides**: `.cluster_env.local.sh` in the checkout (not tracked), e.g. `OPD_WORK`, `GPUS`,
  `WORKERS_PER_GPU`, `OPD_PYTHON`, `MCOPD_CODE_PYTHONPATH`.

## Data licenses

GSM8K (MIT), MATH (MIT), MBPP (CC BY 4.0), HumanEval (MIT), KodCode-Light-RL-10K (CC BY-NC 4.0, research use; the
kc-* units keep that license).

## Corrected scorers (2026-12-25)

`scoring.py` and `codeexec.py` are the registered scorers and stay unchanged. `bash scripts/h100/run.sh report` also scores the saved responses again with the corrected scorers in `../src/opdgrid/tasks/*_v2.py` (CPU only, up to 20 minutes per call, the next call continues) and prints registered and corrected accuracies and verdicts side by side; files: `runs/analysis/rescore-v2/` and `runs/analysis/rescore-v2.json`.
