# OPD multilingual: experiment code

> **Coding agents** · Read [AGENTS.md](./AGENTS.md) before making changes. Check for more specific guidance in the directories you will edit. If your tool skips project instructions, start with `Read AGENTS.md at the repository root and any applicable subdirectory guides before editing.`

Small-student staged post-training (SFT, on-policy distillation, RL with verifiable rewards) across ten languages:
what each method imprints (answer format, reasoning language) and when each method helps (teacher gap, student
solve rate).

`bash scripts/run.sh` includes [v18 multilingual teacher selection](docs/v18.md) automatically. The same queue runs 12 conditions on four SFT starts and verifies timing, training rewards and fixed evaluation curves.

Done and left experiments at the last push: [PROGRESS.md](PROGRESS.md). On the cluster: `runs-grid/progress/LIVE.md`, rewritten by every `status`.

`bash scripts/run.sh report` writes the full report and its short copy under `$OPD_WORK/reports/YYYY-MM-DD/` (UTC). The latest full report is linked at `$OPD_WORK/reports/grid-report-latest.txt`.

## 실험 구조도 · Archify

[**전체 그림 38장**](docs/archify/README.md) · [파일별 색인](docs/archify/files.md) · [학습](docs/archify/training.md) · [평가](docs/archify/scoring.md) · [결과 확인](docs/archify/reports.md)

![실험 설정부터 평가 보고서까지](docs/archify/images/overview.svg)

| 실험 설계 | 실험별 그림 |
|---|---|
| 모델 크기와 학습 비용 | [v3](docs/archify/opd-v3.md) · [v4](docs/archify/opd-v4.md) · [v5](docs/archify/opd-v5.md) · [v6](docs/archify/opd-v6.md) · [v7](docs/archify/opd-v7.md) |
| 풀이 언어와 학습 순서 | [v8](docs/archify/opd-v8.md) · [v9](docs/archify/opd-v9.md) · [v10](docs/archify/opd-v10.md) · [v11](docs/archify/opd-v11.md) · [v12](docs/archify/opd-v12.md) · [v13](docs/archify/opd-v13.md) |
| 새 과제와 채점 기준 | [v14](docs/archify/opd-v14.md) · [v15](docs/archify/opd-v15.md) · [v16](docs/archify/opd-v16.md) · [v17](docs/archify/opd-v17.md) · [v18](docs/archify/opd-v18.md) |
| 다국어 및 모델 간 비교 | [v19](docs/archify/opd-v19.md) · [v20](docs/archify/opd-v20.md) · [v21](docs/archify/opd-v21.md) · [v22](docs/archify/opd-v22.md) · [v23](docs/archify/opd-v23.md) |
| 언어 보상과 회복 | [v24](docs/archify/opd-v24.md) · [v25](docs/archify/opd-v25.md) · [v26](docs/archify/opd-v26.md) · [v27](docs/archify/opd-v27.md) · [v28](docs/archify/opd-v28.md) |

| Folder | Contents |
|---|---|
| `src/opdgrid/` | [Active experiment queue](docs/archify/scheduler.md) and [CPU checks](docs/archify/checks.md) |
| `mathcode/src/mcopd/` | [Math and Python pipeline](docs/archify/mcopd.md) |
| `src/mlopd/` | experiment code (data, scoring, language ratio, SFT/OPD/RL, evaluation, stage 0, gates, analysis) |
| `configs/` | run settings and pre-registration specs |
| `tests/` | CPU tests (tiny random models) |

<!-- code-structure:begin -->
## Code structure

[**Data flow, change impact, tests and maintenance →**](./docs/code-atlas.md)

![opd-multilingual · Code structure](./docs/code-structure.svg)

[Full-size SVG](./docs/code-structure.svg) · [Source tree `98329ba517`](https://github.com/33modeling/opd-multilingual/tree/98329ba5174023b173070bd34509e4a8e8010347)

<details>
<summary>Source paths and references</summary>

- [`./`](https://github.com/33modeling/opd-multilingual/tree/98329ba5174023b173070bd34509e4a8e8010347)
  - contains → [`src/`](https://github.com/33modeling/opd-multilingual/tree/98329ba5174023b173070bd34509e4a8e8010347/src)
  - contains → [`mathcode/`](https://github.com/33modeling/opd-multilingual/tree/98329ba5174023b173070bd34509e4a8e8010347/mathcode)
  - contains → [`tests_grid/`](https://github.com/33modeling/opd-multilingual/tree/98329ba5174023b173070bd34509e4a8e8010347/tests_grid)
- [`src/mlopd/cli.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/cli.py)
  - [L50](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/cli.py#L50) imports → [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/experiment.py)
  - [L53](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/cli.py#L53) imports → [`src/mlopd/prompts.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/prompts.py)
  - [L57](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/cli.py#L57) imports → [`src/mlopd/data.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py)
- [`src/opdgrid/cli.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/opdgrid/cli.py)
  - [L137](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/opdgrid/cli.py#L137) imports → [`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/opdgrid/grid.py)
  - [L140](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/opdgrid/cli.py#L140) imports → [`src/opdgrid/tasks/mc_prompts.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/opdgrid/tasks/mc_prompts.py)
  - [L141](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/opdgrid/cli.py#L141) imports → [`src/opdgrid/tasks/mgsm_prompts.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/opdgrid/tasks/mgsm_prompts.py)
- [`src/mlopd/data.py:228`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py#L228) · [`build`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py#L228)
  - [L230](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py#L230) calls → [`fetch_all`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py#L115)
  - [L233](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py#L233) calls → [`parse_parallel`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py#L148)
  - [L234](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py#L234) calls → [`parallel_pool`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py#L193)

Related tests

- [`tests/test_data.py:64`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/tests/test_data.py#L64) → [`src/mlopd/data.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/data.py)
- [`tests/test_export.py:33`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/tests/test_export.py#L33) → [`src/mlopd/cli.py`](https://github.com/33modeling/opd-multilingual/blob/98329ba5174023b173070bd34509e4a8e8010347/src/mlopd/cli.py)

[AGENTS.md](./AGENTS.md)

The map shows selected references at this revision. Follow the linked lines for execution order and branches.

</details>
<!-- code-structure:end -->

## Running the experiments (`src/mlopd/`)

Python 3.10+, `torch`, `transformers`, `numpy` (no peft, no scipy). Latin-script language ID needs
`fasttext-wheel` and `lid.176.bin` (`scripts/fetch_lid.sh`, then `export MLOPD_LID_MODEL=...`).

```bash
export PYTHONPATH=$PWD/src HF_ENDPOINT=https://hf-mirror.com
python -m mlopd data build              # pinned datasets -> data/processed/{processed,manifest}.json
python scripts/prefetch_models.py main  # model weights into the HF cache (x for block X)
python -m mlopd queue dry-run           # every task with its state and estimated GPU hours
scripts/run_queue.sh                    # run tasks one at a time (resumable; touch runs/STOP to stop)
python -m mlopd gates                   # stage-0 decisions (gates and language selections, with file hashes)
python -m mlopd analyze                 # runs/analysis/verdicts.json (original, C-*, X record)
python -m mlopd prompts                 # every prompt text
python -m pytest tests                  # CPU tests on tiny random models, no downloads
```

The queue starts with stage 0 (S0-a, S0-b, scorer, teacher targets on F, handoff SFT, start evaluation,
p-measurement, Latin mass), computes the gates of design §5.4 from those files only, then S0-d, and only then
enumerates the grid blocks (G, G-ref, G-x, I, K) and the conditional blocks (A, W, B, X). Outputs go to
`runs/<pair>/<task id>/` with a `COMPLETE.json` per finished task. `src/mlopd/README.md` maps design sections to code.

**Confirmation block C** (pre-registration amendment 2026-11-28, `confirm` in `configs/default.json`): once every
gate of the original blocks exists, the queue also lists block C on new seeds 401-471: per seed teacher targets,
handoff SFT and start evaluation; OPD T-def / T-priv (C-M4 languages) / T-en (C-M1b languages); OPD and RL on all
included languages for the first 4 seeds (C-M3a-p); washout W/N + English RL (C-M6a/b). No new command: after
`git pull`, `scripts/h100/run.sh` picks the tasks up (`run.sh status` shows a `main/C` row) and `analyze` writes the
C-* verdicts (with `p_holm_confirm`) and the block X record next to the original verdicts in `verdicts.json`.
Finished runs of the original blocks are not moved or re-run; `confirm.enabled: false` or `confirm.blocks` switch
the block or its parts off.

## H100 nodes

This repository holds the experiment code only; the papers are in separate repositories. Nodes clone it without
credentials: `git clone https://github.com/33modeling/opd-multilingual.git`.

```bash
bash scripts/h100/run.sh          # same command on every node; Ctrl-C stops this node's workers
bash scripts/h100/run.sh status   # done / running / ready / waiting / failed per block, failure messages
```

- **Storage**: outputs, venv, model cache, lid.176 and logs live under `$OPD_WORK`
  (default `/group-volume/<cluster user>/opd-multilingual-acl2027`; `OPD_USER` or `OPD_WORK` overrides it). `runs/` and `smoke-runs/` in the checkout are
  links into it, and the script refuses a real directory there. HOME, TMPDIR and caches go to
  `$OPD_WORK/runtime/<user>/<host>`.
- **Setup (once, shared by all nodes under a lock)**:
  - Python: `$OPD_WORK/.venv-cu126` with `constraints/h100-cu126.txt` (torch 2.7.1 cu126). If pip has no index,
    the script uses the offpolicy cu126 venv instead and installs fastText into `$OPD_WORK/pylib`.
  - lid.176 is checked against its sha256 and fetched from fbaipublicfiles or the HF mirror.
  - Models are fetched at the commits in `configs/h100.json`, from `HF_ENDPOINT` (default hf-mirror.com) or
    huggingface.co.
  - The data needs no network: `data/processed/processed.json` is in git and checked against its manifest hash.
  - The CPU tests run before anything else.
- **GPU check**: before any task, every GPU does a calculation under a time limit (`gpu_check.py`). A GPU that is broken
  or held by another program gets no worker; with no good GPU `run.sh` ends with exit code 5. A worker whose task
  fails tests its GPU too: a GPU fault is not counted against the task, and that worker ends. `GPUS=0,1` limits the
  GPUs used.
- **Smoke (once)**: `configs/h100-smoke.json` runs real models and data with 3 languages, 16 items, 4 updates, a
  16-item evaluation and loose gates. It goes through every task kind and both model pairs, and prints the peak
  GPU memory and the time per block. Its outputs are not results. `SKIP_SMOKE=1` skips it.
- **All blocks at once (`queue.parallel_blocks`, on in `configs/h100.json`)**: after stage 0, G (ten languages, six seeds), G-ref, I, K, A, W, B and X are queued together. Gates are still computed from the same files and decide whether a result is a verdict or `record (gate no-go)`, so a failed gate never leaves GPUs idle. The M3 pilot (`gates/m3-pilot`: highest-p and lowest-p languages, two seeds, |ΔD| >= 4 pp) stops the rest of G only in sequential mode (`configs/default.json`).
- **Real queue (`configs/h100.json`)**: the default settings, except that the teacher stays on the GPU, generation
  batches hold 128 sequences and the vocabulary chunk is 512. The learning settings, seeds, splits and gates are
  unchanged.
  - Each GPU runs `WORKERS_PER_GPU` workers (default 2). A worker takes a task under a lease in `runs/.leases`;
    a lease without a heartbeat for 15 minutes is taken over, and the task resumes from its `latest.pt`.
  - A task that fails twice is skipped (`run.sh retry-failed` clears this). A worker stops after 3 failures in a
    row.
  - `run.sh stop` stops all workers after their current task.
  - When nothing is left, `analyze` writes `runs/analysis/verdicts.json`.
- **Per-node overrides**: `.cluster_env.local.sh` in the checkout (not tracked), e.g. `OPD_WORK`, `GPUS`,
  `WORKERS_PER_GPU`, `OPD_PYTHON`.

## Math and code study (`mathcode/`)

The math and code version (package `mcopd`, ten units: GSM8K, five MATH subjects, MBPP, three KodCode subsets) was merged here on 2026-11-29 with its history. It keeps its own root: run its commands from `mathcode/` (`cd mathcode && bash scripts/h100/run.sh ...`, tests `PYTHONPATH=src python -m pytest tests`).

## Size grid (`src/opdgrid`)
Student 0.6B-14B x teacher 1.7B-30B-A3B over 9 MGSM, math and code units (design: `docs/DESIGN-v3-size-grid-2026-11-29.md`,
pre-registration: `configs/prereg-grid.json`). One package merges the shared code of `src/mlopd` and
`mathcode/src/mcopd`; both stay unchanged for reproducing the earlier results. Map from the design to the code:
`src/opdgrid/README.md`.

    PYTHONPATH=src python -m opdgrid --config configs/grid-h100.json queue dry-run
    PYTHONPATH=src python -m pytest -q -o addopts="" tests_grid   # on the PC before every push; the cluster run.sh runs no CPU tests

    bash scripts/run.sh          # H100 nodes: setup (minutes), workers at once (models download in the background and on demand; GPU pairs for the 2-GPU tasks), analysis; SMOKE=1 runs the smoke first

Every design from v3 to v36, one line each: [docs/README.md](docs/README.md).

**Corrected scorers (2026-12-25).** Five faults of the registered scorers were confirmed: a formula at the end of a MATH response read as its last number, a bold answer line, Indian digit grouping (`1,14,200`), unit exponents and `1{,}000` in MGSM responses, and code that ends before its tests. The registered scorers, the training reward and all registered results are unchanged. `src/opdgrid/tasks/*_v2.py` hold the corrected scorers; the same commands (`run.sh`, `report`) score the saved responses again on the CPU, continue where they stopped, and print registered and corrected accuracies and verdicts side by side (`runs-grid/analysis/rescore-v2.json`, AGENTS.md section 4.1). The multilingual and the math-code study do the same in their own `report`.

## Data licenses

`data/processed/` is built from GSM8K (MIT), MGSM8KInstruct (Apache-2.0) and MGSM (CC BY-SA 4.0); the sources and
revisions are in `data/processed/manifest.json`. The MGSM-derived parts keep CC BY-SA 4.0.
