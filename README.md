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

Design v4 (`docs/DESIGN-v4-reverse-kl-2026-11-30.md`, registered in `configs/prereg-v4.json`, tag `prereg-v4`): reverse-KL OPD (Thinking Machines sampled-token and full-vocabulary), LoRA r32 on every linear layer, a learning-rate check and a 128-response learning curve in the 1.7B and 8B x 30B-A3B cells, against the v3 forward-KL OPD and RL runs. H100: the plain `bash scripts/run.sh` runs it with the grid (models checked before any GPU work), `run.sh status`, `run.sh report`; analysis `python -m opdgrid --config configs/grid.json,configs/v4.json v4`.

Design v5 (`docs/DESIGN-v5-reverse-kl-all-cells-2026-12-01.md`, `configs/prereg-v5.json`, tag `prereg-v5`): the sampled-token reverse KL in the other 13 T-def cells of the grid, so all 15 cells have it; registered equivalence test with RL (margin 1 pp) and size slopes. Same plain commands (`run.sh`, `run.sh status`, `run.sh report`); analysis `python -m opdgrid --config configs/grid.json,configs/v4.json,configs/v5.json v5`.

Design v6 (`docs/DESIGN-v6-budget-replication-2026-12-03.md`, `configs/prereg-v6.json`, tag `prereg-v6`): GRPO with as many gradient updates as OPD (128), a confirmatory replication of reverse-KL OPD vs equal-budget RL on four new seeds for students of 1.7B or more (lenient and strict), and 2048-response learning curves in two cells. Every v6 run keeps its adapter every 25 updates and a fixed held-out subset is evaluated at each; `bash scripts/run.sh records` exports `runs-grid/analysis/v6-records.jsonl` (training-batch and held-out series kept apart, unmeasured points marked missing) and verifies it. Same plain commands; analysis `python -m opdgrid --config configs/grid.json,configs/v4.json,configs/v5.json,configs/v6.json v6`.

Design v7 (`docs/DESIGN-v7-followup-2026-12-03.md`, `configs/prereg-v7.json`, tag `prereg-v7`): what v6 leaves open about the strict (answer-line) gap of reverse-KL OPD, with strict pass@1 as the primary metric. F1: rollout cap raised to the evaluation cap (1024 for number_theory and algebra, 768 for mgsm-bn) for both reverse-KL OPD and RL in 4B x 8B (8 seeds; the seed 501-531 controls are v6's) and, measured only, 0.6B x 1.7B. K1 tests the change in the OPD - RL gap on seeds 501-531 only (the cell was chosen from the v5 result at seeds 87-127, so those 512-token controls may be low by chance); the 8-seed value is reported as measured. F2: reverse KL plus the group-normalised strict reward advantage at a fixed weight w = 1 (`rkl_sample_rew`) in the three cells where v5 OPD was more than 2 pp below RL under strict scoring (K2 against RL with the same 512 responses, K5 against reverse KL, K8 against v6's 128-update RL `rl+u128`). F4: learning rate {3e-5, 1e-4, 3e-4} picked per method on the fixed S0 split at seeds 87/97 (CPU task `v7/select/...`), then tested on v6's new seeds 501-531 (K3). Holm over K1-K3, and separately over K4-K8. The v3-v6 queue, plans and analyses are checked against the `prereg-v6` code by a fingerprint in `configs/prereg-v7.json` (test `test_v7_keeps_v6_registration`). 1,664 tasks (F1 216, F2 324, F4 1,124), about 340 GPU-hours by the v5 measured/planned ratio. Every v7 run keeps adapters every 25 updates with a held-out curve; `run.sh records` also exports `runs-grid/analysis/v7-records.jsonl`. Same plain commands (v7 tasks run after v6); analysis `python -m opdgrid --config configs/grid.json,configs/v4.json,configs/v5.json,configs/v6.json,configs/v7.json v7`.
    bash scripts/run.sh          # H100 nodes: setup (minutes), workers at once (models download in the background and on demand; GPU pairs for the 2-GPU tasks), analysis; SMOKE=1 runs the smoke first

Designs v8 to v15 are listed in `AGENTS.md` (section 1) and registered in `configs/prereg-v8.json` to `prereg-v15.json`.

Design v16 (`configs/v16.json`, registered in `configs/prereg-v16.json`): four gaps on the grid seeds and one confirmation on new seeds, each its own Holm family. RLVR on mgsm-bn whose reward is 1 only for a strict-correct response with its reasoning in Bengali (`rl+lang`, reward `strict+lang`), against the finished grid RLVR and reverse-KL runs; the grid end points of mgsm-bn evaluated again with a 2048-token limit (`.../max2048`, evaluations only); seven code properties read from stored evaluation responses of reverse-KL OPD and RLVR on four code units (no task); and RLVR started from forward-KL OPD, from reverse-KL OPD with the 8B teacher, from a second SFT stage on all units, from a second SFT stage on the run's own unit alone and run for 2048 responses, to see what protects the reasoning language (`rl+after-fkl`, `rl+after-rkl_sample-8b`, `rl+after-sft2`, `rl+after-sft2u`, `rl+r2048`). A fifth family is the registered confirmation of the order contrast at seeds 581-651 (1.7B and 4B on mgsm-bn and mgsm-de: RLVR, reverse-KL OPD, RLVR after OPD and OPD after RLVR from the handoffs of the v14 seed setup). Same plain commands; the v16 tasks run after v13 and before v14, and `report` prints the v16 analysis and records.

[v19](docs/v19.md) repeats both training orders on Chinese and Spanish and with OLMo 3 on Bengali; it is in the default queue.

[v20](docs/v20.md) repeats them on Japanese, Thai, Russian, French and Swahili; it is in the default queue after v19.

[v21](docs/v21.md) tests the explanations of the order result (new seeds, content of the first stage, matched starts, one-update probes, instructions, reward rules, longer training, cost); it is in the default queue after v20.

[v24](docs/v24.md) rewards RLVR for a right answer written in the question language, with OLMo 3 and Qwen3 on Bengali; it runs before v22.

[v25](docs/v25.md) supplements v24 with Chinese and Spanish, a scheduled language reward and 2,048 responses.

[v22](docs/v22.md) trains one student on eight languages and compares one teacher with group and language teachers, GRPO with RLOO, and shared with routed adapters; it is in the default queue after v21.
[v23](docs/v23.md) runs both training orders with six more model pairs (OLMo 3, Gemma 4, Llama 3, Qwen2.5, Granite 4.1, Qwen3 8B) on the same nine languages and seeds; it is in the default queue after v22.

[v26](docs/v26.md) tests why Bengali use declines more than German during answer-only RLVR. It holds problem order fixed and varies the language component of the training signal and the rollout token cap.

[v27](docs/v27.md) compares weak, medium, full, rising and falling teacher weights after answer-only RLVR. It uses 2, 4, 8, 16 or 25 questions in Bengali, Swahili, Russian and German. Each update retains its adapter and separate training and development measurements.

[opd-v28](docs/v28.md) tests whether language recovery lasts after RLVR resumes and whether OPD in one language transfers to others. It adds paired response diagnostics and a separate Bengali math evaluation.

[opd-v29](docs/v29.md) measures how an explicit language instruction changes Bengali and German use before and after answer-only RLVR. It adds 32 SFT evaluations and reuses the other three conditions.

[opd-v32](docs/v32.md) repeats opd-v30 on French, Japanese and Thai, which completes the nine languages.

[opd-v31](docs/v31.md) asks whether OPD in one anchor per language group (English, Spanish, Chinese, Japanese) restores German, French, Thai and Bengali.

[opd-v30](docs/v30.md) asks how many OPD problems restore Chinese and Spanish after answer-only RLVR, whether OPD in English alone does it, and whether the result survives 100 more RLVR updates.

The [v17 follow-up](docs/v17.md) adds optional controls for language, answer accuracy and token limits. Its order stage (32 evaluations of finished checkpoints at 2,048 tokens, no training, registered in `configs/prereg-v17-order.json`) is part of the default queue, `status` and `report`. The full stage is not.

**Corrected scorers (2026-12-25).** Five faults of the registered scorers were confirmed: a formula at the end of a MATH response read as its last number, a bold answer line, Indian digit grouping (`1,14,200`), unit exponents and `1{,}000` in MGSM responses, and code that ends before its tests. The registered scorers, the training reward and all registered results are unchanged. `src/opdgrid/tasks/*_v2.py` hold the corrected scorers; the same commands (`run.sh`, `report`) score the saved responses again on the CPU, continue where they stopped, and print registered and corrected accuracies and verdicts side by side (`runs-grid/analysis/rescore-v2.json`, AGENTS.md section 4.1). The multilingual and the math-code study do the same in their own `report`.

## Data licenses

`data/processed/` is built from GSM8K (MIT), MGSM8KInstruct (Apache-2.0) and MGSM (CC BY-SA 4.0); the sources and
revisions are in `data/processed/manifest.json`. The MGSM-derived parts keep CC BY-SA 4.0.
