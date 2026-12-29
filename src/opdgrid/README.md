# opdgrid: map from the design (docs/DESIGN-v3-size-grid-2026-11-29.md) to the code

[실행 구조와 코드](../../docs/archify/README.md) · [전체 그림 목차](../../docs/archify/README.md)

![OPD 다국어 실험 · 설정부터 보고서까지](../../docs/archify/images/overview.svg)

One package for the size grid. The shared parts of the two earlier packages (`src/mlopd`, `mathcode/src/mcopd`) are
merged here; the task families are modules under `tasks/`. The two earlier packages stay unchanged so their results
can be reproduced.

| Design | What | Code |
|---|---|---|
| §3 | students 0.6B-14B, teachers 1.7B-30B-A3B, 15 OPD cells (teacher > student), 5 RL cells, common handoff from 30B-A3B | `configs/grid.json` `grid`, `grid.opd_cells`, `grid.build_queue` |
| §4 | 9 units: mgsm-en/de/ja/bn, gsm8k, algebra, number_theory, mbpp, kc-algorithm | `util.py` (unit names, domains), `data.py` (both processed files, the earlier splits) |
| §5.1 | equal rollout budget (512 responses; skipped RL candidates count) | `train.Unit.run` (`rollout_budget`), `train.Unit.rl_step` |
| §5.2 | rollout 512, evaluation and targets 768 / 1024 | `configs/grid.json` `lengths` |
| §5.3 | T-def = student prompt; T-en (MGSM) | `tasks.teacher_messages` |
| §5.4-5.5 | no gates; formats and languages measured, not tested | `tasks.score_responses` (`format`, `c`), `records.summarize` |
| §5.6 | lenient pass@1 (4 samples, full set), strict pass@1, pass@16 (128 items x 16) | `measure.evaluate`, `records.pass_at_k`, eval / passk tasks |
| §6 | cells (paired t), Q1, Q2, Q3 (REML mixed models), Holm | `analysis.py`, `stats.mixed_model`, `stats.paired_t`, `stats.holm` |
| §7 | 2-GPU tasks (student on cuda:0, teacher on cuda:1), estimates | `grid.gpus_for`, `runtime.Runtime(gpus=2)`, `estimates_hours`, `scripts/grid/run.sh` (PAIRS) |

Task families (`tasks/`): `mgsm_prompts`, `mgsm_scoring`, `mgsm_targets`, `langid` (from mlopd); `mc_prompts`,
`mc_scoring`, `mc_targets`, `codeexec` (from mcopd). `tasks/__init__.py` gives one interface: prompts, score dicts
(strict, lenient, format, c), SFT targets, KL segments, the recorded teacher-mass token class.

Commands (repository root):

    PYTHONPATH=src python -m opdgrid --config configs/grid-h100.json queue dry-run
    PYTHONPATH=src python -m pytest -q -o addopts="" tests_grid      # CPU, tiny models, about 1 minute
    bash scripts/grid/run.sh                                          # H100 nodes
