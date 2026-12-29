# opd-v28 implementation checks · 2026-12-29

These checks used a CPU and an isolated run directory. They provide no evidence of
language recovery, transfer or accuracy on the research models. The
[protocol](v28.md) and [registration](../configs/prereg-v28.json) specify those comparisons.

## Queue and inputs

- With all production config files from `scripts/grid/run.sh`, the first 36,380 task
  dictionaries matched the queue without opd-v28 in order, arguments and dependencies.
  The new 2,000 tasks comprise 544 training runs and 1,456 evaluation tasks.
  Every new training schedule had the requested number of distinct items.
- The ten MGSM/MSVAMP evaluation languages each had 500 unique item IDs and 64
  fixed curve items. Fetching the five public Indic-MATH pages returned 500 unique
  question IDs. The 64 eligible records passed the revision and digest checks.
- In a clean folder, `bash scripts/run.sh status --full` reported 38,380 tasks.
  The `v28 --records` command marked all 544 training runs missing. The `v28`
  report emitted no paired estimates and marked all 80 response analyses missing.
  This checks the empty state only. Live counts come from the cluster.

## CPU tests

- All 25 tests in `tests_grid/test_v28.py` and `tests_grid/test_v28_analysis.py`
  passed. A small model resumed from the chosen intermediate adapter. The recorded
  initial policy matched that adapter. Changing its recorded hash caused verification
  to fail as expected. A synthetic external evaluation also passed row verification.
  Training rewards use fractions. Fixed evaluations use percentages and the target
  language even when the source language differs.
- The initial reduced fixture requested a single-item minimum budget, which the
  earlier opd-v27 protocol rejects. The final fixture uses 2 and 3 training items
  and a separate continuation. The registered research budgets did not change.
- All 42 selected regression tests passed across opd-v26, opd-v27, progress,
  rescoring, three status-screen cases and the short report. The existing rescoring
  test emitted six Python warnings about fork in a multithreaded process.
- The new Python modules and tests passed Ruff. Changed Python files compiled,
  and Bash validated the grid wrapper syntax.
- Two of ten additional historical fingerprint tests completed successfully before
  the 140-second limit. The other eight have no verdict from this invocation.
  The independent comparison of all 36,380 existing queue entries completed.
