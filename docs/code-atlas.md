# opd-multilingual · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `3f297ad000`](https://github.com/33modeling/opd-multilingual/tree/3f297ad000bbbbd4121ac97944b8886d3a976391)

Selected 199 of 237 candidate files. Links open that exact revision. This is a static analysis.

![opd-multilingual · Source evidence](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `parse_args` [`src/mlopd/cli.py:49`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L49) · `parse_args` [`src/opdgrid/cli.py:239`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py#L239)
- **Process** · `parse_args` [`src/mlopd/cli.py:49`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L49) · `process` [`src/opdgrid/cli.py:4`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py#L4)
- **Storage** · `write_text` [`src/mlopd/cli.py:145`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L145) · `write_text` [`src/mlopd/util.py:64`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/util.py#L64)
- **Output** · `print` [`src/mlopd/cli.py:6`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L6) · `print` [`src/opdgrid/cli.py:38`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py#L38)

## 02 · Call sequence

[`src/mlopd/cli.py:20`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L20) · `main` · Call sites

1. [`ArgumentParser:21`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L21)
2. [`add_argument:22`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L22)
3. [`add_subparsers:24`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L24)
4. [`add_parser:25`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L25)
5. [`parse_args:49`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L49)
6. [`load_config:52`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L52)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

Inspect direct dependents and reachable tests before editing. Totals include transitive dependents.

- **[`src/opdgrid/util.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/util.py)** · Dependents 91 · [`scripts/prepare_recovery.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/prepare_recovery.py), [`scripts/table3_recovery.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/table3_recovery.py), [`src/opdgrid/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/analysis.py), [`src/opdgrid/cli.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py) …
  - Tests · [`tests/test_report_paths.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_report_paths.py), [`tests_grid/test_grid.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_grid.py), [`tests_grid/test_node_recovery.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_node_recovery.py) …
- **[`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/grid.py)** · Dependents 77 · [`scripts/prepare_recovery.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/prepare_recovery.py), [`scripts/table3_recovery.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/table3_recovery.py), [`src/opdgrid/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/analysis.py), [`src/opdgrid/cli.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py) …
  - Tests · [`tests/test_report_paths.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_report_paths.py), [`tests_grid/test_grid.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_grid.py), [`tests_grid/test_recovery_design.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_recovery_design.py) …
- **[`src/opdgrid/__init__.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/__init__.py)** · Dependents 57 · [`scripts/progress_plan.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/progress_plan.py), [`scripts/table3_recovery.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/table3_recovery.py), [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/experiment.py), [`tests_grid/test_forecast.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_forecast.py) …
  - Tests · [`tests/test_analysis.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_analysis.py), [`tests/test_export.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_export.py), [`tests/test_gates.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_gates.py) …
- **[`src/opdgrid/records.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/records.py)** · Dependents 83 · [`scripts/table3_recovery.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/table3_recovery.py), [`src/opdgrid/domains.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/domains.py), [`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/grid.py), [`src/opdgrid/measure.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/measure.py) …
  - Tests · [`tests/test_report_paths.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_report_paths.py), [`tests_grid/test_grid.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_grid.py), [`tests_grid/test_recovery_design.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_recovery_design.py) …
- **[`src/opdgrid/v6.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/v6.py)** · Dependents 77 · [`src/opdgrid/cli.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py), [`src/opdgrid/domains.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/domains.py), [`src/opdgrid/v10.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/v10.py), [`src/opdgrid/v11.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/v11.py) …
  - Tests · [`tests/test_report_paths.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_report_paths.py), [`tests_grid/test_grid.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_grid.py), [`tests_grid/test_recovery_design.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid/test_recovery_design.py) …

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- **Network** · `urlopen` [`scripts/grid/run.sh:204`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/grid/run.sh#L204) · `fetch` [`src/mlopd/data.py:93`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/data.py#L93)

- [`./`](https://github.com/33modeling/opd-multilingual/tree/3f297ad000bbbbd4121ac97944b8886d3a976391) → contains [`src/`](https://github.com/33modeling/opd-multilingual/tree/3f297ad000bbbbd4121ac97944b8886d3a976391/src) · contains [`mathcode/`](https://github.com/33modeling/opd-multilingual/tree/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode) · contains [`tests_grid/`](https://github.com/33modeling/opd-multilingual/tree/3f297ad000bbbbd4121ac97944b8886d3a976391/tests_grid)
- [`src/mlopd/cli.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py) → imports [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/experiment.py) · imports [`src/mlopd/prompts.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/prompts.py) · imports [`src/mlopd/data.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/data.py)
- [`src/opdgrid/cli.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py) → imports [`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/grid.py) · imports [`src/opdgrid/lease.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/lease.py) · imports [`src/opdgrid/status.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/status.py)
- [`build:228`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/data.py#L228) → calls [`fetch_all:115`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/data.py#L115) · calls [`parse_parallel:148`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/data.py#L148) · calls [`parallel_pool:193`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/data.py#L193)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Storage** · `write_text` [`src/mlopd/cli.py:145`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/cli.py#L145) · `write_text` [`src/mlopd/util.py:64`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/util.py#L64)

## 07 · Build and release

Declaration order by file. Verify deployment status in the remote run history.

- [`pyproject.toml`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/pyproject.toml) · [`pyproject.toml:1`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/pyproject.toml#L1)
- [`mathcode/pyproject.toml`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/pyproject.toml) · [`pyproject.toml:1`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/pyproject.toml#L1)

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

## 09 · Test evidence

75 candidate test files · 64 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

[`mathcode/tests/conftest.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/tests/conftest.py), [`mathcode/tests/test_analysis.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/tests/test_analysis.py), [`mathcode/tests/test_codeexec.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/tests/test_codeexec.py), [`mathcode/tests/test_data.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/tests/test_data.py), [`mathcode/tests/test_gates.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/tests/test_gates.py), [`mathcode/tests/test_lease.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/tests/test_lease.py), [`mathcode/tests/test_queue_e2e.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/tests/test_queue_e2e.py), [`mathcode/tests/test_runtime_train.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/tests/test_runtime_train.py) …

- [`tests/conftest.py:124`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/conftest.py#L124) → [`src/mlopd/records.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/records.py)
- [`tests/test_data.py:3`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_data.py#L3) → [`src/mlopd/__init__.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/__init__.py)
- [`tests/test_data.py:4`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_data.py#L4) → [`src/mlopd/util.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/util.py)
- [`tests/test_data.py:64`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_data.py#L64) → [`src/mlopd/data.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/data.py)
- [`tests/test_gates.py:4`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_gates.py#L4) → [`src/mlopd/__init__.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/__init__.py)
- [`tests/test_gates.py:89`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/tests/test_gates.py#L89) → [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/experiment.py)

## 10 · Maintenance review

3 reference cycles (strongly connected groups) · 3 byte-identical file groups of at least 1 KiB.

- Cycle · [`src/opdgrid/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/analysis.py), [`src/opdgrid/domains.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/domains.py), [`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/grid.py), [`src/opdgrid/status.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/status.py), [`src/opdgrid/train.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/train.py), [`src/opdgrid/v12.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/v12.py) …
- Cycle · [`mathcode/src/mcopd/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/src/mcopd/analysis.py), [`mathcode/src/mcopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/src/mcopd/experiment.py)
- Cycle · [`src/mlopd/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/analysis.py), [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/experiment.py)
- Identical · [`mathcode/src/mcopd/gpu_check.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/src/mcopd/gpu_check.py), [`scripts/h100/gpu_check.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/scripts/h100/gpu_check.py)
- Identical · [`mathcode/src/mcopd/lora.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/src/mcopd/lora.py), [`src/mlopd/lora.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/lora.py)
- Identical · [`mathcode/src/mcopd/statusbox.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/mathcode/src/mcopd/statusbox.py), [`src/mlopd/statusbox.py`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/mlopd/statusbox.py)

Of 2108 named Python and JS/TS functions, 43 exceed 80 lines and 227 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`main:64`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py#L64) (781) · [`build_plan:4397`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/grid.py#L4397) (232) · [`_run_queue:3945`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/grid.py#L3945) (222)
- Branch score · [`main:64`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/cli.py#L64) (162) · [`records:700`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/v16.py#L700) (115) · [`build_plan:4397`](https://github.com/33modeling/opd-multilingual/blob/3f297ad000bbbbd4121ac97944b8886d3a976391/src/opdgrid/grid.py#L4397) (102)
