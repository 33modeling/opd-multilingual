# opd-multilingual · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `877b92db73`](https://github.com/33modeling/opd-multilingual/tree/877b92db7335ad9d4a359595ca2cb50fc8b06515)

Selected 143 of 143 candidate files. Links open that exact revision. This is a static analysis.

![opd-multilingual · Maintenance review](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `parse_args` [`src/mlopd/cli.py:48`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L48) · `parse_args` [`src/opdgrid/cli.py:133`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/cli.py#L133)
- **Process** · `parse_args` [`src/mlopd/cli.py:48`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L48) · `process` [`src/opdgrid/cli.py:4`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/cli.py#L4)
- **Storage** · `write_text` [`src/mlopd/cli.py:137`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L137) · `write_text` [`src/mlopd/util.py:64`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/util.py#L64)
- **Output** · `print` [`src/mlopd/cli.py:6`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L6) · `print` [`src/opdgrid/cli.py:15`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/cli.py#L15)

## 02 · Call sequence

[`src/mlopd/cli.py:20`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L20) · `main` · Call sites

1. [`ArgumentParser:21`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L21)
2. [`add_argument:22`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L22)
3. [`add_subparsers:24`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L24)
4. [`add_parser:25`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L25)
5. [`parse_args:48`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L48)
6. [`load_config:51`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L51)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

Inspect direct dependents and reachable tests before editing. Totals include transitive dependents.

- **[`src/opdgrid/util.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/util.py)** · Dependents 53 · [`src/opdgrid/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/analysis.py), [`src/opdgrid/cli.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/cli.py), [`src/opdgrid/data.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/data.py), [`src/opdgrid/diagnose.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/diagnose.py) …
  - Tests · [`tests_grid/test_grid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_grid.py), [`tests_grid/test_rescore.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_rescore.py), [`tests_grid/test_resume.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_resume.py) …
- **[`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/grid.py)** · Dependents 36 · [`src/opdgrid/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/analysis.py), [`src/opdgrid/cli.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/cli.py), [`src/opdgrid/diagnose.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/diagnose.py), [`src/opdgrid/domains.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/domains.py) …
  - Tests · [`tests_grid/test_grid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_grid.py), [`tests_grid/test_rescore.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_rescore.py), [`tests_grid/test_v15.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_v15.py) …
- **[`src/opdgrid/stats.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/stats.py)** · Dependents 23 · [`src/opdgrid/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/analysis.py), [`src/opdgrid/domains.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/domains.py), [`src/opdgrid/v10.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/v10.py), [`src/opdgrid/v11.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/v11.py) …
  - Tests · [`tests_grid/test_grid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_grid.py), [`tests_grid/test_rescore.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_rescore.py), [`tests_grid/test_v15.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_v15.py) …
- **[`src/opdgrid/records.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/records.py)** · Dependents 40 · [`src/opdgrid/diagnose.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/diagnose.py), [`src/opdgrid/domains.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/domains.py), [`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/grid.py), [`src/opdgrid/measure.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/measure.py) …
  - Tests · [`tests_grid/test_grid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_grid.py), [`tests_grid/test_rescore.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_rescore.py), [`tests_grid/test_resume.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid/test_resume.py) …
- **[`src/mlopd/util.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/util.py)** · Dependents 25 · [`scripts/h100/rl_check.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/scripts/h100/rl_check.py), [`src/mlopd/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/analysis.py), [`src/mlopd/data.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/data.py), [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/experiment.py) …
  - Tests · [`tests/conftest.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/conftest.py), [`tests/test_analysis.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/test_analysis.py), [`tests/test_data.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/test_data.py) …

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- **Network** · `fetch` [`src/mlopd/data.py:93`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/data.py#L93) · `fetch` [`mathcode/src/mcopd/data.py:83`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/src/mcopd/data.py#L83)

- [`./`](https://github.com/33modeling/opd-multilingual/tree/877b92db7335ad9d4a359595ca2cb50fc8b06515) → contains [`src/`](https://github.com/33modeling/opd-multilingual/tree/877b92db7335ad9d4a359595ca2cb50fc8b06515/src) · contains [`mathcode/`](https://github.com/33modeling/opd-multilingual/tree/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode) · contains [`tests_grid/`](https://github.com/33modeling/opd-multilingual/tree/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests_grid)
- [`src/mlopd/cli.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py) → imports [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/experiment.py) · imports [`src/mlopd/prompts.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/prompts.py) · imports [`src/mlopd/data.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/data.py)
- [`src/opdgrid/cli.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/cli.py) → imports [`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/grid.py) · imports [`src/opdgrid/tasks/mc_prompts.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/tasks/mc_prompts.py) · imports [`src/opdgrid/tasks/mgsm_prompts.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/tasks/mgsm_prompts.py)
- [`build:228`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/data.py#L228) → calls [`fetch_all:115`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/data.py#L115) · calls [`parse_parallel:148`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/data.py#L148) · calls [`parallel_pool:193`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/data.py#L193)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Storage** · `write_text` [`src/mlopd/cli.py:137`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/cli.py#L137) · `write_text` [`src/mlopd/util.py:64`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/util.py#L64)

## 07 · Build and release

Declaration order by file. Verify deployment status in the remote run history.

- [`pyproject.toml`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/pyproject.toml) · [`pyproject.toml:1`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/pyproject.toml#L1)
- [`mathcode/pyproject.toml`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/pyproject.toml) · [`pyproject.toml:1`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/pyproject.toml#L1)

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

## 09 · Test evidence

33 candidate test files · 51 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

[`mathcode/tests/conftest.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/tests/conftest.py), [`mathcode/tests/test_analysis.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/tests/test_analysis.py), [`mathcode/tests/test_codeexec.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/tests/test_codeexec.py), [`mathcode/tests/test_data.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/tests/test_data.py), [`mathcode/tests/test_gates.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/tests/test_gates.py), [`mathcode/tests/test_lease.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/tests/test_lease.py), [`mathcode/tests/test_queue_e2e.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/tests/test_queue_e2e.py), [`mathcode/tests/test_runtime_train.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/tests/test_runtime_train.py) …

- [`tests/conftest.py:124`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/conftest.py#L124) → [`src/mlopd/records.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/records.py)
- [`tests/test_data.py:3`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/test_data.py#L3) → [`src/mlopd/__init__.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/__init__.py)
- [`tests/test_data.py:4`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/test_data.py#L4) → [`src/mlopd/util.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/util.py)
- [`tests/test_data.py:64`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/test_data.py#L64) → [`src/mlopd/data.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/data.py)
- [`tests/test_gates.py:4`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/test_gates.py#L4) → [`src/mlopd/__init__.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/__init__.py)
- [`tests/test_gates.py:89`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/tests/test_gates.py#L89) → [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/experiment.py)

## 10 · Maintenance review

4 reference cycles (strongly connected groups) · 4 byte-identical file groups of at least 1 KiB.

- Cycle · [`src/opdgrid/grid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/grid.py), [`src/opdgrid/status.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/status.py), [`src/opdgrid/train.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/train.py), [`src/opdgrid/v17.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/v17.py)
- Cycle · [`mathcode/src/mcopd/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/src/mcopd/analysis.py), [`mathcode/src/mcopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/src/mcopd/experiment.py)
- Cycle · [`src/mlopd/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/analysis.py), [`src/mlopd/experiment.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/experiment.py)
- Cycle · [`src/opdgrid/v18_lid.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/v18_lid.py), [`src/opdgrid/v18_teacher.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/v18_teacher.py)
- Identical · [`mathcode/src/mcopd/statusbox.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/src/mcopd/statusbox.py), [`src/mlopd/statusbox.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/statusbox.py), [`src/opdgrid/statusbox.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/statusbox.py)
- Identical · [`mathcode/src/mcopd/codeexec.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/src/mcopd/codeexec.py), [`src/opdgrid/tasks/codeexec.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/tasks/codeexec.py)
- Identical · [`mathcode/src/mcopd/lora.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/mathcode/src/mcopd/lora.py), [`src/mlopd/lora.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/lora.py)
- Identical · [`src/mlopd/scoring.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/mlopd/scoring.py), [`src/opdgrid/tasks/mgsm_scoring.py`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/tasks/mgsm_scoring.py)

Of 1826 named Python and JS/TS functions, 34 exceed 80 lines and 168 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`main:38`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/cli.py#L38) (459) · [`records:700`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/v16.py#L700) (194) · [`export:257`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/v18_report.py#L257) (184)
- Branch score · [`records:700`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/v16.py#L700) (115) · [`main:38`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/cli.py#L38) (85) · [`task_model:295`](https://github.com/33modeling/opd-multilingual/blob/877b92db7335ad9d4a359595ca2cb50fc8b06515/src/opdgrid/status.py#L295) (80)
