# opd-multilingual 소프트웨어 설계

Experiment code: SFT, on-policy distillation and RL for a small multilingual student


### 실행과 구성

`src/mlopd/__main__.py`, `src/mlopd/cli.py`, `pyproject.toml`, `scripts/fetch_lid.sh`, `scripts/prefetch_models.py`, `scripts/run_queue.sh`, `scripts/h100/rl_check.py`, `scripts/h100/run.sh`

### 모듈 연결

| 호출 또는 재노출 모듈 | 참조하는 로컬 모듈 |
|---|---|
| `src/mlopd/__main__.py` | `src/mlopd/cli.py` |

### 코드에서 찾을 수 있는 동작

| 구현 위치 | 함수 또는 타입 |
|---|---|
| `src/mlopd/cli.py` | `main`, `interrupt` |
| `scripts/h100/rl_check.py` | `pct`, `run_line`, `main` |

### 변경 검증

관련 검사는 `tests/test_analysis.py`, `tests/test_data.py`, `tests/test_gates.py`, `tests/test_langid.py`, `tests/test_lease.py`, `tests/test_queue_e2e.py`, `tests/test_runtime_train.py`에서 확인할 수 있습니다.

### 테스트로 고정한 동작

- test_verdicts_on_synthetic_runs (`tests/test_analysis.py`)
- test_reporting_condition_blocks_support (`tests/test_analysis.py`)
- test_stable_seed_matches_english_rule (`tests/test_data.py`)
- test_parse_parallel_groups_and_gold (`tests/test_data.py`)

검토 기준 커밋은 `aa247e54b7569627f0b6c168db4af32c48402905`입니다.
