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
