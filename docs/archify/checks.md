# 회귀 시험 · 무엇을 어떤 조건에서 확인하는가

[← 진행 기록](progress.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [기존 다국어 실험 →](mlopd.md)

사전 등록한 조건과 대기열이 일치하는지, 중단 후 안전하게 재개되는지, 채점 기준이 유지되는지 검사한다. CPU 시험은 실행 경로를 확인하는 데 쓰며 모델 성능을 측정하지 않는다.

![회귀 시험 · 무엇을 어떤 조건에서 확인하는가](images/checks.svg)

[크게 보기](images/checks.svg) · [Archify 원본](specs/checks.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| CPU 테스트 | tests_grid | [`tests_grid/conftest.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/conftest.py) |
| 작업 정의 대조 | 시드 · 순서 · 선행 작업 | [`tests_grid/test_v28.py:17–50`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py#L17-L50)<br>[`tests_grid/test_grid.py:1094–1126`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_grid.py#L1094-L1126) |
| 사전 등록 사양 | 이전 실험 정의 보존 | [`configs/prereg-v28.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v28.json)<br>[`tests_grid/test_v27.py:14–34`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v27.py#L14-L34) |
| 소형 모델 실행 | 학습과 평가 연결 | [`tests_grid/test_v28.py:89–119`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py#L89-L119)<br>[`tests_grid/conftest.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/conftest.py) |
| 채점 기준 확인 | 정답 · 언어 · 재채점 | [`tests_grid/test_rescore.py:25–90`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_rescore.py#L25-L90)<br>[`tests_grid/test_v28_analysis.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28_analysis.py) |
| 중단과 재개 | 누락 · 중복 · 작업 선점 | [`tests_grid/test_resume.py:35–76`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_resume.py#L35-L76)<br>[`tests_grid/test_rescore.py:255–320`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_rescore.py#L255-L320) |
| 불일치 검출 | 잘못된 모델 식별값 | [`tests_grid/test_v28.py:128–145`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py#L128-L145) |
| 진행 기록 검사 | 작업 수와 실측 분리 | [`tests_grid/test_progress.py:31–76`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_progress.py#L31-L76) |
| 작업 소유권 검사 | 이전 작업자의 쓰기 차단 | [`tests_grid/test_rescore.py:255–320`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_rescore.py#L255-L320) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| CPU 테스트 → 작업 정의 대조 | 구성 검사 | [`tests_grid/test_v28.py:17–50`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py#L17-L50) |
| 사전 등록 사양 → 작업 정의 대조 | 등록값 | [`tests_grid/test_v28.py:17–50`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py#L17-L50) |
| CPU 테스트 → 소형 모델 실행 | 실행 검사 | [`tests_grid/test_v28.py:89–119`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py#L89-L119) |
| 소형 모델 실행 → 채점 기준 확인 | 응답 검사 | [`tests_grid/test_v28.py:109–145`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py#L109-L145)<br>[`tests_grid/test_rescore.py:152–193`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_rescore.py#L152-L193) |
| 소형 모델 실행 → 불일치 검출 | 변조 시험 | [`tests_grid/test_v28.py:128–145`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py#L128-L145) |
| CPU 테스트 → 중단과 재개 | 복구 검사 | [`tests_grid/test_resume.py:35–76`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_resume.py#L35-L76) |
| 작업 정의 대조 → 진행 기록 검사 | 집계 검사 | [`tests_grid/test_progress.py:31–76`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_progress.py#L31-L76) |
| 중단과 재개 → 작업 소유권 검사 | 권한 상실 | [`tests_grid/test_rescore.py:255–320`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_rescore.py#L255-L320) |

</details>
