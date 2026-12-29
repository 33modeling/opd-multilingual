# opd-v17 · 출력 한도와 순서 효과

[← opd-v16](opd-v16.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v18 →](opd-v18.md)

**같은 모델이 더 길게 답할 수 있으면 두 학습 순서의 평가 차이도 바뀌는가?**

벵골어 문제에서 두 순서로 학습을 마친 Qwen3 1.7B와 4B의 최종 어댑터 32개를 사용한다.

![opd-v17 · 출력 한도와 순서 효과](images/opd-v17.svg)

[크게 보기](images/opd-v17.svg) · [Archify 원본](specs/opd-v17.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 기존 768토큰 평가 | 두 학습 순서에서 이미 얻은 32개 평가를 기준으로 삼는다. |
| 2,048토큰 재평가 | 같은 어댑터와 문항에 더 긴 출력 한도를 적용한다. 기본 실행은 재학습 없이 평가 32개만 추가한다. |

## 평가 기준

각 출력 한도에서 OPD를 먼저 한 경우와 RLVR을 먼저 한 경우의 차이를 구한 뒤 두 차이를 비교한다.

## 기본 실행과 선택 실행

기본 대기열에서는 학습 순서 실험에 사용한 모델을 다시 평가한다. 전체 설정에서만 실행하는 작업은 아래 그림에 따로 표시했다.

![opd-v17 · 기본 재평가와 선택 실행의 범위](images/opd-v17-full.svg)

[크게 보기](images/opd-v17-full.svg) · [Archify 원본](specs/opd-v17-full.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 설정 선택 | 기존 모델 사용 | [`configs/v17.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v17.json)<br>[`configs/v17-order.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v17-order.json) |
| 기본 대기열 | 학습 순서 재평가 | [`docs/v17.md:20–24`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L20-L24)<br>[`src/opdgrid/v17.py:71–106`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17.py#L71-L106) |
| 선택 실행 | 추가 SFT와 RLVR | [`docs/v17.md:20–29`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L20-L29)<br>[`src/opdgrid/v17.py:102–138`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17.py#L102-L138) |
| 판정 보류 | 필수 평가 누락 | [`docs/v17.md:24`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L24)<br>[`src/opdgrid/v17_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17_report.py) |
| 결과 검증 | 문항 · 표본 · 저장본 대조 | [`src/opdgrid/v17_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17_report.py)<br>[`docs/v17.md:24`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L24) |
| 전체 평가 | 기존 96개와 신규 736개 | [`docs/v17.md:23`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L23)<br>[`src/opdgrid/v17_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17_report.py) |
| 단계별 분석 | 출력 한도와 순서 효과 | [`src/opdgrid/v17_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17_report.py)<br>[`docs/v17.md:22–24`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L22-L24) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 설정 선택 → 기본 대기열 | 기본 | [`configs/v17-order.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v17-order.json)<br>[`docs/v17.md:22`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L22) |
| 설정 선택 → 선택 실행 | 전체 선택 | [`configs/v17.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v17.json)<br>[`docs/v17.md:23`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L23) |
| 기본 대기열 → 결과 검증 | 32개 재평가 | [`docs/v17.md:22`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L22)<br>[`src/opdgrid/v17.py:71–102`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17.py#L71-L102) |
| 선택 실행 → 전체 평가 | 전체 범위 | [`docs/v17.md:23`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L23)<br>[`src/opdgrid/v17.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17.py) |
| 전체 평가 → 결과 검증 | 검증 | [`src/opdgrid/v17_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17_report.py) |
| 결과 검증 → 판정 보류 | 미완료 | [`docs/v17.md:24`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L24)<br>[`src/opdgrid/v17_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17_report.py) |
| 결과 검증 → 단계별 분석 | 검증 완료 | [`docs/v17.md:24`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md#L24)<br>[`src/opdgrid/v17_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17_report.py) |

</details>

## 관련 코드와 설정

- [`src/opdgrid/v17.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17.py)
- [`configs/v17-order.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v17-order.json)
- [`configs/prereg-v17-order.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v17-order.json)
- [`docs/v17.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v17.md)
- [`configs/v17.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v17.json)
- [`src/opdgrid/v17_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v17_report.py)
- [`tests_grid/test_v17.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v17.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
