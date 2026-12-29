# 진행 상황 · 실행 중인 노드와 Git 기록

[← 보고서와 재채점](reports.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [회귀 시험 →](checks.md)

실행 노드의 현황과 Git에 기록한 보고서의 기준 시각은 서로 다를 수 있다. 저장소에서 읽은 수치를 인용할 때는 원본 보고서의 시각을 함께 확인한다.

![진행 상황 · 실행 중인 노드와 Git 기록](images/progress.svg)

[크게 보기](images/progress.svg) · [Archify 원본](specs/progress.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 노드 상태 조회 | run.sh status | [`scripts/grid/run.sh:453`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L453) |
| 작업별 상태 | 대기 · 실행 · 완료 · 실패 | [`src/opdgrid/status.py:342–376`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/status.py#L342-L376) |
| 실시간 현황 | LIVE.md와 변경 이력 | [`src/opdgrid/status.py:1477–1491`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/status.py#L1477-L1491) |
| 실험 구성 | 기본 설정을 읽어 큐 생성 | [`scripts/progress_plan.py:61–72`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress_plan.py#L61-L72) |
| 개수 집계 | 작업과 실험을 구분 | [`src/opdgrid/status.py:1245–1288`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/status.py#L1245-L1288)<br>[`scripts/progress_plan.py:42–60`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress_plan.py#L42-L60) |
| 클러스터 보고서 | 작성 당시의 완료 수 | [`scripts/progress.py:211–228`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L211-L228) |
| 푸시 중단 | 기록 누락 또는 불일치 | [`scripts/progress.py:368–403`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L368-L403) |
| 진행 기록 검증 | 새 이력과 작업 수 확인 | [`scripts/progress.py:368–403`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L368-L403) |
| 저장소 현황 | PROGRESS.md와 이력 | [`scripts/progress.py:331–351`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L331-L351) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 노드 상태 조회 → 작업별 상태 | 상태 수집 | [`src/opdgrid/grid.py:3809–3821`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3809-L3821)<br>[`src/opdgrid/status.py:342–376`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/status.py#L342-L376) |
| 작업별 상태 → 실시간 현황 | 노드에 저장 | [`src/opdgrid/status.py:1477–1491`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/status.py#L1477-L1491) |
| 실험 구성 → 개수 집계 | 예정 작업 | [`scripts/progress_plan.py:61–73`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress_plan.py#L61-L73) |
| 개수 집계 → 저장소 현황 | 계획 집계 | [`scripts/progress.py:331–351`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L331-L351) |
| 클러스터 보고서 → 저장소 현황 | 마지막 실측 | [`scripts/progress.py:228–247`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L228-L247)<br>[`scripts/progress.py:331–351`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L331-L351) |
| 저장소 현황 → 진행 기록 검증 | 푸시 전 | [`scripts/progress.py:368–403`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L368-L403) |
| 진행 기록 검증 → 푸시 중단 | 검증 실패 | [`scripts/progress.py:380–403`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/progress.py#L380-L403) |

</details>
