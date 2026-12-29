# 대기열 · 작업을 맡고 결과를 확정하는 조건

[← 정답과 풀이 언어](scoring.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [중단 후 재개 →](recovery.md)

선행 결과와 필요한 자원을 확인한 뒤 실행할 작업을 고른다. 작업을 맡은 프로세스가 결과를 쓰기 직전에도 그 작업의 소유권을 갖고 있는지 확인한다.

![대기열 · 작업을 맡고 결과를 확정하는 조건](images/scheduler.svg)

[크게 보기](images/scheduler.svg) · [Archify 원본](specs/scheduler.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 대기 중인 작업 | 작업별 의존 관계 | [`src/opdgrid/grid.py:342–365`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L342-L365) |
| 실행 가능 여부 | 선행 작업 · GPU 수 | [`src/opdgrid/grid.py:3408–3442`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3408-L3442) |
| 배정 대기 | 실행 가능한 작업 없음 | [`src/opdgrid/grid.py:3715–3732`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3715-L3732) |
| 실패 기록 | 횟수 상한에서 중단 | [`src/opdgrid/grid.py:3757–3765`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3757-L3765)<br>[`src/opdgrid/lease.py:175–201`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/lease.py#L175-L201) |
| 학습 또는 평가 | 공간 확인 후 실행 | [`src/opdgrid/grid.py:3823–3860`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3823-L3860) |
| 작업 선점 | 소유자와 갱신 시각 | [`src/opdgrid/lease.py:1–10`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/lease.py#L1-L10)<br>[`src/opdgrid/grid.py:3703–3713`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3703-L3713) |
| 저장 취소 | 선점 해제는 실패에서 제외 | [`src/opdgrid/grid.py:3754–3756`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3754-L3756)<br>[`src/opdgrid/grid.py:3858–3865`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3858-L3865) |
| 소유권 확인 | 저장 직전에 다시 검사 | [`src/opdgrid/grid.py:3858–3865`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3858-L3865)<br>[`src/opdgrid/lease.py:308–321`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/lease.py#L308-L321) |
| 완료 기록 | COMPLETE.json | [`src/opdgrid/grid.py:3858–3866`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3858-L3866) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 대기 중인 작업 → 실행 가능 여부 | 조건 확인 | [`src/opdgrid/grid.py:3408–3440`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3408-L3440) |
| 실행 가능 여부 → 배정 대기 | 후보 없음 | [`src/opdgrid/grid.py:3715–3726`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3715-L3726) |
| 실행 가능 여부 → 작업 선점 | 후보 선택 | [`src/opdgrid/grid.py:3700–3713`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3700-L3713) |
| 작업 선점 → 학습 또는 평가 | 선점 성공 | [`src/opdgrid/grid.py:3734–3743`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3734-L3743) |
| 학습 또는 평가 → 실패 기록 | 처리 오류 | [`src/opdgrid/grid.py:3757–3765`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3757-L3765) |
| 학습 또는 평가 → 소유권 확인 | 처리 완료 | [`src/opdgrid/grid.py:3855–3865`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3855-L3865) |
| 소유권 확인 → 저장 취소 | 권한 상실 | [`src/opdgrid/grid.py:3754–3756`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3754-L3756)<br>[`src/opdgrid/grid.py:3858–3865`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3858-L3865) |
| 소유권 확인 → 완료 기록 | 권한 유효 | [`src/opdgrid/grid.py:3858–3866`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3858-L3866) |

</details>
