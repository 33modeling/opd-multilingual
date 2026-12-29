# opd-v18 · 풀이별 teacher 호출

[← opd-v17](opd-v17.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v19 →](opd-v19.md)

**질문과 다른 언어로 쓴 풀이에만 teacher를 호출하면 전체 채점보다 적은 비용으로 학습할 수 있는가?**

Qwen3 1.7B student, 4B teacher와 10개 언어를 사용한다. 같은 SFT에서 시작하는 12개 조건을 시드 4개로 비교한다.

![opd-v18 · 풀이별 teacher 호출](images/opd-v18.svg)

[크게 보기](images/opd-v18.svg) · [Archify 원본](specs/opd-v18.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 정답 보상과 전체 채점 | RLVR만 쓰는 조건과 모든 풀이에 OPD를 더하는 조건, OPD만 쓰는 조건을 구분한다. |
| 언어 불일치와 무작위 | 질문 언어의 비율이 절반 미만인 풀이를 고른다. 같은 수를 무작위로 고르는 대조군을 둔다. |
| 언어 판별 기준 | 질문 언어나 teacher 답변 언어를 기준으로 삼고, 단순 비율 판정과 학습한 분류기를 대조한다. |
| 기울기와 후속 학습 | 언어 단서에 불리한 기울기 성분을 제거하는 조건을 둔다. 증류 뒤 RLVR을 적용할 때도 이 변경을 비교한다. |

## 평가 기준

답 표시 줄의 정답, 질문 언어 일치와 풀이 완료를 함께 확인한다. 채점한 풀이 수와 토큰 수, 소요 시간을 분리한다.

## 관련 코드와 설정

- [`src/opdgrid/v18_grid.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v18_grid.py)
- [`configs/v18-grid.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v18-grid.json)
- [`docs/v18.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v18.md)
- [`src/opdgrid/v18_teacher.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v18_teacher.py)
- [`src/opdgrid/v18_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v18_report.py)
- [`configs/v18-lid.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v18-lid.json)
- [`configs/v18-teacher.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v18-teacher.json)
- [`configs/v18.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v18.json)
- [`src/opdgrid/v18.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v18.py)
- [`src/opdgrid/v18_calibration.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v18_calibration.py)
- [`src/opdgrid/v18_lid.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v18_lid.py)
- [`src/opdgrid/v18_run.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v18_run.py)
- [`tests_grid/test_v18.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v18.py)
- [`tests_grid/test_v18_audit.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v18_audit.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
