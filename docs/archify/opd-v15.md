# opd-v15 · 과제별 teacher와 학습 비용

[← opd-v14](opd-v14.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v16 →](opd-v16.md)

**과제에 맞춰 teacher를 추가 학습한 비용까지 포함하면 증류와 RLVR의 비교가 달라지는가?**

벵골어 수학·대수·MBPP에서 Qwen3 8B teacher와 0.6B·1.7B student를 사용한다.

![opd-v15 · 과제별 teacher와 학습 비용](images/opd-v15.svg)

[크게 보기](images/opd-v15.svg) · [Archify 원본](specs/opd-v15.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 기본 teacher | 추가 학습을 하지 않은 8B teacher가 각 과제의 student 풀이를 채점한다. |
| 과제별 teacher | 과제마다 RLVR로 8B teacher를 학습한다. 해당 어댑터를 고정한 뒤 같은 과제의 student를 증류한다. |
| 증류 시간만 반영 | Student 증류에 쓴 GPU 시간만큼 같은 student에 RLVR을 적용한다. |
| Teacher 비용 포함 | Teacher의 RLVR과 student 증류에 들어간 GPU 시간을 합산해 student의 RLVR 예산으로 사용한다. |

## 평가 기준

같은 과제에서 두 가지 비용 기준의 정답률 차이를 구한다. 풀이 언어와 답안 형식도 대조한다.

## 관련 코드와 설정

- [`src/opdgrid/v15.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v15.py)
- [`configs/v15.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v15.json)
- [`configs/prereg-v15.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v15.json)
- [`tests_grid/test_v15.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v15.py)
- [`tests_grid/test_v15_fixes.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v15_fixes.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
