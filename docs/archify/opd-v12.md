# opd-v12 · 두 학습 단계의 순서

[← opd-v11](opd-v11.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v13 →](opd-v13.md)

**정답 보상과 증류를 어떤 순서로 적용하느냐에 따라 풀이 언어와 답안 형식이 달라지는가?**

Qwen3 0.6B와 4B를 시드 4개에서 비교한다. 각 단계에서 풀이 512개를 사용한다.

![opd-v12 · 두 학습 단계의 순서](images/opd-v12.svg)

[크게 보기](images/opd-v12.svg) · [Archify 원본](specs/opd-v12.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| OPD → RLVR | 증류를 마친 student를 정답 보상으로 학습한다. 두 번째 단계에서 풀이 128개를 생성한 시점도 평가한다. |
| RLVR → OPD | 정답 보상 학습 후 같은 학습 문제에서 새 풀이를 생성해 증류한다. |
| OPD → OPD | 두 단계 모두 증류해 두 번째 단계에서 RLVR로 전환한 경우와 대조한다. |
| RLVR → RLVR | 정답 보상만 두 번 적용해 두 번째 단계에서 증류로 전환한 경우와 대조한다. |

## 평가 기준

단계별 정답률, 풀이의 질문 언어 비율과 답 표시 줄이 있는 응답 비율을 비교한다.

## 관련 코드와 설정

- [`src/opdgrid/v12.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v12.py)
- [`configs/v12.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v12.json)
- [`configs/prereg-v12.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v12.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
