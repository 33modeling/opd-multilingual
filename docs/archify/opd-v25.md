# opd-v25 · 언어 보상의 강도와 기간

[← opd-v24](opd-v24.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v26 →](opd-v26.md)

**언어 보상 효과가 다른 언어와 긴 학습에서도 나타나며, 가중치를 점차 높이면 차이가 있는가?**

벵골어 보상 실험을 바탕으로 Qwen3와 OLMo에서 각각 다른 조건을 검증한다.

![opd-v25 · 언어 보상의 강도와 기간](images/opd-v25.svg)

[크게 보기](images/opd-v25.svg) · [Archify 원본](specs/opd-v25.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 중국어·스페인어 | Qwen3의 SFT 상태에서 정답만 보상한 경우와 풀이 언어도 확인한 경우를 비교한다. |
| 언어 가중치 | 벵골어에서 언어 일치를 필수로 요구하거나 언어 보상 가중치를 점차 높인다. 정답 단독과 고정 보너스도 대조한다. |
| Qwen3 장기 학습 | SFT 직후 벵골어 풀이 2,048개를 생성할 때까지 두 보상 규칙을 비교한다. |
| OLMo 장기 학습 | 증류한 OLMo 3 7B에서 정답과 언어를 함께 보상하며 풀이 2,048개를 생성하고 증류 직후와 비교한다. |

## 평가 기준

언어 사용과 정답을 함께 만족한 비율, 전체 정답률, 언어 비율을 계산한다. 언어 판정 기준을 바꿔 결과의 민감도도 살핀다.

## 관련 코드와 설정

- [`src/opdgrid/v25.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v25.py)
- [`configs/v25.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v25.json)
- [`configs/prereg-v25.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v25.json)
- [`docs/v25.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v25.md)
- [`tests_grid/test_v25.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v25.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
