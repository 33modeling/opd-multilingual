# opd-v11 · 추론 모드와 소형 모델

[← opd-v10](opd-v10.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v12 →](opd-v12.md)

**추론 모드를 켜거나 더 작은 student를 선택했을 때도 증류와 RLVR의 차이가 나타나는가?**

Qwen3의 추론 모드와 소형 모델을 각각 조사하고 Qwen2.5에서 별도로 반복한다.

![opd-v11 · 추론 모드와 소형 모델](images/opd-v11.svg)

[크게 보기](images/opd-v11.svg) · [Archify 원본](specs/opd-v11.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 추론 모드 | 세 student와 세 과제에서 추론 모드를 켜고 정방향·역방향 증류와 RLVR을 비교한다. |
| 0.6B 재현 | Qwen3 0.6B에서 새 시드 4개를 사용한다. 같은 RLVR을 공유하는 다섯 teacher의 차이를 평균한다. |
| Qwen2.5 확장 | Qwen2.5 0.5B와 1.5B student로 9개 과제에서 역방향 증류와 RLVR을 비교한다. |

## 평가 기준

일반 정답률과 엄격한 채점 결과를 분리하고, 추론 모드를 껐던 기존 실험과도 대조한다.

## 관련 코드와 설정

- [`src/opdgrid/v11.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v11.py)
- [`configs/v11.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v11.json)
- [`configs/prereg-v11.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v11.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
