# opd-v16 · 언어 보상과 학습 출발점

[← opd-v15](opd-v15.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v17 →](opd-v17.md)

**풀이 언어의 변화는 정답을 보상하는 방식과 RLVR 직전의 학습 상태에 따라 어떻게 달라지는가?**

Qwen3 모델로 보상, 출력 한도, 코드 특성, 출발점, 학습 순서를 각각 분리해 검증한다.

![opd-v16 · 언어 보상과 학습 출발점](images/opd-v16.svg)

[크게 보기](images/opd-v16.svg) · [Archify 원본](specs/opd-v16.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 언어 보상 | 벵골어 수학에서 정답 줄이 맞고 풀이의 벵골 문자 비율이 50% 이상일 때만 보상한다. |
| 평가 한도 | 기존 벵골어 어댑터를 응답당 최대 2,048토큰으로 다시 평가한다. |
| 코드 특성 | 저장한 코드 응답에서 일곱 가지 특성을 추출해 OPD와 RLVR을 비교한다. |
| 출발점과 학습량 | 벵골어·독일어에서 증류 손실, teacher 크기, 추가 SFT와 RLVR 학습량을 바꿔 비교한다. |
| 순서 재현 | 새 시드 8개에서 1.7B와 4B student에 OPD와 RLVR을 두 순서로 적용한다. |

## 평가 기준

비교별로 풀이 언어 비율과 정답률을 따로 집계하고, 학습 단계 사이의 변화도 기록한다.

## 관련 코드와 설정

- [`src/opdgrid/v16.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v16.py)
- [`configs/v16.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v16.json)
- [`configs/prereg-v16.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v16.json)
- [`tests_grid/test_v16.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v16.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
