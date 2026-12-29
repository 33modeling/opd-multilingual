# opd-v27 · 적은 문항으로 언어 회복

[← opd-v26](opd-v26.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v28 →](opd-v28.md)

**증류 강도를 어떻게 조절해야 적은 문항으로 정답률을 유지하면서 풀이 언어를 회복할 수 있는가?**

정답만 보상한 Qwen3 1.7B·4B에서 벵골어·독일어·러시아어·스와힐리어를 각각 비교한다. 문항 수는 2·4·8·16·25개다.

![opd-v27 · 적은 문항으로 언어 회복](images/opd-v27.svg)

[크게 보기](images/opd-v27.svg) · [Archify 원본](specs/opd-v27.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 일정한 가중치 | Teacher 가중치를 0.25, 0.625, 1로 각각 고정한다. 25회 학습의 중간 저장본으로 짧은 조건도 평가한다. |
| 점차 강화 | 각 문항 수에 맞춰 teacher 가중치를 0.25에서 1까지 선형으로 올린다. |
| 점차 약화 | 같은 문항 순서에서 가중치를 1에서 0.25까지 낮춘다. 평균 가중치는 점차 강화한 경우와 같다. |
| 지시만 변경 | 학습 없이 질문 언어로 풀라는 문구를 추가한 대조군도 평가한다. |

## 평가 기준

개발용 문제에서 SFT의 언어 비율과 RLVR의 답 표시 줄 정답률을 각각 1%포인트 이내로 유지하는 최소 문항 수를 고른 뒤 별도 문항으로 확인한다.

## 관련 코드와 설정

- [`src/opdgrid/v27.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v27.py)
- [`configs/v27.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v27.json)
- [`configs/prereg-v27.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v27.json)
- [`docs/v27.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v27.md)
- [`src/opdgrid/v27_strength.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v27_strength.py)
- [`tests_grid/test_v27.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v27.py)
- [`tests_grid/test_v27_strength.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v27_strength.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
