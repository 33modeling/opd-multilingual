# opd-v26 · 언어별 보상 차이와 출력 한도

[← opd-v25](opd-v25.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v27 →](opd-v27.md)

**벵골어와 독일어의 풀이 언어 변화에 언어별 보상 차이와 응답 길이 한도가 각각 얼마나 영향을 주는가?**

Qwen3 1.7B·4B가 같은 128문항을 두 언어에서 같은 순서로 푼다. 각 방식에서 학습 한도를 512토큰과 2,048토큰으로 바꾼다.

![opd-v26 · 언어별 보상 차이와 출력 한도](images/opd-v26.svg)

[크게 보기](images/opd-v26.svg) · [Archify 원본](specs/opd-v26.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 기본 GRPO | 문항마다 풀이 네 개를 생성하고 정답 줄의 보상으로 그룹 내 상대 점수를 구한다. |
| 언어별 평균 제거 | 질문 언어와 일치한 풀이와 나머지 풀이를 구분해 각 그룹 내의 평균 상대 점수를 뺀다. |
| 점수 크기만 조절 | 기본 상대 점수의 방향은 그대로 두고, 벡터의 크기를 언어별 평균을 제거한 조건에 맞춘다. |

## 평가 기준

평가 한도는 768토큰으로 고정한다. 두 언어에서 질문 언어 비율, 정답률과 출력이 잘린 비율을 비교한다.

## 관련 코드와 설정

- [`src/opdgrid/v26.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v26.py)
- [`configs/v26.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v26.json)
- [`configs/prereg-v26.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v26.json)
- [`docs/v26.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v26.md)
- [`tests_grid/test_v26.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v26.py)
- [`tests_grid/test_v26_smoke.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v26_smoke.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
