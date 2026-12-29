# opd-v3 · 모델 크기와 학습 방식

[그림 목차](README.md) · [파일별 색인](files.md) · [opd-v4 →](opd-v4.md)

**같은 수의 풀이를 생성할 때 student와 teacher의 크기에 따라 OPD와 RLVR의 정답률 차이가 달라지는가?**

Qwen3 student 5종을 같은 방식으로 지도 미세조정(SFT)한 뒤 수학·코드 등 9개 과제에서 비교한다.

![opd-v3 · 모델 크기와 학습 방식](images/opd-v3.svg)

[크게 보기](images/opd-v3.svg) · [Archify 원본](specs/opd-v3.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 증류 기준군 | Student가 생성한 풀이에서 teacher의 다음 토큰 분포를 따라 학습한다. 크기가 다른 15쌍을 비교한다. |
| 정답 보상 기준군 | 같은 student와 과제에서 정답 검증 결과를 보상으로 사용한다. 양쪽 모두 student 풀이 512개를 생성한다. |
| 영어 풀이 지시 | 독일어·일본어·벵골어 문제에서 30B-A3B teacher에만 영어로 풀라는 지시를 추가해 기본 지시와 비교한다. |

## 평가 기준

같은 student·과제·시드의 정답률 차이를 구하고, 모델 크기에 따른 변화를 추정한다.

## 관련 코드와 설정

- [`src/opdgrid/analysis.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/analysis.py)
- [`configs/grid.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/grid.json)
- [`configs/prereg-grid.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-grid.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
