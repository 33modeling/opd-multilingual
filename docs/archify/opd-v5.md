# opd-v5 · 증류와 강화학습의 동등성

[← opd-v4](opd-v4.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v6 →](opd-v6.md)

**15개 모델 조합 전체에서 역방향 증류와 RLVR의 평균 정답률은 1%포인트 이내로 비슷한가?**

기본 지시를 사용한 15개 student·teacher 조합에서 과제와 시드를 맞추고 풀이 512개씩 생성한다.

![opd-v5 · 증류와 강화학습의 동등성](images/opd-v5.svg)

[크게 보기](images/opd-v5.svg) · [Archify 원본](specs/opd-v5.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 역방향 증류 | 앞서 측정한 두 조합에 13개 조합을 추가한다. 모두 student가 생성한 토큰으로 학습한다. |
| 정답 보상 | 같은 student·과제·시드에 해당하는 기존 RLVR 실행을 여러 teacher 조합의 공통 대조군으로 쓴다. |
| 정방향 증류 | 같은 모델 쌍에서 teacher의 전체 분포를 따르도록 학습한 기존 결과와 나란히 본다. |

## 평가 기준

대조군을 공유하는 teacher들의 차이를 먼저 평균한다. ±1%포인트 범위의 동등성과 모델 크기에 따른 기울기를 검정한다.

## 관련 코드와 설정

- [`src/opdgrid/v5.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v5.py)
- [`configs/v5.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v5.json)
- [`configs/prereg-v5.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v5.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
