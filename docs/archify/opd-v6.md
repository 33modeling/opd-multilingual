# opd-v6 · 풀이 수와 갱신 횟수

[← opd-v5](opd-v5.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v7 →](opd-v7.md)

**두 학습 방식의 비교 기준을 생성한 풀이 수에서 파라미터 갱신 횟수로 바꾸면 차이가 달라지는가?**

같은 SFT 상태에서 표본 토큰 역방향 증류와 GRPO 기반 RLVR을 비교한다.

![opd-v6 · 풀이 수와 갱신 횟수](images/opd-v6.svg)

[크게 보기](images/opd-v6.svg) · [Archify 원본](specs/opd-v6.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 풀이 수 고정 | 두 방식 모두 풀이 512개를 생성한다. 1.7B 이상 student에서는 새 시드 4개로 이 비교를 반복한다. |
| 갱신 횟수 고정 | RLVR도 증류와 같이 128회 갱신한다. 이 조건은 풀이 수에 상한을 두지 않는다. |
| 긴 학습 | 선정한 두 모델 조합에서 풀이 수를 2,048개로 늘려 중간 성능을 추적한다. |

## 평가 기준

마지막 숫자와 답 표시 줄의 정답률을 나누어 비교한다. 학습 중 보상과 별도 평가 점수를 따로 기록한다.

## 관련 코드와 설정

- [`src/opdgrid/v6.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v6.py)
- [`configs/v6.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v6.json)
- [`configs/prereg-v6.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v6.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
