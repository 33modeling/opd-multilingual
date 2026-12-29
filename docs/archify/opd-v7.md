# opd-v7 · 답 표시 줄과 학습 조건

[← opd-v6](opd-v6.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v8 →](opd-v8.md)

**정답을 지정한 줄에 써야 점수를 얻는 평가에서 출력 길이와 보상, 학습률이 성능에 어떤 영향을 주는가?**

기존 Qwen3 역방향 증류와 RLVR을 대조군으로 삼고 세 가지 변경을 별도 실험으로 검사한다.

![opd-v7 · 답 표시 줄과 학습 조건](images/opd-v7.svg)

[크게 보기](images/opd-v7.svg) · [Archify 원본](specs/opd-v7.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 생성 한도 | 학습 중 생성 한도를 평가와 맞춘다. 벵골어는 768토큰, 대수와 정수론은 1,024토큰으로 둔다. |
| 정답 보상 결합 | 표본 토큰 역방향 증류에 그룹 안에서 정규화한 정답 보상을 가중치 1로 더한다. |
| 학습률 선택 | 각 방법의 학습률 후보 세 개를 개발용 문제에서 비교하고 별도 시드로 평가한다. |

## 평가 기준

지정한 답 표시 줄을 기준으로 한 정답률을 우선 비교하고 마지막 숫자 기준도 함께 기록한다.

## 관련 코드와 설정

- [`src/opdgrid/v7.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v7.py)
- [`configs/v7.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v7.json)
- [`configs/prereg-v7.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v7.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
