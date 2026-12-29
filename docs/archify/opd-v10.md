# opd-v10 · GPU 시간으로 맞춘 비교

[← opd-v9](opd-v9.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v11 →](opd-v11.md)

**증류에 사용한 GPU 시간만큼 RLVR을 학습시키면 정답률 차이는 얼마나 되는가?**

Qwen3 student 5종과 30B-A3B teacher의 9개 과제에서 기존 증류 실행과 RLVR 시간 기록을 사용한다.

![opd-v10 · GPU 시간으로 맞춘 비교](images/opd-v10.svg)

[크게 보기](images/opd-v10.svg) · [Archify 원본](specs/opd-v10.json)

## 비용을 맞추는 순서

| 단계 | 실험 방법 |
|---|---|
| 증류 비용 측정 | 표본 토큰 역방향 증류에 사용한 GPU 수와 학습 시간을 곱해 조합별 목표 비용을 구한다. |
| RLVR 횟수 산정 | 기존 RLVR 128회 기록에서 목표 시간에 도달하는 횟수를 찾는다. 더 필요하면 평균 비용으로 추정해 최대 512회로 제한한다. |
| 전체 문항 평가 | 산정한 횟수만큼 RLVR을 학습하고 증류와 같은 전체 평가 문항에서 채점한다. |

## 평가 기준

두 정답 기준에서 증류와 RLVR의 차이가 −1%포인트보다 큰지 검정한다. 목표와 실제 GPU 시간의 차이도 기록한다.

## 관련 코드와 설정

- [`src/opdgrid/v10.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v10.py)
- [`configs/v10.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v10.json)
- [`configs/prereg-v10.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v10.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
