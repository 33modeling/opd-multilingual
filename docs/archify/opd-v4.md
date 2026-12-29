# opd-v4 · 증류 손실의 방향

[← opd-v3](opd-v3.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v5 →](opd-v5.md)

**Teacher와 student의 확률 분포를 어느 방향으로 비교하느냐에 따라 학습이 달라지는가?**

Qwen3 1.7B와 8B student에 30B-A3B teacher를 연결한다. 앞선 실험의 정방향 증류와 정답 보상 결과를 대조군으로 쓴다.

![opd-v4 · 증류 손실의 방향](images/opd-v4.svg)

[크게 보기](images/opd-v4.svg) · [Archify 원본](specs/opd-v4.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 표본 토큰 역방향 KL | Student가 실제로 생성한 토큰에서 두 모델의 로그 확률 차이를 학습에 쓴다. |
| 전체 어휘 역방향 KL | 각 위치에서 어휘 전체의 확률 분포를 사용해 역방향 KL 발산을 계산한다. |
| 어댑터 크기 | 별도 비교에서 LoRA의 랭크를 32로 높이고 정방향·표본 역방향 증류와 RLVR을 다시 비교한다. |
| 학습률 | 1.7B student로 세 과제에서 학습률에 따른 변화를 확인한다. |

## 평가 기준

정답률을 비교하고 답 표시 줄만 인정한 점수도 함께 본다. 어댑터 비교에서는 풀이 128개 시점도 평가한다.

## 관련 코드와 설정

- [`src/opdgrid/v4.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v4.py)
- [`configs/v4.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v4.json)
- [`configs/prereg-v4.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v4.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
