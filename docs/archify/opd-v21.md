# opd-v21 · 학습 순서 차이의 원인

[← opd-v20](opd-v20.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v22 →](opd-v22.md)

**증류 직후의 상태와 학습에 쓴 풀이, 보상 규칙이 이후의 언어 사용에 각각 어떤 영향을 주는가?**

Qwen3 1.7B와 4B, 30B-A3B teacher를 쓴다. 벵골어를 중심으로 독일어 비교와 별도 시드 재현을 포함한다.

![opd-v21 · 학습 순서 차이의 원인](images/opd-v21.svg)

[크게 보기](images/opd-v21.svg) · [Archify 원본](specs/opd-v21.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 첫 단계의 학습 신호 | Teacher의 풀이와 student의 풀이, 정답 토큰과 전체 확률 분포를 비교한다. 손실을 계산한 토큰 수를 맞춘다. |
| 비슷한 출발점 | 증류와 추가 SFT 뒤 개발용 정답률과 언어 비율이 각각 1%포인트 이내인 쌍에서 RLVR을 시작한다. |
| 한 번의 갱신 | 같은 응답에서 언어별 평균을 뺀 경우와 원래 보상을 사용한 경우의 변화를 비교한다. |
| 지시와 보상 | 평가 지시와 출력 한도를 바꾸는 실험, 언어와 완료 시점을 보상에 반영하는 실험을 구분한다. |
| 학습량과 순서 | 새 시드로 두 순서를 비교한다. 별도로 RLVR을 늘리거나 같은 학습법을 두 번 반복해 비용과 효과를 살핀다. |

## 평가 기준

한 응답에서 정답과 질문 언어 일치를 동시에 충족한 비율, 단계별 언어 변화와 GPU 시간을 비교한다.

## 관련 코드와 설정

- [`src/opdgrid/v21.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v21.py)
- [`configs/v21.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v21.json)
- [`configs/prereg-v21.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v21.json)
- [`docs/v21.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v21.md)
- [`src/opdgrid/v21_report.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v21_report.py)
- [`tests_grid/test_v21.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v21.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
