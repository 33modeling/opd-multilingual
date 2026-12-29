# opd-v20 · 다섯 언어의 유지와 회복

[← opd-v19](opd-v19.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v21 →](opd-v21.md)

**일본어·태국어·러시아어·프랑스어·스와힐리어에서는 학습 순서가 풀이 언어에 어떤 영향을 미치는가?**

Qwen3 1.7B와 4B, 30B-A3B teacher를 사용한다. 각 언어에서 시드 8개를 맞춘다.

![opd-v20 · 다섯 언어의 유지와 회복](images/opd-v20.svg)

[크게 보기](images/opd-v20.svg) · [Archify 원본](specs/opd-v20.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| OPD → RLVR | 먼저 증류한 상태에서 RLVR 전후의 변화를 측정한다. SFT에서 바로 RLVR을 시작한 경우와 비교한다. |
| RLVR → OPD | 정답 보상 학습을 거친 상태에서 증류 직전과 직후의 질문 언어 비율을 비교한다. |

## 평가 기준

네 언어는 개별 결과와 동일 가중 평균을 검정한다. 스와힐리어는 두 판별기가 일치하지 않아 측정치만 제시한다.

## 관련 코드와 설정

- [`src/opdgrid/v20.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v20.py)
- [`configs/v20.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v20.json)
- [`configs/prereg-v20.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v20.json)
- [`docs/v20.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v20.md)
- [`tests_grid/test_v20.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v20.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
