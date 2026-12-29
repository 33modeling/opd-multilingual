# opd-v19 · 다른 언어와 모델에서의 순서

[← opd-v18](opd-v18.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v20 →](opd-v20.md)

**Qwen3의 다른 언어와 OLMo에서도 먼저 증류한 효과와 사후 회복 정도가 같은가?**

기존 실행을 재사용해 SFT 직후, 각 방식의 단독 학습 뒤, 두 순서의 최종 상태까지 다섯 시점의 평가를 맞춘다.

![opd-v19 · 다른 언어와 모델에서의 순서](images/opd-v19.svg)

[크게 보기](images/opd-v19.svg) · [Archify 원본](specs/opd-v19.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 중국어·스페인어 | Qwen3 1.7B와 4B를 30B-A3B teacher와 조합한다. 두 언어에서 OPD와 RLVR의 순서를 바꿔 본다. |
| 벵골어 | OLMo 3 7B student와 OLMo 3.1 32B teacher로 두 순서를 시험한다. 시드 8개를 쓴다. |

## 평가 기준

중국어와 스페인어에는 같은 가중치를 둔다. OLMo에서는 RLVR 중 언어 유지와 그 뒤 증류에 따른 회복을 따로 검정한다.

## 관련 코드와 설정

- [`src/opdgrid/v19.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v19.py)
- [`configs/v19.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v19.json)
- [`configs/prereg-v19.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v19.json)
- [`docs/v19.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v19.md)
- [`tests_grid/test_v19.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v19.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
