# opd-v23 · 여섯 모델 쌍의 학습 순서

[← opd-v22](opd-v22.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v24 →](opd-v24.md)

**언어 사용의 유지와 회복이 모델 계열을 바꿔도 재현되는가?**

OLMo 3, Gemma 4, Llama 3, Qwen2.5, Granite 4.1, Qwen3 8B에 같은 계열의 teacher를 짝짓는다. 9개 언어와 시드 8개를 쓴다.

![opd-v23 · 여섯 모델 쌍의 학습 순서](images/opd-v23.svg)

[크게 보기](images/opd-v23.svg) · [Archify 원본](specs/opd-v23.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 기본 상태 | 모델 계열마다 해당 teacher가 작성한 풀이로 SFT를 진행하고, 추가 학습 전의 언어 비율을 잰다. |
| OPD → RLVR | 증류 후 RLVR을 거치며 언어 비율이 얼마나 바뀌는지 측정한다. 바로 RLVR을 한 경우와 비교한다. |
| RLVR → OPD | 정답 보상 후 증류했을 때 언어 비율의 변화를 잰다. 두 순서의 최종 정답과 언어 일치도 비교한다. |

## 평가 기준

여덟 언어의 평균을 모델 쌍별로 검정한다. 스와힐리어는 측정만 하며 기존 Qwen3 두 쌍도 함께 제시한다.

## 관련 코드와 설정

- [`src/opdgrid/v23.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v23.py)
- [`configs/v23.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v23.json)
- [`configs/prereg-v23.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v23.json)
- [`docs/v23.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v23.md)
- [`tests_grid/test_v23.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v23.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
