# opd-v24 · 정답과 풀이 언어의 공동 보상

[← opd-v23](opd-v23.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v25 →](opd-v25.md)

**답이 맞아도 풀이 언어가 질문과 다르면 보상을 주지 않을 때, 정확도와 언어 사용이 함께 유지되는가?**

벵골어 수학에서 Qwen3 1.7B·4B와 OLMo 3 7B를 비교한다. 각 모델에 시드 8개를 사용한다.

![opd-v24 · 정답과 풀이 언어의 공동 보상](images/opd-v24.svg)

[크게 보기](images/opd-v24.svg) · [Archify 원본](specs/opd-v24.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| SFT 직후 | 같은 SFT 상태에서 답 표시 줄만 채점한 기존 RLVR과 벵골 문자 비율이 50% 이상이어야 보상하는 RLVR을 비교한다. |
| OPD 직후 | 같은 증류 결과에서 두 보상 규칙을 다시 비교한다. 문제 순서와 생성 시드를 맞추고 풀이 512개씩 사용한다. |

## 평가 기준

정답이면서 질문 언어를 쓴 응답 비율, 숫자 정답률과 평균 벵골 문자 비율을 따로 비교한다.

## 관련 코드와 설정

- [`src/opdgrid/v24.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v24.py)
- [`configs/v24.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v24.json)
- [`configs/prereg-v24.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v24.json)
- [`docs/v24.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v24.md)
- [`tests_grid/test_v24.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v24.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
