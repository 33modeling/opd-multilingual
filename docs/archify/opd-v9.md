# opd-v9 · 다른 모델과 언어에서 재검증

[← opd-v8](opd-v8.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v10 →](opd-v10.md)

**Qwen3에서 비교한 증류와 RLVR의 차이가 OLMo에서도 나타나는가?**

OLMo 3 7B student와 OLMo 3.1 32B teacher를 추가하고, 별도의 Qwen3 비교로 언어와 학습 조건을 점검한다.

![opd-v9 · 다른 모델과 언어에서 재검증](images/opd-v9.svg)

[크게 보기](images/opd-v9.svg) · [Archify 원본](specs/opd-v9.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| OLMo 재현 | 9개 과제에서 역방향 증류와 RLVR을 8개 시드로 비교한다. 정방향 증류도 4개 시드에서 평가한다. |
| 풀이 언어 확장 | Qwen3로 태국어·스와힐리어를 추가해 벵골어·독일어·일본어와 RLVR 전후의 변화를 비교한다. |
| 영어와 모델 크기 | 영어 풀이만 사용한 SFT와 teacher의 언어 지시를 바꾸는 실험을 구분해 분석한다. |
| 비교 조건 점검 | 학습률 선택을 새 시드에서 검사하고, 기존 학습 곡선으로 GPU 시간이 같을 때의 성능을 추정한다. |

## 평가 기준

OLMo의 정답률 차이를 ±1%포인트 범위에서 검정한다. 언어 비율과 실행 시간에 관한 분석은 분리한다.

## 관련 코드와 설정

- [`src/opdgrid/v9.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v9.py)
- [`configs/v9.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v9.json)
- [`configs/prereg-v9.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v9.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
