# opd-v28 · 회복의 지속성과 언어 간 전이

[← opd-v27](opd-v27.md) · [그림 목차](README.md) · [파일별 색인](files.md)

**증류로 회복한 풀이 언어가 이후 정답 보상 학습에서도 유지되며, 한 언어로 증류한 효과가 다른 언어로 전이되는가?**

Qwen3 1.7B·4B에서 기존 정답 보상 학습 결과와 짧은 증류 도중 저장한 어댑터를 사용한다.

![opd-v28 · 회복의 지속성과 언어 간 전이](images/opd-v28.svg)

[크게 보기](images/opd-v28.svg) · [Archify 원본](specs/opd-v28.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 강화학습 재개 | 증류 0·2·4·8·16·25문항 뒤 같은 100문항으로 RLVR을 재개한다. 증류용 25문항을 모두 제외한다. |
| 한 언어로 증류 | 같은 목표 언어에서 영어와 목표 언어의 25문항 증류를 대조한다. 프랑스어와 스페인어는 서로 바꿔서도 시험한다. |
| 열 언어로 평가 | 벵골어 RLVR 이후 영어만 사용한 증류의 전후를 동일 student에서 열 언어에 걸쳐 평가한다. |
| 문항별 재분석 | 응답 네 개 중 둘로 하락 문항과 난이도를 정하고 나머지 둘로 회복을 본다. 전환 위치와 질문 복사 여부도 확인한다. |
| 외부 수학 문항 | 벵골어로 번역한 Indic-MATH-500의 64문항에서 SFT와 RLVR, 증류, 증류 유무에 따른 재학습 결과를 비교한다. |

## 평가 기준

모델·언어별로 시드 8개가 모두 갖춰진 비교만 추정한다. 질문 언어 비율과 숫자 정답률, 두 기준을 함께 충족한 비율을 따로 보고한다.

## 관련 코드와 설정

- [`src/opdgrid/v28.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v28.py)
- [`configs/v28.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v28.json)
- [`configs/prereg-v28.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v28.json)
- [`docs/v28.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v28.md)
- [`src/opdgrid/v28_analysis.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v28_analysis.py)
- [`src/opdgrid/v28_indic.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v28_indic.py)
- [`configs/v28-indic.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v28-indic.json)
- [`docs/v28-validation.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v28-validation.md)
- [`tests_grid/test_v28.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28.py)
- [`tests_grid/test_v28_analysis.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v28_analysis.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
