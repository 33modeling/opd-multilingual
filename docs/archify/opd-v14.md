# opd-v14 · 새 과제에서 학습법 비교

[← opd-v13](opd-v13.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v15 →](opd-v15.md)

**기존 과제에서 세운 학습법 선택 기준을 추가 언어와 수학·코드 과제에도 적용할 수 있는가?**

태국어·스와힐리어·스페인어·중국어, 수학 3개 영역과 코드 2개 과제를 사용한다.

![opd-v14 · 새 과제에서 학습법 비교](images/opd-v14.svg)

[크게 보기](images/opd-v14.svg) · [Archify 원본](specs/opd-v14.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 역방향 증류 | 기존 SFT 상태에서 표본 토큰 역방향 증류를 수행한다. Teacher 자체의 성능도 측정한다. |
| 같은 비용의 RLVR | 증류에 쓴 GPU 시간을 기준으로 RLVR 예산을 정해 과제별로 비교한다. |
| 두 단계 학습 | 태국어와 스와힐리어에서는 OPD 뒤에 RLVR을 적용하는 순서를 검증한다. 같은 방법만 두 번 반복한 조건들과 대조한다. |
| 추가 대조 | 기존 모델의 생성 온도, 태국어 문제에서 teacher의 영어 지시, 벵골어 학습의 길이 한도를 별도로 검사한다. |

## 평가 기준

정답률과 함께 질문 언어 비율, 답 표시 줄 비율을 보고, 한 student와 시드에서 나온 측정값을 묶어 분석한다.

## 관련 코드와 설정

- [`src/opdgrid/v14.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v14.py)
- [`configs/v14.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v14.json)
- [`configs/prereg-v14.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v14.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
