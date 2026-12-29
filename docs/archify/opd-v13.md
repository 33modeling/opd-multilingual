# opd-v13 · 언어 변화와 답안 형식

[← opd-v12](opd-v12.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v14 →](opd-v14.md)

**생성 길이, 채점 규칙, teacher의 출력 특성 중 무엇이 두 방식의 차이와 관련되는가?**

기존 학습 결과와 저장한 풀이를 재분석하고 별도 조건에서 추가 학습한다.

![opd-v13 · 언어 변화와 답안 형식](images/opd-v13.svg)

[크게 보기](images/opd-v13.svg) · [Archify 원본](specs/opd-v13.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| Teacher 직접 평가 | Teacher 자체의 풀이 언어와 답안 형식을 측정해 student와 대조한다. |
| 생성 방식 비교 | 기존 어댑터로 매번 가장 확률이 높은 토큰을 고른 출력과 표본 추출한 출력을 비교한다. |
| 보상·길이 변경 | 수학에서는 마지막 숫자만 확인하는 보상을 시험한다. 언어 과제에서는 별도로 학습 한도를 2,048토큰으로 늘린다. |
| 순서와 언어 판별 | 1.7B student에 두 단계 학습을 추가한다. 저장된 응답에서 어떤 언어로 바뀌었는지와 판별 오류도 살핀다. |

## 평가 기준

정답률·답 표시 줄 비율·풀이 언어를 각 비교에서 측정한다. 저장한 답안 분석과 새 학습을 구분한다.

## 관련 코드와 설정

- [`src/opdgrid/v13.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v13.py)
- [`configs/v13.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v13.json)
- [`configs/prereg-v13.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v13.json)
- [`tests_grid/v13_stored_fingerprint.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/v13_stored_fingerprint.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
