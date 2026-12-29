# opd-v22 · 한 student에 여덟 언어

[← opd-v21](opd-v21.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v23 →](opd-v23.md)

**한 모델이 여덟 언어를 배울 때 teacher를 어떤 기준으로 나누는 것이 유리한가?**

Qwen3 1.7B student가 언어를 번갈아 학습한다. 8B teacher를 쓰며 각 조건의 문제와 생성 예산을 맞춘다.

![opd-v22 · 한 student에 여덟 언어](images/opd-v22.svg)

[크게 보기](images/opd-v22.svg) · [Archify 원본](specs/opd-v22.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 단일 teacher | 기본 teacher와 여덟 언어를 함께 학습한 teacher를 비교한다. |
| 네 그룹 | 언어 또는 문자 특성이 가까운 두 언어씩 묶는다. 네 그룹의 구성을 섞은 대조군과 비교한다. |
| 언어별 teacher | 여덟 언어에 하나씩 학습한 teacher 어댑터를 질문 언어에 맞춰 선택한다. |
| 강화학습 방식 | SFT 직후와 언어별 teacher로 증류한 뒤에 각각 GRPO와 RLOO를 비교한다. |
| 어댑터 공유 | 언어 그룹별 어댑터 네 개와 하나의 공유 어댑터를 비교한다. 학습 파라미터 수를 맞춘 공유 조건도 둔다. |

## 평가 기준

정답과 언어 일치를 동시에 만족한 응답 비율을 여덟 언어에서 평균한다. 같은 student의 영어 수학과 코드 평가도 확인한다.

## 관련 코드와 설정

- [`src/opdgrid/v22.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v22.py)
- [`configs/v22.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v22.json)
- [`configs/prereg-v22.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v22.json)
- [`docs/v22.md`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/docs/v22.md)
- [`tests_grid/test_v22.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/tests_grid/test_v22.py)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
