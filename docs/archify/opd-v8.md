# opd-v8 · 풀이 언어를 정하는 단계

[← opd-v7](opd-v7.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [opd-v9 →](opd-v9.md)

**Student의 풀이 언어에는 SFT에 쓴 풀이와 증류 때 teacher가 받은 지시가 각각 어떤 영향을 미치는가?**

독일어·일본어·벵골어 수학 문제에서 Qwen3 student 4종과 30B-A3B teacher를 사용한다.

![opd-v8 · 풀이 언어를 정하는 단계](images/opd-v8.svg)

[크게 보기](images/opd-v8.svg) · [Archify 원본](specs/opd-v8.json)

## 실험 설계

| 비교 항목 | 실험 방법 |
|---|---|
| 증류 중 언어 지시 | 기본 SFT에서 출발해 teacher에게 기본 지시 또는 영어 풀이 지시를 준다. 정방향과 역방향 증류를 각각 비교한다. |
| 기본 SFT 후 RLVR | 기본 지시로 만든 풀이를 SFT에 사용하고, 정답만 보상하기 전후를 비교한다. |
| 영어 지시 SFT 후 RLVR | 영어 풀이 지시로 만든 답안을 SFT에 사용한다. 초기 언어 차이가 충분한지 먼저 검사한다. |

## 평가 기준

MGSM과 MSVAMP에서 풀이 중 질문 언어가 차지하는 비율을 각각 구해 평균한다. 정답률도 따로 비교한다.

## 관련 코드와 설정

- [`src/opdgrid/v8.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/v8.py)
- [`configs/v8.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/v8.json)
- [`configs/prereg-v8.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/prereg-v8.json)

[실행 현황과 원본 보고서 시각](../../PROGRESS.md)
