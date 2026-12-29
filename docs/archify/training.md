# 학습 · SFT, OPD, RLVR에 쓰는 신호

[← 데이터 분할](data.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [정답과 풀이 언어 →](scoring.md)

SFT에서는 준비한 답안을 사용한다. OPD와 RLVR은 student가 직접 생성한 풀이에서 각각 teacher의 토큰 확률과 채점 결과를 이용한다. 그림의 세 갈래는 한 단계에서 선택할 수 있는 학습 방식이다.

![학습 · SFT, OPD, RLVR에 쓰는 신호](images/training.svg)

[크게 보기](images/training.svg) · [Archify 원본](specs/training.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 학습 계획 | 모델과 업데이트 조건 | [`src/opdgrid/grid.py:3980–4004`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3980-L4004) |
| 단계별 학습법 | 학습할 응답 선택 | [`src/opdgrid/train.py:309–325`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L309-L325) |
| SFT | 검증된 모범 풀이 | [`src/opdgrid/train.py:336–353`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L336-L353)<br>[`src/opdgrid/grid.py:3924–3956`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3924-L3956) |
| Student 생성 | 문항별로 풀이 표본 추출 | [`src/opdgrid/train.py:368–393`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L368-L393) |
| OPD | teacher의 토큰별 분포 | [`src/opdgrid/train.py:404–438`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L404-L438) |
| 파라미터 갱신 | LoRA · 옵티마이저 | [`src/opdgrid/train.py:309–336`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L309-L336)<br>[`src/opdgrid/runtime.py:1–10`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/runtime.py#L1-L10) |
| RLVR | 정답 보상과 상대 점수 | [`src/opdgrid/train.py:486–536`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L486-L536) |
| 학습 기록 | updates.jsonl | [`src/opdgrid/train.py:197–229`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L197-L229) |
| 어댑터 저장 | 중간 저장본과 최종 모델 | [`src/opdgrid/train.py:219–258`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L219-L258) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 학습 계획 → 단계별 학습법 | 학습 단계 | [`src/opdgrid/grid.py:4186–4214`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4186-L4214)<br>[`src/opdgrid/train.py:309–325`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L309-L325) |
| 단계별 학습법 → SFT | 지도 학습 | [`src/opdgrid/train.py:309–325`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L309-L325) |
| 단계별 학습법 → Student 생성 | 직접 생성 | [`src/opdgrid/train.py:368–393`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L368-L393)<br>[`src/opdgrid/train.py:404–412`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L404-L412)<br>[`src/opdgrid/train.py:486–502`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L486-L502) |
| Student 생성 → OPD | 증류 | [`src/opdgrid/train.py:404–438`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L404-L438) |
| Student 생성 → RLVR | 강화학습 | [`src/opdgrid/train.py:486–523`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L486-L523) |
| SFT → 파라미터 갱신 | 정답 토큰 | [`src/opdgrid/train.py:336–353`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L336-L353) |
| OPD → 파라미터 갱신 | 분포 차이 | [`src/opdgrid/train.py:429–471`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L429-L471) |
| RLVR → 파라미터 갱신 | 보상 차이 | [`src/opdgrid/train.py:516–562`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L516-L562) |
| 파라미터 갱신 → 학습 기록 | 회차별 기록 | [`src/opdgrid/train.py:197–229`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L197-L229) |
| 파라미터 갱신 → 어댑터 저장 | 저장 시점 | [`src/opdgrid/train.py:211–251`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L211-L251) |

</details>
