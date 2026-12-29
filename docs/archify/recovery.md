# 중단 후 재개 · 학습 상태와 평가 응답

[← 작업 배정](scheduler.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [보고서와 재채점 →](reports.md)

학습을 재개할 때는 저장된 모델과 최적화 상태를 검사한다. 평가를 재개할 때는 이미 생성한 응답 가운데 다시 쓸 수 있는 항목을 확인한다.

![중단 후 재개 · 학습 상태와 평가 응답](images/recovery.svg)

[크게 보기](images/recovery.svg) · [Archify 원본](specs/recovery.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 학습 재시작 | 계획과 초기 어댑터 | [`src/opdgrid/train.py:155–167`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L155-L167) |
| 저장 상태 검사 | 파일과 메타데이터 대조 | [`src/opdgrid/train.py:164–176`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L164-L176) |
| 처음부터 실행 | 사용 가능한 저장본 없음 | [`src/opdgrid/train.py:164–176`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L164-L176) |
| 재개 거부 | 계획 또는 모델 불일치 | [`src/opdgrid/train.py:176–187`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L176-L187) |
| 학습 상태 복원 | LoRA · 옵티마이저 · 회차 | [`src/opdgrid/train.py:176–187`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L176-L187) |
| 학습 계속 | 남은 업데이트 실행 | [`src/opdgrid/train.py:187–221`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L187-L221) |
| 평가 재시작 | 기존 응답 일부 저장 | [`src/opdgrid/measure.py:89–102`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L89-L102)<br>[`src/opdgrid/resume.py:75–102`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/resume.py#L75-L102) |
| 응답 재사용 검사 | 입력 · 시드 · 모델 대조 | [`src/opdgrid/resume.py:75–108`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/resume.py#L75-L108) |
| 평가 응답 완성 | 압축 원문과 점수 저장 | [`src/opdgrid/measure.py:89–101`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L89-L101) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 학습 재시작 → 저장 상태 검사 | latest.pt | [`src/opdgrid/train.py:160–176`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L160-L176) |
| 저장 상태 검사 → 처음부터 실행 | 없음 또는 손상 | [`src/opdgrid/train.py:164–176`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L164-L176) |
| 저장 상태 검사 → 학습 상태 복원 | 파일 일치 | [`src/opdgrid/train.py:176–185`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L176-L185) |
| 학습 상태 복원 → 재개 거부 | 복원 검사 실패 | [`src/opdgrid/train.py:176–185`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L176-L185) |
| 학습 상태 복원 → 학습 계속 | 검증 통과 | [`src/opdgrid/train.py:181–205`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L181-L205) |
| 처음부터 실행 → 학습 계속 | 초기 상태 | [`src/opdgrid/train.py:164–195`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L164-L195) |
| 평가 재시작 → 응답 재사용 검사 | 기존 표본 | [`src/opdgrid/measure.py:85–100`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L85-L100)<br>[`src/opdgrid/resume.py:75–108`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/resume.py#L75-L108) |
| 응답 재사용 검사 → 평가 응답 완성 | 누락분 생성 | [`src/opdgrid/measure.py:39–75`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L39-L75)<br>[`src/opdgrid/resume.py:75–108`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/resume.py#L75-L108) |

</details>
