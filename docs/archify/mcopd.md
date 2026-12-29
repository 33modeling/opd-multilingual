# 수학과 Python · 기존 mcopd 실행 경로

[← 기존 다국어 실험](mlopd.md) · [그림 목차](README.md) · [파일별 색인](files.md)

수학 답안과 Python 테스트를 먼저 확인한다. 진행 조건을 충족해야 후속 작업이 대기열에 추가된다. 학습한 과제와 평가할 과제를 구분해 전이 성능을 잰다.

![수학과 Python · 기존 mcopd 실행 경로](images/mcopd.svg)

[크게 보기](images/mcopd.svg) · [Archify 원본](specs/mcopd.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 수학 · Python | 문제와 참조 답안 | [`mathcode/src/mcopd/data.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/data.py) |
| 채점기 검사 | 참조 답안과 테스트 | [`mathcode/src/mcopd/experiment.py:907–930`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L907-L930) |
| 진행 조건 확인 | 채점 기준과 과제 선택 | [`mathcode/src/mcopd/gates.py:48–76`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/gates.py#L48-L76)<br>[`mathcode/src/mcopd/gates.py:89–138`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/gates.py#L89-L138) |
| 후속 작업 보류 | 검증 조건 미충족 | [`mathcode/src/mcopd/experiment.py:470–480`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L470-L480) |
| 과제별 작업 구성 | 시작 모델과 후속 학습 | [`mathcode/src/mcopd/experiment.py:470–500`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L470-L500) |
| Student 학습 | SFT · OPD · RLVR | [`mathcode/src/mcopd/train.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/train.py)<br>[`mathcode/src/mcopd/experiment.py:1–16`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L1-L16) |
| 과제 간 전이 | 학습과 다른 과제도 평가 | [`mathcode/src/mcopd/analysis.py:392–408`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/analysis.py#L392-L408) |
| Python 평가 | 생성 코드의 테스트 통과 | [`mathcode/src/mcopd/codeexec.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/codeexec.py)<br>[`mathcode/src/mcopd/scoring.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/scoring.py) |
| 수학 평가 | 정답과 답안 형식 | [`mathcode/src/mcopd/scoring.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/scoring.py) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 수학 · Python → 채점기 검사 | 기준 답안 | [`mathcode/src/mcopd/experiment.py:907–930`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L907-L930) |
| 채점기 검사 → 진행 조건 확인 | 통과율 | [`mathcode/src/mcopd/gates.py:48–59`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/gates.py#L48-L59) |
| 진행 조건 확인 → 과제별 작업 구성 | 진행 허용 | [`mathcode/src/mcopd/experiment.py:470–480`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L470-L480) |
| 진행 조건 확인 → 후속 작업 보류 | 조건 미충족 | [`mathcode/src/mcopd/experiment.py:470–480`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L470-L480) |
| 과제별 작업 구성 → Student 학습 | 학습 계획 | [`mathcode/src/mcopd/experiment.py:470–500`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L470-L500) |
| Student 학습 → Python 평가 | 코드 생성 | [`mathcode/src/mcopd/experiment.py:1115–1128`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L1115-L1128) |
| Student 학습 → 수학 평가 | 수학 풀이 | [`mathcode/src/mcopd/experiment.py:1115–1128`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/experiment.py#L1115-L1128) |
| Python 평가 → 과제 간 전이 | 코드 점수 | [`mathcode/src/mcopd/analysis.py:392–408`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/analysis.py#L392-L408) |
| 수학 평가 → 과제 간 전이 | 수학 점수 | [`mathcode/src/mcopd/analysis.py:392–408`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/src/mcopd/analysis.py#L392-L408) |

</details>
