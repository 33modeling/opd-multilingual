# 다국어 실험 · 기존 mlopd 실행 경로

[← 회귀 시험](checks.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [기존 수학·코드 실험 →](mcopd.md)

초기 측정값으로 후속 학습을 실행할지 판단한다. 이 경로는 src/mlopd에서 관리하며 크기별 대기열인 src/opdgrid와 설정 및 실행 조건이 다르다.

![다국어 실험 · 기존 mlopd 실행 경로](images/mlopd.svg)

[크게 보기](images/mlopd.svg) · [Archify 원본](specs/mlopd.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 문제 구성 | 병렬 번역과 평가 자료 | [`src/mlopd/data.py:193–252`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/data.py#L193-L252) |
| 초기 측정 | 언어별 풀이와 채점 | [`src/mlopd/experiment.py:134–164`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L134-L164) |
| 진행 조건 검사 | 언어와 시드 선택 | [`src/mlopd/gates.py:74–154`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/gates.py#L74-L154) |
| 후속 작업 보류 | 선행 판정이 없는 경우 | [`src/mlopd/experiment.py:528–540`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L528-L540) |
| 공통 모델 준비 | 검증한 답안으로 SFT | [`src/mlopd/experiment.py:164–204`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L164-L204) |
| 학습 조건 비교 | OPD · RLVR · SFT | [`src/mlopd/experiment.py:528–555`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L528-L555)<br>[`src/mlopd/train.py`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/train.py) |
| 실험 근거 묶음 | 수치와 비교 기록 내보내기 | [`src/mlopd/export.py:338`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/export.py#L338) |
| 언어별 분석 | 정답률과 언어 비율 | [`src/mlopd/analysis.py:121–150`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/analysis.py#L121-L150) |
| 평가 응답 | MGSM · MSVAMP | [`src/mlopd/experiment.py:1140–1178`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L1140-L1178) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 문제 구성 → 초기 측정 | 초기 문항 | [`src/mlopd/experiment.py:134–163`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L134-L163) |
| 초기 측정 → 진행 조건 검사 | 기준 판정 | [`src/mlopd/experiment.py:216–236`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L216-L236) |
| 초기 측정 → 공통 모델 준비 | 시작 모델 | [`src/mlopd/experiment.py:164–204`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L164-L204) |
| 진행 조건 검사 → 후속 작업 보류 | 조건 미충족 | [`src/mlopd/experiment.py:528–537`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L528-L537) |
| 진행 조건 검사 → 학습 조건 비교 | 진행 허용 | [`src/mlopd/experiment.py:528–537`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L528-L537) |
| 공통 모델 준비 → 학습 조건 비교 | 초기 상태 | [`src/mlopd/experiment.py:164–204`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L164-L204) |
| 학습 조건 비교 → 평가 응답 | 고정 평가 | [`src/mlopd/experiment.py:1140–1178`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/experiment.py#L1140-L1178) |
| 평가 응답 → 언어별 분석 | 실행별 점수 | [`src/mlopd/analysis.py:121–150`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/analysis.py#L121-L150) |
| 언어별 분석 → 실험 근거 묶음 | 분석 정리 | [`src/mlopd/export.py:338`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/mlopd/export.py#L338) |

</details>
