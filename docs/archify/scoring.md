# 평가 · 풀이가 맞았는지, 어떤 언어로 썼는지 확인

[← 모델 학습](training.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [작업 배정 →](scheduler.md)

수학은 수치 답안을, Python은 코드 실행 결과를 검사한다. 다국어 문항에서는 풀이를 쓴 언어도 따로 측정한다. 정답률, 질문 언어 사용률, 두 조건을 함께 충족한 비율을 구분한다.

![평가 · 풀이가 맞았는지, 어떤 언어로 썼는지 확인](images/scoring.svg)

[크게 보기](images/scoring.svg) · [Archify 원본](specs/scoring.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 평가 설정 | 저장 모델 · 문항 · 시드 | [`src/opdgrid/grid.py:4261–4305`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4261-L4305) |
| 평가 응답 생성 | 문항과 표본별 고정 시드 | [`src/opdgrid/measure.py:77–100`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L77-L100) |
| 과제별 채점 | 문제 유형에 따라 분기 | [`src/opdgrid/tasks/__init__.py:126–140`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/__init__.py#L126-L140) |
| Python 과제 | 코드 추출과 테스트 실행 | [`src/opdgrid/tasks/mc_scoring.py:424–456`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/mc_scoring.py#L424-L456)<br>[`src/opdgrid/tasks/codeexec.py:75–96`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/codeexec.py#L75-L96) |
| 수학 과제 | 답 줄과 완화 기준 | [`src/opdgrid/tasks/mc_scoring.py:312–319`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/mc_scoring.py#L312-L319)<br>[`src/opdgrid/tasks/mc_scoring.py:424–443`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/mc_scoring.py#L424-L443) |
| 다국어 수학 | 숫자 정답과 풀이 언어 | [`src/opdgrid/tasks/__init__.py:140–153`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/__init__.py#L140-L153)<br>[`src/opdgrid/tasks/langid.py:136–159`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/langid.py#L136-L159) |
| 응답 원문 | rows.jsonl.gz | [`src/opdgrid/records.py:88–100`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L88-L100)<br>[`src/opdgrid/measure.py:89–101`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L89-L101) |
| 응답별 기록 | 정답 · 형식 · 잘림 | [`src/opdgrid/records.py:20–39`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L20-L39) |
| 성능 집계 | 전체와 데이터셋별 성능 | [`src/opdgrid/records.py:40–87`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L40-L87) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 평가 설정 → 평가 응답 생성 | 질문 입력 | [`src/opdgrid/measure.py:77–96`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L77-L96) |
| 평가 응답 생성 → 과제별 채점 | 응답 전달 | [`src/opdgrid/records.py:20–39`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L20-L39)<br>[`src/opdgrid/measure.py:39–75`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L39-L75) |
| 과제별 채점 → Python 과제 | 코드 | [`src/opdgrid/tasks/mc_scoring.py:424–456`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/mc_scoring.py#L424-L456) |
| 과제별 채점 → 수학 과제 | 수학 | [`src/opdgrid/tasks/mc_scoring.py:424–450`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/mc_scoring.py#L424-L450) |
| 과제별 채점 → 다국어 수학 | 언어 | [`src/opdgrid/tasks/__init__.py:126–153`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/__init__.py#L126-L153) |
| Python 과제 → 응답별 기록 | 통과 여부 | [`src/opdgrid/records.py:20–39`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L20-L39) |
| 수학 과제 → 응답별 기록 | 정답 여부 | [`src/opdgrid/records.py:20–39`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L20-L39) |
| 다국어 수학 → 응답별 기록 | 언어 비율 | [`src/opdgrid/tasks/__init__.py:140–153`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/tasks/__init__.py#L140-L153) |
| 응답별 기록 → 응답 원문 | 원문 보존 | [`src/opdgrid/measure.py:90–101`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L90-L101) |
| 응답별 기록 → 성능 집계 | 집계 | [`src/opdgrid/records.py:48–86`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L48-L86) |

</details>
