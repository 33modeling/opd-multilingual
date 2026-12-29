# 결과 읽기 · 원래 점수와 재채점 분리

[← 중단 후 재개](recovery.md) · [그림 목차](README.md) · [파일별 색인](files.md) · [진행 기록 →](progress.md)

응답을 다시 생성하지 않고 저장한 답에 다른 채점 기준을 적용할 수 있다. 기존 판정과 새 판정을 구분해 채점 방식에 따라 결론이 달라지는지 확인한다.

![결과 읽기 · 원래 점수와 재채점 분리](images/reports.svg)

[크게 보기](images/reports.svg) · [Archify 원본](specs/reports.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 평가 원본 | 응답별 채점과 요약 | [`src/opdgrid/measure.py:89–101`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L89-L101) |
| 기존 판정 | 설계별 분석 수행 | [`scripts/grid/run.sh:404–431`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L404-L431) |
| 등록 결과 | 기존 채점 기준 유지 | [`src/opdgrid/analysis.py:206–244`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/analysis.py#L206-L244)<br>[`src/opdgrid/rescore.py:1–16`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L1-L16) |
| 응답 재채점 | 수학 · 언어 · Python | [`src/opdgrid/rescore.py:147–184`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L147-L184) |
| 새 점수 별도 저장 | rescore-v2 | [`src/opdgrid/rescore.py:1–16`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L1-L16)<br>[`src/opdgrid/rescore.py:147–172`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L147-L172) |
| 판정 대조 | 동일한 분석 기준 적용 | [`src/opdgrid/rescore.py:396–411`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L396-L411)<br>[`src/opdgrid/rescore.py:450–481`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L450-L481) |
| 요약 보고서 | 길이에 맞춰 요약 | [`scripts/short_report.py:63–110`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/short_report.py#L63-L110) |
| 전체 보고서 | 날짜별 결과와 진단 | [`scripts/grid/run.sh:482–503`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L482-L503) |
| 결론 변화 표시 | 검정 결과가 바뀐 경우 | [`src/opdgrid/rescore.py:396–411`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L396-L411)<br>[`src/opdgrid/rescore.py:481–515`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L481-L515) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 평가 원본 → 기존 판정 | 기존 점수 | [`src/opdgrid/analysis.py:27–55`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/analysis.py#L27-L55) |
| 기존 판정 → 등록 결과 | 설계별 결과 | [`src/opdgrid/analysis.py:206–244`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/analysis.py#L206-L244) |
| 평가 원본 → 응답 재채점 | 저장한 응답 | [`src/opdgrid/rescore.py:147–172`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L147-L172) |
| 응답 재채점 → 새 점수 별도 저장 | 별도 기록 | [`src/opdgrid/rescore.py:147–172`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L147-L172) |
| 등록 결과 → 판정 대조 | 기존 값 | [`src/opdgrid/rescore.py:450–481`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L450-L481) |
| 새 점수 별도 저장 → 판정 대조 | 새 값 | [`src/opdgrid/rescore.py:450–481`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L450-L481) |
| 판정 대조 → 결론 변화 표시 | 판정 변경 | [`src/opdgrid/rescore.py:396–411`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L396-L411)<br>[`src/opdgrid/rescore.py:481–515`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/rescore.py#L481-L515) |
| 판정 대조 → 전체 보고서 | 대조 결과 | [`scripts/grid/run.sh:482–503`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L482-L503) |
| 전체 보고서 → 요약 보고서 | 요약본 | [`scripts/short_report.py:63–110`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/short_report.py#L63-L110) |

</details>
