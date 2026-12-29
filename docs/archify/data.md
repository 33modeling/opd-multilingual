# 데이터 · 학습 문항과 평가 문항의 분리

[그림 목차](README.md) · [파일별 색인](files.md) · [모델 학습 →](training.md)

같은 문제의 번역본을 어떻게 묶는지, 학습에 쓰는 문항과 평가에 쓰는 문항이 어디서 나뉘는지 확인한다.

![데이터 · 학습 문항과 평가 문항의 분리](images/data.svg)

[크게 보기](images/data.svg) · [Archify 원본](specs/data.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 다국어 문제 | 번역 문항과 영어 원문 | [`src/opdgrid/data.py:25–36`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L25-L36)<br>[`data/processed/manifest.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/data/processed/manifest.json) |
| 문항 식별자 | 시드별로 학습 풀 분할 | [`src/opdgrid/data.py:83–108`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L83-L108) |
| 수학과 Python | 수학 문제 · 테스트 코드 | [`src/opdgrid/data.py:25–36`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L25-L36)<br>[`mathcode/data/processed/manifest.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/mathcode/data/processed/manifest.json) |
| 개발 문항 S0 | 제외할 학습 문항 확인 | [`src/opdgrid/data.py:118–138`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L118-L138) |
| 지도 학습용 F | teacher가 만든 정답 검증 | [`src/opdgrid/grid.py:350–364`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L350-L364)<br>[`src/opdgrid/grid.py:3924–3956`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3924-L3956) |
| 후속 학습용 U | student가 풀이 생성 | [`src/opdgrid/grid.py:174–175`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L174-L175)<br>[`src/opdgrid/train.py:368–383`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L368-L383) |
| 평가 전용 문항 | MGSM · MSVAMP 등 | [`src/opdgrid/data.py:69–80`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L69-L80) |
| 공통 시작 모델 | 검증한 풀이로 SFT | [`src/opdgrid/grid.py:353–365`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L353-L365) |
| 고정 문항 채점 | 학습 전후 점수 비교 | [`src/opdgrid/grid.py:4261–4299`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4261-L4299)<br>[`src/opdgrid/measure.py:77–102`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/measure.py#L77-L102) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 다국어 문제 → 문항 식별자 | 같은 문제 ID | [`src/opdgrid/data.py:83–92`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L83-L92) |
| 수학과 Python → 문항 식별자 | 영문 중복 제외 | [`src/opdgrid/data.py:93–108`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L93-L108) |
| 문항 식별자 → 개발 문항 S0 | 개발용 | [`src/opdgrid/data.py:118–138`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L118-L138) |
| 문항 식별자 → 지도 학습용 F | 검증용 | [`src/opdgrid/data.py:83–108`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L83-L108)<br>[`src/opdgrid/grid.py:351–364`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L351-L364) |
| 문항 식별자 → 후속 학습용 U | 추가 학습용 | [`src/opdgrid/grid.py:174–175`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L174-L175)<br>[`src/opdgrid/data.py:83–108`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L83-L108) |
| 지도 학습용 F → 공통 시작 모델 | 검증 통과 | [`src/opdgrid/grid.py:350–365`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L350-L365) |
| 공통 시작 모델 → 고정 문항 채점 | 시작점 | [`src/opdgrid/grid.py:357–366`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L357-L366) |
| 후속 학습용 U → 고정 문항 채점 | 학습 후 | [`src/opdgrid/grid.py:4261–4299`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4261-L4299) |
| 평가 전용 문항 → 고정 문항 채점 | 별도 문제 | [`src/opdgrid/data.py:69–80`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/data.py#L69-L80)<br>[`src/opdgrid/grid.py:4292–4304`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4292-L4304) |

</details>
