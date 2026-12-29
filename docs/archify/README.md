# OPD 다국어 실험 구조도

[저장소](../../README.md) · [파일별 색인](files.md) · [그림 검증과 재생성](render.md) · [실험 진행 기록](../../PROGRESS.md)

**26개 실험 설계와 실행 경로를 그림 38장으로 정리했다.** 각 그림은 [코드 `756ed0a`](https://github.com/33modeling/opd-multilingual/tree/756ed0a5a982388d0e97ece421fcf5cfa98f9064)에서 정의한 실험을 보여 준다. 실제 완료 여부와 측정값은 해당 실행의 보고서에서 확인한다.

![OPD 다국어 실험 · 설정부터 보고서까지](images/overview.svg)

[크게 보기](images/overview.svg) · [Archify 원본](specs/overview.json)

<details>
<summary>구성 요소와 화살표별 소스 코드</summary>

| 구성 요소 | 역할 | 구현 위치 |
|---|---|---|
| 실험 실행 | scripts/run.sh | [`scripts/run.sh:8`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/run.sh#L8) |
| 작업 대기열 | 선행 작업과 GPU 수 | [`src/opdgrid/grid.py:342–365`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L342-L365)<br>[`src/opdgrid/grid.py:3408–3426`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3408-L3426) |
| 작업 배정 | 실행 권한과 디스크 확인 | [`src/opdgrid/grid.py:3700–3715`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3700-L3715)<br>[`src/opdgrid/grid.py:3823–3829`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3823-L3829) |
| 실험 설정 | 모델 · 언어 · 시드 | [`scripts/grid/run.sh:99–127`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L99-L127)<br>[`configs/grid.json`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/configs/grid.json) |
| 모델 학습 | SFT · OPD · RLVR | [`src/opdgrid/grid.py:4186–4214`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4186-L4214)<br>[`src/opdgrid/train.py:136–148`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/train.py#L136-L148) |
| 실행 보류 | 배정 실패 또는 공간 부족 | [`src/opdgrid/grid.py:3700–3715`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3700-L3715)<br>[`src/opdgrid/grid.py:3823–3829`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3823-L3829) |
| 실험 보고서 | 설계별 분석과 재채점 | [`scripts/grid/run.sh:482–503`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L482-L503) |
| 고정 문항 평가 | 정답 · 언어 · 출력 길이 | [`src/opdgrid/grid.py:4215–4258`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4215-L4258)<br>[`src/opdgrid/records.py:20–39`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L20-L39) |
| 평가 기록 | 응답 원문과 집계값 | [`src/opdgrid/grid.py:4312–4326`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4312-L4326)<br>[`src/opdgrid/records.py:88–98`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/records.py#L88-L98) |

| 연결 | 전달 내용 또는 조건 | 코드 근거 |
|---|---|---|
| 실험 실행 → 작업 대기열 | 큐 생성 | [`scripts/grid/run.sh:322`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L322)<br>[`src/opdgrid/grid.py:342–351`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L342-L351) |
| 실험 설정 → 작업 대기열 | 설정 병합 | [`scripts/grid/run.sh:99–127`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L99-L127)<br>[`src/opdgrid/grid.py:342–350`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L342-L350) |
| 작업 대기열 → 작업 배정 | 실행 가능 | [`src/opdgrid/grid.py:3700–3715`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3700-L3715) |
| 작업 배정 → 실행 보류 | 조건 미달 | [`src/opdgrid/grid.py:3700–3715`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3700-L3715)<br>[`src/opdgrid/grid.py:3823–3829`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3823-L3829) |
| 작업 배정 → 모델 학습 | 학습 작업 | [`src/opdgrid/grid.py:3849–3865`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L3849-L3865) |
| 모델 학습 → 고정 문항 평가 | 저장 모델 | [`src/opdgrid/grid.py:4215–4237`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4215-L4237) |
| 고정 문항 평가 → 평가 기록 | 결과 저장 | [`src/opdgrid/grid.py:4312–4326`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/src/opdgrid/grid.py#L4312-L4326) |
| 고정 문항 평가 → 실험 보고서 | 평가 집계 | [`scripts/grid/run.sh:482–503`](https://github.com/33modeling/opd-multilingual/blob/756ed0a5a982388d0e97ece421fcf5cfa98f9064/scripts/grid/run.sh#L482-L503) |

</details>

## 어디부터 읽을까

- 언어가 달라진 원인을 살펴보려면 [학습 순서](opd-v12.md), [보상과 초기 상태](opd-v21.md), [언어별 보상과 출력 한도](opd-v26.md)를 차례로 본다.
- 소량의 증류로 회복할 수 있는지 보려면 [문항 수와 증류 강도](opd-v27.md)에서 [효과의 지속성과 다른 언어로의 전이](opd-v28.md)로 이어진다.
- 풀이마다 teacher를 부를지 결정하는 [opd-v18](opd-v18.md)과 학습 단계를 나누는 [opd-v12](opd-v12.md)는 서로 다른 설계다.

**Student**는 학습하는 모델이고 **teacher**는 학습 신호를 제공하는 모델이다. SFT(지도 미세조정)는 준비된 답안으로 학습한다. OPD(온폴리시 증류)는 student가 생성한 풀이에 teacher가 부여한 토큰 확률을 사용한다. RLVR(검증 가능한 보상을 이용한 강화학습)은 채점기로 확인한 결과를 보상으로 쓴다.

## 실행 경로

| 구분 | 그림과 코드 |
|---|---|
| 학습과 평가 | [데이터 분할](data.md) · [모델 학습](training.md) · [정답과 풀이 언어](scoring.md) |
| 실행과 복구 | [작업 배정](scheduler.md) · [중단 후 재개](recovery.md) · [회귀 시험](checks.md) |
| 결과와 진행 상황 | [보고서와 재채점](reports.md) · [진행 기록](progress.md) |
| 기존 코드 | [기존 다국어 실험](mlopd.md) · [기존 수학·코드 실험](mcopd.md) |

## 모델 크기와 학습 비용

| 실험 | 연구 질문 |
|---|---|
| [opd-v3 · 모델 크기와 학습 방식](opd-v3.md) | 같은 수의 풀이를 생성할 때 student와 teacher의 크기에 따라 OPD와 RLVR의 정답률 차이가 달라지는가? |
| [opd-v4 · 증류 손실의 방향](opd-v4.md) | Teacher와 student의 확률 분포를 어느 방향으로 비교하느냐에 따라 학습이 달라지는가? |
| [opd-v5 · 증류와 강화학습의 동등성](opd-v5.md) | 15개 모델 조합 전체에서 역방향 증류와 RLVR의 평균 정답률은 1%포인트 이내로 비슷한가? |
| [opd-v6 · 풀이 수와 갱신 횟수](opd-v6.md) | 두 학습 방식의 비교 기준을 생성한 풀이 수에서 파라미터 갱신 횟수로 바꾸면 차이가 달라지는가? |
| [opd-v7 · 답 표시 줄과 학습 조건](opd-v7.md) | 정답을 지정한 줄에 써야 점수를 얻는 평가에서 출력 길이와 보상, 학습률이 성능에 어떤 영향을 주는가? |

## 풀이 언어와 학습 순서

| 실험 | 연구 질문 |
|---|---|
| [opd-v8 · 풀이 언어를 정하는 단계](opd-v8.md) | Student의 풀이 언어에는 SFT에 쓴 풀이와 증류 때 teacher가 받은 지시가 각각 어떤 영향을 미치는가? |
| [opd-v9 · 다른 모델과 언어에서 재검증](opd-v9.md) | Qwen3에서 비교한 증류와 RLVR의 차이가 OLMo에서도 나타나는가? |
| [opd-v10 · GPU 시간으로 맞춘 비교](opd-v10.md) | 증류에 사용한 GPU 시간만큼 RLVR을 학습시키면 정답률 차이는 얼마나 되는가? |
| [opd-v11 · 추론 모드와 소형 모델](opd-v11.md) | 추론 모드를 켜거나 더 작은 student를 선택했을 때도 증류와 RLVR의 차이가 나타나는가? |
| [opd-v12 · 두 학습 단계의 순서](opd-v12.md) | 정답 보상과 증류를 어떤 순서로 적용하느냐에 따라 풀이 언어와 답안 형식이 달라지는가? |
| [opd-v13 · 언어 변화와 답안 형식](opd-v13.md) | 생성 길이, 채점 규칙, teacher의 출력 특성 중 무엇이 두 방식의 차이와 관련되는가? |

## 새 과제와 채점 기준

| 실험 | 연구 질문 |
|---|---|
| [opd-v14 · 새 과제에서 학습법 비교](opd-v14.md) | 기존 과제에서 세운 학습법 선택 기준을 추가 언어와 수학·코드 과제에도 적용할 수 있는가? |
| [opd-v15 · 과제별 teacher와 학습 비용](opd-v15.md) | 과제에 맞춰 teacher를 추가 학습한 비용까지 포함하면 증류와 RLVR의 비교가 달라지는가? |
| [opd-v16 · 언어 보상과 학습 출발점](opd-v16.md) | 풀이 언어의 변화는 정답을 보상하는 방식과 RLVR 직전의 학습 상태에 따라 어떻게 달라지는가? |
| [opd-v17 · 출력 한도와 순서 효과](opd-v17.md) | 같은 모델이 더 길게 답할 수 있으면 두 학습 순서의 평가 차이도 바뀌는가? |
| [opd-v18 · 풀이별 teacher 호출](opd-v18.md) | 질문과 다른 언어로 쓴 풀이에만 teacher를 호출하면 전체 채점보다 적은 비용으로 학습할 수 있는가? |

## 다국어 및 모델 간 비교

| 실험 | 연구 질문 |
|---|---|
| [opd-v19 · 다른 언어와 모델에서의 순서](opd-v19.md) | Qwen3의 다른 언어와 OLMo에서도 먼저 증류한 효과와 사후 회복 정도가 같은가? |
| [opd-v20 · 다섯 언어의 유지와 회복](opd-v20.md) | 일본어·태국어·러시아어·프랑스어·스와힐리어에서는 학습 순서가 풀이 언어에 어떤 영향을 미치는가? |
| [opd-v21 · 학습 순서 차이의 원인](opd-v21.md) | 증류 직후의 상태와 학습에 쓴 풀이, 보상 규칙이 이후의 언어 사용에 각각 어떤 영향을 주는가? |
| [opd-v22 · 한 student에 여덟 언어](opd-v22.md) | 한 모델이 여덟 언어를 배울 때 teacher를 어떤 기준으로 나누는 것이 유리한가? |
| [opd-v23 · 여섯 모델 쌍의 학습 순서](opd-v23.md) | 언어 사용의 유지와 회복이 모델 계열을 바꿔도 재현되는가? |

## 언어 보상과 회복

| 실험 | 연구 질문 |
|---|---|
| [opd-v24 · 정답과 풀이 언어의 공동 보상](opd-v24.md) | 답이 맞아도 풀이 언어가 질문과 다르면 보상을 주지 않을 때, 정확도와 언어 사용이 함께 유지되는가? |
| [opd-v25 · 언어 보상의 강도와 기간](opd-v25.md) | 언어 보상 효과가 다른 언어와 긴 학습에서도 나타나며, 가중치를 점차 높이면 차이가 있는가? |
| [opd-v26 · 언어별 보상 차이와 출력 한도](opd-v26.md) | 벵골어와 독일어의 풀이 언어 변화에 언어별 보상 차이와 응답 길이 한도가 각각 얼마나 영향을 주는가? |
| [opd-v27 · 적은 문항으로 언어 회복](opd-v27.md) | 증류 강도를 어떻게 조절해야 적은 문항으로 정답률을 유지하면서 풀이 언어를 회복할 수 있는가? |
| [opd-v28 · 회복의 지속성과 언어 간 전이](opd-v28.md) | 증류로 회복한 풀이 언어가 이후 정답 보상 학습에서도 유지되며, 한 언어로 증류한 효과가 다른 언어로 전이되는가? |
