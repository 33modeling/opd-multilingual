# opd-multilingual (OPD 다국어 논문): 실험 현황 기록

`python3 scripts/progress.py update`가 쓰는 파일이다. 손으로 고치지 않는다.

## 지금까지

- **작업 38,380개 중 25,151개 완료, 13,229개 남음, 실패 4개**
- 학습·평가 묶음으로 세면 실험 13,918개 중 9,790개 완료, 4,128개 남음
- 완료 수의 근거: 2026-12-28 21:51 KST 클러스터 report(LEFT 48 of 25,199 · DONE 25,151 · FAILED 4, 남은 48개는 모두 v18), 코드 `1826d46`. 그 뒤에 끝난 작업은 여기에 없다.
- 그 보고서 뒤에 추가된 작업: 13,181개 (v24, v25, v22, v23, v26, v27, v28)
- 세는 단위: 작업 1개 = 큐의 작업 하나(학습, 평가, 준비를 따로 셈). `status --full`과 보고서의 숫자와 같다. `status` 짧은 화면은 학습과 그 평가를 묶은 실험으로 센다.
- 마지막 갱신: 2026-12-30 00:01 KST

## 현황을 답할 때

1. 클러스터 노드에서는 `bash scripts/run.sh status`를 실행하고 `runs-grid/progress/LIVE.md`를 읽는다. 그 숫자가 이 파일보다 우선한다.
2. PC에서는 이 파일을 읽고, 완료 수의 근거 시각을 함께 말한다.
3. `?`와 `확인 안 됨`은 0이 아니다. 모르는 값은 모른다고 말한다.

## 막힌 작업과 할 일

- v18/1.7b/4b/s87/rl: STOPPED: v18 incompatible handoff: handoff/1.7b/s87
- v18/1.7b/4b/s97/rl: STOPPED: v18 incompatible handoff: handoff/1.7b/s97
- v18/1.7b/4b/s117/rl: STOPPED: v18 incompatible handoff: handoff/1.7b/s117
- v18/1.7b/4b/s127/rl: STOPPED: v18 incompatible handoff: handoff/1.7b/s127
- v18의 멈춤 원인은 `27d9836`(12-28 23:27)에서 고쳤다. 새 코드로 신규 노드에서 `bash scripts/run.sh`를 시작하면 멈춘 4개와 이를 기다리는 v18 작업이 스스로 다시 시작된다. 고친 코드의 클러스터 실행 결과는 아직 없다.

## 묶음별

| 묶음 | 내용 | 완료/전체 | 남음 | 실행 중 | 실패 | 실험(학습·평가 묶음) | 상태 |
|---|---|---:|---:|---:|---:|---:|---|
| v3 | 크기 비교: 학생 5종과 교사, OPD와 RLVR | 2,576/2,576 | 0 | 0 | 0 | 780/780 | 완료 |
| v4 | reverse KL, LoRA r32, 학습률 확인 | 1,008/1,008 | 0 | 0 | 0 | 396/396 | 완료 |
| v5 | 나머지 13칸의 reverse KL | 936/936 | 0 | 0 | 0 | 468/468 | 완료 |
| v6 | RLVR 128 업데이트, 새 시드 재현, 응답 2,048개 | 2,464/2,464 | 0 | 0 | 0 | 756/756 | 완료 |
| v7 | 응답 길이, 보상 항, 학습률 선택 | 1,664/1,664 | 0 | 0 | 0 | 468/468 | 완료 |
| v8 | 풀이 언어를 정하는 단계 | 400/400 | 0 | 0 | 0 | 108/108 | 완료 |
| v9 | OLMo 3, 새 시드, 태국어·스와힐리어 | 2,057/2,057 | 0 | 0 | 0 | 560/560 | 완료 |
| v10 | 같은 GPU 시간의 RLVR와 OPD | 540/540 | 0 | 0 | 0 | 180/180 | 완료 |
| v11 | thinking 모드, 0.6B 새 시드, Qwen2.5 | 1,760/1,760 | 0 | 0 | 0 | 528/528 | 완료 |
| v12 | 두 단계 학습의 순서(OPD와 RLVR) | 936/936 | 0 | 0 | 0 | 288/288 | 완료 |
| v13 | 원인: 교사, 디코딩, 보상, 길이 제한 | 1,332/1,332 | 0 | 0 | 0 | 764/764 | 완료 |
| v14 | 학습에 쓰지 않은 9개 과제에서 검증 | 3,926/3,926 | 0 | 0 | 0 | 1,754/1,754 | 완료 |
| v15 | 과제별로 학습한 교사, 채점과 설정 점검 | 2,202/2,202 | 0 | 0 | 0 | 1,138/1,138 | 완료 |
| v16 | 언어 확인 보상, 긴 평가, 새 시드 확인 | 660/660 | 0 | 0 | 0 | 304/304 | 완료 |
| v17 | 두 순서의 2,048토큰 재평가 | 32/32 | 0 | 0 | 0 | 32/32 | 완료 |
| v18 | 언어가 벗어날 때만 교정하는 선택적 증류 | 0/48 | 48 | 0 | 4 | 0/48 | 실패 4개 |
| v19 | 두 순서: 중국어·스페인어, OLMo 벵골어 | 224/224 | 0 | 0 | 0 | 112/112 | 완료 |
| v20 | 두 순서: 일본어·태국어·러시아어·프랑스어·스와힐리어 | 624/624 | 0 | 0 | 0 | 288/288 | 완료 |
| v21 | 순서 결과의 원인을 가르는 실험 | 1,810/1,810 | 0 | 0 | 0 | 866/866 | 완료 |
| v24 | 정답과 풀이 언어를 함께 보는 보상: OLMo 3와 Qwen3, 벵골어 | 0/264 | 264 | 0 | 0 | 0/48 | 보고 뒤 추가 |
| v25 | 부록 보강: 중국어·스페인어, 단계적 언어 보상, 2,048응답 | 0/376 | 376 | 0 | 0 | 0/88 | 보고 뒤 추가 |
| v22 | 학생 하나로 8개 언어: 멀티티처, GRPO와 RLOO, 언어군별 어댑터 | 0/2,168 | 2,168 | 0 | 0 | 0/320 | 보고 뒤 추가 |
| v23 | 두 순서: 모델 6종 추가(OLMo 3, Gemma 4, Llama 3, Qwen2.5, Granite 4.1, Qwen3 8B) × 9개 언어 | 0/4,405 | 4,405 | 0 | 0 | 0/1,688 | 보고 뒤 추가 |
| v26 | 벵골어·독일어 풀이 비율과 언어별 보상 차이, 출력 한도 | 0/576 | 576 | 0 | 0 | 0/192 | 보고 뒤 추가 |
| v27 | 벵골어·스와힐리어·러시아어·독일어 소량 증류 강도와 언어 회복 | 0/3,392 | 3,392 | 0 | 0 | 0/832 | 보고 뒤 추가 |
| v28 | 소량 증류 후 재학습과 언어 간 전이, 문항별 회복과 외부 평가 | 0/2,000 | 2,000 | 0 | 0 | 0/912 | 보고 뒤 추가 |

## 끝나지 않은 단계 33개

| 단계 | 이름 | 완료/전체 | 남음 | 실패 |
|---|---|---:|---:|---:|
| `v18` | v18 language selection | 0/48 | 48 | 4 |
| `v24-olmo` | v24 language reward, OLMo | 0/32 | 32 | 0 |
| `v24-qwen` | v24 language reward, Qwen3 | 0/64 | 64 | 0 |
| `v24-curve` | v24 curves | 0/88 | 88 | 0 |
| `v24-long` | v24 2048 tokens | 0/80 | 80 | 0 |
| `v25-languages` | v25 zh, es | 0/64 | 64 | 0 |
| `v25-schedule` | v25 scheduled reward | 0/96 | 96 | 0 |
| `v25-long` | v25 2048 responses | 0/32 | 32 | 0 |
| `v25-retain` | v25 2048 resp., OLMo | 0/16 | 16 | 0 |
| `v25-curve` | v25 curves | 0/168 | 168 | 0 |
| `v22-start` | v22 starts | 0/96 | 96 | 0 |
| `v22-teacher` | v22 language teachers | 0/392 | 392 | 0 |
| `v22-algorithm` | v22 GRPO and RLOO | 0/288 | 288 | 0 |
| `v22-opd` | v22 teachers, OPD, RL | 0/960 | 960 | 0 |
| `v22-adapters` | v22 adapters | 0/432 | 432 | 0 |
| `v23-setup` | v23 teachers and SFT | 0/445 | 445 | 0 |
| `v23-olmo3-7b` | v23 OLMo 3 7B | 0/648 | 648 | 0 |
| `v23-long` | v23 2048-token evals | 0/192 | 192 | 0 |
| `v23-gemma4-e4b` | v23 Gemma 4 E4B | 0/648 | 648 | 0 |
| `v23-llama3-3b` | v23 Llama 3.2 3B | 0/648 | 648 | 0 |
| `v23-qwen2.5-1.5b` | v23 Qwen2.5 1.5B | 0/648 | 648 | 0 |
| `v23-granite4-3b` | v23 Granite 4.1 3B | 0/648 | 648 | 0 |
| `v23-qwen3-8b` | v23 Qwen3 8B | 0/528 | 528 | 0 |
| `v26-credit` | v26 bn/de credit | 0/384 | 384 | 0 |
| `v26-curve` | v26 curves | 0/192 | 192 | 0 |
| `v27-control` | v27 SFT dev and prompt | 0/128 | 128 | 0 |
| `v27-strength` | v27 OPD strength | 0/2,432 | 2,432 | 0 |
| `v27-curve` | v27 development curves | 0/832 | 832 | 0 |
| `v28-resume` | v28 RLVR after OPD | 0/768 | 768 | 0 |
| `v28-curve` | v28 fixed evaluations | 0/544 | 544 | 0 |
| `v28-external` | v28 Indic-MATH | 0/80 | 80 | 0 |
| `v28-anchor` | v28 single-language OPD | 0/320 | 320 | 0 |
| `v28-transfer` | v28 transfer | 0/288 | 288 | 0 |

## push 기록 (최근 15개, 전체는 `docs/progress/history.jsonl`)

| 시각 | 계획 | 완료 | 남음 | 실패 | 계획 변화 | 바꾼 내용 |
|---|---:|---:|---:|---:|---|---|
| 2026-12-30 00:01 KST | 38,380 | 25,151 | 13,229 | 4 | 없음 | 노드 종료 복구 보강. 완료 기록과 파일을 대조하고 저장소 오류와 인수 경합에서 기록을 보호한다. CPU에서 교차 종료와 3회 종료 뒤 최종 가중치와 이력 일치를 확인했다. 실제 H100 결과는 새로 측정하지 않았다. |
| 2026-12-29 22:52 KST | 38,380 | 25,151 | 13,229 | 4 | 없음 | opd-v18 교사 답변 중간 저장 및 재개 확인. 이전 실행 시간이 누락되면 합계는 미측정. 새 H100 결과 없음. |
| 2026-12-29 22:44 KST | 38,380 | 25,151 | 13,229 | 4 | 없음 | H100 노드 중단 시 학습·평가 복원 검증, 작업자 실패와 미완료 구분, 현황·빈 보고서 보완. CPU 시험이며 새로운 클러스터 측정은 없음. |
| 2026-12-29 22:38 KST | 38,380 | 25,151 | 13,229 | 4 | 없음 | Archify 구조도 38개와 실험별 비교 조건, 소스 파일 색인 추가. 실험 설정 변경 없음. |
| 2026-12-29 21:56 KST | 38,380 | 25,151 | 13,229 | 4 | 없음 | run.sh header: only the commands in use |
| 2026-12-29 21:34 KST | 38,380 | 25,151 | 13,229 | 4 | v28 +2,000 | opd-v28 소량 증류 후 언어 유지와 전이, 문항별 분석과 외부 평가 추가. 학습 544개와 평가 1,456개를 등록하고 CPU에서 검증함. 클러스터 완료 수는 기존 보고서 기준. |
| 2026-12-29 19:47 KST | 36,380 | 25,151 | 11,229 | 4 | 없음 | AGENTS.md lists tasks to try with a local model on a new computer |
| 2026-12-29 19:20 KST | 36,380 | 25,151 | 11,229 | 4 | 없음 | AGENTS.md에 v26, v27 설명과 코드 위치 추가 |
| 2026-12-29 13:31 KST | 36,380 | 25,151 | 11,229 | 4 | v27 +3,392 | opd-v27에 벵골어·스와힐리어·러시아어·독일어의 언어 회복 실험을 등록했다. 증류 강도 5조건과 2·4·8·16·25문항을 비교한다. 학습 832건, 평가 2,560건이다. CPU 및 현황·기록 검사 53건을 통과했고 실모델 결과는 미확인이다. |
| 2026-12-29 12:04 KST | 32,988 | 25,151 | 7,837 | 4 | v26 +576 | opd-v26에서 같은 문제를 같은 순서로 풀며 벵골어·독일어의 풀이 언어 변화와 보상 차이, 512·2048토큰 한도를 비교한다. 학습 192건과 평가 384건을 추가했다. CPU에서 저장·재개와 기록 검증을 마쳤고 실제 모델 결과는 미확인이다. |
| 2026-12-29 08:38 KST | 32,412 | 25,151 | 7,261 | 4 | 없음 | run.sh: the second scoring of older code is replaced too; a start on some GPUs leaves workers on the others alone |
| 2026-12-29 08:36 KST | 32,412 | 25,151 | 7,261 | 4 | v25 +376 | Added v25 (376 tasks, 88 training runs, after v24): supplement on Chinese and Spanish, a scheduled language reward and 2,048 responses. A start of run.sh replaces workers that still run older code |
| 2026-12-29 08:12 KST | 32,036 | 25,151 | 6,885 | 4 | v23 +4,405 | v23 추가: 두 학습 순서를 모델 6종(OLMo 3 7B, Gemma 4 E4B, Llama 3.2 3B, Qwen2.5 1.5B, Granite 4.1 3B, Qwen3 8B) × 9개 언어로 확대 |
| 2026-12-29 08:01 KST | 27,631 | 25,151 | 2,480 | 4 | v24 +264 | Added v24 (264 tasks, 48 training runs, before v22): RLVR reward for a right answer in the question language, OLMo 3 and Qwen3 on Bengali. A start of run.sh now tries STOPPED tasks again by itself |
| 2026-12-29 00:29 KST | 27,367 | 25,151 | 2,216 | 4 | 없음 | Five defects fixed: v18 seeds after a code or GPU change, v18 evaluation batch, blank and miscounted status rows, unequal teacher rollouts per language, evaluation time after a resume. No experiment added |
