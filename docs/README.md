# 문서 목록

일은 [AGENTS.md](../AGENTS.md)로 시작한다. 여기는 더 찾아볼 것이 있을 때 쓴다. 코드와 사전 등록 파일이 문서 경로를 적어 두었으므로 문서를 옮기거나 이름을 바꾸지 않는다.

| 필요한 것 | 문서 |
|---|---|
| 상태 화면의 모든 줄, 오류별 조치, 오래 지켜보기, 고칠 파일과 시험 | [OPERATOR.md](OPERATOR.md) |
| 진행 기록 | [PROGRESS.md](../PROGRESS.md) |
| 노드가 꺼졌을 때 복구 점검 (2026-12-29) | [node-recovery-2026-12-29.md](node-recovery-2026-12-29.md) |
| 실험별 그림 | [archify/README.md](archify/README.md) |
| 코드 구조 | [code-atlas.md](code-atlas.md) |
| opd-v28 검증 기록 | [v28-validation.md](v28-validation.md) |

`docs/DESIGN-v*.md`라고 적힌 설계 문서는 원고 저장소 `33modeling/opd-multilingual-acl2027`의 `docs/`에 있다.

## 실험 설계

Design v4 (`docs/DESIGN-v4-reverse-kl-2026-11-30.md`, registered in `configs/prereg-v4.json`, tag `prereg-v4`): reverse-KL OPD (Thinking Machines sampled-token and full-vocabulary), LoRA r32 on every linear layer, a learning-rate check and a 128-response learning curve in the 1.7B and 8B x 30B-A3B cells, against the v3 forward-KL OPD and RL runs. H100: the plain `bash scripts/run.sh` runs it with the grid (models checked before any GPU work), `run.sh status`, `run.sh report`; analysis `python -m opdgrid --config configs/grid.json,configs/v4.json v4`.

Design v5 (`docs/DESIGN-v5-reverse-kl-all-cells-2026-12-01.md`, `configs/prereg-v5.json`, tag `prereg-v5`): the sampled-token reverse KL in the other 13 T-def cells of the grid, so all 15 cells have it; registered equivalence test with RL (margin 1 pp) and size slopes. Same plain commands (`run.sh`, `run.sh status`, `run.sh report`); analysis `python -m opdgrid --config configs/grid.json,configs/v4.json,configs/v5.json v5`.

Design v6 (`docs/DESIGN-v6-budget-replication-2026-12-03.md`, `configs/prereg-v6.json`, tag `prereg-v6`): GRPO with as many gradient updates as OPD (128), a confirmatory replication of reverse-KL OPD vs equal-budget RL on four new seeds for students of 1.7B or more (lenient and strict), and 2048-response learning curves in two cells. Every v6 run keeps its adapter every 25 updates and a fixed held-out subset is evaluated at each; `bash scripts/run.sh records` exports `runs-grid/analysis/v6-records.jsonl` (training-batch and held-out series kept apart, unmeasured points marked missing) and verifies it. Same plain commands; analysis `python -m opdgrid --config configs/grid.json,configs/v4.json,configs/v5.json,configs/v6.json v6`.

Design v7 (`docs/DESIGN-v7-followup-2026-12-03.md`, `configs/prereg-v7.json`, tag `prereg-v7`): what v6 leaves open about the strict (answer-line) gap of reverse-KL OPD, with strict pass@1 as the primary metric. F1: rollout cap raised to the evaluation cap (1024 for number_theory and algebra, 768 for mgsm-bn) for both reverse-KL OPD and RL in 4B x 8B (8 seeds; the seed 501-531 controls are v6's) and, measured only, 0.6B x 1.7B. K1 tests the change in the OPD - RL gap on seeds 501-531 only (the cell was chosen from the v5 result at seeds 87-127, so those 512-token controls may be low by chance); the 8-seed value is reported as measured. F2: reverse KL plus the group-normalised strict reward advantage at a fixed weight w = 1 (`rkl_sample_rew`) in the three cells where v5 OPD was more than 2 pp below RL under strict scoring (K2 against RL with the same 512 responses, K5 against reverse KL, K8 against v6's 128-update RL `rl+u128`). F4: learning rate {3e-5, 1e-4, 3e-4} picked per method on the fixed S0 split at seeds 87/97 (CPU task `v7/select/...`), then tested on v6's new seeds 501-531 (K3). Holm over K1-K3, and separately over K4-K8. The v3-v6 queue, plans and analyses are checked against the `prereg-v6` code by a fingerprint in `configs/prereg-v7.json` (test `test_v7_keeps_v6_registration`). 1,664 tasks (F1 216, F2 324, F4 1,124), about 340 GPU-hours by the v5 measured/planned ratio. Every v7 run keeps adapters every 25 updates with a held-out curve; `run.sh records` also exports `runs-grid/analysis/v7-records.jsonl`. Same plain commands (v7 tasks run after v6); analysis `python -m opdgrid --config configs/grid.json,configs/v4.json,configs/v5.json,configs/v6.json,configs/v7.json v7`.

Designs v8 to v15 are listed in [OPERATOR.md](OPERATOR.md) (section 1) and registered in `configs/prereg-v8.json` to `prereg-v15.json`.

Design v16 (`configs/v16.json`, registered in `configs/prereg-v16.json`): four gaps on the grid seeds and one confirmation on new seeds, each its own Holm family. RLVR on mgsm-bn whose reward is 1 only for a strict-correct response with its reasoning in Bengali (`rl+lang`, reward `strict+lang`), against the finished grid RLVR and reverse-KL runs; the grid end points of mgsm-bn evaluated again with a 2048-token limit (`.../max2048`, evaluations only); seven code properties read from stored evaluation responses of reverse-KL OPD and RLVR on four code units (no task); and RLVR started from forward-KL OPD, from reverse-KL OPD with the 8B teacher, from a second SFT stage on all units, from a second SFT stage on the run's own unit alone and run for 2048 responses, to see what protects the reasoning language (`rl+after-fkl`, `rl+after-rkl_sample-8b`, `rl+after-sft2`, `rl+after-sft2u`, `rl+r2048`). A fifth family is the registered confirmation of the order contrast at seeds 581-651 (1.7B and 4B on mgsm-bn and mgsm-de: RLVR, reverse-KL OPD, RLVR after OPD and OPD after RLVR from the handoffs of the v14 seed setup). Same plain commands; the v16 tasks run after v13 and before v14, and `report` prints the v16 analysis and records.

[v19](v19.md) repeats both training orders on Chinese and Spanish and with OLMo 3 on Bengali; it is in the default queue.

[v20](v20.md) repeats them on Japanese, Thai, Russian, French and Swahili; it is in the default queue after v19.

[v21](v21.md) tests the explanations of the order result (new seeds, content of the first stage, matched starts, one-update probes, instructions, reward rules, longer training, cost); it is in the default queue after v20.

[v24](v24.md) rewards RLVR for a right answer written in the question language, with OLMo 3 and Qwen3 on Bengali; it runs before v22.

[v25](v25.md) supplements v24 with Chinese and Spanish, a scheduled language reward and 2,048 responses.

[v22](v22.md) trains one student on eight languages and compares one teacher with group and language teachers, GRPO with RLOO, and shared with routed adapters; it is in the default queue after v21.
[v23](v23.md) runs both training orders with six more model pairs (OLMo 3, Gemma 4, Llama 3, Qwen2.5, Granite 4.1, Qwen3 8B) on the same nine languages and seeds; it is in the default queue after v22.

[v26](v26.md) tests why Bengali use declines more than German during answer-only RLVR. It holds problem order fixed and varies the language component of the training signal and the rollout token cap.

[v27](v27.md) compares weak, medium, full, rising and falling teacher weights after answer-only RLVR. It uses 2, 4, 8, 16 or 25 questions in Bengali, Swahili, Russian and German. Each update retains its adapter and separate training and development measurements.

[opd-v28](v28.md) tests whether language recovery lasts after RLVR resumes and whether OPD in one language transfers to others. It adds paired response diagnostics and a separate Bengali math evaluation.

[opd-v29](v29.md) measures how an explicit language instruction changes Bengali and German use before and after answer-only RLVR. It adds 32 SFT evaluations and reuses the other three conditions.

[opd-v36](v36.md) compares transfer to Bengali from four OPD languages with equal loss token counts and follows 100 more RLVR updates.

[opd-v40](v40.md) adds reading comprehension and nine more test languages, and compares OPD with other ways to recover the question language.

[opd-v39](v39.md) adds Gemma 4, Granite 4.1 and Qwen2.5 to the shared eight-language RLVR and runs Python tests on all ten shared students.

[opd-v38](v38.md) measures the Bengali curve in Figure 1B at every update from 0 through 25 in a separate replay.

[opd-v37](v37.md) ranks five OPD languages on ten targets with separate direct controls.

[opd-v35](v35.md) asks whether OPD on 1, 2 or 4 English problems restores eight languages, and whether one repeated problem does as well.

[opd-v34](v34.md) gives each of five language groups one anchor (English, Spanish, Russian, Urdu, Telugu) and tests ten related languages on four students.

[opd-v33](v33.md) repeats the shared eight-language RLVR comparison on six more students and re-scores joint success at four cutoffs.

[opd-v32](v32.md) repeats opd-v30 on French, Japanese and Thai, which completes the nine languages.

[opd-v31](v31.md) asks whether OPD in English, Spanish, Chinese and Japanese restores German, French, Thai and Bengali.

[opd-v30](v30.md) asks how many OPD problems restore Chinese and Spanish after answer-only RLVR, whether OPD in English alone does it, and whether the result survives 100 more RLVR updates.

The [v17 follow-up](v17.md) adds optional controls for language, answer accuracy and token limits. Its order stage (32 evaluations of finished checkpoints at 2,048 tokens, no training, registered in `configs/prereg-v17-order.json`) is part of the default queue, `status` and `report`. The full stage is not.
