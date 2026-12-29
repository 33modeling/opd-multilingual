# mcopd: map from the design (math and code, v0.1.0) to the code

[실행 구조와 코드](../../../docs/archify/mcopd.md) · [전체 그림 목차](../../../docs/archify/README.md)

![수학과 Python · 기존 mcopd 실행 경로](../../../docs/archify/images/mcopd.svg)

| Design | What | Code |
|---|---|---|
| §2.1 | units T10 (6 math, 4 code), pinned sources (HF revision + parquet sha256), pools, E_t, HumanEval, dropped items, splits S0 128 / F 64 / U 128 | `util.T10`, `data.py` (`SOURCES`, `parse_all`, `assemble`, `third_party_imports`, `Dataset.splits`) |
| §2.1 | evaluation: 4 samples at temperature 1, max new tokens gsm8k 512 / MATH 768 / code 768, truncation recorded | `configs/default.json` `lengths`, `measure.evaluate`, `records.summarize` |
| §2.2 | math strict / lenient / c_box, Hendrycks is_equiv (+ `\text{}` unwrap, trailing period, numeric value equality; no sympy) | `scoring.score_math`, `scoring.is_equiv`, `scoring.strip_string` |
| §2.2 | code strict / lenient / c_doc, first fenced block, unfenced `def` fallback | `scoring.fenced_blocks`, `strict_code`, `lenient_code`, `code_c`, `score_responses` |
| §2.2 | sandboxed execution: temp folder, `python -I`, 10 s, RLIMIT_AS 1 GB, bwrap when it works, parallel workers, pytest or the `test_*` runner | `codeexec.Executor` |
| §2.2 | scorer gate: code references >= 0.98, math references >= 0.99 | `experiment.run_scorer` (task `s0/scorer`), `gates.scorer_gate` |
| §3 | student / teacher, LoRA q/v r4 a8, AdamW 1e-4, clip 1, handoff 32 x 8 over the units, OPD, GRPO with strict reward and dynamic sampling, SFT-continue | `configs/default.json`, `lora.py`, `runtime.py`, `train.py`, `experiment.build_plan`, `experiment.rl_candidates` |
| §3 | SFT target rule: first EOS-ended lenient-correct teacher sample; math answer line -> `#### <gold>`, code -> one ```` ```python ```` block | `targets.verified_target`, `rewrite_answer_line`, `rewrite_code` |
| §3, §4 | prompts: student (gsm8k verbatim from the English record, MATH, code with MBPP test line / KodCode signature), T-def, T-conv, T-priv, S0-b lines | `prompts.py` (`python -m mcopd prompts`) |
| §4 | symbols p_t, q_t, g_t, c^S_t, c^T_t, s(p), Acc_t, D_{t,s} | `gates.stage0_a`, `analysis.collect_grid` |
| §4 M0 | teacher shift on student prefixes: marker-token mass and KL(T-conv || T-def) at convention positions | `experiment.run_conv_shift` (task `shift/...`), `runtime.marker_mask` |
| §4 M1-M6, G-x | hypotheses | `analysis.verdict_M1a`, `verdict_M1b`, `verdict_M1c`, `verdict_M2a`, `verdict_M2b`, `m3_verdicts` (M3a, M3a-p, M3b, M3c), `verdict_M3d`, `verdict_M4`, `verdict_M5`, `washout_verdicts` (M6a, M6b), `cross_domain_record` |
| §4 M2 | convention positions: first 16 tokens, the `####` line, `\boxed{}` spans, ```` ``` ```` fence lines, docstrings and comments; masked OPD | `targets.segments`, `targets.CONVENTION_SEGMENTS`, `train.Unit.opd_step` (`opd_mask`) |
| §5 | blocks S0-a, S0-b, S0-c, S0-d, G, G-ref, G-x, I, K, A, W, X, B | `experiment.stage0_tasks`, `handoff_chain`, `stage0_gate_tasks`, `grid_tasks`, `washout_tasks`, `x_tasks` |
| §6 | gates and selection rules (file hashes recorded) | `gates.py` (pure rules), `experiment.gate_*` (inputs from files) |
| per-run records | truncation, convention marker and format rates of rollouts (also per quarter), RL group shares and zero-advantage updates, OPD loss, KL and token share per segment and at convention positions, teacher marker mass, collapse flag | `train.summarize_updates`, `train.Unit.opd_step` / `rl_step`, `measure.collapse_flag` |
| §7 | paired t, non-inferiority, MDE (noncentral t), Spearman permutation test, Holm, item bootstrap, mixed-model slope | `stats.py` |
| §7 | pre-registration draft | `configs/prereg-math-code.json` |
| §5 | queue, leases, status, resumable runs | `experiment.build_queue`, `run_queue`, `status`, `format_status`, `lease.py`, `scripts/h100/run.sh` |

Choices the design leaves open (also in the module docstrings):

- Training rollouts (OPD, RL) stop at 384 new tokens for gsm8k (English record) and 512 for MATH and code; evaluation,
  stage 0 and teacher targets use the design's 512 / 768 / 768. `max_context` is 4096 (KodCode prompts with the
  T-priv reference reach about 2,000 tokens).
- Code items whose reference solution or tests import modules outside the standard library are dropped like the
  items whose reference fails, so the data does not depend on the executing interpreter. KodCode test files without
  `from solution import ...` get `from solution import *` in front.
- Math scorer gate: for every stored math item, the mean of lenient(reference solution) and
  strict(reference solution + `#### <gold>`); MATH has no separate answer field, so the gold is the last `\boxed{}`
  of the reference solution and the gate checks the scorer's reading of it.
- M1 units: the top-2 p math units and the top-2 p code units; M4: the 4 lowest-p units of either domain; B (M2b):
  the first math and the first code unit of M1. M2b's non-inferiority value is c(handoff) - c(masked OPD under
  T-conv), margin 3 points.
- M6: arm W = every handoff unit, arm N = the math handoff units, RL on gsm8k U, code evaluation on mbpp and
  kc-leetcode (accuracy for M6a, the closed ```` ```python ```` block rate for M6b).
- G-x: every grid run of the four base seeds is also evaluated on the other domain (math runs on mbpp and HumanEval,
  code runs on gsm8k); mbpp runs are also evaluated on HumanEval.

Conventions kept from the English code (continual-pair-opd, read only) and the multilingual study: `stable_seed`
(sha256 of ":"-joined parts, first 8 hex digits), the English gsm8k pool draw (pool_seed 20261102, 1024 items), the
gsm8k student prompt, token-mean SFT loss, GRPO advantages (r - mean) / (std + 1e-4), mean-token policy-gradient
loss, mean-position forward KL, RL dynamic sampling (up to 8 problems, stride 37).
