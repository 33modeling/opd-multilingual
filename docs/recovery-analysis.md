# Recovery after answer-only training

These offline tools read existing data. They never register jobs, change a training queue, generate solutions or load model weights. Run them from the repository root. The original 64-question comparison and the shared multilingual comparison have different students, seeds and item sets.

## Reconstruct the 64-question comparison

```bash
python3 -B scripts/table3_recovery.py --runs "$OPD_WORK/runs-grid" > table3.json
python3 -B scripts/recovery_contrasts.py table3 table3.json
```

The first command checks the Bengali curves, parent identities, evaluation settings and row hashes against the training and evaluation records. It exits with status 1 after writing the diagnostics if the reference means or the seven common pairs cannot be reproduced. Check `published_checks`, `excluded`, the missing fields in each point and the two language denominators before using any results. The summary separates all available runs from pairs that contributed to both paths at update 25. The final comparison fixes the budget at 512 additional responses. Updates are not interchangeable with the number of problems when rewards are tied.

A is last-number accuracy, S requires the correct number on the answer line, J requires A and a language match in the same response, and J_strict requires S, a language match and no truncation. M counts letterless responses. T counts output terminated by the length cap. The original generator checks EOS before setting its explicit `truncated` flag. An exact-length output alone cannot establish T. Missing metrics are null. Four rollouts on each of 32 MGSM and 32 MSVAMP questions give 256 responses per point. Training rewards stay outside these denominators.

The second command compares S after 25 OPD updates to S at update zero for each model size. This exploratory analysis has four pairs per size. Even the smallest attainable one-sided exact sign-flip probability is 1/16. Its results cannot satisfy a 0.05 threshold when using the larger of the paired t and sign-flip probabilities.

## Shared multilingual student

```bash
python3 -B scripts/recovery_contrasts.py table2 "$OPD_WORK/runs-grid/analysis/v33-records.jsonl"
python3 -B scripts/prepare_recovery.py --cache "$CACHE" --download > selection.json
python3 -B scripts/prepare_recovery.py --cache "$CACHE" --runs "$OPD_WORK/runs-grid" > verified.json
```

Use a writable cache directory for CACHE. Only `--download` may fetch the two pinned training files. The table2 command consumes audited endpoint records for the original shared 1.7B model, eight seeds and eight languages. Non-English means are computed within seed before the paired interval. With A and J expressed as proportions, C = J/A is the conditional language match rate among correct answers. The two terms C_before × ΔA and A_after × ΔC sum to ΔJ. C is undefined when A is zero.

The selection command excludes the entire multilingual pool, the English GSM8K pool and matching evaluation texts before drawing Bengali problems by original ID. Each seed gets a distinct set of 25 problems in one order shared by continued SFT and OPD. The repetition controls use the first one or five of those same problems. The 32 update and 64 validation probes are separate. The 180 rating slots identify responses to sample regardless of correctness. Keep the mapping private. Re-randomize their order and use new private IDs before sending any blinded evaluation to raters.

The verification command requires both adapter files per seed, matching completion records, the parent training plan and matching SFT provenance. It stops on a missing, altered or unrelated checkpoint. Check the local evaluation hashes against the originals before training. A verified schedule still contains no new measurements.

## Prospective paired analysis

```bash
python3 -B scripts/recovery_contrasts.py e1 seed-means.json --design verified.json
```

Supply a JSON array with one record per seed. Required fields are `seed`, `unit` (mgsm-bn), `initial`, `rl`, `e1_sft` and `e1_opd`. The four arm objects each contain S, J_strict and r in percent, `responses` (800) and `eval_sha256` (the frozen evaluation item digest). The two reference arms carry `checkpoint` and `adapter_sha256`. Both new arms carry `parent` (the post-RLVR run ID) and `order` (all 25 original IDs attempted, including rejected teacher groups). Derive these fields from checked run records. This calculator operates on supplied summaries and cannot authenticate new training runs.

For the optional crossed bootstrap supply `item_diffs` in each seed record. Each key (`strict_joint_vs_sft`, `S_vs_parent`) maps original evaluation IDs mgsm:0 through mgsm:99 and msvamp:0 through msvamp:99 to integer success-count differences across the four generations. No matching by rollout number is assumed. The code checks the seed means, then resamples seeds and source questions independently 10,000 times, preserving both benchmark sizes. NumPy is needed for this sensitivity analysis.

The proposed joint criterion requires the two-sided 95% interval for OPD minus further SFT in J_strict to lie above zero. Strict accuracy versus the post-RLVR parent must have a one-sided 95% lower bound above −1 percentage point and the larger one-sided p-value below 0.05. The shifted sign-flip test assumes symmetric paired errors under the null. Require both criteria on the same complete eight-seed panel. Treat secondary outcomes as descriptive.
