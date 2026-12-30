"""Read-only, post-hoc Table 3 audit. Run with --runs /path/to/runs-grid.

Uses the original Bengali held-out rows only. Never loads weights, runs inference,
writes to the queue, or substitutes the final full evaluation for a missing point.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opdgrid import receipt
from opdgrid.grid import tag, v12_run_id, v12_runs
from opdgrid.records import read_rows
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json

SETS = ("mgsm", "msvamp")
UNIT = "mgsm-bn"
ARMS = ("rl>rkl", "rl>rl")
KEYS = ("r", "A", "S", "J", "J_strict", "T", "M", "mean_tokens")
ITEMS = {s: [f"{s}:{i}" for i in range(32)] for s in SETS}
FINISH = {"length": 1, "max_tokens": 1, "stop": 0, "eos": 0}
ERRORS = (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, AttributeError, zlib.error)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def metrics(rows):
    # Equal numbers of samples per item and items per set make the response
    # average identical to the item-then-set average, except for r.
    expected = {(s, i, k) for s in SETS for i in ITEMS[s] for k in range(4)}
    sums = {key: [] for key in KEYS if key != "r"}
    ratios = {s: [] for s in SETS}
    by_item = {item: [] for items in ITEMS.values() for item in items}
    for row in rows:
        key = row["set"], row["id"], row["sample"]
        require(row["unit"] == UNIT and key in expected, "wrong item, sample or duplicate")
        expected.remove(key)
        a, s = row.get("lenient"), row.get("strict")
        require(a in (0, 1, None) and s in (0, 1, None), "invalid score")
        r = row["r"]  # an explicit null means no letters; absent is not a measurement
        if r is not None:
            require(0 <= r <= 1, "invalid r")
            ratios[row["set"]].append(r)
            by_item[row["id"]].append(r)
        match = r is not None and r >= .5
        # The original runtime (71681b1) records truncated directly. It tests
        # EOS first, then the length limit. Never reconstruct it from tokens.
        flag = row.get("truncated")
        require(flag in (0, 1, None), "invalid truncation flag")
        length = FINISH.get(row.get("finish_reason"))
        if length is not None and flag is not None:
            require(flag == length, "contradictory termination fields")
        if row.get("finish_reason") is None:
            length = flag
        tokens = row.get("tokens")
        require(tokens is None or type(tokens) is int and tokens >= 0, "invalid tokens")
        sums["M"].append(r is None)
        sums["A"].append(a)
        sums["S"].append(s)
        sums["J"].append(None if a is None else bool(a and match))
        sums["T"].append(length)
        sums["J_strict"].append(None if length is None or s is None else bool(s and match and not length))
        sums["mean_tokens"].append(tokens)
    require(not expected, "incomplete 64 x 4 evaluation")
    out = {k: (None if None in v else fmean(v) * (1 if k == "mean_tokens" else 100))
           for k, v in sums.items()}
    # Mirror grid.rows_language: omit letterless responses within each set.
    means = [fmean(v) for v in ratios.values() if v]
    out["r"] = 100 * fmean(means) if means else None
    item_means = [[fmean(by_item[i]) for i in ITEMS[s] if by_item[i]] for s in SETS]
    out["r_item_weighted"] = 100 * fmean(map(fmean, item_means)) if all(item_means) else None
    out["valid_letters"] = {k: len(v) for k, v in ratios.items()}
    out["responses"] = len(rows)
    out["missing"] = {k: v.count(None) for k, v in sums.items() if None in v}
    return out


def complete(base, task):
    c = receipt.read_complete(base / task, task)
    require(c and not c.get("skipped"), f"missing or invalid {task}/COMPLETE.json")
    return c


def point(folder, run, k, policy, pt):
    name = f"curve-u{k}"
    meta = read_json(folder / (name + ".json"))
    path = folder / (name + ".rows.jsonl.gz")
    require(policy and meta["policy_hash"] == policy and meta["adapter_task"] == run
            and meta["task"] == run + "/curve" and meta["unit"] == UNIT
            and meta["update"] == pt["update"] == k, "checkpoint mismatch")
    require(meta["eval_seed"] == 20261201 and meta["max_new_tokens"] == 768
            and meta["samples"] == 4 and pt["items"] == 64 and pt["responses"] == 256,
            "unexpected evaluation settings")
    # v12 saved this digest in the curve marker before per-point summaries gained it.
    digest = sha256_file(path)
    require(digest == pt["rows_sha256"] == meta.get("rows_sha256", digest), "row digest mismatch")
    raw = read_rows(path)
    result = metrics(raw)
    for metric, score in (("r", pt["language"]["r"]), ("A", pt.get("acc")), ("S", pt.get("strict_acc"))):
        if result[metric] is not None and score is not None:
            require(math.isclose(result[metric], score * 100, abs_tol=1e-8), f"{metric} mismatch")
    result.update(update=k, policy_hash=policy, rows_sha256=pt["rows_sha256"])
    # Pair only identical sampled starts. Ignore gzip header timestamps.
    result["sample_hash"] = sha256_json(sorted(raw, key=lambda x: (x["id"], x["sample"])))
    return result


def inspect(base, spec):
    run, parent = v12_run_id(spec), spec["start"]
    start = complete(base, parent)
    tr = complete(base, run)
    cv = complete(base, run + "/curve")
    plan = read_json(base / run / "plan.json")
    require(sha256_json(plan) == tr["plan_hash"] and plan["student"] == spec["student"]
            and plan["seed"] == spec["seed"] and plan["kind"] == spec["method"]
            and plan["teacher"] == spec["teacher"] and plan.get("objective") == spec["objective"],
            "wrong training plan")
    require(plan["start"]["task"] == parent and plan["start"]["sha256"] == start["adapter_sha256"]
            and tr["start_policy_hash"] == start["final_policy_hash"], "wrong stage-1 checkpoint")
    end = tr["updates"]
    require(type(end) is int and 0 < end <= 128 and (spec["method"] == "rl" or end == 128),
            "unexpected step count")
    require(cv["series"] == "heldout_eval" and cv["items"] == 64 and cv["samples"] == 4
            and cv["updates"] == end and tr["responses"] == 512 and end == max(map(int, cv["points"])),
            "invalid curve or response budget")
    order = [step["item"] for step in plan["steps"]]
    require(len(order) == 128 and len(set(order)) == 128 and
            all(step["unit"] == UNIT for step in plan["steps"]), "unexpected training split")
    result = dict(run=run, parent=parent, parent_sha256=start["adapter_sha256"],
                  training_order_sha256=sha256_json(order),
                  updates=end, points={}, missing={})
    history = base / run / "updates.jsonl"
    updates = read_jsonl(history) if history.exists() else None
    if updates is not None:
        result["history_sha256"] = sha256_json(updates)
        result["history_digest_recorded"] = "history_sha256" in tr
        if "history_sha256" in tr:
            require(result["history_sha256"] == tr["history_sha256"], "history digest mismatch")
        require(len(updates) == end and all(u["step"] == i and u["unit"] == UNIT
                                            for i, u in enumerate(updates))
                and sum(u["responses"] for u in updates) == 512, "wrong update history")
    for k in sorted({0, 25, 50, end}):
        pt = cv["points"].get(str(k))
        if not pt:
            result["missing"][str(k)] = "run ended earlier" if k > end else "no recorded curve point"
            continue
        try:
            policy = (start["final_policy_hash"] if k == 0 else tr["final_policy_hash"] if k == end
                      else tr["update_snapshots"][str(k)]["policy_hash"])
            row = point(base / run / "curve", run, k, policy, pt)
            row.update(distinct_problems=0 if k == 0 else None,
                       generated_responses=512 if k == end else 0 if k == 0 else None)
            if updates is not None:
                rows = updates[:k]
                trials = [trial for u in rows for trial in u.get("tries", [u])]
                if spec["method"] == "opd":
                    require([u["item"] for u in rows] == order[:k] and
                            all(u["responses"] == 4 for u in rows), "wrong OPD problem sequence")
                row.update(distinct_problems=len({x["item"] for x in trials}),
                           generated_responses=sum(u["responses"] for u in rows))
            result["points"][str(k)] = row
        except ERRORS as exc:
            result["missing"][str(k)] = str(exc)
    return result


def average(points):
    values = {}
    for metric in KEYS:
        xs = [p[metric] for p in points]
        values[metric] = fmean(xs) if xs and None not in xs else None
    return dict(n=len(points), **values)


def summarize(runs):
    def get(pair, arm, k):
        r = pair[arm]
        return r.get("points", {}).get(str(r.get("updates") if k == "end" else k))

    matched, excluded = [], {}
    for pair in runs:
        op, rl = [get(pair, a, 0) for a in ARMS]
        if not op or not rl or any(get(pair, a, 25) is None for a in ARMS):
            excluded[pair["id"]] = "missing verified start or update 25"
        elif any(pair[ARMS[0]][k] != pair[ARMS[1]][k]
                 for k in ("parent_sha256", "training_order_sha256")):
            excluded[pair["id"]] = "different parent or training split"
        elif op["sample_hash"] != rl["sample_hash"] or op["policy_hash"] != rl["policy_hash"]:
            excluded[pair["id"]] = "different starts"
        else:
            matched.append(pair)
    cohorts = {}
    for label, group in (("available", runs), ("common25", matched)):
        for size in ("all", "0.6b", "4b"):
            subset = [q for q in group if size == "all" or size == q["size"]]
            stats = {}
            for arm in ARMS:
                for k in (0, 25, 50, "end"):
                    pts = [v for q in subset if (v := get(q, arm, k))]
                    stats[f"{arm}/{k}"] = average(pts)
            if label == "common25":
                diffs = []
                for q in subset:
                    op, rl = [get(q, a, 25) for a in ARMS]
                    diffs.append({m: None if None in (op[m], rl[m]) else op[m] - rl[m] for m in KEYS})
                stats["opd_minus_rlvr_25"] = average(diffs)
            cohorts[f"{label}/{size}"] = stats
    return {"common25": [p["id"] for p in matched], "excluded": excluded, "cohorts": cohorts}


def extract(runs_dir):
    cfg = read_json(ROOT / "configs/grid.json")
    cfg.update(read_json(ROOT / "configs/v12.json"))
    pairs = {}
    for spec in v12_runs(cfg):
        if spec["unit"] != UNIT or spec["first"] != "rl":
            continue
        size, seed = tag(spec["student"]), spec["seed"]
        key = f"{size}/s{seed}"
        pair = pairs.setdefault(key, dict(id=key, size=size, seed=seed))
        try:
            data = inspect(Path(runs_dir) / "grid", spec)
        except ERRORS as exc:
            data = {"run": v12_run_id(spec), "error": str(exc)}
        pair[spec["sequence"].replace("rkl_sample", "rkl")] = data
    runs = list(pairs.values())
    stats = summarize(runs)
    published = {"rl>rkl/0": (8, 64.3), "rl>rl/0": (8, 64.3), "rl>rkl/25": (8, 98.0),
                 "rl>rkl/50": (8, 99.4), "rl>rkl/end": (8, 99.6), "rl>rl/25": (7, 64.9),
                 "rl>rl/end": (8, 59.5)}
    check = {}
    for name, (n, r) in published.items():
        obs = stats["cohorts"]["available/all"][name]
        check[name] = dict(reference_n=n, reference_r=r, matches=obs["n"] == n and
                           obs["r"] is not None and round(obs["r"], 1) == r)
    return dict(study="opd-v12 Table 3", runs=runs, items=ITEMS, **stats, published_checks=check,
                notes=["Rates in %, differences in percentage points. Counts are runs, paired by size and seed.",
                       "Equal weight per benchmark. r excludes letterless responses within each benchmark.",
                       "Missing score or unknown finish_reason leaves the affected metric null. No token-length proxy.",
                       "end = 512 generated responses, not a fixed update. Problem counts include rejected attempts.",
                       "r_item_weighted is a diagnostic. Table 3 uses r from all valid responses within each set.",
                       "Historical reanalysis only. Adapter identity uses recorded digests, not reloaded weights.",
                       "Original model revisions and raw problem text are not encoded in these scoring rows.",
                       "Exit 0 checks the seven pairs and displayed r values only; inspect missing counts for scores."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="runs-grid directory containing grid/")
    args = parser.parse_args()
    report = extract(args.runs)
    print(json.dumps(report, indent=2, allow_nan=False))
    ok = len(report["common25"]) == 7 and all(c["matches"] for c in report["published_checks"].values())
    sys.exit(0 if ok else 1)
