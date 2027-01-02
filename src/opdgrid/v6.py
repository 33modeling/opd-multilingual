"""Registered analysis and intermediate records of design v6 (docs/DESIGN-v6-budget-replication-2026-12-03.md).

Values: lenient pass@1 in pp on E_u (4 samples per item, every item) per (arm, student, teacher, unit, seed); strict
pass@1 is the second metric (the same tables and tests are written for it; registered tests H2 use it directly).

Arms
  start                    handoff checkpoint (grid seeds: v3 start/...; new seeds: v6-setup)
  rkl_sample               sampled-token reverse-KL OPD, 512 responses (grid seeds: v4/v5 runs; new seeds: v6)
  rl                       GRPO, 512 responses (grid seeds: v3 runs; new seeds: v6)
  rl+u128                  GRPO with 128 gradient updates, no response cap (v6-updates)
  rkl_sample+b2048, rl+b2048   2048 responses (v6-long)

Primary family (Holm over four, alpha 0.05). D values are first averaged over the teachers of one student, unit and
seed (they share one RL run and one start), as v5 E1.
  H1  new seeds, students >= 1.7B: rkl_sample - rl within +-margin (TOST), lenient          (144 means)
  H2  the same on strict pass@1                                                                (144 means)
  H3  grid seeds, all 15 cells: rkl_sample - rl+u128 > -margin (non-inferiority), lenient    (180 means)
  H4  grid seeds, all students: rl+u128 - rl > 0 (one-sided paired t), lenient                (180 pairs)
Secondary family (Holm over two, two-sided paired t over unit x seed): L1, L2 = rkl_sample+b2048 - rl+b2048 in the
two v6-long cells.
Sensitivity (reported, not used for verdicts): exact sign-flip test on the (student, seed) cluster means.
Measured only: held-out curves (fixed 64-item subset of E_u at every kept adapter), training-batch rewards per
update, update-matched and GPU-hour-matched comparisons, responses and updates used, strict and format tables.

Intermediate records (AGENTS.md): export_records writes one row per (run, series, point) with the series
"train_batch" (rewards of the rollouts each update trained on, from updates.jsonl), "heldout_eval" (curve subset) and
"heldout_eval_full" (final E_u); missing values carry status "missing" and no number. check_records verifies the
exported file against the run directories (every update present, kept adapters every <= 25 updates with matching
sha256, held-out points at every kept adapter).
"""
from __future__ import annotations

import json
from pathlib import Path

from .grid import PAIR, build_queue, curve_points, tag, v6_arms, v6_run_id
from .stats import holm, noninferiority, paired_t
from .util import model_size, read_jsonl, sha256_file, write_json
from .v5 import tost

ALPHA = 0.05


# ================================================================ values
def arm_of_train(id, params):
    """Arm label of a training task id: rl, rl+u128, rl+b2048, fkl, rkl_sample, rkl_sample+b2048 ... (None: T-en)."""
    parts = id.split("/")
    if params["plan"] == "rl":
        return parts[0]
    if params["plan"] != "opd":
        return None
    cond = parts[3]
    if cond == "T-def":
        return "fkl"
    if cond.startswith("T-def+"):
        return cond[len("T-def+"):]
    return None


def collect(ctx, metric="acc"):
    """{(arm, student, teacher or None, unit, seed): pp} over every finished final evaluation (all blocks; the tests
    pick their arms and seeds), plus {(arm, student, teacher, unit, seed): train task id}."""
    tasks = build_queue(ctx)
    trains = {t["id"]: t for t in tasks if t["kind"] == "train"}
    values, runs = {}, {}
    for t in tasks:
        if t["kind"] != "eval" or t["params"].get("curve") or t["params"].get("snapshot") \
                or t["id"].endswith("/passk") or t["block"].startswith(("v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")):   # design v7-v14: their modules only
            continue
        p = t["params"]
        if t["id"].startswith("start/"):
            arm, teacher, seed = "start", None, int(t["id"].split("/")[2][1:])
        else:
            tr = trains.get(p["adapter"])
            if tr is None:
                continue
            arm = arm_of_train(tr["id"], tr["params"])
            if arm is None:
                continue
            teacher, seed = (tr["params"].get("teacher") if tr["params"]["plan"] == "opd" else None), tr["params"]["seed"]
            runs[(arm, p["student"], teacher, p["unit"], int(seed))] = tr["id"]
        done = ctx.complete(t["id"])
        if done is None:
            continue
        v = done.get(metric, done.get("combined", {}).get(metric))
        if v is not None:
            values[(arm, p["student"], teacher, p["unit"], int(seed))] = 100 * v
    return values, runs


def teachers_of(cfg, s):
    return [t for t in cfg["grid"]["teachers"] if model_size(t) > model_size(s)]


def teacher_mean_diffs(values, cfg, students, seeds, a, b):
    """[((student, unit, seed), mean over the teachers of a - b)] with b a teacher-free arm; and pairs found / expected."""
    out, found, expected = [], 0, 0
    for s in students:
        for u in cfg["grid"]["units"]:
            for seed in seeds:
                y = values.get((b, s, None, u, seed))
                ds = []
                for t in teachers_of(cfg, s):
                    expected += 1
                    x = values.get((a, s, t, u, seed))
                    if x is not None and y is not None:
                        ds.append(x - y)
                found += len(ds)
                if ds:
                    out.append(((s, u, seed), sum(ds) / len(ds)))
    return out, found, expected


def plain_diffs(values, cfg, students, seeds, a, b, teacher=None):
    out = []
    for s in students:
        for u in cfg["grid"]["units"]:
            for seed in seeds:
                x, y = values.get((a, s, teacher, u, seed)), values.get((b, s, None, u, seed))
                if x is not None and y is not None:
                    out.append(((s, u, seed), x - y))
    return out


def signflip(diffs, alternative="two-sided", shift=0.):
    """Exact sign-flip test of mean(cluster means) - shift on the (student, seed) cluster means (2^k patterns)."""
    import numpy as np
    clusters = {}
    for (s, _, seed), d in diffs:
        clusters.setdefault((s, seed), []).append(d - shift)
    m = np.asarray([sum(v) / len(v) for v in clusters.values()], float)
    k = len(m)
    if k < 2 or k > 22:
        return {"clusters": k, "p": None}
    obs = m.mean()
    hits, total = 0, 0
    for start in range(0, 2 ** k, 1 << 16):     # chunks of 65,536 sign patterns
        codes = np.arange(start, min(2 ** k, start + (1 << 16)), dtype=np.int64)[:, None]
        stats = ((1 - 2 * ((codes >> np.arange(k)) & 1)) @ m) / k
        if alternative == "greater":
            hits += int(np.sum(stats >= obs - 1e-12))
        elif alternative == "less":
            hits += int(np.sum(stats <= obs + 1e-12))
        else:
            hits += int(np.sum(np.abs(stats) >= abs(obs) - 1e-12))
        total += len(stats)
    return {"clusters": k, "mean": float(obs + shift), "p": hits / total}


def _summary(r, keys=("n", "mean", "se", "p", "positive", "negative")):
    return {k: r.get(k) for k in keys}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def analyze(ctx, metric="acc"):
    cfg = ctx.cfg
    g, v6 = cfg["grid"], cfg["v6"]
    margin = float(v6.get("margin_pp", 1.0))
    values, runs = collect(ctx, metric)
    lenient = values if metric == "acc" else collect(ctx, "acc")[0]
    strict = values if metric == "strict_acc" else collect(ctx, "strict_acc")[0]
    tests = {}
    B, A, C = v6.get("replicate"), v6.get("updates"), v6.get("long")
    if B:
        for name, vals in (("H1", lenient), ("H2", strict)):   # registered metrics, whatever `metric` is
            diffs, found, expected = teacher_mean_diffs(vals, cfg, B["students"], B["seeds"], "rkl_sample", "rl")
            r = tost([d for _, d in diffs], margin) if len(diffs) >= 2 else {"n": len(diffs), "p": None}
            r.update(kind="TOST", metric="acc" if name == "H1" else "strict_acc", pairs=found, pairs_expected=expected,
                     complete=found == expected and expected > 0,
                     signflip_lower=signflip(diffs, "greater", -margin), signflip_upper=signflip(diffs, "less", margin))
            tests[name] = r
    if A:
        diffs, found, expected = teacher_mean_diffs(values, cfg, g["students"], A["seeds"], "rkl_sample",
                                                    "rl" + A["variant"])
        r = _summary(noninferiority([d for _, d in diffs], margin)) if len(diffs) >= 2 else {"n": len(diffs), "p": None}
        r.update(kind="non-inferiority", metric=metric, margin=margin, pairs=found, pairs_expected=expected,
                 complete=found == expected and expected > 0, signflip=signflip(diffs, "greater", -margin))
        tests["H3"] = r
        diffs = plain_diffs(values, cfg, A["students"], A["seeds"], "rl" + A["variant"], "rl")
        expected = len(A["students"]) * len(g["units"]) * len(A["seeds"])
        r = _summary(paired_t([d for _, d in diffs], "greater")) if len(diffs) >= 2 else {"n": len(diffs), "p": None}
        r.update(kind="paired t (greater)", metric=metric, pairs=len(diffs), pairs_expected=expected,
                 complete=len(diffs) == expected, signflip=signflip(diffs, "greater"))
        tests["H4"] = r
    complete = bool(tests) and all(r["complete"] for r in tests.values())
    adjusted = holm({k: r["p"] for k, r in tests.items() if r.get("p") is not None}) if complete else {}
    for k, r in tests.items():
        r["p_holm"] = adjusted.get(k)
        if not complete:
            r["verdict"] = f"partial ({r['pairs']}/{r['pairs_expected']} pairs; no verdict until H1-H4 are complete)"
        elif r["p_holm"] is None:
            r["verdict"] = "no test"
        elif k in ("H1", "H2"):
            r["verdict"] = "equivalent within margin" if r["p_holm"] < ALPHA else "equivalence not shown"
        elif k == "H3":
            r["verdict"] = "non-inferior" if r["p_holm"] < ALPHA else "non-inferiority not shown"
        else:
            r["verdict"] = "supported" if r["p_holm"] < ALPHA else "not supported"
    secondary = {}
    if C:
        for i, (s, t) in enumerate(C["cells"], 1):
            diffs = plain_diffs(values, cfg, [s], C["seeds"], "rkl_sample" + C["variant"], "rl" + C["variant"],
                                teacher=t)
            expected = len(g["units"]) * len(C["seeds"])
            r = _summary(paired_t([d for _, d in diffs], "two-sided")) if len(diffs) >= 2 else {"n": len(diffs),
                                                                                              "p": None}
            same = plain_diffs(values, cfg, [s], C["seeds"], "rkl_sample", "rl", teacher=t)   # at 512 responses
            secondary[f"L{i}"] = {**r, "cell": [tag(s), tag(t)], "pairs": len(diffs), "pairs_expected": expected,
                                  "complete": len(diffs) == expected,
                                  "at_512": _mean([d for _, d in same])}
        done = all(r["complete"] for r in secondary.values())
        adj = holm({k: r["p"] for k, r in secondary.items() if r.get("p") is not None}) if done else {}
        for k, r in secondary.items():
            r["p_holm"] = adj.get(k)
            r["verdict"] = ("partial; no verdict" if not done else "differs" if (r["p_holm"] or 1) < ALPHA
                            else "no difference shown")
    return {"design": v6.get("design"), "metric": metric, "margin_pp": margin, "complete": complete, "tests": tests,
            "secondary": secondary, "table": table(ctx, values, runs), "curves": curves(ctx, metric),
            "note": "H1-H4 Holm over four (alpha 0.05), L1-L2 Holm over two; measured-only parts have no verdicts"}


def table(ctx, values, runs):
    """Mean pp per (student, arm, seed set), runs counted, mean updates / responses / training GPU-hours per run."""
    cfg = ctx.cfg
    out = {}
    gpus = {t["id"]: t["gpus"] for t in build_queue(ctx) if t["kind"] == "train"}
    grid_seeds = set(cfg["grid"]["seeds"])
    for (arm, s, t, u, seed), v in values.items():
        key = (tag(s), arm, "grid seeds" if seed in grid_seeds else "new seeds")
        out.setdefault(key, {"values": [], "updates": [], "responses": [], "gpu_hours": []})["values"].append(v)
        id = runs.get((arm, s, t, u, seed))
        c = ctx.complete(id) if id else None
        if c:
            out[key]["updates"].append(c.get("updates"))
            out[key]["responses"].append(c.get("responses"))
            sec = c.get("train_seconds")
            if sec is not None:
                out[key]["gpu_hours"].append(sec * gpus.get(id, 1) / 3600)
    return [{"student": k[0], "arm": k[1], "seeds": k[2], "n": len(v["values"]), "mean": _mean(v["values"]),
             "updates": _mean(v["updates"]), "responses": _mean(v["responses"]), "gpu_hours": _mean(v["gpu_hours"])}
            for k, v in sorted(out.items(), key=lambda x: (model_size("Qwen/Qwen3-" + x[0][0].upper()), x[0][1:]))]


# ================================================================ curves and records
def v6_runs(ctx):
    """[(arm dict, train id, train task)] for every v6 training run."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    out = []
    for a in v6_arms(ctx.cfg):
        id = v6_run_id(a)
        out.append((a, id, tasks[id]))
    return out


def label(a):
    if a["method"] == "rl":
        return "rl" + a["variant"]
    return a["objective"] + a["variant"]


def train_series(rows):
    """Per update: rewards of the rollouts the update trained on (OPD: its samples; RL: the group used for the
    gradient, after dynamic sampling) and, for RL, the first try (the scheduled item, before selection)."""
    out, used = [], 0
    for k, r in enumerate(rows, 1):
        used += r.get("responses", 0)
        strict = r.get("strict_rewards") if r.get("strict_rewards") is not None else r.get("rewards")
        lenient = r.get("lenient")
        t0 = (r.get("tries") or [{}])[0]   # design v13 lenient-reward runs store the strict scores of a try apart
        first = (t0.get("strict_rewards") if t0.get("strict_rewards") is not None else t0.get("rewards")) \
            if r.get("method") == "rl" else None
        out.append({"update": k, "responses_cum": used,
                    "train_strict_reward": _mean(strict) if strict else None,
                    "train_lenient_reward": _mean(lenient) if lenient else None,
                    "train_first_try_strict_reward": _mean(first) if first else None,
                    "zero_advantage": r.get("zero_advantage"), "seconds": r.get("seconds")})
    return out


def export_records(ctx, path=None, *, runs=None, record=None, name="v6"):
    """One JSON row per (run, series, point). Unfinished runs and points carry status "missing" without values.
    runs / record / name: another design's runs (design v7 passes its own; default the v6 runs and rule)."""
    out = Path(path) if path else ctx.runs / "analysis" / f"{name}-records.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    R = record or ctx.cfg["v6"]["record"]
    rows = []
    for a, id, t in (v6_runs(ctx) if runs is None else runs):
        base = {"run": id, "block": a["block"], "arm": label(a), "student": tag(a["student"]),
                "teacher": tag(a["teacher"]) if a["teacher"] else None, "unit": a["unit"], "seed": a["seed"]}
        c = ctx.complete(id)
        if c is None:
            rows.append({**base, "series": "train_batch", "status": "missing", "reason": "training not finished"})
            rows.append({**base, "series": "heldout_eval", "status": "missing", "reason": "training not finished"})
            rows.append({**base, "series": "heldout_eval_full", "status": "missing", "reason": "training not finished"})
            continue
        ups = read_jsonl(ctx.runs / PAIR / id / "updates.jsonl")
        for r in train_series(ups):
            rows.append({**base, "series": "train_batch", "status": "measured", **r})
        cv = ctx.complete(f"{id}/curve")
        expected = [0] + [k for k, *_ in curve_points(c)]
        for k in expected:
            snap = (c.get("update_snapshots") or {}).get(str(k))
            point = (cv or {}).get("points", {}).get(str(k))
            row = {**base, "series": "heldout_eval", "update": k,
                   "checkpoint": "start" if k == 0 else (snap["adapter"] if snap else c["adapter"]),
                   "protocol": f"first {(cv or {}).get('items', R['curve_items'])} items of E_u"
                               f" x {(cv or {}).get('samples', R['curve_samples'])} samples, "
                               f"eval seed {ctx.cfg['eval']['eval_seed']}"}
            if point is None:
                rows.append({**row, "status": "missing", "reason": "curve task not finished"})
            else:
                rows.append({**row, "status": "measured", **{x: point.get(x) for x in
                             ("acc", "strict_acc", "format", "truncated", "mean_tokens", "items", "responses")}})
        ev = ctx.complete(f"{id}/eval")
        full = {**base, "series": "heldout_eval_full", "update": c["updates"], "checkpoint": c["adapter"],
                "protocol": f"E_u, {ctx.cfg['eval']['samples']} samples"}
        rows.append({**full, "status": "measured", "acc": ev["acc"], "strict_acc": ev["strict_acc"]} if ev
                    else {**full, "status": "missing", "reason": "final evaluation not finished"})
    with open(out, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    return out, rows


def check_records(ctx, path=None, *, verify_sha=True, runs=None, record=None, name="v6"):
    """Verify the exported records against the run directories. Returns {"ok", "problems", counts}. A run that has
    not finished is "missing" (not a problem); a finished run must have every update in the train_batch series,
    a kept adapter every snapshot_every (<= max_gap_updates) updates with matching sha256, and, once its curve task is
    done, a measured held-out point at update 0, at every kept adapter and at the end."""
    R = record or ctx.cfg["v6"]["record"]
    every, gap = int(R["snapshot_every"]), int(R["max_gap_updates"])
    path = Path(path) if path else ctx.runs / "analysis" / f"{name}-records.jsonl"
    problems = []
    if every > gap:
        problems.append(f"snapshot_every {every} > max_gap_updates {gap}")
    if not path.exists():
        return {"ok": False, "problems": [f"{path} does not exist (run export first)"], "runs": 0, "finished": 0,
                "curves": 0, "missing": 0, "file": str(path)}
    exported = {}
    for line in open(path):
        r = json.loads(line)
        exported.setdefault((r["run"], r["series"]), []).append(r)
    counts = {"runs": 0, "finished": 0, "curves": 0, "missing": 0}
    for a, id, t in (v6_runs(ctx) if runs is None else runs):
        counts["runs"] += 1
        if t["params"].get("snapshot_every") != every:
            problems.append(f"{id}: task keeps adapters every {t['params'].get('snapshot_every')} updates, not {every}")
        c = ctx.complete(id)
        series = {s: exported.get((id, s), []) for s in ("train_batch", "heldout_eval", "heldout_eval_full")}
        if c is None:
            counts["missing"] += 1
            if any(r["status"] != "missing" for rs in series.values() for r in rs):
                problems.append(f"{id}: not finished but exported with measured values")
            continue
        counts["finished"] += 1
        ups = read_jsonl(ctx.runs / PAIR / id / "updates.jsonl")
        n = c["updates"]
        at = [r.get("step") for r in ups]    # with a budget per language, a language that spent its own is passed over
        ordered = at == (sorted(set(at)) if t["params"].get("rollout_budget_per_unit") else list(range(n)))
        if len(ups) != n or not ordered:
            problems.append(f"{id}: updates.jsonl has {len(ups)} rows / steps out of order (COMPLETE: {n})")
        tb = series["train_batch"]
        if [r.get("update") for r in tb] != list(range(1, n + 1)) or any(r["status"] != "measured" for r in tb):
            problems.append(f"{id}: exported train_batch does not cover updates 1..{n}")
        elif any(r["train_strict_reward"] is None for r in tb):
            problems.append(f"{id}: a train_batch row has no strict reward")
        snaps = c.get("update_snapshots") or {}
        want = list(range(every, n + 1, every))
        if sorted(int(k) for k in snaps) != want:
            problems.append(f"{id}: kept adapters at {sorted(int(k) for k in snaps)}, expected {want}")
        for k, s in snaps.items():
            p = Path(s["adapter"])
            if not p.exists():
                problems.append(f"{id}: adapter at update {k} missing ({p})")
            elif verify_sha and sha256_file(p) != s["adapter_sha256"]:
                problems.append(f"{id}: adapter at update {k} sha256 differs")
        pts = [0] + [k for k, *_ in curve_points(c)]
        if any(b - a_ > gap for a_, b in zip(pts, pts[1:])):
            problems.append(f"{id}: held-out points {pts} leave a gap over {gap} updates")
        he = series["heldout_eval"]
        if [r.get("update") for r in he] != pts:
            problems.append(f"{id}: exported heldout_eval points {[r.get('update') for r in he]}, expected {pts}")
        other = bool(he) and all(r["status"] == "not registered" for r in he)   # a curve that a later design added
        cv = None if other else ctx.complete(f"{id}/curve")
        if cv is not None:
            counts["curves"] += 1
            if sorted(int(k) for k in cv["points"]) != pts:
                problems.append(f"{id}/curve: points {sorted(int(k) for k in cv['points'])}, expected {pts}")
            if any(r["status"] != "measured" or r.get("acc") is None for r in he):
                problems.append(f"{id}: curve finished but exported heldout_eval has missing values")
        elif any(r["status"] == "measured" for r in he):
            problems.append(f"{id}: heldout_eval exported as measured without a finished curve task")
        for r in he + series["heldout_eval_full"] + tb:
            if r["status"] == "missing" and any(r.get(x) is not None for x in ("acc", "strict_acc",
                                                                                "train_strict_reward")):
                problems.append(f"{id}: a missing point carries a value")
    return {"ok": not problems, "problems": problems, **counts, "file": str(path)}


def curves(ctx, metric="acc"):
    """Mean held-out curve per (block, arm, student) over the finished curve tasks, by update; and the mean
    training-batch strict reward per 16-update window."""
    out = {}
    for a, id, t in v6_runs(ctx):
        cv = ctx.complete(f"{id}/curve")
        key = f"{a['block']}|{label(a)}|{tag(a['student'])}" + (f"|{tag(a['teacher'])}" if a["teacher"] else "")
        e = out.setdefault(key, {"heldout": {}, "train": {}, "runs": 0, "curves": 0})
        c = ctx.complete(id)
        if c is None:
            continue
        e["runs"] += 1
        every = int(ctx.cfg["v6"]["record"]["snapshot_every"])
        for r in train_series(read_jsonl(ctx.runs / PAIR / id / "updates.jsonl")):
            w = str(((r["update"] - 1) // every + 1) * every)
            if r["train_strict_reward"] is not None:
                e["train"].setdefault(w, []).append(r["train_strict_reward"])
        if cv is None:
            continue
        e["curves"] += 1
        for k, pt in cv["points"].items():
            if pt.get(metric) is not None:
                e["heldout"].setdefault(k, []).append(100 * pt[metric])
    for e in out.values():
        e["heldout"] = {k: {"mean": _mean(v), "n": len(v)} for k, v in sorted(e["heldout"].items(), key=lambda x: int(x[0]))}
        e["train"] = {k: {"mean": _mean(v), "n": len(v)} for k, v in sorted(e["train"].items(), key=lambda x: int(x[0]))}
    return out


def matched(ctx, metric="acc"):
    """Measured only. For each OPD run with a v6 curve and the RL run of the same student, unit and seed in the same
    block: held-out (curve subset) values at equal updates, and the RL point whose cumulative training GPU-seconds
    first reach the OPD run's total (equal GPU-hours; RL points exist every 16 updates)."""
    rows = []
    by = {}
    for a, id, t in v6_runs(ctx):
        by[(a["block"], a["method"], a["student"], a["unit"], a["seed"], a["teacher"])] = (a, id, t)
    for (block, method, s, u, seed, teacher), (a, id, t) in by.items():
        if method != "opd":
            continue
        other = by.get((block, "rl", s, u, seed, None))
        if other is None:
            continue
        oc, rc = ctx.complete(f"{id}/curve"), ctx.complete(f"{other[1]}/curve")
        if oc is None or rc is None:
            continue
        ups_o = read_jsonl(ctx.runs / PAIR / id / "updates.jsonl")
        ups_r = read_jsonl(ctx.runs / PAIR / other[1] / "updates.jsonl")
        gpu_o = sum(r.get("seconds", 0.) for r in ups_o) * t["gpus"]
        cum, at = 0., None
        for k, r in enumerate(ups_r, 1):
            cum += r.get("seconds", 0.) * other[2]["gpus"]
            if str(k) in rc["points"] and at is None and cum >= gpu_o:
                at = k
        last_o = max(int(k) for k in oc["points"])
        rows.append({"block": block, "student": tag(s), "teacher": tag(teacher), "unit": u, "seed": seed,
                     "equal_updates": {k: [100 * oc["points"][k][metric], 100 * rc["points"][k][metric]]
                                       for k in oc["points"] if k in rc["points"]},
                     "opd_final": 100 * oc["points"][str(last_o)][metric], "opd_gpu_hours": gpu_o / 3600,
                     "rl_update_at_equal_gpu_hours": at,
                     "rl_at_equal_gpu_hours": 100 * rc["points"][str(at)][metric] if at else None,
                     "rl_gpu_hours_total": cum / 3600})
    return rows


# ================================================================ report and files
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = [f"== design v6 ({result['metric']}; margin {result['margin_pp']} pp)"]
    for k, r in result["tests"].items():
        lines.append(f"{k:3s} {r['verdict']:<40s} {r['kind']:<20s} {r['metric']:<10s} estimate {f(r.get('mean'))}pp "
                     f"SE {g(r.get('se'))}  p {g(r.get('p'), 4)}  Holm {g(r.get('p_holm'), 4)}  "
                     f"pairs {r['pairs']}/{r['pairs_expected']}")
    for k, r in result.get("secondary", {}).items():
        lines.append(f"{k:3s} {r['verdict']:<40s} {' x '.join(r['cell'])} 2048 responses: rkl - rl {f(r.get('mean'))}pp "
                     f"p {g(r.get('p'), 4)} Holm {g(r.get('p_holm'), 4)} (at 512: {f(r.get('at_512'))})  "
                     f"pairs {r['pairs']}/{r['pairs_expected']}")
    lines.append("-- mean pp by student, arm and seed set (updates, responses, GPU-hours per training run)")
    for r in result["table"]:
        lines.append(f"{r['student']:>5s} {r['arm']:<20s} {r['seeds']:<10s} {g(r['mean'], 1):>6s}  n {r['n']:<4d} "
                     f"upd {g(r['updates'], 1)}  resp {g(r['responses'], 0)}  gpu-h {g(r['gpu_hours'], 3)}")
    lines.append("-- held-out curve (subset of E_u, mean pp by update) and training-batch strict reward by window")
    for k, e in result["curves"].items():
        if e["curves"]:
            lines.append(f"{k}: " + "  ".join(f"u{u}:{g(v['mean'], 1)}" for u, v in e["heldout"].items())
                         + f"  ({e['curves']}/{e['runs']} curves)")
    return "\n".join(lines)


def write_v6(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v6.json"
    result = {"acc": analyze(ctx, "acc"), "strict_acc": analyze(ctx, "strict_acc"), "matched": matched(ctx)}
    records, _ = export_records(ctx)
    result["records"] = check_records(ctx, records)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
