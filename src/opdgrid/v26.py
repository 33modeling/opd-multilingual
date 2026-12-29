"""opd-v26: language credit and the rollout cap on aligned Bengali and German problems (docs/v26.md)."""
from __future__ import annotations

import math
from pathlib import Path

from .grid import (
    PAIR,
    build_plan,
    build_queue,
    curve_points,
    eval_hours,
    eval_items,
    gpus_for,
    max_new,
    size_factor,
    tag,
    task,
)
from .records import read_rows
from .stats import holm
from .util import (
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    shuffled,
    write_json,
    write_jsonl,
)
from .v6 import check_records, export_records, signflip
from .v19 import _f, _mean, record
from .v21 import credit, without_language_mean
from .v24 import language_series

ARMS = ("plain", "within", "scaled")


def advantages(rewards, match, arm):
    """Preserve within-label contrasts, or shrink the original vector to the same L2 norm on this group."""
    from .train import grpo_advantages
    if arm not in ARMS or len(match) != len(rewards) or len(rewards) != 4:
        raise ValueError("v26 needs one registered arm and four labelled responses")
    raw = grpo_advantages(rewards)
    if arm == "plain" or len(set(match)) == 1 or not raw.any():
        return raw
    within = raw.new_tensor(without_language_mean(raw.tolist(), match))
    return within if arm == "within" else raw * (within.norm() / raw.norm())


def training_signal(samples, rewards, arm, identifier, language):
    from .tasks.langid import body_text, clean, lid_ratio
    from .train import language_ok
    match = [language_ok(s["score"]) for s in samples]
    # Identify English separately in both languages. A failed match alone does not identify English.
    bodies = [clean(body_text(s["text"])) for s in samples]
    en = [lid_ratio(text, "en", identifier) for text in bodies]
    lid = [lid_ratio(text, language, identifier) for text in bodies]
    return advantages(rewards, match, arm), {"v26_arm": arm, "language_ok": match, "english_r": en,
                                            "target_lid_r": lid,
                                            "response_ids": [s["response_ids"] for s in samples]}


def fixed_steps(ctx, params, n):
    """An identical permutation of parallel items, including groups with no reward variation."""
    seed, unit = params["seed"], params["unit"]
    languages = ctx.cfg["v26"]["languages"]
    splits = [ctx.splits(seed, u) for u in languages]
    items = sorted(splits[0]["U"])
    if (unit not in languages or params["v26_arm"] not in ARMS or n > len(items) or len(set(items)) != len(items)
            or any(sorted(x["U"]) != items or not set(items).isdisjoint(x["F"] + x["S0"])
                   for x in splits)):
        raise ValueError("v26 requires aligned U items disjoint from S0 and F, without repeats")
    a, b = languages
    if any(ctx.dataset.problem(i, a)["gold"] != ctx.dataset.problem(i, b)["gold"] for i in items):
        raise ValueError("v26 parallel items have different reference answers")
    order = shuffled(items, seed, "v26-order")
    return [{"method": "rl", "item": item, "unit": unit, "cycle": 0, "condition": "T-def"} for item in order[:n]]


def cells(cfg):
    V = cfg["v26"]
    for seed in V["seeds"]:
        for s in V["students"]:
            for u in V["languages"]:
                suffix = f"{tag(s)}/{u}/s{seed}"
                runs = {f"{a}-{k}": f"v26/{a}-{k}/{suffix}" for k in V["caps"] for a in ARMS}
                yield {"seed": seed, "student": s, "unit": u, "start": f"handoff/{tag(s)}/s{seed}",
                       "runs": runs, "evals": {"start": f"start/{tag(s)}/s{seed}/{u}",
                                              **{p: f"{i}/eval" for p, i in runs.items()}}}


def experiment(ctx, existing):
    cfg = ctx.cfg
    V, E, R = cfg["v26"], cfg["eval"], cfg["v26"]["record"]
    steps, every = V["updates"], R["snapshot_every"]
    if (len(set(V["languages"])) != 2 or len(V["languages"]) != 2 or not all(u.startswith("mgsm-") for u in V["languages"])
            or len(V["caps"]) != 2 or not 0 < V["caps"][0] < V["caps"][1] or not 0 < every <= R["max_gap_updates"] <= 25
            or steps < 1 or not V["students"] or not V["seeds"]):
        raise ValueError("v26 requires two MGSM languages, increasing caps and snapshots at most 25 updates apart")
    by = {t["id"]: t for t in existing}
    out = []
    for c in cells(cfg):
        s, u, h = c["student"], c["unit"], c["start"]
        if h not in by or by.get(c["evals"]["start"], {}).get("params", {}).get("adapter") != h:
            raise ValueError(f"v26: missing handoff or its evaluation for {h}/{u}")
        full = eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
        points = 1 + math.ceil(steps / every)
        curve = points * eval_hours(cfg, s, u, R["curve_samples"], eval_items(ctx, u, R["curve_items"]))
        for p, run in c["runs"].items():
            if run in by:
                raise ValueError(f"v26: duplicate run {run}")
            arm, cap = p.split("-")
            hours = cfg["estimates_hours"]["rl_128"] * size_factor(cfg, s) * steps / 128 * int(cap) / cfg["lengths"]["rollout"]
            by[run] = task(run, "v26-credit", "train", [h], hours, gpus_for(cfg, s), plan="rl", student=s, unit=u,
                           seed=c["seed"], start=h, v26_arm=arm, rollout_max_new=int(cap), rollout_samples=4,
                           updates=steps, rollout_budget=steps * 4, snapshot_every=every, record_cost=True)
            base = {"student": s, "unit": u, "adapter": run, "language": True}
            out.extend([by[run], task(c["evals"][p], "v26-credit", "eval", [run], full, samples=E["samples"], **base),
                        task(f"{run}/curve", "v26-curve", "eval", [run], curve, curve=True, samples=R["curve_samples"],
                             limit=R["curve_items"], **base)])
    return out


def train_runs(ctx):
    by = {t["id"]: t for t in build_queue(ctx)}
    return [({**{k: c[k] for k in ("student", "seed", "unit", "start")}, "method": "rl", "teacher": None,
              "block": "v26-credit", "variant": f":{p}", "point": p}, run, by[run])
            for c in cells(ctx.cfg) for p, run in c["runs"].items()]


def group_record(up, p, item):
    """Recompute the update and record mixed-group credit. An absent stratum has no conditional rate."""
    rewards, ratios = up["rewards"], up["r"]
    match = [int(r is not None and r >= .5) for r in ratios]
    arm = p["v26_arm"]
    if (up["item"] != item or up["unit"] != p["unit"] or up["responses"] != 4 or len(up["tries"]) != 1
            or up["tries"][0]["item"] != item or up["v26_arm"] != arm or match != up["language_ok"]
            or up["c"] != [1 - x for x in match] or up["tries"][0]["c"] != up["c"]
            or any(up["tries"][0][k] != up[k] for k in ("rewards", "r", "response_tokens", "truncated", "lenient"))
            or any(len(up[k]) != 4 for k in ("response_ids", "english_r", "target_lid_r", "truncated", "lenient"))
            or (any(x is not None and not 0 <= x <= 1 for k in ("r", "english_r", "target_lid_r") for x in up[k]))
            or [len(ids) for ids in up["response_ids"]] != up["response_tokens"]
            or max(up["response_tokens"]) > p["rollout_max_new"] or any(x not in (0, 1) for x in rewards)):
        raise ValueError("wrong problem, grouping, labels, tokens or rewards")
    expected = advantages(rewards, match, arm).tolist()
    if (len(up["advantages"]) != 4 or up["zero_advantage"] != int(not any(expected))
            or any(not math.isclose(a, b, abs_tol=1e-6) for a, b in zip(expected, up["advantages"]))):
        raise ValueError("wrong advantages")
    stats = credit(rewards, match)
    stats.update(item=item, mixed=int(0 < sum(match) < 4), no_letters=ratios.count(None) / 4,
                 beta_used=sum(a * m for a, m in zip(expected, match)) / 4,
                 target_lid_r=_mean(up["target_lid_r"]), english_r=_mean(up["english_r"]),
                 strict_gap=None if sum(match) in (0, 4) else stats["c1"] - stats["c0"],
                 truncated=_mean(up["truncated"]), tokens=_mean(up["response_tokens"]),
                 prompt_tokens=up["tries"][0]["prompt_tokens"], zero_advantage=up["zero_advantage"])
    for k in ("truncated", "response_tokens", "lenient"):
        for label in (0, 1):
            stats[f"{k}_{label}"] = _mean([x for x, m in zip(up[k], match) if m == label])
    return stats


def verify_eval(ctx, task_id, unit, adapter, policy, update=None):
    """Check the raw rows of a full evaluation or curve point against the assigned items and actual policy."""
    c = ctx.complete(task_id)
    if c is None:
        return
    E = ctx.cfg["eval"]
    if update is None:
        name, point, samples, limit = "eval", c, E["samples"], E.get("limit_per_set")
    else:
        R = ctx.cfg["v26"]["record"]
        name, point = f"curve-u{update}", c["points"][str(update)]
        samples, limit = R["curve_samples"], R["curve_items"]
    folder = ctx.runs / PAIR / task_id
    path = folder / f"{name}.rows.jsonl.gz"
    meta = read_json(folder / f"{name}.json")
    expected = {"task": task_id, "unit": unit, "adapter_task": adapter, "policy_hash": policy,
                "eval_seed": E["eval_seed"], "samples": samples, "max_new_tokens": max_new(ctx.cfg, "eval", unit)}
    if (any(meta.get(k) != v for k, v in expected.items()) or meta.get("update") != update
            or sha256_file(path) != point["rows_sha256"]):
        raise ValueError(f"{name}: wrong model, settings or rows checksum")
    items = ctx.dataset.eval_problems(unit, limit=limit)
    want = sorted((unit, p["id"], j) for p in items for j in range(samples))
    rows = read_rows(path)
    if (sorted((r["unit"], r["id"], r["sample"]) for r in rows) != want
            or any("r" not in r or r.get("language_match") is None for r in rows)
            or any(point.get(k) is None or point[k] != meta["combined"][k] for k in ("acc", "strict_acc"))):
        raise ValueError(f"{name}: wrong items or scores")
    if update is None:
        from .tasks.langid import body_text, clean, lid_ratio
        bodies = [clean(body_text(r["text"])) for r in rows]
        goal = unit.split("-", 1)[1]
        target = [lid_ratio(x, goal, ctx.identifier) for x in bodies]
        en = [lid_ratio(x, "en", ctx.identifier) for x in bodies]
        return {"target_lid_r": _mean(target), "english_r": _mean(en), "no_letters": target.count(None) / len(target),
                "responses": len(rows)}


def verify_evaluations(ctx, a, run, c, checked, problems):
    key = f"start/{tag(a['student'])}/s{a['seed']}/{a['unit']}"
    cases = [(key, a["start"], c["start_policy_hash"], None), (f"{run}/eval", run, c["final_policy_hash"], None)]
    if ctx.complete(f"{run}/curve"):
        cases.append((f"{run}/curve", run, c["start_policy_hash"], 0))
        cases.extend((f"{run}/curve", run, policy, k) for k, _, _, policy in curve_points(c))
    for task_id, adapter, policy, k in cases:
        if (task_id, k) in checked:
            continue
        try:
            checked[task_id, k] = verify_eval(ctx, task_id, a["unit"], adapter, policy, k)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            problems.append(f"{task_id}: {exc}")
            checked[task_id, k] = None


def records(ctx, path=None):
    """Separate train and fixed evaluation records. Check the actual update and starting policy, including on resume."""
    runs, R = train_runs(ctx), ctx.cfg["v26"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v26")
    check = check_records(ctx, path, runs=runs, record=R, name="v26")
    problems = check["problems"]
    checked = {}
    rows.extend(language_series(ctx, runs))
    for a, run, t in runs:
        base = {"run": run, "series": "credit", "arm": a["point"], "unit": a["unit"], "seed": a["seed"],
                "student": tag(a["student"])}
        c = ctx.complete(run)
        if c is None:
            rows.append({**base, "status": "missing", "reason": "training not finished"})
            continue
        p = t["params"]
        folder = ctx.runs / PAIR / run
        plan = read_json(folder / "plan.json")
        start = ctx.complete(p["start"])
        if (not start or start["final_policy_hash"] != c["start_policy_hash"] or c["updates"] != p["updates"]
                or c["responses"] != p["rollout_budget"] or sha256_json(plan) != c["plan_hash"]
                or plan != build_plan(ctx, t) or sha256_file(c["adapter"]) != c["adapter_sha256"]):
            problems.append(f"{run}: invalid starting policy, plan, final adapter or budget")
            continue
        for k, up in enumerate(read_jsonl(folder / "updates.jsonl"), 1):
            try:
                values = group_record(up, p, plan["steps"][k - 1]["item"])
                rows.append({**base, "status": "measured", "update": k, **values})
            except (ValueError, IndexError, KeyError, TypeError) as e:
                problems.append(f"{run}: update {k}: {e}")
                rows.append({**base, "status": "missing", "update": k, "reason": "invalid update"})
        verify_evaluations(ctx, a, run, c, checked, problems)
    for a, run, _ in runs:
        for point, evaluation in (("start", f"start/{tag(a['student'])}/s{a['seed']}/{a['unit']}"), ("end", f"{run}/eval")):
            values = checked.get((evaluation, None))
            rows.append({"run": run, "series": "heldout_lid", "student": tag(a["student"]), "seed": a["seed"],
                         "unit": a["unit"], "arm": a["point"], "evaluation": evaluation, "point": point,
                         **({"status": "measured", **values} if values else {"status": "missing"})})
    write_jsonl(path, rows)
    check["ok"] = not problems
    return path, rows, check


def contrasts(V):
    """Effects on r in points, signed so the registered alternative is positive."""
    short, long = V["caps"]
    a, b, c = (f"{arm}-{short}" for arm in ARMS)
    return {"D1": ("start", a, True), "D2": (b, a, False), "D3": (b, a, True),
            "D4": (b, c, True), "D5": (f"plain-{long}", a, True)}


def analyze(ctx):
    """Paired changes. Average over the two sizes inside each seed before the exact sign test."""
    V = ctx.cfg["v26"]
    target, control = V["languages"]
    levels, by = {}, {}
    for cell in cells(ctx.cfg):
        s, u = tag(cell["student"]), cell["unit"]
        for arm, evaluation in cell["evals"].items():
            r = record(ctx, evaluation) or {}
            by[s, cell["seed"], u, arm] = r.get("r")
            row = levels.setdefault(f"{s} {u} {arm}", [])
            if r:
                row.append(r)
    measured = {k: {"evaluations": len(rs), **{f: _mean([r.get(f) for r in rs]) for f in
                ("r", "match", "strict_acc", "acc", "joint", "truncated", "tokens")}} for k, rs in levels.items()}
    tests = {}
    for key, (a, b, paired) in contrasts(V).items():
        values = {}
        for seed in V["seeds"]:
            diffs = []
            for student in V["students"]:
                s = tag(student)
                numbers = [by[s, seed, u, p] for u in ([target, control] if paired else [target]) for p in (a, b)]
                if None not in numbers:
                    diffs.append(numbers[0] - numbers[1] - (numbers[2] - numbers[3] if paired else 0.))
            if len(diffs) == len(V["students"]):
                values[str(seed)] = _mean(diffs)
        complete = len(values) == len(V["seeds"]) and len(values) >= 2
        test = signflip([(("sizes", key, seed), x) for seed, x in values.items()], "greater") if complete else {}
        tests[key] = {"estimand": f"r({a}) - r({b}), {target}" + (f" minus {control}" if paired else ""),
                      "seeds": len(values), "expected": len(V["seeds"]), "by_seed": values,
                      "mean": test.get("mean"), "p": test.get("p"), "p_holm": None, "verdict": "incomplete"}
    if all(t["p"] is not None for t in tests.values()):
        for name, p in holm({k: t["p"] for k, t in tests.items()}).items():
            tests[name].update(p_holm=p, verdict="supported" if p <= .05 else "not supported")
    return {"design": V["design"], "tests": tests, "measured": measured}


def diagnostics(rows):
    """Training summaries by window, with exact denominators for the within-problem contrasts."""
    windows = {}
    for row in rows:
        if row["series"] == "credit" and row["status"] == "measured":
            k = (row["update"] - 1) // 25
            key = f"{row['student']} {row['unit']} {row['arm']} from {25 * k + 1}"
            windows.setdefault(key, []).append(row)
    return {w: {"groups": len(rs), "mixed_groups": sum(x["mixed"] for x in rs),
                **{k: _mean([x[k] for x in rs]) for k in
                   ("strict_gap", "beta", "beta_used", "english_r", "target_lid_r", "no_letters",
                    "truncated", "tokens", "zero_advantage")}} for w, rs in windows.items()}


def report(result):
    out = ["== design v26 (Bengali and German, language credit and rollout limits): configs/prereg-v26.json, docs/v26.md"]
    for k, t in result["tests"].items():
        out.append(f"  {k} {t['estimand']}: mean {_f(t['mean'])} pp, {t['seeds']}/{t['expected']} seeds "
                   f"p {_f(t['p'], 4)} Holm {_f(t['p_holm'], 4)} -> {t['verdict']}")
    out.append("held-out levels by size (percent except tokens; finished evaluations in brackets)")
    for k, r in result["measured"].items():
        if r["evaluations"]:
            out.append(f"  {k} [{r['evaluations']}] " + "  ".join(f"{n} {_f(v)}" for n, v in r.items() if n != "evaluations"))
    if result.get("training"):
        out.append("training by update window (descriptive; fractions, gap only on mixed groups)")
        for k, r in result["training"].items():
            out.append(f"  {k} " + " ".join(f"{n} {_f(v, 4)}" for n, v in r.items()))
    return "\n".join(out)


def write_v26(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v26.json"
    _, rows, check = records(ctx)
    result = analyze(ctx)
    result.update(records=check, training=diagnostics(rows))
    # The same start is referenced by six comparisons. Count each evaluation once.
    lid = {}
    for row in rows:
        if row["series"] == "heldout_lid" and row["status"] == "measured":
            point = "start" if row["point"] == "start" else row["arm"]
            key = f"{row['student']} {row['unit']} {point}"
            lid.setdefault(key, {})[row["evaluation"]] = row
    for key, unique in lid.items():
        for field in ("target_lid_r", "english_r", "no_letters"):
            value = _mean([r[field] for r in unique.values()])
            result["measured"][key][field] = None if value is None else 100 * value
    if not check["ok"] or check["missing"] or check["curves"] != check["runs"]:
        for t in result["tests"].values():
            t.update(p=None, p_holm=None, verdict="incomplete" if check["ok"] else "invalid records")
    write_json(out, result)
    return out, result
