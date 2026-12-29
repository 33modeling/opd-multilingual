"""Small-data OPD after RLVR. Compare the weight of the teacher over equal problem budgets."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

from .grid import (
    PAIR,
    build_plan,
    build_queue,
    eval_hours,
    eval_items,
    gpus_for,
    max_new,
    model_size,
    size_factor,
    tag,
    task,
    v4_arm_id,
)
from .records import read_rows, summarize_eval
from .util import (
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    shuffled,
    write_json,
    write_jsonl,
)
from .v6 import check_records, export_records
from .v19 import _mean
from .v27_strength import FIXED, alpha

ARMS = (*FIXED, "up", "down")
BLOCK = "v27-strength"


def development(ctx, unit):
    """Use the same S0 subset for every model, seed, budget and step. Exclude F and U overlaps."""
    V = ctx.cfg["v27"]
    cache = ctx.__dict__.setdefault("_v27_dev", {})
    if unit not in cache:
        pool = ctx.dataset.dev_problems(unit, exclude_seeds=V["seeds"], units=ctx.cfg["grid"]["units"])
        n = V["record"]["curve_items"]
        if len(pool) < n:
            raise ValueError(f"v27: {unit} has only {len(pool)} eligible S0 problems, expected at least {n}")
        cache[unit] = pool[:n]
    return cache[unit]


def fixed_steps(ctx, p, n):
    """The order and rollout random seeds are independent of strength, budget and model."""
    V = ctx.cfg["v27"]
    unit, seed, arm = p["unit"], p["seed"], p["v27_arm"]
    if (unit not in V["languages"] or arm not in ARMS or n not in V["budgets"]
            or (arm in FIXED and n != max(V["budgets"])) or p["plan"] != "opd"
            or p["objective"] != "rkl_sample" or p["condition"] != "T-def"
            or p["rollout_samples"] != 4 or p["rollout_budget"] != n * 4):
        raise ValueError("v27: inconsistent arm or OPD budget")
    split = ctx.splits(seed, unit)
    order = shuffled(sorted(split["U"]), seed, "v27-recovery")
    if len(order) < n or len(set(order)) != len(order) or set(order).intersection(split["S0"] + split["F"]):
        raise ValueError("v27 needs distinct U items outside S0 and F")
    return [{"method": "opd", "item": item, "unit": unit, "cycle": 1, "condition": "T-def",
             "v27_alpha": alpha(arm, i, n)} for i, item in enumerate(order[:n])]


def cells(cfg):
    V = cfg["v27"]
    for seed in V["seeds"]:
        for unit in V["languages"]:
            for student in V["students"]:
                suffix = f"{tag(student)}/{unit}/s{seed}"
                handoff = f"handoff/{tag(student)}/s{seed}"
                rl = v4_arm_id("rl", student, None, unit, seed)
                yield {"seed": seed, "unit": unit, "student": student, "suffix": suffix, "handoff": handoff, "rl": rl,
                           "before": f"start/{tag(student)}/s{seed}/{unit}", "after": f"{rl}/eval",
                           "dev": f"v27/before/{suffix}", "prompt": f"v27/prompt/{suffix}"}


def paths(c, V):
    """One long run per fixed weight. Only ramps need to restart at each budget."""
    for arm in ARMS:
        for n in ([max(V["budgets"])] if arm in FIXED else V["budgets"]):
            run = f"v27/{arm}-{n}/{c['suffix']}"
            budgets = V["budgets"] if arm in FIXED else [n]
            yield arm, n, run, {k: f"{run}/eval" if k == n else f"{run}/eval-u{k}" for k in budgets}


def experiment(ctx, existing):
    cfg = ctx.cfg
    V, E, e = cfg["v27"], cfg["eval"], cfg["estimates_hours"]
    R, T = V["record"], V["teacher"]
    if (any(not V[k] or len(V[k]) != len(set(V[k])) for k in ("students", "languages", "seeds", "budgets"))
            or any(type(n) is not int or n < 2 for n in V["budgets"]) or sorted(V["budgets"]) != V["budgets"]
            or any(not u.startswith("mgsm-") for u in V["languages"]) or not 0 <= V["margin_pp"] <= 100
            or max(V["budgets"]) > cfg["splits"]["mgsm"]["U"] or R["snapshot_every"] != 1
            or R["max_gap_updates"] != 1 or R["curve_items"] < 1 or R["curve_samples"] < 1):
        raise ValueError("v27 needs distinct cells, increasing budgets and a fixed S0 curve at every step")
    by = {t["id"]: t for t in existing}
    out = []
    for c in cells(cfg):
        s, u, seed, rl = c["student"], c["unit"], c["seed"], c["rl"]
        p = by.get(rl, {}).get("params", {})
        if (model_size(T) <= model_size(s) or p.get("plan") != "rl" or p.get("start") != c["handoff"]
                or p.get("student") != s or p.get("seed") != seed or p.get("unit") != u
                or p.get("reward", "strict") != "strict"
                or any(by.get(c[key], {}).get("params", {}).get("adapter") != c[source]
                       for key, source in (("before", "handoff"), ("after", "rl")))):
            raise ValueError(f"v27: missing or incompatible RLVR control for {rl}")
        full = eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
        dev = eval_hours(cfg, s, u, R["curve_samples"], R["curve_items"])
        base = {"student": s, "unit": u, "language": True}
        out.append(task(c["dev"], "v27-control", "eval", [c["handoff"]], dev, 1, adapter=c["handoff"],
                        samples=R["curve_samples"], split="v27-dev", **base))
        out.append(task(c["prompt"], "v27-control", "eval", [rl], full, 1, adapter=rl,
                        samples=E["samples"], prompt_line="control_language", **base))
        for arm, n, run, endpoints in paths(c, V):
            ref_steps = 0 if arm == "full" else n - int(arm in ("up", "down"))
            hours = ((e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) * n
                     + e["teacher_pass_128"] * size_factor(cfg, s) * ref_steps) / 128
            out.append(task(run, BLOCK, "train", [rl], hours, gpus_for(cfg, s, T),
                            student=s, teacher=T, unit=u, seed=seed, start=rl, plan="opd", condition="T-def",
                            objective="rkl_sample", v27_arm=arm, updates=n, rollout_samples=4,
                            rollout_budget=4 * n, snapshot_every=1, record_cost=True))
            out.append(task(f"{run}/curve", "v27-curve", "eval", [run], (n + 1) * dev, 1, adapter=run,
                            samples=R["curve_samples"], limit=R["curve_items"], split="v27-dev", curve=True, **base))
            for k, endpoint in endpoints.items():
                out.append(task(endpoint, BLOCK, "eval", [run], full, 1, adapter=run, samples=E["samples"],
                                **({"v27_update": k} if k < n else {}), **base))
    if len({t["id"] for t in out} - by.keys()) != len(out):
        raise ValueError("v27 duplicate task")
    return out


def train_runs(ctx):
    runs = []
    for t in build_queue(ctx):
        if t["block"] == BLOCK and t["kind"] == "train":
            p = t["params"]
            runs.append(({**p, "method": "opd", "variant": f":{p['v27_arm']}-{p['updates']}", "block": BLOCK},
                         t["id"], t))
    return runs


def update_record(up, spec, arm, cap):
    """Recompute the sampled mixture mean and token costs from the saved update."""
    a = spec["v27_alpha"]
    ids = up["response_ids"]
    lens = [len(x) for x in ids]
    labels = [int(r is not None and r >= .5) for r in up["r"]]
    if (any(up[k] != spec[k] for k in ("item", "unit", "cycle", "condition", "v27_alpha"))
            or up["v27_arm"] != arm or up["objective"] != "rkl_sample"
            or up["responses"] != 4 or len(ids) != 4 or lens != up["response_tokens"]
            or labels != up["language_ok"] or max(lens) > cap
            or any(len(up[k]) != 4 or any(v not in (0, 1) for v in up[k])
                   for k in ("strict_rewards", "lenient", "language_ok", "truncated"))
            or any(r is not None and not 0 <= r <= 1 for r in up["r"])):
        raise ValueError("wrong schedule, problem, labels or samples")
    for name, prompt, active in (("teacher", "teacher_prompt_tokens", True), ("reference", "prompt_tokens", a < 1)):
        n = sum(lens) if active else 0
        cost = n + up[prompt] * sum(bool(x) for x in ids) if active else 0
        if up[name + "_tokens"] != n or up[name + "_input_tokens"] != cost:
            raise ValueError("wrong token cost")
        if (up[name + "_kl"] is None) != (n == 0):
            raise ValueError("missing or spurious sampled KL")
    if sum(lens):
        mean = a * up["teacher_kl"] + (1 - a) * (up["reference_kl"] or 0)
        if not math.isfinite(mean) or not math.isclose(mean, up["kl_mean"], abs_tol=2e-6, rel_tol=1e-5):
            raise ValueError("inconsistent mixture")
    elif up["kl_mean"] is not None:
        raise ValueError("empty samples with a KL value")
    fields = ("item", "v27_alpha", "teacher_tokens", "teacher_input_tokens", "reference_tokens",
              "reference_input_tokens", "teacher_kl", "reference_kl", "kl_mean", "gradient_norm")
    return {**{k: up[k] for k in fields}, "match": _mean(labels), "r": _mean(up["r"]),
            "truncated": _mean(up["truncated"])}


def metrics(rows, identifier=None):
    """Percent scale throughout. The script ratio excludes letterless rows. Joint outcomes include them."""
    groups = {}
    for row in rows:
        groups.setdefault(row["set"], []).append(row["r"])
    ratios = [_mean(values) for values in groups.values()]
    matched = [x["r"] is not None and x["r"] >= .5 for x in rows]
    def pct(f):
        return 100 * sum(bool(f(x, m)) for x, m in zip(rows, matched)) / len(rows)
    result = {"r": 100 * _mean(ratios) if None not in ratios else None,
              "strict_acc": pct(lambda x, m: x["strict"]), "acc": pct(lambda x, m: x["lenient"]),
              "match": pct(lambda x, m: m), "joint": pct(lambda x, m: x["strict"] and m and not x["truncated"]),
              "truncated": pct(lambda x, m: x["truncated"]), "no_letters": pct(lambda x, m: x["r"] is None)}
    if identifier is not None:
        from .tasks.langid import body_text, clean, lid_ratio
        texts = [clean(body_text(x["text"])) for x in rows]
        for lang, key in ((rows[0]["unit"].split("-")[1], "target_lid_r"), ("en", "english_r")):
            value = _mean([lid_ratio(t, lang, identifier) for t in texts])
            result[key] = 100 * value if value is not None else None
    return result


def point(ctx, unit, task_id, adapter, policy, *, dev=False, step=None, prompt=False, audit=True):
    complete = ctx.complete(task_id)
    if not complete:
        return None
    folder = ctx.runs / PAIR / task_id
    name = "eval" if step is None else f"curve-u{step}"
    path = folder / f"{name}.rows.jsonl.gz"
    rows = read_rows(path)
    if audit:
        from .v21 import line_text
        info = complete if step is None else complete["points"][str(step)]
        E = ctx.cfg["eval"]
        samples = ctx.cfg["v27"]["record"]["curve_samples"] if dev else E["samples"]
        items = development(ctx, unit) if dev else ctx.dataset.eval_problems(unit, limit=E.get("limit_per_set"))
        meta = read_json(folder / f"{name}.json")
        expect = {"task": task_id, "unit": unit, "adapter_task": adapter, "policy_hash": policy,
                  "samples": samples, "eval_seed": E["eval_seed"], "update": step,
                  "prompt_line": line_text("control_language", unit) if prompt else None,
                  "max_new_tokens": max_new(ctx.cfg, "eval", unit)}
        if (not policy or any(meta.get(k) != v for k, v in expect.items())
                or sha256_file(path) != info["rows_sha256"]):
            raise ValueError(f"{name}: wrong model, settings or checksum")
        expected = sorted((unit, p["id"], p["set"], j) for p in items for j in range(samples))
        if (sorted((r["unit"], r["id"], r["set"], r["sample"]) for r in rows) != expected
                or any(x.get("language_match") != int(x["r"] is not None and x["r"] >= .5) for x in rows)):
            raise ValueError(f"{name}: wrong items or labels")
        computed = summarize_eval(rows)["combined"]
        if any(info[k] != computed[k] or meta["combined"][k] != computed[k] for k in ("acc", "strict_acc")):
            raise ValueError(f"{name}: wrong rewards")
    return metrics(rows, ctx.identifier if audit and not dev else None)


def evaluations(ctx, c, problems, *, audit=True):
    """Store per-cell evidence. Do not treat unfinished or unreadable evaluations as zero."""
    V, out = ctx.cfg["v27"], []
    base = {"unit": c["unit"], "student": tag(c["student"]), "seed": c["seed"]}
    def add(task_id, adapter, arm, n, policy, dev=False, step=None, cost=None):
        row = dict(base, series="recovery_dev" if dev else "recovery_test", evaluation=task_id,
                   arm=arm, budget=n, update=step, policy_hash=policy, status="missing")
        try:
            m = point(ctx, c["unit"], task_id, adapter, policy, dev=dev, step=step,
                      prompt=arm == "prompt", audit=audit)
            if m:
                row.update(status="measured", **m)
                if cost:
                    row.update(cost)
        except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
            problems.append(f"{task_id}: {exc}")
        out.append(row)
    h = (ctx.complete(c["handoff"]) or {}).get("final_policy_hash")
    start = (ctx.complete(c["rl"]) or {}).get("final_policy_hash")
    add(c["dev"], c["handoff"], "before", 0, h, dev=True)
    add(c["before"], c["handoff"], "before", 0, h)
    add(c["after"], c["rl"], "after", 0, start)
    add(c["prompt"], c["rl"], "prompt", 0, start)
    for arm, n, run, endpoints in paths(c, V):
        trained = ctx.complete(run) or {}
        snaps = trained.get("update_snapshots", {})
        cv = f"{run}/curve"
        add(cv, run, arm, n, start, dev=True, step=0)
        for k in range(1, n + 1):
            policy = snaps.get(str(k), {}).get("policy_hash")
            add(cv, run, arm, n, policy, dev=True, step=k)
        costs = {}
        if trained and audit:
            ups = read_jsonl(ctx.runs / PAIR / run / "updates.jsonl")
            for k in endpoints:
                fields = ("teacher_tokens", "teacher_input_tokens", "reference_input_tokens", "seconds")
                costs[k] = {f: sum(u[f] for u in ups[:k]) for f in fields if all(f in u for u in ups[:k])}
        for k, endpoint in endpoints.items():
            policy = snaps.get(str(k), {}).get("policy_hash")
            add(endpoint, run, arm, k, policy, cost=costs.get(k))
    return out


def records(ctx, path=None):
    runs = train_runs(ctx)
    R = ctx.cfg["v27"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v27")
    check = check_records(ctx, path, runs=runs, record=R, name="v27")
    problems = check["problems"]
    for row in rows:
        if row["series"] == "heldout_eval" and "protocol" in row:
            row["protocol"] = f"fixed S0 subset, {R['curve_items']} items x {R['curve_samples']}, seed {ctx.cfg['eval']['eval_seed']}"
    for p, run, task_info in runs:
        c = ctx.complete(run)
        if not c:
            continue
        folder = ctx.runs / PAIR / run
        try:
            plan = read_json(folder / "plan.json")
            start = ctx.complete(p["start"])
            if (not start or start["final_policy_hash"] != c["start_policy_hash"]
                    or sha256_file(start["adapter"]) != start["adapter_sha256"]
                    or c["updates"] != p["updates"] or c["responses"] != p["rollout_budget"]
                    or c["update_snapshots"][str(p["updates"])]["policy_hash"] != c["final_policy_hash"]
                    or sha256_json(plan) != c["plan_hash"] or plan != build_plan(ctx, task_info)
                    or sha256_file(c["adapter"]) != c["adapter_sha256"]):
                raise ValueError("wrong start, final checkpoint, plan or budget")
            for i, up in enumerate(read_jsonl(folder / "updates.jsonl")):
                details = update_record(up, plan["steps"][i], p["v27_arm"], plan["rollout"]["max_new"])
                rows.append({"series": "strength", "status": "measured", "run": run, "arm": p["v27_arm"],
                             "unit": p["unit"], "student": tag(p["student"]), "seed": p["seed"], "update": i+1,
                             "policy_hash": c["update_snapshots"][str(i+1)]["policy_hash"], **details})
        except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
            problems.append(f"{run}: {exc}")
    for c in cells(ctx.cfg):
        rows.extend(evaluations(ctx, c, problems))
    check["missing_evaluations"] = sum(r["status"] == "missing" for r in rows if r["series"].startswith("recovery_"))
    check["ok"] = not problems
    write_jsonl(path, rows)
    return path, rows, check


@lru_cache(maxsize=32)
def _critical(n):
    from .stats import t_ppf
    return t_ppf(.975, n - 1)


def paired(values):
    """Descriptive paired seed interval, in percentage points. Missing pairs never become zeros."""
    import statistics

    n = len(values)
    mean = _mean(values)
    half = _critical(n) * statistics.stdev(values) / math.sqrt(n) if n > 1 else None
    return {"mean": mean, "pairs": n, "ci95": [mean-half, mean+half] if half is not None else None}


def summarize(V, rows, valid=True):
    # S0 controls selection. Never use E scores to choose a larger budget if the selected one fails.
    groups = {}
    for r in rows:
        if r["series"] not in ("recovery_dev", "recovery_test") or r["status"] != "measured":
            continue
        arm, n = r["arm"], r["budget"]
        dev = r["series"] == "recovery_dev"
        if dev and r["update"] is not None:
            if r["update"] == 0:
                arm, n = "after", 0
            elif arm in FIXED:
                n = r["update"]
            elif r["update"] != n:
                continue
        g = groups.setdefault((r["unit"], r["student"], dev, arm, n), {})
        # The same RL snapshot begins each curve. Different GPU batches can break ties in decoding.
        # Use one predeclared baseline for the development comparison (the weak run at step zero).
        if dev and r["update"] == 0 and r["arm"] != "weak":
            continue
        g[r["seed"]] = r

    result = {}
    for unit in V["languages"]:
        for s in V["students"]:
            student_tag = tag(s)

            def get(dev, arm, n=0, unit=unit, student=student_tag):
                return groups.get((unit, student, dev, arm, n), {})

            def delta(a, b, field):
                return paired([a[i][field] - b[i][field] for i in V["seeds"]
                               if a.get(i, {}).get(field) is not None and b.get(i, {}).get(field) is not None])

            def enough(d):
                return d["pairs"] == len(V["seeds"]) and d["mean"] >= -V["margin_pp"]

            def eligible(dev, arm, n):
                p = get(dev, arm, n)
                r = delta(p, get(dev, "before"), "r")
                acc = delta(p, get(dev, "after"), "strict_acc")
                if min(r["pairs"], acc["pairs"]) != len(V["seeds"]):
                    return None
                return enough(r) and enough(acc)

            def summary(p):
                keys = ("r", "strict_acc", "acc", "match", "joint", "truncated", "no_letters", "target_lid_r",
                        "english_r", "teacher_tokens", "teacher_input_tokens", "reference_input_tokens", "seconds")
                return {"seeds": len(p), **{k: _mean([v.get(k) for v in p.values()]) for k in keys}}

            drop = delta(get(True, "after"), get(True, "before"), "r")
            out = {"exploratory": unit == "mgsm-sw", "dev_change_after_rl": drop, "arms": {},
                   "controls": {k: summary(get(False, k)) for k in ("before", "after", "prompt")}}
            for arm in ARMS:
                levels = {}
                for n in V["budgets"]:
                    test = get(False, arm, n)
                    levels[str(n)] = {"dev": summary(get(True, arm, n)), "test": summary(test),
                                          "language_vs_sft": delta(test, get(False, "before"), "r"),
                                          "strict_vs_rl": delta(test, get(False, "after"), "strict_acc"),
                                          "joint_vs_rl": delta(test, get(False, "after"), "joint"),
                                          "dev_pass": eligible(True, arm, n)}
                choice, status = None, "incomplete"
                if not valid:
                    status = "invalid records"
                elif drop["pairs"] == len(V["seeds"]):
                    if enough(drop):
                        status = "no dev drop"
                    elif all(x["dev_pass"] is not None for x in levels.values()):
                        choice = next((n for n in V["budgets"] if levels[str(n)]["dev_pass"]), None)
                        if choice is None:
                            status = "no qualifying budget"
                        else:
                            passed = eligible(False, arm, choice)
                            if passed is not None:
                                status = "met on test" if passed else "missed on test"
                verdict = status if choice is None else f"{status} at {choice}"
                out["arms"][arm] = {"levels": levels, "selected": choice, "estimate": choice,
                                    "status": status, "verdict": verdict, "pairs": drop["pairs"]}
            out["up_minus_control"] = {
                f"{n} vs {control}": {k: delta(get(False, "up", n), get(False, control, n), k)
                                     for k in ("r", "strict_acc", "joint")}
                for n in V["budgets"] for control in ("medium", "full", "down", "weak")}
            result[f"{unit} {tag(s)}"] = out
    return {"measured": result}


def analyze(ctx):
    """Read-only counterpart for rescoring: recompute the rates from replacement response rows."""
    problems, rows = [], []
    for c in cells(ctx.cfg):
        rows.extend(evaluations(ctx, c, problems, audit=False))
    return summarize(ctx.cfg["v27"], rows, valid=not problems)


def write_v27(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v27.json"
    _, rows, check = records(ctx)
    result = summarize(ctx.cfg["v27"], rows, valid=check["ok"])
    result["records"] = check
    write_json(out, result)
    return out, result


def report(result):
    lines = ["== design v27 (OPD strength after RLVR): configs/prereg-v27.json, docs/v27.md",
             "S0-selected problem counts and independent test outcomes (descriptive means)"]
    for key, cell in result["measured"].items():
        label = " (exploratory)" if cell["exploratory"] else ""
        lines.append(key + label + "  " + "  ".join(
            f"{a}: {r['selected'] or '-'} {r['status']}" for a, r in cell["arms"].items()))
    return "\n".join(lines)
