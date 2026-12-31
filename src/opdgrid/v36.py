"""Matched loss budgets and a common RLVR continuation for the four single anchors of opd-v31."""
from __future__ import annotations

import math
from pathlib import Path

from . import v31, v36_stats
from .grid import PAIR, build_plan, build_queue, eval_hours, eval_items, gpus_for, size_factor, tag, task
from .records import read_rows
from .util import read_json, read_jsonl, sha256_file, sha256_json, shuffled, write_json, write_jsonl
from .v6 import train_series
from .v22 import languages
from .v28 import _audit_evaluation, _metrics


def fixed_steps(ctx, p):
    v, ref = ctx.cfg["v36"], ctx.cfg["v31"]
    seed, n = p["seed"], p["updates"]
    if p["rollout_samples"] != 4 or p["rollout_budget"] != 4 * n:
        raise ValueError("v36: wrong response budget")
    if p["plan"] == "opd":
        if p["units"] != [p["unit"]] or p["unit"] not in v["anchors"] or p["loss_tokens"] != v["loss_tokens"]:
            raise ValueError("v36: wrong anchor or loss budget")
        return [{**step, "v36": {"tokens": p["loss_tokens"]}} for step in v31.fixed_steps(ctx, p)]
    every = languages(ctx.cfg["v22"])
    if p["plan"] != "rl" or n != v["resume_updates"] or p["units"] != every:
        raise ValueError("v36: wrong continuation")
    excluded = set(v31.problems(ctx, seed))
    offset = ref["seeds"].index(seed) % len(every)
    order = {}
    for unit in every:
        remaining = sorted(set(ctx.splits(seed, unit)["U"]) - excluded)
        order[unit] = shuffled(remaining, seed, "v36-resume", unit)
    steps = []
    for i in range(n):
        unit = every[(i + offset) % len(every)]
        if i // len(every) >= len(order[unit]):
            raise ValueError("v36: too few disjoint continuation items")
        item = order[unit][i // len(every)]
        # Exactly one group. No reward-dependent replacement, even for a zero advantage.
        steps.append({"method": "rl", "item": item, "unit": unit, "cycle": 3, "condition": "T-def"})
    return steps


def design(ctx):
    cfg = ctx.cfg
    v, ref, e = cfg["v36"], cfg["v31"], cfg["estimates_hours"]
    s, teacher, anchors = ref["student"], ref["teacher"], v["anchors"]
    every, limit = languages(cfg["v22"]), int(cfg["v22"]["eval"]["language_limit"])
    budgets, keep = ref["budgets"], ref["record"]["snapshot_every"]
    total, gap = v["resume_updates"], v["resume_every"]
    if (not 0 < gap <= 25 or total <= 0 or total % gap or not 0 < keep <= 25
            or any(b - a > 25 for a, b in zip([0] + budgets, budgets))
            or anchors != ref["anchors"] or v["loss_tokens"] != 64
            or len(set(ref["seeds"])) != len(ref["seeds"])):
        raise ValueError("v36: incompatible anchors, seeds, loss budget or recording schedule")
    tasks, panels = [], []
    controls = {"rl", "sft"} | {f"{u[5:]}-{k}" for u in anchors for k in budgets}

    def add(arm, start, units, schedule, method, interval):
        run = f"v36/{arm}/{tag(s)}/s{seed}"
        n = schedule[-1]
        block = "v36-opd" if method == "opd" else "v36-resume"
        rate = e[f"{method}_128"] * size_factor(cfg, s)
        extra = {}
        if method == "opd":
            extra.update(teacher=teacher, condition="T-def", objective="rkl_sample", loss_tokens=v["loss_tokens"])
            rate += e["teacher_pass_128"] * size_factor(cfg, teacher)
        tasks.append(task(run, block, "train", [start], rate * n / 128, gpus_for(cfg, s, extra.get("teacher")),
                          student=s, unit=units[0], units=units, seed=seed, start=start, plan=method, v36=True,
                          updates=n, rollout_samples=4, rollout_budget=n * 4, snapshot_every=interval,
                          record_cost=True, **extra))
        for k in schedule:
            point = points[f"{arm}-{k}"] = {}
            for u in every:
                name = f"{run}/eval" + (f"-u{k}" if k < n else "") + f"/{u}"
                tasks.append(task(name, block, "eval", [run], eval_hours(cfg, s, u, 4, eval_items(ctx, u, limit)),
                                  student=s, unit=u, adapter=run, samples=4, limit=limit, language=True,
                                  **({"v27_update": k} if k < n else {})))
                point[u] = name
        return run

    for panel in v31.design(ctx)[1]:
        seed = panel["seed"]
        points = {k: p for k, p in panel["points"].items() if k in controls}
        start = f"v22/rl/{tag(s)}/s{seed}"
        sources = {"rl": start}
        for u in anchors:
            sources[u[5:]] = add(f"matched-{u[5:]}", start, [u], budgets, "opd", keep)
        for anchor, source in sources.items():
            add(f"resume-{anchor}", source, every, list(range(gap, total + 1, gap)), "rl", gap)
        panels.append({"seed": seed, "points": points})
    return tasks, panels


def experiment(ctx, existing):
    tasks, panels = design(ctx)
    by = {t["id"]: t for t in existing}
    for t in tasks:
        if t["id"] in by or any(d not in by for d in t["deps"]):
            raise ValueError(f"v36: duplicate or missing dependency for {t['id']}")
        by[t["id"]] = t
    for panel in panels:
        for point in panel["points"].values():
            for unit, name in point.items():
                p = by.get(name, {}).get("params", {})
                if (p.get("unit"), p.get("limit"), p.get("samples"), p.get("student")) != (
                        unit, int(ctx.cfg["v22"]["eval"]["language_limit"]), 4, ctx.cfg["v31"]["student"]):
                    raise ValueError(f"v36: missing or different control {name}")
    return tasks


def _verify_step(row, step, k):
    if (row["step"], row["method"], row["item"], row["unit"], row["cycle"], row["responses"]) != (
            k - 1, step["method"], step["item"], step["unit"], step["cycle"], 4):
        raise ValueError(f"update {k}: wrong training problem, order, method or sample count")
    rewards = row["strict_rewards"] if step["method"] == "opd" else row["rewards"]
    if (len(rewards) != 4 or any(x not in (0, 1) for x in rewards)
            or not math.isfinite(row["gradient_norm"]) or row["gradient_norm"] < 0):
        raise ValueError(f"update {k}: missing training scores or invalid norm")
    if step["method"] == "rl":
        if len(row["tries"]) != 1 or row["tries"][0]["rewards"] != rewards:
            raise ValueError(f"update {k}: changed RLVR sample")
        return
    for key in ["r", "truncated", "response_tokens"]:
        if len(row[key]) != 4:
            raise ValueError(f"update {k}: incomplete {key}")
    if (any(x is not None and not 0 <= x <= 1 for x in row["r"]) or any(x not in (0, 1) for x in row["truncated"])
            or not math.isfinite(row["kl_mean"]) or min(row["response_tokens"]) < 1
            or min(row["prompt_tokens"], row["teacher_prompt_tokens"]) < 1):
        raise ValueError(f"update {k}: invalid OPD measurements")
    if "v36" not in step:
        return
    from .v36_train import WIDTH, loss_positions
    counts = list(map(len, loss_positions(row["response_tokens"], step["v36"]["tokens"])))
    if (row["loss_tokens_per_response"] != counts or row["loss_tokens"] != sum(counts)
            or not math.isfinite(row["loss_kl"]) or row["loss_kl"] != -row["teacher_logprob_gap"]):
        raise ValueError(f"update {k}: wrong loss budget or teacher signal")
    for key in ("english_r", "target_lid_r"):
        if len(row[key]) != 4 or any(x is not None and not 0 <= x <= 1 for x in row[key]):
            raise ValueError(f"update {k}: invalid {key}")
    if (row["no_letters"] != [int(r is None) for r in row["r"]] or len(row["gradient_layout"]) != 64
            or len(row["gradient_sketch"]) != WIDTH or not all(map(math.isfinite, row["gradient_sketch"]))):
        raise ValueError(f"update {k}: invalid language or gradient record")


def _training(ctx, task, done, base):
    name, p = task["id"], task["params"]
    folder = ctx.runs / PAIR / name
    plan = read_json(folder / "plan.json")
    start = ctx.complete(p["start"])
    if (not start or done["start_policy_hash"] != start["final_policy_hash"]
            or sha256_file(start["adapter"]) != start["adapter_sha256"]
            or done["updates"] != p["updates"] or done["responses"] != p["rollout_budget"]
            or sha256_json(plan) != done["plan_hash"] or plan != build_plan(ctx, task)
            or sha256_file(done["adapter"]) != done["adapter_sha256"]):
        raise ValueError("wrong budget, start, plan or final adapter")
    snapshots = done["update_snapshots"]
    if (set(snapshots) != {str(k) for k in range(p["snapshot_every"], p["updates"] + 1, p["snapshot_every"])}
            or snapshots[str(p["updates"])]["policy_hash"] != done["final_policy_hash"]):
        raise ValueError("incomplete adapter history")
    updates = read_jsonl(folder / "updates.jsonl")
    series = train_series(updates)
    rows = []
    for k, (row, step, score) in enumerate(zip(updates, plan["steps"], series, strict=True), 1):
        _verify_step(row, step, k)
        if score["train_strict_reward"] is None:
            raise ValueError(f"update {k}: missing training reward")
        snap = snapshots.get(str(k))
        if snap is not None and (not snap["policy_hash"] or snap["step"] != k or snap["responses"] != 4 * k
                                 or sha256_file(snap["adapter"]) != snap["adapter_sha256"]):
            raise ValueError(f"update {k}: wrong adapter digest")
        rows.append({**row, **score, **base, "status": "measured", "checkpoint": snap,
                     "start_policy_hash": done["start_policy_hash"], "plan_hash": done["plan_hash"]})
    if p.get("v36") and p["plan"] == "opd" and len({r["gradient_layout"] for r in rows}) != 1:
        raise ValueError("gradient layout changed within a run")
    return rows


def _endpoints(ctx, panels, queue, invalid, problems):
    for panel in panels:
        for arm, point in panel["points"].items():
            for unit, name in point.items():
                t = queue[name]
                p = t["params"]
                run = p["adapter"]
                row = {"series": "endpoint", "scale": "percent", "arm": arm, "unit": unit, "seed": panel["seed"],
                       "run": run, "evaluation": name, "status": "missing",
                       "update": p.get("v27_update", queue[run]["params"].get("updates"))}
                if ctx.complete(name):
                    try:
                        if run in invalid:
                            raise ValueError("training failed verification")
                        scores = _audit_evaluation(ctx, t)
                        if row["update"] is None:
                            row["update"] = ctx.complete(run)["updates"]
                        row.update(scores, status="measured")
                    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError) as exc:
                        problems.append(f"{name}: {exc}")
                        row["status"] = "invalid"
                yield row


def records(ctx, path=None, *, include_diagnostics=False):
    path = Path(path) if path else ctx.runs / "analysis" / "v36-records.jsonl"
    queue = {t["id"]: t for t in build_queue(ctx)}
    panels = design(ctx)[1]
    controls = {u[5:] for u in ctx.cfg["v36"]["anchors"]}
    runs = [t for t in queue.values() if t["kind"] == "train" and
            (t["params"].get("v36") or t["params"].get("v31") and t["id"].split("/")[1] in controls)]
    rows, problems, invalid, missing = [], [], set(), 0
    for t in runs:
        name, p = t["id"], t["params"]
        base = {"series": "train_batch", "scale": "fraction", "run": name, "arm": name.split("/")[1],
                "seed": p["seed"], "block": t["block"], "source": p["start"]}
        done = ctx.complete(name)
        if not done:
            missing += 1
            rows.append({**base, "status": "missing"})
            continue
        try:
            if p["start"] in invalid:
                raise ValueError("starting run failed verification")
            rows.extend(_training(ctx, t, done, base))
        except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
            invalid.add(name)
            problems.append(f"{name}: {exc}")
            rows.append({**base, "status": "invalid"})
    rows.extend(_endpoints(ctx, panels, queue, invalid, problems))
    check = {"runs": len(runs), "finished": len(runs) - missing - len(invalid), "missing": missing,
             "invalid": len(invalid), "file": str(path), "problems": problems, "ok": not problems,
             "missing_evaluations": sum(r["series"] == "endpoint" and r["status"] == "missing" for r in rows)}
    if include_diagnostics:
        from .v36_diagnostics import diagnostics
        check["diagnostics"] = diagnostics(rows)
    # The raw, restartable update files retain the projection. Avoid a second ~90 MB copy.
    for row in rows:
        row.pop("gradient_sketch", None)
    path.parent.mkdir(exist_ok=True, parents=True)
    write_jsonl(path, rows)
    if read_jsonl(path) != rows:
        raise ValueError("v36: failed to round-trip exported records")
    return path, rows, check


def _summary(ctx, rows):
    return v36_stats.summarize(rows, ctx.cfg["v31"]["seeds"], languages(ctx.cfg["v22"]))


def analyze(ctx):
    """Fast preview only. write_v36 checks the provenance of both sources before reporting."""
    rows = [{"series": "endpoint", "arm": arm, "seed": panel["seed"], "unit": u, "status": "measured",
             **_metrics(read_rows(ctx.runs / PAIR / name / "eval.rows.jsonl.gz"))}
            for panel in design(ctx)[1] for arm, point in panel["points"].items() for u, name in point.items()
            if ctx.complete(name)]
    return {"measured": _summary(ctx, rows), "preview": True}


def write_v36(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v36.json"
    _, rows, check = records(ctx, include_diagnostics=True)
    measured = _summary(ctx, rows)
    check["problems"].extend(measured["problems"])
    check["ok"] = not check["problems"]
    diagnostics = check.pop("diagnostics")
    result = {"records": check, "measured": measured, "diagnostics": diagnostics}
    write_json(path, result)
    return path, result


def report(result):
    title = "== design v36  matched OPD loss tokens and RLVR continuation"
    if result.get("preview"):
        title += " (unaudited preview)"
    lines = [title, *v36_stats.summary_lines(result["measured"])]
    for baseline, arms in (("rl", ("en-32", "es-32", "matched-en-32", "matched-es-32")),
                           ("resume-rl-100", ("resume-en-100", "resume-es-100"))):
        for arm in arms:
            contrast = f"{arm} minus {baseline}"
            bn = result["measured"]["differences"][contrast].get("mgsm-bn")
            if bn and bn["r"]["pairs"]:
                lines.append(f"  -> Bengali {contrast}  r {bn['r']['mean']:+.2f}  acc {bn['acc']['mean']:+.2f}"
                             f"  joint {bn['numeric_joint']['mean']:+.2f} pp  pairs {bn['r']['pairs']}")
    if "records" in result:
        check = result["records"]
        lines.append(f"  -> {check['finished']}/{check['runs']} training histories verified including v31, "
                     f"{check['missing_evaluations']} evaluations pending, {len(check['problems'])} problems")
    return "\n".join(lines)
