"""Fresh matched OPD runs for five anchors, ten direct controls and two mixtures."""
from pathlib import Path

from . import v34, v36, v37_stats
from .grid import build_queue, eval_hours, gpus_for, size_factor, tag, task
from .util import GLOBAL, read_jsonl, write_json, write_jsonl
from .v22 import languages
from .v28 import _audit_evaluation


def design(ctx):
    cfg = ctx.cfg
    spec = cfg["v37"]
    ref = cfg[spec["groups_from"]]
    targets = v34.tested(ref)
    arms = {**v34.arms(ref), **{"direct-" + u: [u] for u in targets}}
    n, limit = ref["problems"], ref["test_problems"]
    interval = ref["record"]["snapshot_every"]
    if (not 0 < interval <= 25 or not 0 < limit <= 100 or cfg["eval"]["samples"] != 4
            or spec["schedule"] != list(range(interval, n + 1, interval)) or n <= 0 or n % interval
            or any(n % len(units) for units in arms.values())):
        raise ValueError("v37: unequal OPD budgets or incomplete checkpoint schedule")
    tasks, panels = [], []
    estimates = cfg["estimates_hours"]
    for model, m in ref["models"].items():
        student, teacher = m["student"], m["teacher"]
        rate = (estimates["opd_128"] * size_factor(cfg, student)
                + estimates["teacher_pass_128"] * size_factor(cfg, teacher))
        if not 1 <= len(m["seeds"]) <= 8 or len(set(m["seeds"])) != len(m["seeds"]):
            raise ValueError("v37: expected 1 to 8 distinct paired seeds")
        for seed in m["seeds"]:
            end = f"{tag(student)}/s{seed}"
            start = f"{m['start']}/rl/{end}"
            points = {}
            panels.append({"model": model, "seed": seed, "points": points})
            for arm, units in [("sft", []), ("rl", []), *arms.items()]:
                prefix = f"v37/{arm}/{end}"
                adapter = f"handoff/{end}" if arm == "sft" else start
                block = "v37-start"
                if units:
                    adapter, block = prefix, "v37-opd"
                    train_units = [GLOBAL + lang for lang in units]
                    tasks.append(task(adapter, block, "train", [start], rate * n / 128,
                                      gpus_for(cfg, student, teacher), student=student, teacher=teacher,
                                      objective="rkl_sample", condition="T-def", unit=train_units[0],
                                      units=train_units, seed=seed, start=start, plan="opd", v37=True,
                                      updates=n, rollout_samples=4, rollout_budget=4*n,
                                      snapshot_every=interval, record_cost=True))
                # Direct OPD is the target's own control, never one of the five anchors.
                for k in spec["schedule"] if units else [0]:
                    for u in units if arm.startswith("direct-") else targets:
                        name = f"{prefix}/eval-u{k}/{u}"
                        points[arm, k, u] = name
                        unit = GLOBAL + u
                        tasks.append(task(name, block, "eval", [adapter],
                                          eval_hours(cfg, student, unit, 4, limit),
                                          student=student, unit=unit, adapter=adapter, samples=4,
                                          limit=limit, language=True, **({"v27_update": k} if 0 < k < n else {})))
    return tasks, panels


def experiment(ctx, existing):
    tasks, _ = design(ctx)
    by = {t["id"]: t for t in existing}
    for t in tasks:
        if t["id"] in by or any(d not in by for d in t["deps"]):
            raise ValueError(f"v37: duplicate or missing control for {t['id']}")
        p = t["params"]
        if t["kind"] == "train":
            src = by[p["start"]]["params"]
            if ((src["student"], src["seed"], src["plan"], src.get("reward", "strict"), src.get("advantage"))
                    != (p["student"], p["seed"], "rl", "strict", None)
                    or src["units"] != languages(ctx.cfg["v22"])):
                raise ValueError(f"v37: incompatible RLVR checkpoint for {t['id']}")
        by[t["id"]] = t
    return tasks


def records(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v37-records.jsonl"
    queue = {t["id"]: t for t in build_queue(ctx)}
    rows, problems, invalid = [], [], set()
    errors = (OSError, EOFError, ValueError, KeyError, TypeError, IndexError, RuntimeError)
    runs = [t for t in queue.values() if t["kind"] == "train" and t["params"].get("v37")]
    absent = set()
    for t in runs:
        name, p = t["id"], t["params"]
        base = {"series": "train_batch", "scale": "fraction", "run": name,
                "arm": name.split("/")[1], "seed": p["seed"], "block": t["block"], "source": p["start"]}
        done = ctx.complete(name)
        if not done:
            absent.add(name)
            rows.append({**base, "status": "missing"})
            continue
        try:
            rows.extend(v36._training(ctx, t, done, base))
        except errors as exc:
            invalid.add(name)
            problems.append(f"{name}: {exc}")
            rows.append({**base, "status": "invalid"})
    for panel in design(ctx)[1]:
        for (arm, k, u), name in panel["points"].items():
            t = queue[name]
            run = t["params"]["adapter"]
            row = {"series": "endpoint", "scale": "percent", "status": "missing", "model": panel["model"],
                   "seed": panel["seed"], "unit": u, "arm": arm, "update": k, "run": run, "evaluation": name}
            if ctx.complete(name):
                try:
                    if run in invalid or run in absent:
                        raise ValueError("invalid training history")
                    row.update(_audit_evaluation(ctx, t), status="measured")
                except errors as exc:
                    problems.append(f"{name}: {exc}")
                    row["status"] = "invalid"
            rows.append(row)
    path.parent.mkdir(exist_ok=True, parents=True)
    write_jsonl(path, rows)
    if read_jsonl(path) != rows:
        raise ValueError("v37: record export mismatch")
    return path, rows, {"runs": len(runs), "finished": len(runs)-len(absent)-len(invalid), "missing": len(absent),
                        "invalid": len(invalid), "file": str(path), "problems": problems, "ok": not problems,
                        "missing_evaluations": sum(r["series"] == "endpoint" and r["status"] == "missing" for r in rows)}


def write_v37(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v37.json"
    _, rows, check = records(ctx)
    result = {"records": check, "measured": v37_stats.summarize(ctx.cfg, rows)}
    write_json(path, result)
    return path, result


def report(result):
    return v37_stats.report(result)
