"""opd-v34: one OPD anchor per language group, tested on the other languages of that group, for four students."""
from __future__ import annotations

from pathlib import Path

from .global_mgsm import TRAIN
from .grid import PAIR, build_plan, build_queue, eval_hours, gpus_for, size_factor, tag, task
from .records import read_rows
from .util import GLOBAL, read_json, read_jsonl, sha256_file, sha256_json, shuffled, write_json, write_jsonl
from .v6 import check_records, export_records
from .v22 import languages
from .v27 import paired
from .v28 import _audit_evaluation, _metrics

FIELDS = ("r", "acc", "numeric_joint", "truncated")
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError)


def anchors(v):
    return [g["anchor"] for g in v["groups"].values()]


def tested(v):
    return {u: g["anchor"] for g in v["groups"].values() for u in g["tested"]}


def arms(v):
    """{arm: OPD languages, taken in turn}. Every arm has the same problems and the same number of problems."""
    own, targets = anchors(v), tested(v)
    if len({*own, *targets}) != len(own) + sum(len(g["tested"]) for g in v["groups"].values()) or len(own) < 2:
        raise ValueError("v34: every language belongs to one group, as its anchor or as a tested language")
    return {**{a: [a] for a in own}, "anchors": own, "all": own + list(targets)}


def fixed_steps(ctx, p):
    n = p["updates"]
    if p["rollout_samples"] != 4 or p["rollout_budget"] != 4 * n or p["plan"] != "opd" or n > len(TRAIN):
        raise ValueError("v34: wrong budget")
    return [{"method": "opd", "item": x, "unit": p["units"][k % len(p["units"])], "cycle": 2, "condition": "T-def"}
            for k, x in enumerate(shuffled(TRAIN, p["seed"], "v34-opd")[:n])]


def design(ctx):
    cfg = ctx.cfg
    v, E, e = cfg["v34"], cfg["eval"], cfg["estimates_hours"]
    n, limit, every = v["problems"], v["test_problems"], arms(v)
    if E["samples"] != 4 or not 0 < limit <= 100 or any(n % len(units) for units in every.values()):
        raise ValueError("v34: incompatible schedule")
    tasks, panels = [], []
    for name, m in v["models"].items():
        s, T = m["student"], m["teacher"]
        rate = e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)

        def evaluate(prefix, adapter, block, s=s):
            out = {}
            for u in tested(v):
                unit = GLOBAL + u
                out[u] = f"{prefix}/{u}"
                tasks.append(task(out[u], block, "eval", [adapter], eval_hours(cfg, s, unit, E["samples"], limit),
                                  student=s, unit=unit, adapter=adapter, samples=E["samples"], limit=limit, language=True))
            return out
        for seed in m["seeds"]:
            end = f"{tag(s)}/s{seed}"
            start = f"{m['start']}/rl/{end}"
            points = {"sft": evaluate(f"v34/sft/{end}", f"handoff/{end}", "v34-start"),
                      "rl": evaluate(f"v34/rl/{end}", start, "v34-start")}
            for arm, langs in every.items():
                run, units = f"v34/{arm}/{end}", [GLOBAL + x for x in langs]
                tasks.append(task(run, "v34-opd", "train", [start], rate * n / 128, gpus_for(cfg, s, T), student=s,
                                  teacher=T, objective="rkl_sample", condition="T-def", unit=units[0], units=units,
                                  seed=seed, start=start, plan="opd", v34=True, updates=n, rollout_samples=4,
                                  rollout_budget=4 * n, snapshot_every=v["record"]["snapshot_every"], record_cost=True))
                points[arm] = evaluate(run + "/eval", run, "v34-opd")
            panels.append({"model": name, "seed": seed, "points": points})
    return tasks, panels


def experiment(ctx, existing):
    tasks, _ = design(ctx)
    by = {t["id"]: t for t in existing}
    for t in tasks:
        if t["id"] in by or any(d not in by for d in t["deps"]):
            raise ValueError(f"v34: duplicate or missing control for {t['id']}")
        if t["kind"] == "train":
            src, p = by[t["params"]["start"]]["params"], t["params"]
            if (src["student"], src["seed"], src["plan"], src.get("reward", "strict"), src.get("advantage")) != (
                    p["student"], p["seed"], "rl", "strict", None) or src["units"] != languages(ctx.cfg["v22"]):
                raise ValueError(f"v34: incompatible start for {t['id']}")
        by[t["id"]] = t
    return tasks


def records(ctx, path=None):
    queue = {t["id"]: t for t in build_queue(ctx)}
    runs = [({**p, "method": "opd", "variant": ":" + name.split("/")[1], "unit": "+".join(p["units"]), "block": t["block"]},
             name, t) for name, t in queue.items() if t["kind"] == "train" and (p := t["params"]).get("v34")]
    spec = {"curve_items": 0, "curve_samples": 4, **ctx.cfg["v34"]["record"]}
    path, rows = export_records(ctx, path, runs=runs, record=spec, name="v34")
    check = check_records(ctx, path, runs=runs, record=spec, name="v34")
    found = check["problems"]
    for p, run, t in runs:
        done = ctx.complete(run)
        if not done:
            continue
        folder = ctx.runs / PAIR / run
        try:
            plan = read_json(folder / "plan.json")
            if (done["start_policy_hash"] != ctx.complete(p["start"])["final_policy_hash"] or done["updates"] != p["updates"]
                    or done["responses"] != p["rollout_budget"] or sha256_json(plan) != done["plan_hash"]
                    or plan != build_plan(ctx, t) or sha256_file(done["adapter"]) != done["adapter_sha256"]):
                raise ValueError("wrong budget, start or plan")
            for up, step in zip(read_jsonl(folder / "updates.jsonl"), plan["steps"], strict=True):
                if (up["item"], up["unit"], up["responses"]) != (step["item"], step["unit"], 4):
                    raise ValueError("wrong training problem, language or sample count")
        except ERRORS as exc:
            found.append(f"{run}: {exc}")
    # the held-out points of these runs are the endpoint rows below, one per tested language
    rows = [{**r, "scale": "fraction"} for r in rows if r["series"] == "train_batch"]
    for panel in design(ctx)[1]:
        for arm, point in panel["points"].items():
            for u, name in point.items():
                t = queue[name]
                row = {"series": "endpoint", "scale": "percent", "model": panel["model"], "arm": arm, "unit": u,
                       "seed": panel["seed"], "run": t["params"]["adapter"], "evaluation": name, "status": "missing"}
                if ctx.complete(name):
                    try:
                        row.update(_audit_evaluation(ctx, t), status="measured")
                    except ERRORS as exc:
                        found.append(f"{name}: {exc}")
                        row["status"] = "invalid"
                rows.append(row)
    check["missing_evaluations"] = sum(r["status"] == "missing" for r in rows if r["series"] == "endpoint")
    check["ok"] = not found
    write_jsonl(path, rows)
    return path, rows, check


def summarize(cfg, panels, values):
    """Per model: means, and differences paired by seed. A missing evaluation is never a zero."""
    v = cfg["v34"]
    own, targets = anchors(v), tested(v)
    out = {}
    for name in v["models"]:
        group = [p for p in panels if p["model"] == name]

        def at(p, arm, units, field):
            xs = [values.get(p["points"][arm][u], {}).get(field) for u in units]
            return None if any(x is None for x in xs) else sum(xs) / len(xs)

        def diff(make, group=group):
            got = {f: [make(p, f) for p in group] for f in FIELDS}
            return {f: paired([a - b for a, b in xs if a is not None and b is not None]) for f, xs in got.items()}

        def matched(p, f, units, at=at):
            """The anchor of the group against the mean of the other anchors, on the same tested languages."""
            mine = [at(p, targets[u], [u], f) for u in units]
            rest = [at(p, a, [u], f) for u in units for a in own if a != targets[u]]
            if any(x is None for x in mine + rest):
                return None, None
            return sum(mine) / len(mine), sum(rest) / len(rest)
        levels = {}
        for arm in ("sft", "rl", *arms(v)):
            levels[arm] = {}
            for u in targets:
                have = [values[p["points"][arm][u]] for p in group if p["points"][arm][u] in values]
                levels[arm][u] = {"seeds": len(have), **{f: (sum(x[f] for x in have) / len(have)
                                  if have and all(x[f] is not None for x in have) else None) for f in FIELDS}}
        every = list(targets)
        effects = {f"{a} minus {b}": diff(lambda p, f, a=a, b=b: (at(p, a, every, f), at(p, b, every, f)))
                   for a, b in (("rl", "sft"), ("anchors", "rl"), ("anchors", own[0]), ("anchors", "all"))}
        groups = {f"{targets[u]}->{u}": diff(lambda p, f, u=u: matched(p, f, [u])) for u in every}
        groups["all tested languages"] = diff(lambda p, f: matched(p, f, every))
        out[name] = {"expected": len(group), "levels": levels, "differences": effects, "own_anchor_minus_others": groups}
    return out


def analyze(ctx):
    panels = design(ctx)[1]
    names = {n for p in panels for point in p["points"].values() for n in point.values()}
    data = {n: _metrics(read_rows(ctx.runs / PAIR / n / "eval.rows.jsonl.gz")) for n in names if ctx.complete(n)}
    return {"measured": summarize(ctx.cfg, panels, data)}


def write_v34(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v34.json"
    _, rows, check = records(ctx)
    data = {r["evaluation"]: r for r in rows if r["series"] == "endpoint" and r["status"] == "measured"}
    result = {"records": check, "measured": summarize(ctx.cfg, design(ctx)[1], data)}
    write_json(path, result)
    return path, result


def report(result):
    def show(x):
        return "-" if x is None else f"{x:.2f}"

    out = ["== design v34 (one OPD anchor per language group, four students; exploratory)",
           "arm = OPD language; anchors = all anchors in turn; all = anchors and tested languages in turn; same problems",
           "question-language share r / last-number accuracy / both, percent; finished seeds in brackets"]
    for model, m in result["measured"].items():
        body = []
        for arm, x in m["levels"].items():
            if any(c["seeds"] for c in x.values()):
                body.append(f"  {arm} " + "  ".join(f"{u}[{c['seeds']}] {show(c['r'])}/{show(c['acc'])}/{show(c['numeric_joint'])}"
                                                    for u, c in x.items() if c["seeds"]))
        for title, block in (("mean of the tested languages", m["differences"]),
                             ("anchor of the group minus the mean of the other anchors", m["own_anchor_minus_others"])):
            rows = []
            for k, d in block.items():
                if d["acc"]["pairs"]:
                    lo, hi = d["r"]["ci95"] or (None, None)
                    rows.append(f"  {k}: r {show(d['r']['mean'])} [{show(lo)}, {show(hi)}]  acc {show(d['acc']['mean'])}  "
                                f"joint {show(d['numeric_joint']['mean'])}  seeds {d['acc']['pairs']}/{m['expected']}")
            body += [f" {title}", *rows] if rows else []
        out += [f"-- {model}", *(body or ["  no finished evaluation yet"])]
    return "\n".join(out)
