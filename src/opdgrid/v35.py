"""opd-v35: OPD on 1, 2 or 4 English problems, and on one problem repeated, after RLVR on eight languages."""
from __future__ import annotations

from pathlib import Path

from .grid import PAIR, build_plan, build_queue, eval_hours, eval_items, gpus_for, size_factor, tag, task
from .records import read_rows
from .util import read_json, read_jsonl, sha256_file, sha256_json, write_json, write_jsonl
from .v6 import check_records, export_records
from .v22 import languages
from .v27 import paired
from .v28 import _audit_evaluation, _metrics
from .v31 import problems

FIELDS = ("r", "acc", "numeric_joint", "truncated")
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError)


def fixed_steps(ctx, p):
    """Rollout seeds follow (item, unit, cycle): a repeated problem gets a new cycle, so its solutions are new."""
    n, order = p["updates"], problems(ctx, p["seed"])
    if p["rollout_samples"] != 4 or p["rollout_budget"] != 4 * n or p["plan"] != "opd" or n > len(order):
        raise ValueError("v35: wrong budget")
    same = {"new": False, "same": True}[p["v35"]]
    return [{"method": "opd", "item": order[0 if same else k], "unit": p["unit"], "cycle": 2 + k if same else 2,
             "condition": "T-def"} for k in range(n)]


def design(ctx):
    cfg = ctx.cfg
    v, V, E, e = cfg["v35"], cfg["v22"], cfg["eval"], cfg["estimates_hours"]
    s, T, every, limit = v["student"], v["teacher"], languages(V), int(V["eval"]["language_limit"])
    ref = cfg["v31"]
    if (E["samples"] != 4 or (s, T, v["seeds"]) != (ref["student"], ref["teacher"], ref["seeds"])
            or v["language"] not in ref["anchors"] or set(v["arms"]) != {"new", "same"}):
        raise ValueError("v35: the design extends the single-anchor arm of v31")
    lang, tasks, panels = v["language"], [], []
    rate = e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)
    for seed in v["seeds"]:
        end = f"{tag(s)}/s{seed}"
        start = f"v22/rl/{end}"
        points = {"sft": {u: f"v22/start/{end}/{u}" for u in every}, "rl": {u: f"{start}/eval/{u}" for u in every}}
        for arm, a in v["arms"].items():
            n, run = a["updates"], f"v35/{arm}/{end}"
            if a["evaluate"][-1] != n or v["record"]["snapshot_every"] != 1:
                raise ValueError("v35: every update keeps its adapter and the last one is evaluated")
            tasks.append(task(run, "v35-opd", "train", [start], rate * n / 128, gpus_for(cfg, s, T), student=s, teacher=T,
                              objective="rkl_sample", condition="T-def", unit=lang, seed=seed, start=start, plan="opd",
                              v35=arm, updates=n, rollout_samples=4, rollout_budget=4 * n, snapshot_every=1,
                              record_cost=True))
            for k in a["evaluate"]:
                points[f"{arm}-{k}"] = {}
                for u in every:
                    name = f"{run}/eval" + (f"-u{k}" if k < n else "") + f"/{u}"
                    tasks.append(task(name, "v35-opd", "eval", [run],
                                      eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, limit)), student=s, unit=u,
                                      adapter=run, samples=E["samples"], limit=limit, language=True,
                                      **({"v27_update": k} if k < n else {})))
                    points[f"{arm}-{k}"][u] = name
        old = f"v31/{lang[5:]}/{end}"   # opd-v31 continues the arm "new": the same problems, seeds and language
        for k in ref["budgets"]:
            points[f"new-{k}"] = {u: f"{old}/eval" + (f"-u{k}" if k < max(ref["budgets"]) else "") + f"/{u}" for u in every}
        panels.append({"seed": seed, "points": points})
    return tasks, panels


def experiment(ctx, existing):
    tasks, panels = design(ctx)
    by = {t["id"]: t for t in existing}
    for t in tasks:
        if t["id"] in by or any(d not in by for d in t["deps"]):
            raise ValueError(f"v35: duplicate or missing control for {t['id']}")
        by[t["id"]] = t
    limit = int(ctx.cfg["v22"]["eval"]["language_limit"])
    for panel in panels:
        for point in panel["points"].values():
            for u, name in point.items():
                p = by[name]["params"] if name in by else {}
                if (p.get("unit"), p.get("limit")) != (u, limit):
                    raise ValueError(f"v35: missing or different control {name}")
    return tasks


def records(ctx, path=None):
    queue = {t["id"]: t for t in build_queue(ctx)}
    runs = [({**p, "method": "opd", "variant": ":" + p["v35"], "block": t["block"]}, name, t)
            for name, t in queue.items() if t["kind"] == "train" and (p := t["params"]).get("v35")]
    spec = {"curve_items": 0, "curve_samples": 4, **ctx.cfg["v35"]["record"]}
    path, rows = export_records(ctx, path, runs=runs, record=spec, name="v35")
    check = check_records(ctx, path, runs=runs, record=spec, name="v35")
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
                if (up["item"], up["unit"], up["cycle"], up["responses"]) != (step["item"], step["unit"], step["cycle"], 4):
                    raise ValueError("wrong training problem, repetition or sample count")
        except ERRORS as exc:
            found.append(f"{run}: {exc}")
    # the held-out points of these runs are the endpoint rows below, one per language
    rows = [{**r, "scale": "fraction"} for r in rows if r["series"] == "train_batch"]
    for panel in design(ctx)[1]:
        for arm, point in panel["points"].items():
            for u, name in point.items():
                t = queue[name]
                row = {"series": "endpoint", "scale": "percent", "arm": arm, "unit": u, "seed": panel["seed"],
                       "run": t["params"]["adapter"], "evaluation": name, "status": "missing"}
                if ctx.complete(name):
                    try:
                        row.update(_audit_evaluation(ctx, t), status="measured")
                    except ERRORS as exc:
                        found.append(f"{name}: {exc}")
                        row["status"] = "invalid"
                rows.append(row)
    check["missing_evaluations"] = sum(r["status"] == "missing" and r["run"].startswith("v35/")
                                       for r in rows if r["series"] == "endpoint")
    check["ok"] = not found
    write_jsonl(path, rows)
    return path, rows, check


def order(cfg):
    a = cfg["v35"]["arms"]
    return ["sft", "rl", *(f"new-{k}" for k in a["new"]["evaluate"] + cfg["v31"]["budgets"]),
            *(f"same-{k}" for k in a["same"]["evaluate"])]


def summarize(cfg, panels, values):
    """Means and differences paired by seed, by language and over the languages without OPD. Missing is never zero."""
    every, lang = languages(cfg["v22"]), cfg["v35"]["language"]
    others = [u for u in every if u != lang]
    names = order(cfg)

    def at(p, arm, units, field):
        xs = [values.get(p["points"][arm][u], {}).get(field) for u in units]
        return None if any(x is None for x in xs) else sum(xs) / len(xs)

    def diff(a, b, units):
        out = {}
        for f in FIELDS:
            got = [(at(p, a, units, f), at(p, b, units, f)) for p in panels]
            out[f] = paired([x - y for x, y in got if x is not None and y is not None])
        return out
    levels = {}
    for arm in names:
        levels[arm] = {}
        for u in every:
            have = [values[p["points"][arm][u]] for p in panels if p["points"][arm][u] in values]
            levels[arm][u] = {"seeds": len(have), **{f: (sum(x[f] for x in have) / len(have)
                              if have and all(x[f] is not None for x in have) else None) for f in FIELDS}}
    contrasts = [(a, "rl") for a in names[2:]] + [("new-4", "same-4"), ("new-8", "same-8")]
    groups = {"mean of the languages without OPD": others, **{u[5:]: [u] for u in every}}
    return {"expected": len(panels), "language": lang, "levels": levels,
            "differences": {g: {f"{a} minus {b}": diff(a, b, units) for a, b in contrasts} for g, units in groups.items()}}


def analyze(ctx):
    panels = design(ctx)[1]
    names = {n for p in panels for point in p["points"].values() for n in point.values()}
    data = {n: _metrics(read_rows(ctx.runs / PAIR / n / "eval.rows.jsonl.gz")) for n in names if ctx.complete(n)}
    return {"measured": summarize(ctx.cfg, panels, data)}


def write_v35(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v35.json"
    _, rows, check = records(ctx)
    data = {r["evaluation"]: r for r in rows if r["series"] == "endpoint" and r["status"] == "measured"}
    result = {"records": check, "measured": summarize(ctx.cfg, design(ctx)[1], data)}
    write_json(path, result)
    return path, result


def report(result):
    def show(x):
        return "-" if x is None else f"{x:.2f}"

    m = result["measured"]
    out = ["== design v35 (OPD on very few English problems after RLVR on eight languages; exploratory)",
           "new-N = N different problems, one update each (8 and 32 from opd-v31); same-N = one problem, N updates",
           "question-language share r / last-number accuracy / both, percent; finished seeds in brackets"]
    for arm, x in m["levels"].items():
        if any(c["seeds"] for c in x.values()):
            out.append(f"  {arm} " + "  ".join(f"{u[5:]}[{c['seeds']}] {show(c['r'])}/{show(c['acc'])}/{show(c['numeric_joint'])}"
                                               for u, c in x.items() if c["seeds"]))
    if len(out) == 3:
        out.append("  no finished evaluation yet")
    for group, block in m["differences"].items():
        rows = []
        for k, d in block.items():
            if d["acc"]["pairs"]:
                lo, hi = d["r"]["ci95"] or (None, None)
                rows.append(f"  {k}: r {show(d['r']['mean'])} [{show(lo)}, {show(hi)}]  acc {show(d['acc']['mean'])}  joint "
                            f"{show(d['numeric_joint']['mean'])}  seeds {d['acc']['pairs']}/{m['expected']}")
        out += [f" {group}", *rows] if rows else []
    return "\n".join(out)
