"""Anchor languages: OPD in one, four or eight languages after RLVR on eight languages, read on the languages without OPD."""
from __future__ import annotations

from pathlib import Path

from .grid import (
    PAIR,
    build_plan,
    build_queue,
    eval_hours,
    eval_items,
    gpus_for,
    size_factor,
    tag,
    task,
)
from .records import read_rows
from .util import read_json, read_jsonl, sha256_file, sha256_json, shuffled, write_json, write_jsonl
from .v6 import check_records, export_records
from .v22 import languages
from .v27 import paired
from .v28 import _audit_evaluation, _metrics

FIELDS = ("r", "acc", "numeric_joint", "truncated")


def arms(cfg):
    """{arm: OPD languages, taken in turn}. Every arm has the same number of problems in total."""
    v, every = cfg["v31"], languages(cfg["v22"])
    anchors, targets = v["anchors"], v["targets"]
    if (len(set(anchors)) != len(anchors) or set(anchors) & set(targets) or set(anchors) | set(targets) != set(every)
            or any(u not in targets or a not in anchors for u, a in v["same_branch"].items())):
        raise ValueError("v31: every language is one anchor or one target")
    return {**{a[5:]: [a] for a in anchors}, "four": anchors, "all": every}


def problems(ctx, seed):
    """The same problems in the same order for every arm. A verbatim English copy in any language excludes a problem."""
    every, n = languages(ctx.cfg["v22"]), max(ctx.cfg["v31"]["budgets"])
    ids = sorted(ctx.splits(seed, every[0])["U"])
    for u in every:
        split = ctx.splits(seed, u)
        if sorted(split["U"]) != ids or len(set(ids)) != len(ids) or set(ids).intersection(split["F"] + split["S0"]):
            raise ValueError("v31: overlapping splits or unpaired problems")
    out = []
    for item in shuffled(ids, seed, "v31-opd"):
        same = [ctx.dataset.problem(item, u) for u in every]
        if len({str(p["gold"]) for p in same}) != 1:
            raise ValueError("v31: inconsistent translations")
        if all(p["question"].strip() and (u == "mgsm-en" or p["question"].strip() != p["english_question"].strip())
               for u, p in zip(every, same)):
            out.append(item)
    if len(out) < n:
        raise ValueError("v31: too few distinct problems")
    return out[:n]


def fixed_steps(ctx, p):
    order, n = problems(ctx, p["seed"]), p["updates"]
    if n != len(order) or p["rollout_samples"] != 4 or p["rollout_budget"] != 4 * n or p["plan"] != "opd":
        raise ValueError("v31: wrong budget")
    return [{"method": "opd", "item": x, "unit": p["units"][k % len(p["units"])], "cycle": 2, "condition": "T-def"}
            for k, x in enumerate(order)]


def design(ctx):
    cfg = ctx.cfg
    v, V, E, e = cfg["v31"], cfg["v22"], cfg["eval"], cfg["estimates_hours"]
    s, T, budgets, every = v["student"], v["teacher"], v["budgets"], languages(V)
    keep, n, limit = v["record"]["snapshot_every"], max(budgets), int(V["eval"]["language_limit"])
    if sorted(set(budgets)) != budgets or any(k % keep for k in budgets) or E["samples"] != 4 or n % len(every):
        raise ValueError("v31: incompatible schedule")
    tasks, panels = [], []
    rate = e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)
    for seed in v["seeds"]:
        end = f"{tag(s)}/s{seed}"
        start = f"v22/rl/{end}"
        points = {"sft": {u: f"v22/start/{end}/{u}" for u in every}, "rl": {u: f"{start}/eval/{u}" for u in every}}
        for arm, units in arms(cfg).items():
            run = f"v31/{arm}/{end}"
            tasks.append(task(run, "v31-opd", "train", [start], rate * n / 128, gpus_for(cfg, s, T), student=s, teacher=T,
                              objective="rkl_sample", condition="T-def", unit=units[0], units=units, seed=seed, start=start,
                              plan="opd", v31=True, updates=n, rollout_samples=4, rollout_budget=4 * n,
                              snapshot_every=keep, record_cost=True))
            for k in budgets:
                points[f"{arm}-{k}"] = {}
                for u in every:
                    name = f"{run}/eval" + (f"-u{k}" if k < n else "") + f"/{u}"
                    tasks.append(task(name, "v31-opd", "eval", [run],
                                      eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, limit)), student=s, unit=u,
                                      adapter=run, samples=E["samples"], limit=limit, language=True,
                                      **({"v27_update": k} if k < n else {})))
                    points[f"{arm}-{k}"][u] = name
        panels.append({"seed": seed, "points": points})
    return tasks, panels


def experiment(ctx, existing):
    tasks, panels = design(ctx)
    by = {t["id"]: t for t in existing}
    for t in tasks:
        if t["id"] in by or any(d not in by for d in t["deps"]):
            raise ValueError(f"v31: duplicate or missing control for {t['id']}")
        if t["kind"] == "train":
            src, p = by[t["params"]["start"]]["params"], t["params"]
            if (src["student"], src["seed"], src["plan"], src.get("reward", "strict"), src.get("advantage")) != (
                    p["student"], p["seed"], "rl", "strict", None) or sorted(src["units"]) != sorted(languages(ctx.cfg["v22"])):
                raise ValueError(f"v31: incompatible start for {t['id']}")
        by[t["id"]] = t
    for panel in panels:
        for point in panel["points"].values():
            for u, name in point.items():
                p = by[name]["params"] if name in by else {}
                if (p.get("unit"), p.get("limit")) != (u, int(ctx.cfg["v22"]["eval"]["language_limit"])):
                    raise ValueError(f"v31: missing or different control {name}")
    return tasks


def records(ctx, path=None):
    queue = {t["id"]: t for t in build_queue(ctx)}
    runs = [({**p, "method": "opd", "variant": ":" + name.split("/")[1], "unit": "+".join(p["units"]), "block": t["block"]},
             name, t) for name, t in queue.items() if t["kind"] == "train" and (p := t["params"]).get("v31")]
    spec = {"curve_items": 0, "curve_samples": 4, **ctx.cfg["v31"]["record"]}
    path, rows = export_records(ctx, path, runs=runs, record=spec, name="v31")
    check = check_records(ctx, path, runs=runs, record=spec, name="v31")
    found = check["problems"]
    for p, run, t in runs:
        done = ctx.complete(run)
        if not done:
            continue
        folder = ctx.runs / PAIR / run
        try:
            start, plan = ctx.complete(p["start"]), read_json(folder / "plan.json")
            if (done["start_policy_hash"] != start["final_policy_hash"] or done["updates"] != p["updates"]
                    or done["responses"] != p["rollout_budget"] or sha256_json(plan) != done["plan_hash"]
                    or plan != build_plan(ctx, t) or sha256_file(done["adapter"]) != done["adapter_sha256"]):
                raise ValueError("wrong budget, start or plan")
            for up, step in zip(read_jsonl(folder / "updates.jsonl"), plan["steps"], strict=True):
                if (up["item"], up["unit"], up["responses"]) != (step["item"], step["unit"], 4):
                    raise ValueError("wrong training problem, language or sample count")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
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
                    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                        found.append(f"{name}: {exc}")
                        row["status"] = "invalid"
                rows.append(row)
    check["missing_evaluations"] = sum(r["status"] == "missing" for r in rows if r["series"] == "endpoint")
    check["ok"] = not found
    write_jsonl(path, rows)
    return path, rows, check


def summarize(cfg, panels, values):
    """Means by language and paired differences over the finished seeds. A missing evaluation is never a zero."""
    v, every = cfg["v31"], languages(cfg["v22"])
    targets, anchors, branch = v["targets"], v["anchors"], v["same_branch"]

    def at(p, arm, units, field):
        xs = [values.get(p["points"][arm][u], {}).get(field) for u in units]
        return None if any(x is None for x in xs) else sum(xs) / len(xs)

    def diff(make):
        out = {}
        for f in FIELDS:
            got = [make(p, f) for p in panels]
            out[f] = paired([a - b for a, b in got if a is not None and b is not None])
        return out

    levels = {}
    for arm in panels[0]["points"]:
        levels[arm] = {}
        for u in every:
            have = [values[p["points"][arm][u]] for p in panels if p["points"][arm][u] in values]
            levels[arm][u] = {"seeds": len(have), **{f: sum(x[f] for x in have) / len(have) if have else None for f in FIELDS}}
    differences, transfer, related = {}, {}, {}
    for k in v["budgets"]:
        for a, b in ((f"four-{k}", "rl"), (f"en-{k}", "rl"), (f"all-{k}", "rl"), (f"four-{k}", f"en-{k}"),
                     (f"four-{k}", f"all-{k}")):
            differences[f"{a} minus {b}"] = diff(lambda p, f, a=a, b=b: (at(p, a, targets, f), at(p, b, targets, f)))

        def match(p, f, us, k=k):
            """The anchor from the same branch against the mean of the other anchors, on the same target language."""
            own = [at(p, f"{branch[u][5:]}-{k}", [u], f) for u in us]
            rest = [at(p, f"{a[5:]}-{k}", [u], f) for u in us for a in anchors if a != branch[u]]
            if not rest or any(x is None for x in own + rest):
                return None, None
            return sum(own) / len(own), sum(rest) / len(rest)
        for a in anchors:   # every anchor on every target; no pairing is assumed
            for u in targets:
                transfer[f"{a[5:]}->{u[5:]} at {k}"] = diff(
                    lambda p, f, a=a, u=u, k=k: (at(p, f"{a[5:]}-{k}", [u], f), at(p, "rl", [u], f)))
        for u in branch:
            related[f"{branch[u][5:]}->{u[5:]} at {k}"] = diff(lambda p, f, u=u: match(p, f, [u]))
    return {"expected": len(panels), "languages": every, "targets": targets, "levels": levels,
            "differences": differences, "transfer": transfer, "same_branch_minus_other_anchors": related}


def analyze(ctx):
    panels = design(ctx)[1]
    names = {n for p in panels for point in p["points"].values() for n in point.values()}
    data = {n: _metrics(read_rows(ctx.runs / PAIR / n / "eval.rows.jsonl.gz")) for n in names if ctx.complete(n)}
    return {"measured": summarize(ctx.cfg, panels, data)}


def write_v31(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v31.json"
    _, rows, check = records(ctx)
    data = {r["evaluation"]: r for r in rows if r["series"] == "endpoint" and r["status"] == "measured"}
    result = {"records": check, "measured": summarize(ctx.cfg, design(ctx)[1], data)}
    write_json(path, result)
    return path, result


def report(result):
    def show(x):
        return "-" if x is None else f"{x:.2f}"

    m = result["measured"]

    def line(name, d):
        ci = d["r"]["ci95"] or (None, None)
        return (f"  {name}: r {show(d['r']['mean'])} [{show(ci[0])}, {show(ci[1])}]  acc {show(d['acc']['mean'])}  joint "
                f"{show(d['numeric_joint']['mean'])}  seeds {d['r']['pairs']}/{m['expected']}")

    out = ["== design v31 (anchor languages after RLVR on eight languages; exploratory)",
           "ARM-N = OPD on N problems in total, in one anchor (en, es, zh, ja), in the four anchors or in all eight languages",
           "question-language share r / last-number accuracy / both, percent; finished seeds in brackets"]
    for arm, x in m["levels"].items():
        if any(c["seeds"] for c in x.values()):
            out.append(f"  {arm} " + "  ".join(f"{u[5:]}[{c['seeds']}] {show(c['r'])}/{show(c['acc'])}/{show(c['numeric_joint'])}"
                                               for u, c in x.items() if c["seeds"]))
    if len(out) == 3:
        out.append("  no finished evaluation yet")
    for title, block in (("mean of the languages without an anchor of their own: " + ", ".join(u[5:] for u in m["targets"]),
                          m["differences"]),
                         ("each anchor alone minus the RLVR start", m["transfer"]),
                         ("anchor of the same branch minus the mean of the other anchors, same number of problems",
                          m["same_branch_minus_other_anchors"])):
        rows = [line(k, d) for k, d in block.items() if d["r"]["pairs"]]
        out += [f" {title}", *(rows or ["  no complete pair yet"])]
    return "\n".join(out)
