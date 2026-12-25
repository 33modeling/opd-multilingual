"""Design v19: both training orders in two more languages (Qwen3) and in a second model family (OLMo 3).

Per cell (student, unit, seed) the five points of the v16 confirmation, with the same ids and plans:
  start    start/S/s<seed>/u                                  the SFT handoff on E_u
  rl       rl/S/u/s<seed>                                     RLVR from the handoff
  rkl      opd/S/T/T-def+rkl_sample/u/s<seed>                 reverse-KL OPD from the handoff
  rkl>rl   rl+after-rkl_sample/S/u/s<seed>                    RLVR after that OPD run
  rl>rkl   opd/S/T/T-def+rkl_sample+after-rl/u/s<seed>        OPD after that RLVR run
A task that an earlier design has is reused when its parameters are identical, and is an error when they differ.

Tests (configs/prereg-v19.json; pair = (student, unit, seed), cluster = (student, seed), v14.clustered, Holm per family):
  languages  L1  [r(rkl>rl) - r(rkl)] - [r(rl) - r(start)] > 0 on zh and es (equal weight per unit)
             L2  r(rl>rkl) - r(rl) > 0 on zh and es
  olmo       O1  r(rkl>rl) - r(rkl) > -margin on bn (RLVR after OPD keeps the language)
             O2  r(rl>rkl) - r(rl) > 0 on bn
The contrast of L1 is measured only for OLMo: its handoff may already write little in the question language, and then
the fall during RLVR that L1 subtracts has no room.
"""
from __future__ import annotations

from pathlib import Path

from .domains import eval_record
from .grid import (PAIR, build_queue, eval_hours, eval_items, gpus_for, model_size, size_factor, tag, task, v4_arm_id)
from .records import read_rows
from .stats import holm, mde
from .util import read_json, write_json
from .v6 import check_records, export_records
from .v14 import clustered

ALPHA = 0.05
POINTS = ("start", "rl", "rkl", "rkl>rl", "rl>rkl")
FAMILIES = {"languages": ("L1", "L2"), "olmo": ("O1", "O2")}
FIELDS = ("acc", "strict_acc", "format", "truncated", "tokens", "r")


def cells(cfg):
    """[{group, student, teacher, unit, seed, key, handoff, ids: {point: checkpoint}, evals: {point: evaluation}}]"""
    out, seen = [], set()
    if set(cfg["v19"]["groups"]) != set(FAMILIES):
        raise ValueError("v19: the registered groups are " + ", ".join(FAMILIES))
    for group, g in cfg["v19"]["groups"].items():
        T = g["teacher"]
        for s in g["students"]:
            if model_size(T) <= model_size(s):
                raise ValueError(f"v19: teacher {T} is not larger than {s}")
            for u in g["units"]:
                for seed in g["seeds"]:
                    key = (tag(s), u, seed)
                    if key in seen or not u.startswith("mgsm-"):
                        raise ValueError(f"v19: repeated or non-MGSM cell {key}")
                    seen.add(key)
                    h = f"handoff/{tag(s)}/s{seed}"
                    ids = {"start": h, "rl": v4_arm_id("rl", s, None, u, seed),
                           "rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample"),
                           "rkl>rl": v4_arm_id("rl", s, None, u, seed, variant="+after-rkl_sample"),
                           "rl>rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample", variant="+after-rl")}
                    evals = {k: f"{x}/eval" for k, x in ids.items()}
                    evals["start"] = f"start/{tag(s)}/s{seed}/{u}"
                    out.append({"group": group, "student": s, "teacher": T, "unit": u, "seed": seed, "key": key,
                                "handoff": h, "ids": ids, "evals": evals})
    return out


def wanted(cfg, c):
    """{training id: parameters} of the four trained points."""
    ids = c["ids"]
    common = {"student": c["student"], "unit": c["unit"], "seed": c["seed"],
              "snapshot_every": int(cfg["v19"]["record"]["snapshot_every"])}
    rl = {"plan": "rl", "teacher": None, "condition": None, **common}
    opd = {"plan": "opd", "teacher": c["teacher"], "condition": "T-def", "objective": "rkl_sample", **common}
    return {ids["rl"]: {**rl, "start": c["handoff"]},
            ids["rkl"]: {**opd, "start": c["handoff"]},
            ids["rkl>rl"]: {**rl, "start": ids["rkl"], "cycle_offset": 1,
                            "relay": {"stage": 2, "first": "rkl_sample", "second": "rl"}},
            ids["rl>rkl"]: {**opd, "start": ids["rl"], "cycle_offset": 1,
                            "relay": {"stage": 2, "first": "rl", "second": "rkl_sample"}}}


def experiment(ctx, existing):
    """New tasks in queue order. existing: every task already in the queue."""
    cfg = ctx.cfg
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    by = {t["id"]: t for t in existing}
    out = []

    def add(id, block, kind, deps, hours, gpus, params):
        if id in by:
            if by[id]["kind"] != kind or by[id]["params"] != params:
                raise ValueError(f"v19: {id} exists with other parameters")
            return
        for d in deps:
            if d not in by:
                raise ValueError(f"v19: {id} needs {d}, which is not in the queue")
        by[id] = task(id, block, kind, deps=deps, hours=hours, gpus=gpus, **params)
        out.append(by[id])

    for c in cells(cfg):
        s, T, u, block = c["student"], c["teacher"], c["unit"], f"v19-{c['group']}"
        if c["handoff"] not in by:
            raise ValueError(f"v19: {c['handoff']} is not in the queue")
        ev = eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
        rl_h = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128
        opd_h = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) \
            * tr["opd"]["updates"] / 128
        measure = {"student": s, "unit": u, "samples": E["samples"], "language": True}
        add(c["evals"]["start"], block, "eval", [c["handoff"]], ev, 1, {**measure, "adapter": c["handoff"]})
        for id, p in wanted(cfg, c).items():
            opd = p["plan"] == "opd"
            add(id, block, "train", [p["start"]], opd_h if opd else rl_h, gpus_for(cfg, s, T if opd else None), p)
            add(f"{id}/eval", block, "eval", [id], ev, 1, {**measure, "adapter": id})
    return out


# ================================================================ analysis
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def record(ctx, id):
    """The stored evaluation plus joint success: the same response is correct, passes the language check (r >= 0.5)
    and, for `delivered`, is not cut at the token limit. A response without a language value fails the check."""
    cache = ctx.__dict__.setdefault("_v19_records", {})
    if cache.get(id) is None:
        rec = eval_record(ctx, id)
        path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
        if rec is not None and path.exists():
            rows = read_rows(path)
            ok = [x.get("r") is not None and x["r"] >= 0.5 for x in rows]
            rate = lambda f: 100 * sum(bool(f(x)) and l for x, l in zip(rows, ok)) / len(rows)  # noqa: E731
            rec = dict(rec, match=rate(lambda x: True), joint=rate(lambda x: x["lenient"]),
                       strict_joint=rate(lambda x: x["strict"]),
                       delivered=rate(lambda x: x["strict"] and not x["truncated"]))
        cache[id] = rec
    return cache[id]


def analyze(ctx):
    V = ctx.cfg["v19"]
    all_cells = cells(ctx.cfg)
    margin = float(V["margin_keep_pp"])

    def r(c, point):
        x = record(ctx, c["evals"][point])
        return None if x is None else x.get("r")

    def pairs(group, points, f):
        out = []
        for c in all_cells:
            if c["group"] == group:
                v = {p: r(c, p) for p in points}
                if all(x is not None for x in v.values()):
                    out.append((c["key"], f(v)))
        return out

    def protect(v):
        return (v["rkl>rl"] - v["rkl"]) - (v["rl"] - v["start"])

    def recover(v):
        return v["rl>rkl"] - v["rl"]

    spec = {"L1": ("languages", ("start", "rl", "rkl", "rkl>rl"), protect, "greater", None,
                   "[r(rkl>rl) - r(rkl)] - [r(rl) - r(start)] > 0 on zh and es"),
            "L2": ("languages", ("rl", "rl>rkl"), recover, "greater", None, "r(rl>rkl) - r(rl) > 0 on zh and es"),
            "O1": ("olmo", ("rkl", "rkl>rl"), lambda v: v["rkl>rl"] - v["rkl"], "noninf", margin,
                   f"r(rkl>rl) - r(rkl) > -{margin:g} pp on bn, OLMo 3 7B"),
            "O2": ("olmo", ("rl", "rl>rkl"), recover, "greater", None, "r(rl>rkl) - r(rl) > 0 on bn, OLMo 3 7B")}
    tests, families = {}, {}
    for name, (group, points, f, kind, m, text) in spec.items():
        n = sum(c["group"] == group for c in all_cells)
        tests[name] = dict(clustered(pairs(group, points, f), n, kind, m, V.get("signflip") or {}),
                           family=group, estimand=text)
    for fam, names in FAMILIES.items():
        complete = all(tests[k]["complete"] for k in names)
        adjusted = holm({k: tests[k]["p"] for k in names if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            t = tests[k]
            t["p_holm"] = adjusted.get(k)
            t["verdict"] = (f"incomplete ({t['pairs']}/{t['pairs_expected']} pairs; no verdict until the {fam} family "
                            "is complete)" if not complete else "no test" if t["p_holm"] is None else
                            ("kept within the margin" if k == "O1" else "supported") if t["p_holm"] < ALPHA else
                            ("not shown to be kept" if k == "O1" else "not supported"))
            t["mde"] = mde(t["sd"], t["clusters"], alpha=ALPHA / len(names), alternative="greater") \
                if t.get("sd") and t["clusters"] > 1 else None
        families[fam] = {"tests": list(names), "complete": complete, "alpha": ALPHA, "holm": len(names)}
    measured = {}
    for s, u in dict.fromkeys((c["student"], c["unit"]) for c in all_cells):
        cs = [c for c in all_cells if (c["student"], c["unit"]) == (s, u)]
        group = cs[0]["group"]
        own = lambda points, f: [d for k, d in pairs(group, points, f) if k[:2] == (tag(s), u)]  # noqa: E731
        d1, d2 = own(("start", "rl", "rkl", "rkl>rl"), protect), own(("rl", "rl>rkl"), recover)
        measured[f"{tag(s)} {u}"] = {
            "protect": _mean(d1), "protect_cells": len(d1), "recover": _mean(d2), "recover_cells": len(d2),
            "levels": {p: {"evaluations": sum(record(ctx, c["evals"][p]) is not None for c in cs),
                           **{f: _mean([(record(ctx, c["evals"][p]) or {}).get(f) for c in cs])
                              for f in (*FIELDS, "match", "joint", "strict_joint", "delivered")}} for p in POINTS}}
    return {"design": V["design"], "tests": tests, "families": families, "measured": measured,
            "note": "pp of the full-E_u evaluations; r = share of the explanation in the question language; joint = "
                    "last number correct and r >= 0.5 on the same response (strict_joint: answer line); delivered = "
                    "strict_joint and not cut; pair = (student, unit, seed), inference unit = (student, seed) cluster"}


# ================================================================ records
def train_runs(ctx):
    """[(arm, id, task)] of the runs this design adds (a reused run is in its own design's records)."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    out = []
    for c in cells(ctx.cfg):
        for id, p in wanted(ctx.cfg, c).items():
            if tasks[id]["block"].startswith("v19-"):
                opd = p["plan"] == "opd"
                out.append(({"block": tasks[id]["block"], "method": p["plan"], "objective": p.get("objective"),
                             "variant": "+after-" + p["relay"]["first"] if p.get("relay") else "",
                             "student": c["student"], "teacher": c["teacher"] if opd else None, "unit": c["unit"],
                             "seed": c["seed"], "start": p["start"], "cycle_offset": p.get("cycle_offset", 0)},
                            id, tasks[id]))
    return out


def records(ctx, path=None):
    """Export runs-grid/analysis/v19-records.jsonl and check every new run: updates, kept adapters, its start
    checkpoint, budget and pass over the items. No held-out curve is registered."""
    R, cfg = ctx.cfg["v19"]["record"], ctx.cfg
    R = {**cfg["v6"]["record"], **R}
    runs = train_runs(ctx)
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v19")
    check = check_records(ctx, path, runs=runs, record=R, name="v19")
    problems = check["problems"]
    for a, id, _ in runs:
        if ctx.complete(id) is None:
            continue
        plan = read_json(ctx.runs / PAIR / id / "plan.json")
        if (plan.get("start") or {}).get("task") != a["start"]:
            problems.append(f"{id}: started from {(plan.get('start') or {}).get('task')}, registered {a['start']}")
        steps = int(cfg["train"][a["method"]]["updates"])
        if plan.get("rollout_budget") != cfg["train"]["rollout_budget"] or len(plan["steps"]) != steps:
            problems.append(f"{id}: budget {plan.get('rollout_budget')} in {len(plan['steps'])} updates")
        if (plan["steps"][0].get("cycle") or 0) != a["cycle_offset"]:
            problems.append(f"{id}: pass {plan['steps'][0].get('cycle')}, registered {a['cycle_offset']}")
        if a["cycle_offset"] and (plan.get("relay") or {}).get("stage1") != a["start"]:
            problems.append(f"{id}: stage 1 {(plan.get('relay') or {}).get('stage1')}, registered {a['start']}")
    check["ok"] = not problems
    return path, rows, check


def _f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


def report(result):
    out = ["== design v19 (both training orders on Chinese and Spanish with Qwen3, and on Bengali with OLMo 3): "
           "configs/prereg-v19.json"]
    for fam, F in result["families"].items():
        out.append(f"family {fam} (Holm {F['holm']}; {'complete' if F['complete'] else 'incomplete'})")
        for k in F["tests"]:
            t = result["tests"][k]
            out.append(f"  {k} {t['estimand']}: mean {_f(t['mean'])} se {_f(t['se'])} pairs {t['pairs']}/"
                       f"{t['pairs_expected']} clusters {t['clusters']} p {_f(t['p'], 4)} Holm {_f(t['p_holm'], 4)} "
                       f"mde {_f(t['mde'])} -> {t['verdict']}")
            for u, x in t["by_unit"].items():
                out.append(f"      {u}: {_f(x['mean'])} ({x['pairs']} pairs)")
    out.append("measured only (percent; evaluations finished in brackets)")
    for name, m in result["measured"].items():
        out.append(f"  {name}: fall during RLVR avoided after OPD {_f(m['protect'])} ({m['protect_cells']} cells), "
                   f"rise during OPD after RLVR {_f(m['recover'])} ({m['recover_cells']} cells)")
        for p in POINTS:
            v = m["levels"][p]
            out.append(f"    {p:7s} [{v['evaluations']}] " + "  ".join(
                f"{f} {_f(v[f])}" for f in ("r", "acc", "strict_acc", "joint", "strict_joint", "delivered",
                                            "truncated", "tokens")))
    return "\n".join(out)


def write_v19(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v19.json"
    result = analyze(ctx)
    _, _, result["records"] = records(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
