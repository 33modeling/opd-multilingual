"""Design v20: both training orders in the five MGSM languages that v16 (bn, de) and v19 (zh, es) leave out.

Same five points per cell (student, unit, seed), task ids and plans as v19 (opdgrid.v19.wanted): the start, RLVR,
reverse-KL OPD, RLVR after OPD, OPD after RLVR. A finished run of an earlier design is reused, never trained again.
On th and sw design v14 has an RLVR-after-OPD run that stops at a GPU-time budget; the 512-response run of this design
has its own id there (rl+after-rkl_sample+n512).

  P = [r(rkl>rl) - r(rkl)] - [r(rl) - r(start)]   the fall in question-language use during RLVR that OPD first avoids
  R = r(rl>rkl) - r(rl)                           the rise during OPD after RLVR

Tests (configs/prereg-v20.json; pair = (student, unit, seed), cluster = (student, seed), v14.clustered, Holm per family):
  pooled    P > 0 and R > 0 over ja, th, ru and fr with equal weight per unit (2 tests)
  language  P > 0 and R > 0 in each of ja, th, ru and fr alone (8 tests)
Swahili is measured only: the two language identifiers disagree on it (design v14, kappa 0.718).
"""
from __future__ import annotations

from pathlib import Path

from .grid import PAIR, build_queue, eval_hours, eval_items, gpus_for, model_size, size_factor, tag, task, v4_arm_id
from .stats import holm, mde
from .util import read_json, write_json
from .v6 import check_records, export_records
from .v14 import clustered
from .v19 import ALPHA, FIELDS, POINTS, _f, _mean, record, wanted

BLOCK = "v20-languages"
JOINT = ("match", "joint", "strict_joint", "delivered")


def cells(cfg):
    """[{student, teacher, unit, seed, key, handoff, ids: {point: checkpoint}, evals: {point: evaluation}}]"""
    V, out, seen = cfg["v20"], [], set()
    T = V["teacher"]
    if set(V["tested_units"]) & set(V["measured_units"]):
        raise ValueError("v20: a unit is either tested or measured only")
    for u in (*V["tested_units"], *V["measured_units"]):
        for s in V["students"]:
            if model_size(T) <= model_size(s):
                raise ValueError(f"v20: teacher {T} is not larger than {s}")
            for seed in V["seeds"]:
                key = (tag(s), u, seed)
                if key in seen or not u.startswith("mgsm-"):
                    raise ValueError(f"v20: repeated or non-MGSM cell {key}")
                seen.add(key)
                h = f"handoff/{tag(s)}/s{seed}"
                ids = {"start": h, "rl": v4_arm_id("rl", s, None, u, seed),
                       "rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample"),
                       "rkl>rl": v4_arm_id("rl", s, None, u, seed, variant=V.get("relay_variant", {}).get(u, "+after-rkl_sample")),
                       "rl>rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample", variant="+after-rl")}
                evals = {k: f"{x}/eval" for k, x in ids.items()}
                evals["start"] = f"start/{tag(s)}/s{seed}/{u}"
                out.append({"student": s, "teacher": T, "unit": u, "seed": seed, "key": key, "handoff": h,
                            "ids": ids, "evals": evals})
    return out


def plans(cfg, c):
    """The four training runs of a cell with the v19 settings and this design's record interval."""
    return wanted({**cfg, "v19": {"record": cfg["v20"]["record"]}}, c)


def experiment(ctx, existing):
    """New tasks in queue order. existing: every task already in the queue."""
    cfg = ctx.cfg
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    by = {t["id"]: t for t in existing}
    out = []

    def add(id, block, kind, deps, hours, gpus, params):
        if id in by:
            if by[id]["kind"] != kind or by[id]["params"] != params:
                raise ValueError(f"v20: {id} exists with other parameters")
            return
        for d in deps:
            if d not in by:
                raise ValueError(f"v20: {id} needs {d}, which is not in the queue")
        by[id] = task(id, block, kind, deps=deps, hours=hours, gpus=gpus, **params)
        out.append(by[id])

    for c in cells(cfg):
        s, T, u, block = c["student"], c["teacher"], c["unit"], BLOCK
        if c["handoff"] not in by:
            raise ValueError(f"v20: {c['handoff']} is not in the queue")
        ev = eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
        rl_h = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128
        opd_h = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) \
            * tr["opd"]["updates"] / 128
        measure = {"student": s, "unit": u, "samples": E["samples"], "language": True}
        add(c["evals"]["start"], block, "eval", [c["handoff"]], ev, 1, {**measure, "adapter": c["handoff"]})
        for id, p in plans(cfg, c).items():
            opd = p["plan"] == "opd"
            add(id, block, "train", [p["start"]], opd_h if opd else rl_h, gpus_for(cfg, s, T if opd else None), p)
            add(f"{id}/eval", block, "eval", [id], ev, 1, {**measure, "adapter": id})
    return out


# ================================================================ analysis
def protect(v):
    return (v["rkl>rl"] - v["rkl"]) - (v["rl"] - v["start"])


def recover(v):
    return v["rl>rkl"] - v["rl"]


CONTRASTS = {"P": (protect, ("start", "rl", "rkl", "rkl>rl"), "[r(rkl>rl) - r(rkl)] - [r(rl) - r(start)] > 0"),
             "R": (recover, ("rl", "rl>rkl"), "r(rl>rkl) - r(rl) > 0")}


def analyze(ctx):
    V, all_cells = ctx.cfg["v20"], cells(ctx.cfg)
    tested = tuple(V["tested_units"])

    def pairs(units, contrast):
        f, points, _ = CONTRASTS[contrast]
        out = []
        for c in all_cells:
            if c["unit"] in units:
                v = {p: (record(ctx, c["evals"][p]) or {}).get("r") for p in points}
                if all(x is not None for x in v.values()):
                    out.append((c["key"], f(v)))
        return out

    spec = {"pooled": {k: (k, tested) for k in CONTRASTS},
            "language": {f"{k}-{u[5:]}": (k, (u,)) for u in tested for k in CONTRASTS}}
    tests, families = {}, {}
    for fam, members in spec.items():
        for name, (k, units) in members.items():
            tests[name] = dict(clustered(pairs(units, k), sum(c["unit"] in units for c in all_cells), "greater", None,
                                         V.get("signflip") or {}), family=fam,
                               estimand=f"{CONTRASTS[k][2]} on {', '.join(u[5:] for u in units)}")
        complete = all(tests[n]["complete"] for n in members)
        adjusted = holm({n: tests[n]["p"] for n in members if tests[n]["p"] is not None}) if complete else {}
        for n in members:
            t = tests[n]
            t["p_holm"] = adjusted.get(n)
            t["verdict"] = (f"incomplete ({t['pairs']}/{t['pairs_expected']} pairs; no verdict until the {fam} family "
                            "is complete)" if not complete else "no test" if t["p_holm"] is None else
                            "supported" if t["p_holm"] < ALPHA else "not supported")
            t["mde"] = mde(t["sd"], t["clusters"], alpha=ALPHA / len(members), alternative="greater") \
                if t.get("sd") and t["clusters"] > 1 else None
        families[fam] = {"tests": list(members), "complete": complete, "alpha": ALPHA, "holm": len(members)}
    measured = {}
    for s, u in dict.fromkeys((c["student"], c["unit"]) for c in all_cells):
        cs = [c for c in all_cells if (c["student"], c["unit"]) == (s, u)]
        own = {k: [d for key, d in pairs((u,), k) if key[0] == tag(s)] for k in CONTRASTS}
        measured[f"{tag(s)} {u}"] = {
            "tested": u in tested, "protect": _mean(own["P"]), "protect_cells": len(own["P"]),
            "recover": _mean(own["R"]), "recover_cells": len(own["R"]),
            "levels": {p: {"evaluations": sum(record(ctx, c["evals"][p]) is not None for c in cs),
                           **{f: _mean([(record(ctx, c["evals"][p]) or {}).get(f) for c in cs])
                              for f in (*FIELDS, *JOINT)}} for p in POINTS}}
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
        for id, p in plans(ctx.cfg, c).items():
            if tasks[id]["block"].startswith("v20-"):
                opd = p["plan"] == "opd"
                out.append(({"block": tasks[id]["block"], "method": p["plan"], "objective": p.get("objective"),
                             "variant": "+after-" + p["relay"]["first"] if p.get("relay") else "",
                             "student": c["student"], "teacher": c["teacher"] if opd else None, "unit": c["unit"],
                             "seed": c["seed"], "start": p["start"], "cycle_offset": p.get("cycle_offset", 0)},
                            id, tasks[id]))
    return out


def records(ctx, path=None):
    """Export runs-grid/analysis/v20-records.jsonl and check every new run: updates, kept adapters, its start
    checkpoint, budget and pass over the items. No held-out curve is registered."""
    R, cfg = ctx.cfg["v20"]["record"], ctx.cfg
    R = {**cfg["v6"]["record"], **R}
    runs = train_runs(ctx)
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v20")
    check = check_records(ctx, path, runs=runs, record=R, name="v20")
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


def report(result):
    out = ["== design v20 (both training orders on Japanese, Thai, Russian, French and Swahili with Qwen3): "
           "configs/prereg-v20.json"]
    for fam, F in result["families"].items():
        out.append(f"family {fam} (Holm {F['holm']}; {'complete' if F['complete'] else 'incomplete'})")
        for k in F["tests"]:
            t = result["tests"][k]
            out.append(f"  {k} {t['estimand']}: mean {_f(t['mean'])} se {_f(t['se'])} pairs {t['pairs']}/"
                       f"{t['pairs_expected']} clusters {t['clusters']} p {_f(t['p'], 4)} Holm {_f(t['p_holm'], 4)} "
                       f"mde {_f(t['mde'])} -> {t['verdict']}")
    out.append("measured only (percent; evaluations finished in brackets)")
    for name, m in result["measured"].items():
        out.append(f"  {name}{'' if m['tested'] else ' (no test)'}: fall during RLVR avoided after OPD "
                   f"{_f(m['protect'])} ({m['protect_cells']} cells), rise during OPD after RLVR {_f(m['recover'])} "
                   f"({m['recover_cells']} cells)")
        for p in POINTS:
            v = m["levels"][p]
            out.append(f"    {p:7s} [{v['evaluations']}] " + "  ".join(
                f"{f} {_f(v[f])}" for f in ("r", "acc", "strict_acc", "joint", "strict_joint", "delivered",
                                            "truncated", "tokens")))
    return "\n".join(out)


def write_v20(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v20.json"
    result = analyze(ctx)
    _, _, result["records"] = records(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
