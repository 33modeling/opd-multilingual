"""Design v23: both training orders for eight model pairs on the same nine languages, problems and seeds.

v16, v19 and v20 trained Qwen3 1.7B and 4B in every MGSM language except English; outside Qwen3 only OLMo 3 on Bengali
has both orders. v23 adds six pairs (cfg["v23"]["pairs"]) on the same cells, so that model and language are crossed.

Five points per cell (pair, unit, seed) with the ids and plans of v19 (opdgrid.v19.wanted): the start, RLVR, reverse-KL
OPD, RLVR after OPD (OR) and OPD after RLVR (RO). A finished run of an earlier design is reused, never trained again.
A pair with "setup" gets its own teacher targets and SFT start per seed, as the OLMo pair of v9.

  P = [r(OR) - r(O)] - [r(R) - r(S)]    K = r(OR) - r(R)
  R = r(RO) - r(R)                      J = J(OR) - J(RO), joint success on one response
  (r = share of the explanation in the question language)

Tests (configs/prereg-v23.json; within a pair: cell = (unit, seed), cluster = seed, v14.clustered; Holm per family):
  preserve  P != 0 for each new pair, equal weight on the tested languages (6)
  keep      K != 0 for each new pair (6). P alone can be positive because OPD left nothing to lose, so "OPD first
            preserves the language" needs P and K
  recover   R > 0 for each new pair (6)
  joint     J != 0 for each new pair (6)
  models    mean K > 0 and mean R > 0 with the model pair as the unit (2 tests, 6 clusters)
  teacher   across languages inside a pair, r(RO) follows the teacher's own r at equal r(R): one coefficient per pair,
            the six coefficients tested against 0 (1 test)
Swahili is measured only (the two language identifiers disagree on it, design v14).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .grid import (PAIR, build_queue, eval_hours, eval_items, gpus_for, model_size, size_factor, tag, task, v4_arm_id,
                   v13_teacher_id)
from .stats import holm, mde
from .util import read_json, write_json
from .v6 import check_records, export_records
from .v14 import clustered
from .v19 import ALPHA, FIELDS, POINTS, _f, _mean, record, wanted
from .v20 import CONTRASTS, JOINT

SHOWN = ("r", "acc", "strict_acc", "joint", "strict_joint", "delivered", "truncated", "tokens")


def cells(cfg, known=False):
    """[{pair, student, teacher, unit, seed, key, handoff, ids, evals}] of the new pairs (known: of the finished ones)."""
    V, out, seen = cfg["v23"], [], set()
    units = (*V["tested_units"], *V["measured_units"])
    if len(set(units)) != len(units):
        raise ValueError("v23: a unit is either tested or measured only")
    if set(V["pairs"]) & set(V["known_pairs"]):
        raise ValueError("v23: a pair is either new or known")
    for name, x in V["known_pairs" if known else "pairs"].items():
        s, T = x["student"], x["teacher"]
        if model_size(T) <= model_size(s):
            raise ValueError(f"v23: teacher {T} is not larger than {s}")
        for u in units:
            for seed in V["seeds"]:
                key = (tag(s), u, seed)
                if key in seen or not u.startswith("mgsm-"):
                    raise ValueError(f"v23: repeated or non-MGSM cell {key}")
                seen.add(key)
                relay = V.get("relay_variant", {}).get(u, "+after-rkl_sample")
                ids = {"start": f"handoff/{tag(s)}/s{seed}", "rl": v4_arm_id("rl", s, None, u, seed),
                       "rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample"),
                       "rkl>rl": v4_arm_id("rl", s, None, u, seed, variant=relay),
                       "rl>rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample", variant="+after-rl")}
                evals = {k: f"{i}/eval" for k, i in ids.items()}
                evals["start"] = f"start/{tag(s)}/s{seed}/{u}"
                out.append({"pair": name, "student": s, "teacher": T, "unit": u, "seed": seed, "key": key,
                            "handoff": ids["start"], "ids": ids, "evals": evals})
    return out


def plans(cfg, c):
    """The four training runs of a cell with the v19 settings and this design's record interval."""
    return wanted({**cfg, "v19": {"record": cfg["v23"]["record"]}}, c)


def long_id(cfg, c, point):
    return f"{c['ids'][point]}/v23-eval/{cfg['v23']['long']['max_new']}"


def experiment(ctx, existing):
    """New tasks in queue order: pair by pair its targets, starts and teacher evaluations, then its cells. existing:
    every task already in the queue."""
    cfg = ctx.cfg
    V, g, e, E, tr, Tt = (cfg[k] for k in ("v23", "grid", "estimates_hours", "eval", "train", "teacher_targets"))
    by, out = {t["id"]: t for t in existing}, []

    def add(id, block, kind, deps, hours, gpus=1, **params):
        if id in by:
            if by[id]["kind"] != kind or by[id]["params"] != params:
                raise ValueError(f"v23: {id} exists with other parameters")
            return id
        for d in deps:
            if d not in by:
                raise ValueError(f"v23: {id} needs {d}, which is not in the queue")
        by[id] = task(id, block, kind, deps=deps, hours=hours, gpus=gpus, **params)
        out.append(by[id])
        return id

    def ev(model, u):
        return eval_hours(cfg, model, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))

    def items(u):
        return cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]

    all_cells = cells(cfg)
    for name, x in V["pairs"].items():
        s, T, block, setup = x["student"], x["teacher"], f"v23-{name}", "v23-setup"
        for seed in V["seeds"]:
            h = f"handoff/{tag(s)}/s{seed}"
            if x["setup"]:
                sources = {u: add(f"targets/{tag(T)}/{u}/s{seed}", setup, "teacher_targets", [],
                                  e["teacher_per_1000_responses"] * items(u) * Tt["samples"] / 1000 * size_factor(cfg, T),
                                  teacher=T, unit=u, seed=seed) for u in g["units"]}
                add(h, setup, "train", list(sources.values()),
                    e["sft_32x8"] * size_factor(cfg, s) * tr["handoff"]["updates"] / 32,
                    plan="handoff", student=s, seed=seed, units=g["units"], target_tasks=sources)
            elif h not in by:
                raise ValueError(f"v23: {h} is not in the queue")
        for u in (*V["tested_units"], *V["measured_units"]):   # the teacher itself, as v13
            add(v13_teacher_id(T, "T-def", u), setup, "eval", [], ev(T, u), teacher=T, role="teacher",
                condition="T-def", unit=u, samples=E["samples"], language=True)
        rl_h = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128
        opd_h = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) \
            * tr["opd"]["updates"] / 128
        for c in (c for c in all_cells if c["pair"] == name):
            u = c["unit"]
            measure = {"student": s, "unit": u, "samples": E["samples"], "language": True}
            add(c["evals"]["start"], block, "eval", [c["handoff"]], ev(s, u), adapter=c["handoff"], **measure)
            for id, p in plans(cfg, c).items():
                opd = p["plan"] == "opd"
                add(id, block, "train", [p["start"]], opd_h if opd else rl_h, gpus_for(cfg, s, T if opd else None), **p)
                add(f"{id}/eval", block, "eval", [id], ev(s, u), adapter=id, **measure)
            if u in V["long"]["units"]:
                for point in V["long"]["points"]:
                    add(long_id(cfg, c, point), "v23-long", "eval", [c["ids"][point]],
                        ev(s, u) * V["long"]["max_new"] / cfg["lengths"]["eval"]["mgsm"], adapter=c["ids"][point],
                        max_new=int(V["long"]["max_new"]), **measure)
    return out


# ================================================================ analysis
def joint(v):
    return v["rkl>rl"] - v["rl>rkl"]


EFFECTS = {"P": (CONTRASTS["P"][0], CONTRASTS["P"][1], "r"), "R": (CONTRASTS["R"][0], CONTRASTS["R"][1], "r"),
           "K": (lambda v: v["rkl>rl"] - v["rl"], ("rkl>rl", "rl"), "r"), "J": (joint, ("rkl>rl", "rl>rkl"), "joint"),
           "rl": (lambda v: v["rl"], ("rl",), "r"), "rl>rkl": (lambda v: v["rl>rkl"], ("rl>rkl",), "r")}
MIN_SPREAD = 1.   # points: below this the teacher's share does not vary enough at equal r(R) to give a coefficient
MIN_PAIRS = 5     # with four pairs the exact sign-flip p cannot go below 0.0625


def effects(ctx, cs, name):
    """{(pair, unit, seed): value} over the cells whose evaluations are finished."""
    f, points, field = EFFECTS[name]
    out = {}
    for c in cs:
        v = {p: (record(ctx, c["evals"][p]) or {}).get(field) for p in points}
        if all(x is not None for x in v.values()):
            out[c["pair"], c["unit"], c["seed"]] = f(v)
    return out


def teacher_coefficient(end, rl, teacher):
    """Coefficient of the teacher's share in end = a + b teacher + c rl over the languages of one pair (least squares);
    None when the teacher's share varies by less than MIN_SPREAD (SD) at equal rl."""
    def residual(y):
        my, mx = _mean(y), _mean(rl)
        sxx = sum((x - mx) ** 2 for x in rl)
        b = sum((x - mx) * (v - my) for x, v in zip(rl, y)) / sxx if sxx > 1e-9 else 0.
        return [v - my - b * (x - mx) for x, v in zip(rl, y)]
    t, e = residual(teacher), residual(end)
    stt = sum(x * x for x in t)
    if len(t) < 4 or (stt / (len(t) - 2)) ** .5 < MIN_SPREAD:
        return None
    return sum(x * y for x, y in zip(t, e)) / stt


@lru_cache(maxsize=None)
def unit_mde(clusters, alpha, alternative):
    """Smallest detectable mean for a standard deviation of 1 (mde is proportional to it)."""
    return mde(1., clusters, alpha=alpha, alternative=alternative)


def analyze(ctx):
    cfg = ctx.cfg
    V = cfg["v23"]
    new, known, tested, seeds = cells(cfg), cells(cfg, known=True), V["tested_units"], V["seeds"]
    S = V.get("signflip") or {}
    value = {k: effects(ctx, new + known, k) for k in EFFECTS}
    teacher = {(p, u): (record(ctx, f"{v13_teacher_id(x['teacher'], 'T-def', u)}") or {}).get("r")
               for p, x in (*V["pairs"].items(), *V["known_pairs"].items()) for u in tested}
    expected = len(tested) * len(seeds)
    tests, families = {}, {}

    def put(fam, name, t, estimand, alternative, n):
        t.update(family=fam, estimand=estimand, alternative=alternative)
        t["mde"] = t["sd"] * unit_mde(t["clusters"], ALPHA / n, alternative) \
            if t.get("sd") and t["clusters"] > 1 else None
        tests[name] = t

    n = len(V["pairs"])
    for fam, k, kind, text in (("preserve", "P", "two-sided", "[r(OR) - r(O)] - [r(R) - r(S)]"),
                               ("keep", "K", "two-sided", "r(OR) - r(R)"),
                               ("recover", "R", "greater", "r(RO) - r(R) > 0"),
                               ("joint", "J", "two-sided", "J(OR) - J(RO)")):
        for p in V["pairs"]:
            d = [((p, u, seed), x) for (q, u, seed), x in value[k].items() if q == p and u in tested]
            put(fam, f"{k}-{p}", clustered(d, expected, kind, None, S), f"{text}, {p}", kind, n)
    for k in ("K", "R"):
        d = [((p, u, "all"), x) for (p, u, _), x in value[k].items() if p in V["pairs"] and u in tested]
        t = clustered(d, expected * n, "greater", None, S)
        by = {p: tests[f"{k}-{p}"]["mean"] for p in V["pairs"]}
        t["positive_pairs"] = sum(x is not None and x > 0 for x in by.values())
        put("models", f"{k}-models", t, f"mean {k} over the {n} new pairs > 0", "greater", 2)

    def coefficients(ps):
        """{pair: coefficient}, over the pairs with every cell and teacher evaluation, and the cells that are there."""
        out, done = {}, 0
        for p in ps:
            at = {q: [[value[q].get((p, u, seed)) for seed in seeds] for u in tested] for q in ("rl", "rl>rkl")}
            ready = [teacher.get((p, u)) is not None and all(x is not None for q in at for x in at[q][m])
                     for m, u in enumerate(tested)]
            done += sum(ready) * len(seeds)
            if all(ready):
                out[p] = teacher_coefficient([_mean(x) for x in at["rl>rkl"]], [_mean(x) for x in at["rl"]],
                                             [teacher[p, u] for u in tested])
        return out, done
    own, done = coefficients(V["pairs"])
    usable = {p: b for p, b in own.items() if b is not None}
    t = clustered([((p, "all", "all"), b) for p, b in usable.items()], len(usable), "greater", None, S)
    if len(usable) < MIN_PAIRS:
        t["p"] = None
    t.update(pairs=done, pairs_expected=expected * n, missing=expected * n - done, complete=done == expected * n,
             by_pair=own, known_pairs=coefficients(V["known_pairs"])[0])
    t.pop("by_unit", None)
    put("teacher", "T-models", t, "coefficient of r(teacher) on r(RO) at equal r(R) > 0, unit = model pair", "greater", 1)
    for fam in ("preserve", "keep", "recover", "joint", "models", "teacher"):
        names = [k for k, t in tests.items() if t["family"] == fam]
        complete = all(tests[k]["complete"] for k in names)
        adjusted = holm({k: tests[k]["p"] for k in names if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            t = tests[k]
            t["p_holm"] = adjusted.get(k)
            t["verdict"] = (f"incomplete ({t['pairs']}/{t['pairs_expected']} cells; no verdict until the {fam} family is "
                            "complete)" if not complete else "no test" if t["p_holm"] is None else
                            "not shown" if t["p_holm"] >= ALPHA else
                            "supported" if t["alternative"] == "greater" else "higher" if t["mean"] > 0 else "lower")
        families[fam] = {"tests": names, "complete": complete, "alpha": ALPHA, "holm": len(names)}

    measured = {}
    for c in new + known:
        measured.setdefault(f"{c['pair']} {c['unit']}", []).append(c)
    for name, cs in measured.items():
        p, u = cs[0]["pair"], cs[0]["unit"]
        own = {k: [value[k].get((p, u, c["seed"])) for c in cs] for k in ("P", "K", "R", "J")}
        T = record(ctx, v13_teacher_id(cs[0]["teacher"], "T-def", u)) or {}
        measured[name] = {
            "new": p in V["pairs"], "tested": u in tested,
            **{k: _mean(xs) for k, xs in own.items()}, "cells": {k: sum(x is not None for x in xs) for k, xs in own.items()},
            "teacher": {f: T.get(f) for f in SHOWN},
            "levels": {q: {"evaluations": sum(record(ctx, c["evals"][q]) is not None for c in cs),
                           **{f: _mean([(record(ctx, c["evals"][q]) or {}).get(f) for c in cs])
                              for f in (*FIELDS, *JOINT)}} for q in POINTS}}
        if p in V["pairs"] and u in V["long"]["units"]:
            measured[name]["long"] = {q: {"evaluations": sum(record(ctx, long_id(cfg, c, q)) is not None for c in cs),
                                          **{f: _mean([(record(ctx, long_id(cfg, c, q)) or {}).get(f) for c in cs])
                                             for f in SHOWN}} for q in V["long"]["points"]}
    return {"design": V["design"], "tests": tests, "families": families, "measured": measured,
            "note": "pp of the full-E_u evaluations; r = share of the explanation in the question language; joint = last "
                    "number correct and r >= 0.5 on the same response (strict_joint: answer line); delivered = "
                    "strict_joint and not cut; inside a pair the inference unit is the seed (SFT start); known pairs are "
                    "finished runs of v16, v19 and v20 and enter no test"}


# ================================================================ records
def train_runs(ctx):
    """[(arm, id, task)] of the runs this design adds (a reused run is in its own design's records)."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    out = []
    for c in cells(ctx.cfg):
        for id, p in plans(ctx.cfg, c).items():
            if tasks[id]["block"].startswith("v23-"):
                opd = p["plan"] == "opd"
                out.append(({"block": tasks[id]["block"], "method": p["plan"], "objective": p.get("objective"),
                             "variant": "+after-" + p["relay"]["first"] if p.get("relay") else "",
                             "student": c["student"], "teacher": c["teacher"] if opd else None, "unit": c["unit"],
                             "seed": c["seed"], "start": p["start"], "cycle_offset": p.get("cycle_offset", 0)},
                            id, tasks[id]))
    return out


def records(ctx, path=None):
    """Export runs-grid/analysis/v23-records.jsonl and check every new run: updates, kept adapters, its start
    checkpoint, budget and pass over the items. No held-out curve is registered."""
    cfg = ctx.cfg
    R = {**cfg["v6"]["record"], **cfg["v23"]["record"]}
    runs = train_runs(ctx)
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v23")
    check = check_records(ctx, path, runs=runs, record=R, name="v23")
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
    out = ["== design v23 (both training orders, eight model pairs x nine languages): configs/prereg-v23.json, docs/v23.md"]
    for fam, F in result["families"].items():
        out.append(f"family {fam} (Holm {F['holm']}; {'complete' if F['complete'] else 'incomplete'})")
        for k in F["tests"]:
            t = result["tests"][k]
            out.append(f"  {k} {t['estimand']}: mean {_f(t['mean'])} se {_f(t['se'])} cells {t['pairs']}/"
                       f"{t['pairs_expected']} clusters {t['clusters']} p {_f(t['p'], 4)} Holm {_f(t['p_holm'], 4)} "
                       f"mde {_f(t['mde'])} -> {t['verdict']}"
                       + (f" ({t['positive_pairs']} of {t['clusters']} pairs above 0)" if "positive_pairs" in t else ""))
            if "by_pair" in t:
                out.append("      by pair: " + "  ".join(f"{p} {_f(b)}" for p, b in (*t["by_pair"].items(),
                                                                                    *t["known_pairs"].items())))
    M = result["measured"]
    pairs, units = list(dict.fromkeys(k.split()[0] for k in M)), list(dict.fromkeys(k.split()[1] for k in M))
    for title, get in (("P, fall during RLVR smaller after OPD than after SFT", lambda m: m["P"]),
                       ("K, r after OPD then RLVR - r after RLVR alone", lambda m: m["K"]),
                       ("R, rise during OPD after RLVR", lambda m: m["R"]),
                       ("J, joint success OPD first - RLVR first", lambda m: m["J"]),
                       ("r at the start", lambda m: m["levels"]["start"]["r"]),
                       ("r after RLVR", lambda m: m["levels"]["rl"]["r"]),
                       ("r after OPD", lambda m: m["levels"]["rkl"]["r"]),
                       ("r after OPD then RLVR", lambda m: m["levels"]["rkl>rl"]["r"]),
                       ("r after RLVR then OPD", lambda m: m["levels"]["rl>rkl"]["r"]),
                       ("r of the teacher", lambda m: m["teacher"]["r"])):
        out.append(f"{title} (no test per language)")
        out.append("  " + " " * 13 + "".join(f"{u[5:]:>8s}" for u in units))
        out += [f"  {p:13s}" + "".join(f"{_f(get(M[f'{p} {u}'])):>8s}" for u in units) for p in pairs]
    out.append("levels (percent; evaluations finished in brackets)")
    for name, m in M.items():
        out.append(f"  {name}{'' if m['new'] else ' (known)'}{'' if m['tested'] else ' (no test)'}")
        for p, v in (*m["levels"].items(), *((f"{p}@long", v) for p, v in m.get("long", {}).items())):
            out.append(f"    {p:11s} [{v['evaluations']}] " + "  ".join(f"{f} {_f(v[f])}" for f in SHOWN))
    return "\n".join(out)


def write_v23(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v23.json"
    result = analyze(ctx)
    _, _, result["records"] = records(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
