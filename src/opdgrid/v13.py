"""Registered analysis and intermediate records of design v13 (docs/DESIGN-v13-causes-2026-12-16.md): the experiments
and stored-output analyses that test the causes the manuscript leaves open.

Blocks (tasks) and what is read
  v13-teacher  teacher/<T>/<cond>/<unit>   the frozen teacher itself on E_u (T-def = the student's prompt; T-en)
  v13-probe    <run>/probe                 a finished grid adapter decoded greedily and sampled once per item, with
                                           the mean next-token entropy of the policy along each response
  v13-reward   rl+lenient/S/u/s<seed>      RLVR with the last-number reward (no answer-line requirement); math units
  v13-long     ...+len2048...              the grid plans with a rollout cap of 2048 tokens; language units
  v13-relay    the design v12 stage-2 runs for one more student (pooled with the v12 runs)
  stored       no task: final-evaluation responses of the grid (where the reasoning goes, check of the language
               measure and the sheet for the human check) and the stored 768-token length arms of design v7

Families (Holm within each family, alpha 0.05; a pair = (student, unit, seed) with the same handoff start; verdicts
only when every registered pair of every test of the family is present; missing pairs are counted, never filled;
sensitivity: exact sign-flip test on (student, seed) cluster means; values in pp unless said otherwise)

  length limit            L1  r(rl+len2048) - r(rl) > 0, low-resource MGSM units, every seed of the block
                          L2  the same on the non-English MGSM units, grid seeds
                          L3  r(rl+len2048) - r(start) < 0, low-resource MGSM units (the drift without the limit)
  length limit, OPD       L4a r(rkl_sample+len2048) - r(rkl_sample), L4b r(fkl+len2048) - r(fkl), two-sided
  length limit, accuracy  L5a acc, L5b strict_acc: rl+len2048 - rl, two-sided, non-English MGSM units, grid seeds
  length limit, stored    S1  r(rl+lenE) - r(rl) > 0 and S2 r(rkl_sample+lenE) - r(rkl_sample), two-sided: the stored
                          design v7 runs with a 768-token rollout cap on the stored unit
  reward format           W1  format(rl+lenient) - format(rl) < 0, math units
                          W2  format(rl+lenient) - format(start), two-sided
                          W3  acc(rl+lenient) - acc(rl), two-sided
  reward format, OPD      W4  strict_acc(rkl_sample) - strict_acc(rl+lenient), W5 the same for format, two-sided
  decoding                E1  [acc_greedy(fkl) - acc_greedy(rl)] - [acc_T1(fkl) - acc_T1(rl)] > 0, all units
                          E2  the same against rkl_sample
                          E3  entropy(fkl) - entropy(start) > 0 (sampled pass, nats x 100)
                          E4  entropy(rkl_sample) - entropy(start) < 0
  teacher                 T1/T2  within a student, the teacher's own r and the student's r after fkl / rkl_sample OPD
                          go together (> 0), non-English MGSM units; T3/T4 the same for the answer-line share on the
                          math units. One cell = (student, teacher, unit), the student value is the mean over the
                          grid seeds; pooled within-(student, unit) correlation, permutation of the teachers within
                          a student; no verdict when the teachers of a student differ by less than min_spread_pp
  relay pooled            P1, P2a, P2b = R1, R2a, R2b of design v12 over the v12 students and the v13 student
  destination             D1  English share(rl) - English share(start) > 0, low-resource MGSM units
                          D2  the same on the non-English MGSM units
                          (no verdict unless the labelling passes its check on text of known language)

Measured only: every property of every arm of every block; the teachers' table; the share of the drift a longer
limit removes; the share of the forward-KL gap that greedy decoding closes; where the letters of the reasoning go;
the check of the language measure (known-language text, a second identifier) and the sheet for the human check.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import unicodedata

from .domains import domain_units, eval_record
from .grid import (PAIR, build_queue, model_size, tag, v4_arm_id, v13_probes, v13_run_id, v13_runs, v13_teacher_evals,
                   v13_teacher_id)
from .stats import holm, mde, spearman
from .util import language_of, read_json, read_jsonl, sha256_file, write_json
from .v6 import check_records, export_records
from .v8 import _mean, test_result
from .v9 import _verdict

ALPHA = 0.05
FIELDS = ("acc", "strict_acc", "format", "c", "truncated", "tokens", "r")
FAMILIES = {"length limit": ("L1", "L2", "L3"),
            "length limit, OPD": ("L4a", "L4b"),
            "length limit, accuracy": ("L5a", "L5b"),
            "length limit, stored": ("S1", "S2"),
            "reward format": ("W1", "W2", "W3"),
            "reward format, OPD": ("W4", "W5"),
            "decoding": ("E1", "E2", "E3", "E4"),
            "teacher": ("T1", "T2", "T3", "T4"),
            "relay pooled": ("P1", "P2a", "P2b"),
            "destination": ("D1", "D2")}
WHERE = ("target", "english", "latin_other", "other")
WHERE_VERSION = 1


def short(name):
    return str(name).replace("rkl_sample", "rkl")


def rec(ctx, id):
    """Cached domains.eval_record: acc, strict_acc, format, c, truncated, r in pp, tokens as a count; None when the
    evaluation is not finished."""
    cache = ctx.__dict__.setdefault("_v13_records", {})
    if id not in cache:
        cache[id] = eval_record(ctx, id)
    return cache[id]


def _get(ctx, id, field):
    r = rec(ctx, id)
    return None if r is None else r.get(field)


def _test(found, alternative, metric, estimand, **more):
    d, expected = found
    return {**test_result(d, expected, alternative), "metric": metric, "estimand": estimand, **more}


def _paired(ctx, rows, field, a, b):
    """rows: [{"key": (student tag, unit, seed), a: eval id, b: eval id}] -> ([(key, value a - value b)], expected)."""
    out = []
    for row in rows:
        x, y = _get(ctx, row[a], field), _get(ctx, row[b], field)
        if x is not None and y is not None:
            out.append((row["key"], x - y))
    return out, len(rows)


def _levels(ctx, rows, names):
    """{name: {unit: {field: {"mean", "n"}}}} over the rows whose evaluation of that name is finished."""
    out = {}
    for name in names:
        per = {}
        for row in rows:
            r = rec(ctx, row[name]) if row.get(name) else None
            if r is None:
                continue
            for f in FIELDS:
                if r.get(f) is not None:
                    per.setdefault(row["key"][1], {}).setdefault(f, []).append(r[f])
        out[name] = {u: {f: {"mean": _mean(v), "n": len(v)} for f, v in fs.items()} for u, fs in per.items()}
    return out


def _arm(a):
    return "rl" if a["method"] == "rl" else a["objective"]


def _start(a):
    return f"start/{tag(a['student'])}/s{a['seed']}/{a['unit']}"


# ================================================================ length limit (v13-long and the stored v7 arms)
def long_rows(cfg):
    out = []
    for a in v13_runs(cfg):
        if a["block"] == "v13-long":
            out.append({"key": (tag(a["student"]), a["unit"], a["seed"]), "arm": _arm(a),
                        "new": f"{v13_run_id(a)}/eval", "control": f"{a['control']}/eval", "start": _start(a)})
    return out


def long_block(ctx):
    V = ctx.cfg["v13"]
    L = V.get("long")
    if not L:
        return {}, None
    rows = long_rows(ctx.cfg)
    low, lang, seeds = set(V["low_resource_units"]), set(V["language_units"]), set(L["rl"]["seeds"])
    pick = lambda arm, units, grid=False: [r for r in rows if r["arm"] == arm and r["key"][1] in units  # noqa: E731
                                           and (not grid or r["key"][2] in seeds)]
    cap = int(L["rollout_max_new"])
    t = {"L1": _test(_paired(ctx, pick("rl", low), "r", "new", "control"), "greater", "r",
                     f"r after RLVR with a {cap}-token rollout cap minus r after RLVR with the grid cap, "
                     "low-resource MGSM units"),
         "L2": _test(_paired(ctx, pick("rl", lang, True), "r", "new", "control"), "greater", "r",
                     "the same on the non-English MGSM units, grid seeds"),
         "L3": _test(_paired(ctx, pick("rl", low), "r", "new", "start"), "less", "r",
                     f"r after RLVR with a {cap}-token rollout cap minus r at the start, low-resource MGSM units"),
         "L5a": _test(_paired(ctx, pick("rl", lang, True), "acc", "new", "control"), "two-sided", "acc",
                      "last-number accuracy, long cap minus grid cap, RLVR, non-English MGSM units"),
         "L5b": _test(_paired(ctx, pick("rl", lang, True), "strict_acc", "new", "control"), "two-sided",
                      "strict_acc", "answer-line accuracy, long cap minus grid cap, RLVR, non-English MGSM units")}
    for name, arm in (("L4a", "rkl_sample"), ("L4b", "fkl")):
        if pick(arm, lang):
            t[name] = _test(_paired(ctx, pick(arm, lang), "r", "new", "control"), "two-sided", "r",
                            f"r after {short(arm)} OPD with the long cap minus with the grid cap, non-English MGSM "
                            "units")
    measured = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        measured[short(arm)] = _levels(ctx, [r for r in rows if r["arm"] == arm], ("start", "control", "new"))
    full = [r for r in pick("rl", low) if all(_get(ctx, r[k], "r") is not None for k in ("new", "control", "start"))]
    drift = _mean([_get(ctx, r["start"], "r") - _get(ctx, r["control"], "r") for r in full])
    back = _mean([_get(ctx, r["new"], "r") - _get(ctx, r["control"], "r") for r in full])
    measured["drift"] = {"pairs": len(full), "start_minus_grid_cap": drift, "long_cap_minus_grid_cap": back,
                         "share_removed": back / drift if drift and drift > 0 else None,
                         "note": "low-resource MGSM units, RLVR: how much of the fall of r under the grid cap the "
                                 "long cap takes back (1 = all of it, 0 = none); not a test"}
    return t, measured


def stored_block(ctx, tasks):
    """The stored design v7 length arms (rollout cap = the evaluation cap) on the stored unit against their
    controls with the grid cap: no task of v13, only finished evaluations are read."""
    S = (ctx.cfg["v13"].get("stored") or {}).get("length_768")
    if not S:
        return {}, None
    have = {x["id"] for x in tasks}
    rows = []
    for x in tasks:
        if x["block"] == "v7-length" and x["kind"] == "train" and x["params"]["unit"] == S["unit"]:
            control = x["id"].replace("+lenE", "")
            if f"{control}/eval" in have and f"{x['id']}/eval" in have:
                p = x["params"]
                rows.append({"key": (tag(p["student"]), p["unit"], p["seed"]),
                             "arm": "rl" if p["plan"] == "rl" else p.get("objective") or "fkl",
                             "new": f"{x['id']}/eval", "control": f"{control}/eval",
                             "start": f"start/{tag(p['student'])}/s{p['seed']}/{p['unit']}"})
    t = {}
    for name, arm, alt in (("S1", "rl", "greater"), ("S2", "rkl_sample", "two-sided")):
        sel = [r for r in rows if r["arm"] == arm]
        if sel:
            t[name] = _test(_paired(ctx, sel, "r", "new", "control"), alt, "r",
                            f"r after {short(arm)} with the 768-token rollout cap of design v7 minus with the grid "
                            f"cap, {S['unit']} (stored runs)")
    measured = {short(arm): _levels(ctx, [r for r in rows if r["arm"] == arm], ("start", "control", "new"))
                for arm in dict.fromkeys(r["arm"] for r in rows)}
    return t, measured


# ================================================================ reward format (v13-reward)
def reward_block(ctx):
    W = ctx.cfg["v13"].get("reward")
    if not W:
        return {}, None
    rows = []
    for a in v13_runs(ctx.cfg):
        if a["block"] == "v13-reward":
            s, u, seed = a["student"], a["unit"], a["seed"]
            opd = model_size(W["teacher"]) > model_size(s)
            rows.append({"key": (tag(s), u, seed), "new": f"{v13_run_id(a)}/eval", "control": f"{a['control']}/eval",
                         "start": _start(a),
                         "rkl": v4_arm_id("opd", s, W["teacher"], u, seed, objective="rkl_sample") + "/eval"
                         if opd else None})
    with_opd = [r for r in rows if r["rkl"]]
    t = {"W1": _test(_paired(ctx, rows, "format", "new", "control"), "less", "format",
                     "answer-line share after RLVR with the last-number reward minus after RLVR with the "
                     "answer-line reward, math units"),
         "W2": _test(_paired(ctx, rows, "format", "new", "start"), "two-sided", "format",
                     "answer-line share after RLVR with the last-number reward minus at the start"),
         "W3": _test(_paired(ctx, rows, "acc", "new", "control"), "two-sided", "acc",
                     "last-number accuracy, last-number reward minus answer-line reward"),
         "W4": _test(_paired(ctx, with_opd, "strict_acc", "rkl", "new"), "two-sided", "strict_acc",
                     "answer-line accuracy after rkl OPD minus after RLVR with the last-number reward"),
         "W5": _test(_paired(ctx, with_opd, "format", "rkl", "new"), "two-sided", "format",
                     "answer-line share after rkl OPD minus after RLVR with the last-number reward")}
    return t, _levels(ctx, rows, ("start", "control", "new", "rkl"))


# ================================================================ decoding (v13-probe)
def probe_value(ctx, x, what):
    """what: "stored_<field>" (the final evaluation of the same adapter, 4 samples at temperature 1; pp) or
    "<pass>_<field>" from the probe (acc, strict_acc, format, truncated x 100; entropy and logprob in nats x 100;
    mean_tokens as a count; r in pp)."""
    kind, field = what.split("_", 1)
    if kind == "stored":
        return _get(ctx, x["eval"], field)
    c = ctx.complete(x["id"])
    if c is None:
        return None
    p = c["passes"][kind]
    v = (p.get("language") or {}).get("r") if field == "r" else p.get(field)
    return None if v is None else (v if field == "mean_tokens" else 100 * v)


def probe_block(ctx):
    P = ctx.cfg["v13"].get("probe")
    if not P:
        return {}, None
    X = {(x["arm"], x["student"], x["unit"], x["seed"]): x for x in v13_probes(ctx.cfg)}
    keys = list(dict.fromkeys(k[1:] for k in X))
    val = lambda arm, key, what: probe_value(ctx, X[(arm, *key)], what) if (arm, *key) in X else None  # noqa: E731

    def contrast(f, arms):
        out, n = [], 0
        for key in keys:
            if any((a, *key) not in X for a in arms):
                continue
            n += 1
            v = f(key)
            if v is not None:
                out.append(((tag(key[0]), key[1], key[2]), v))
        return out, n

    def did(other):
        def f(key):
            xs = [val(a, key, w) for a in ("fkl", other) for w in ("greedy_acc", "stored_acc")]
            return None if any(x is None for x in xs) else (xs[0] - xs[2]) - (xs[1] - xs[3])
        return f

    def ent(arm):
        def f(key):
            x, y = val(arm, key, "sampled_entropy"), val("start", key, "sampled_entropy")
            return None if x is None or y is None else x - y
        return f
    t = {}
    arms = set(P["arms"])
    for name, other, word in (("E1", "rl", "RLVR"), ("E2", "rkl_sample", "rkl OPD")):
        if {"fkl", other} <= arms:
            t[name] = _test(contrast(did(other), ("fkl", other)), "greater", "acc",
                            f"fkl minus {word}: the difference under greedy decoding minus the difference at "
                            "temperature 1 (stored evaluation), all units")
    if {"fkl", "start"} <= arms:
        t["E3"] = _test(contrast(ent("fkl"), ("fkl", "start")), "greater", "entropy",
                        "mean next-token entropy (nats x 100, sampled responses) after fkl OPD minus at the start")
    if {"rkl_sample", "start"} <= arms:
        t["E4"] = _test(contrast(ent("rkl_sample"), ("rkl_sample", "start")), "less", "entropy",
                        "mean next-token entropy (nats x 100, sampled responses) after rkl OPD minus at the start")
    dom = domain_units(ctx.cfg)
    what = ("stored_acc", "sampled_acc", "greedy_acc", "stored_strict_acc", "greedy_strict_acc", "sampled_entropy",
            "greedy_entropy", "sampled_top1", "sampled_truncated", "greedy_truncated", "sampled_mean_tokens",
            "greedy_mean_tokens", "stored_r", "greedy_r")
    levels = {}
    for arm in P["arms"]:
        per = {}
        for d, units in dom.items():
            ks = [k for k in keys if k[1] in units and (arm, *k) in X]
            done = [k for k in ks if ctx.complete(X[(arm, *k)]["id"]) is not None]
            per[d] = {"n": len(done), "expected": len(ks),
                      **{w: _mean([val(arm, k, w) for k in done]) for w in what}}
        levels[short(arm)] = per
    closed = {}
    for other in ("rl", "rkl_sample"):
        if not {"fkl", other} <= arms:
            continue
        for d, units in list(dom.items()) + [("all", list(ctx.cfg["grid"]["units"]))]:
            rows = []
            for k in keys:
                if k[1] in units:
                    xs = [val(a, k, w) for a in ("fkl", other) for w in ("greedy_acc", "stored_acc")]
                    if all(x is not None for x in xs):
                        rows.append((xs[0] - xs[2], xs[1] - xs[3]))
            g, s = _mean([a for a, _ in rows]), _mean([b for _, b in rows])
            closed.setdefault(f"fkl - {short(other)}", {})[d] = {
                "pairs": len(rows), "gap_greedy": g, "gap_temperature_1": s,
                "share_closed": 1 - g / s if rows and s and s < 0 else None}
    xs, ys = [], []
    for k in keys:
        if ("fkl", *k) in X and ("start", *k) in X:
            v = [val("fkl", k, "sampled_entropy"), val("start", k, "sampled_entropy"), val("fkl", k, "stored_acc"),
                 val("start", k, "stored_acc")]
            if all(x is not None for x in v):
                xs.append(v[0] - v[1])
                ys.append(v[2] - v[3])
    rho = spearman(xs, ys) if len(xs) >= 3 and len(set(xs)) > 1 and len(set(ys)) > 1 else None
    return t, {"levels": levels, "gap_closed": closed,
               "entropy_against_accuracy": {
                   "runs": len(xs), "spearman": rho,
                   "note": "over the fkl runs: rise of the entropy over the start against the change of the "
                           "temperature-1 accuracy over the start (exploratory, no test)"},
               "note": "stored = the final evaluation (4 samples per item, temperature 1); sampled and greedy = "
                       "the probe (1 response per item); acc, strict_acc, truncated, r in pp; entropy in nats x "
                       "100, token-weighted over the responses of a pass; top1 in percent"}


# ================================================================ teacher (v13-teacher)
def teacher_table(ctx):
    out = []
    for x in v13_teacher_evals(ctx.cfg):
        r = rec(ctx, v13_teacher_id(x["teacher"], x["condition"], x["unit"]))
        out.append({"teacher": tag(x["teacher"]), "condition": x["condition"], "unit": x["unit"],
                    "finished": r is not None, **({f: r.get(f) for f in FIELDS} if r else {})})
    return out


def follow(ctx, arm, field, units, *, min_spread, permutations, seed=0):
    """Does a student's value after OPD go with its teacher's own value? Cells (student, teacher, unit) of the
    students with at least two teachers; x = the teacher's value on E_u, y = the student's value (mean over the
    grid seeds). Pooled within-(student, unit) correlation; one-sided permutation p (the teachers of a student are
    exchanged within the unit)."""
    cfg = ctx.cfg
    g, T = cfg["grid"], cfg["v13"]["teacher"]
    groups, expected, have = [], 0, 0
    for s in g["students"]:
        ts = [t for t in g["teachers"] if t in T["teachers"] and model_size(t) > model_size(s)]
        if len(ts) < 2:
            continue
        for u in units:
            cells = []
            for t in ts:
                expected += 1
                ids = [(f"opd/{tag(s)}/{tag(t)}/T-def/{u}/s{seed_}" if arm == "fkl"
                        else v4_arm_id("opd", s, t, u, seed_, objective=arm)) + "/eval" for seed_ in g["seeds"]]
                ys = [_get(ctx, i, field) for i in ids]
                x = _get(ctx, v13_teacher_id(t, "T-def", u), field)
                if x is None or any(y is None for y in ys):
                    continue
                have += 1
                cells.append((x, sum(ys) / len(ys)))
            if len(cells) >= 2:
                groups.append(cells)
    out = {"metric": field, "alternative": "greater", "pairs": have, "pairs_expected": expected,
           "missing": expected - have, "complete": have == expected and expected > 0, "n": have, "groups": len(groups),
           "mean": None, "sd": None, "se": None, "p": None, "slope": None, "spread_pp": None, "unit_of_pair": "cell"}
    if not groups:
        return out
    cx = [[x - sum(a for a, _ in c) / len(c) for x, _ in c] for c in groups]
    cy = [[y - sum(b for _, b in c) / len(c) for _, y in c] for c in groups]
    sxx = sum(v * v for row in cx for v in row)
    syy = sum(v * v for row in cy for v in row)
    sxy = sum(a * b for rx, ry in zip(cx, cy) for a, b in zip(rx, ry))
    out["spread_pp"] = _mean([(sum(v * v for v in row) / (len(row) - 1)) ** 0.5 for row in cx])
    if sxx <= 0 or syy <= 0:
        out["not_informative"] = "the teacher or the student values do not vary within a student"
        return out
    out["mean"] = sxy / (sxx * syy) ** 0.5      # pooled within-group correlation
    out["slope"] = sxy / sxx                    # pp of the student per pp of the teacher
    if out["spread_pp"] < min_spread:
        out["not_informative"] = (f"the teachers of a student differ by {out['spread_pp']:.2f} pp in this value "
                                  f"(below {min_spread:g} pp): no verdict")
        return out
    rng = random.Random(seed)
    hits = 0
    for _ in range(int(permutations)):
        total = 0.
        for rx, ry in zip(cx, cy):
            sh = ry[:]
            rng.shuffle(sh)
            total += sum(a * b for a, b in zip(rx, sh))
        hits += total >= sxy - 1e-12
    out["p"] = (1 + hits) / (1 + int(permutations))
    out["permutations"] = int(permutations)
    return out


def teacher_block(ctx):
    T = ctx.cfg["v13"].get("teacher")
    if not T:
        return {}, None
    V = ctx.cfg["v13"]
    grid = list(ctx.cfg["grid"]["units"])
    lang = [u for u in V["language_units"] if u in grid]
    math = domain_units(ctx.cfg).get("math", [])
    t = {}
    for name, arm, field, units, word in (("T1", "fkl", "r", lang, "r, non-English MGSM units"),
                                          ("T2", "rkl_sample", "r", lang, "r, non-English MGSM units"),
                                          ("T3", "fkl", "format", math, "answer-line share, math units"),
                                          ("T4", "rkl_sample", "format", math, "answer-line share, math units")):
        if units:
            t[name] = {**follow(ctx, arm, field, units, min_spread=float(T["min_spread_pp"]),
                                permutations=int(T["permutations"])),
                       "estimand": f"within-student correlation of the teacher's own value and the student's value "
                                   f"after {short(arm)} OPD ({word})"}
    return t, {"table": teacher_table(ctx)}


# ================================================================ relay pooled (v12 runs + v13-relay)
def relay_block(ctx):
    cfg = ctx.cfg
    R = cfg["v13"].get("relay")
    if not R or not cfg.get("v12"):
        return {}, None
    from . import v12
    L = v12.layout(cfg)
    units = [u for u in R["units"] if u in cfg["grid"]["units"]]
    mine = {(a["sequence"], a["student"], a["unit"], a["seed"]): a
            for a in v13_runs(cfg) if a["block"] == "v13-relay"}
    both = set(mine) & set(L["runs"])
    if both:
        raise ValueError(f"v13.relay repeats v12 runs: {sorted(both)[:2]}")
    pooled = dict(L, runs={**L["runs"], **mine},
                  keys=[k for k in L["keys"] if k[1] in units] + list(dict.fromkeys(k[1:] for k in mine)))
    own = dict(pooled, keys=list(dict.fromkeys(k[1:] for k in mine)))
    non_english = [u for u in L["units"]["non_english"] if u in units]
    math = [u for u in L["units"]["math"] if u in units]
    specs = {"P1": ("r", [v12.OPD_RL], [v12.OPD_OPD], non_english, "less",
                    "r after OPD then RLVR minus after OPD then OPD, non-English MGSM units, v12 and v13 students"),
             "P2a": ("format", [v12.RL_OPD], [v12.RL_RL], math, "less",
                     "answer-line share after RLVR then OPD minus after RLVR then RLVR, math units, v12 and v13 "
                     "students"),
             "P2b": ("format", [v12.OPD_RL], [v12.OPD_OPD], math, "greater",
                     "answer-line share after OPD then RLVR minus after OPD then OPD, math units, v12 and v13 "
                     "students")}
    t, alone = {}, {}
    for name, (field, a, b, us, alt, estimand) in specs.items():
        if not us or not set(a + b) <= set(L["sequences"]):
            continue
        t[name] = _test(v12.contrast(ctx, pooled, a, b, us, field), alt, field, estimand)
        d, n = v12.contrast(ctx, own, a, b, us, field)
        alone[name] = {"mean": _mean([x for _, x in d]), "pairs": len(d), "pairs_expected": n}
    return t, {"v13_student_alone": alone, "students": [tag(s) for s in cfg["v12"]["relay"]["students"]] +
               [tag(s) for s in R["students"]]}


# ================================================================ stored responses: where the reasoning goes
_SCRIPT = {}


def _script(ch):
    from .tasks.langid import script_of
    s = _SCRIPT.get(ch)
    if s is None:
        s = _SCRIPT[ch] = script_of(ch)
    return s


def split_letters(text, language, identifier, min_latin=3):
    """Letters (Unicode L* and M*) of the reasoning (the text before the last answer line, cleaned as for r) by
    where they belong: [question language, English, another Latin-script language, another script].
    Question languages with their own script: the script of each letter; the Latin-script letters of a sentence
    are English when lid.176 labels the Latin-script part of the sentence "en" (fewer than min_latin letters: not
    labelled, counted as other Latin). Latin-script question languages: the lid.176 label of the sentence."""
    from .tasks.langid import SENTENCE_RE, TARGET_SCRIPTS, body_text, clean
    out = [0, 0, 0, 0]
    targets = TARGET_SCRIPTS.get(language)
    for sentence in SENTENCE_RE.findall(clean(body_text(text))):
        letters = [ch for ch in sentence if unicodedata.category(ch)[0] in "LM"]
        if not letters:
            continue
        if targets is None:
            label = identifier.predict(sentence.strip())
            out[0 if label == language else 1 if label == "en" else 2] += len(letters)
            continue
        latin = 0
        for ch in letters:
            sc = _script(ch)
            if sc in targets:
                out[0] += 1
            elif sc == "latin":
                latin += 1
            else:
                out[3] += 1
        if latin:
            if latin < min_latin:
                out[2] += latin
            else:
                part = "".join(ch if ch.isspace() or _script(ch) == "latin" else " " for ch in sentence)
                out[1 if identifier.predict(" ".join(part.split())) == "en" else 2] += latin
    return out


def where_ids(ctx, have):
    """[(arm, student, unit, seed, evaluation id)]: the stored final evaluations of the grid the analysis reads."""
    cfg = ctx.cfg
    V, g = cfg["v13"], cfg["grid"]
    W = V["stored"]["where"]
    T = W["teacher"]
    more = W.get("more") or {}   # further seeds whose start and RLVR evaluations exist (designs v6 and v8)
    out = []
    for u in V["language_units"]:
        if u not in g["units"]:
            continue
        for s in g["students"]:
            for seed in list(g["seeds"]) + list(more.get("seeds", [])):
                for arm in W["arms"]:
                    if arm in ("fkl", "rkl_sample") and model_size(T) <= model_size(s):
                        continue
                    if seed not in g["seeds"] and arm not in more.get("arms", []):
                        continue
                    id = {"start": f"start/{tag(s)}/s{seed}/{u}", "rl": v4_arm_id("rl", s, None, u, seed) + "/eval",
                          "fkl": f"opd/{tag(s)}/{tag(T)}/T-def/{u}/s{seed}/eval"}.get(arm) \
                        or v4_arm_id("opd", s, T, u, seed, objective=arm) + "/eval"
                    if id in have:
                        out.append((arm, s, u, seed, id))
    return out


def where_eval(ctx, id, identifier, glot, min_latin):
    """Per response of one stored evaluation: [item, sample, set, r, question-language, English, other Latin, other
    script letters, r of the second identifier]. Cached by the sha256 of the rows file."""
    from .records import read_rows
    from .tasks.langid import body_text, clean, lid_ratio
    path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
    if ctx.complete(id) is None or not path.exists():
        return None
    sha = sha256_file(path)
    cache = ctx.runs / "analysis" / "v13-where" / (hashlib.sha256(id.encode()).hexdigest()[:24] + ".json")
    got = read_json(cache) if cache.exists() else None
    if not got or got.get("rows_sha256") != sha or got.get("glot") != bool(glot) or \
            got.get("version") != WHERE_VERSION or got.get("min_latin") != min_latin:
        rows = read_rows(path)
        lang = language_of(rows[0]["unit"])
        out = []
        for r in rows:
            second = lid_ratio(clean(body_text(r["text"])), lang, glot) if glot is not None else None
            out.append([r["id"], r.get("sample"), str(r.get("set")), r.get("r"),
                        *split_letters(r["text"], lang, identifier, min_latin), second])
        got = {"rows_sha256": sha, "glot": bool(glot), "version": WHERE_VERSION, "min_latin": min_latin,
               "lang": lang, "rows": out}
        write_json(cache, got)
    return got


def _shares(rows):
    """Per-set mean of the response shares (responses with letters), then the mean of the set means; pp."""
    sets = {}
    for row in rows:
        n = sum(row[4:8])
        if n:
            sets.setdefault(row[2], []).append([x / n for x in row[4:8]])
    if not sets:
        return None
    means = [[sum(v[k] for v in vs) / len(vs) for k in range(4)] for vs in sets.values()]
    return {name: 100 * sum(m[k] for m in means) / len(means) for k, name in enumerate(WHERE)}


def known_text(ctx, identifier, W):
    """The labelling on text whose language is known: the evaluation questions of each non-English unit (should be
    labelled as the question language) and the English questions (should be labelled English, and should not
    reach r >= 0.5 for the other language)."""
    from .tasks.langid import MATCH_THRESHOLD, language_metrics
    cfg = ctx.cfg
    K, m = int(W["known_items"]), int(W["min_latin_letters"])
    english = [p["question"] for p in ctx.dataset.eval_problems("mgsm-en", limit=K)] \
        if "mgsm-en" in cfg["grid"]["units"] else []
    out = {}
    hit = lambda rows, k: _mean([float(x[k] / sum(x) >= 0.5) for x in rows if sum(x)])  # noqa: E731
    for u in cfg["v13"]["language_units"]:
        if u not in cfg["grid"]["units"]:
            continue
        lang = language_of(u)
        own = [p["question"] for p in ctx.dataset.eval_problems(u, limit=K)]
        r_own = [language_metrics(q, lang, identifier=identifier)["r"] for q in own]
        r_en = [language_metrics(q, lang, identifier=identifier)["r"] for q in english]
        match = lambda rs: _mean([float(r is not None and r >= MATCH_THRESHOLD) for r in rs])  # noqa: E731
        out[lang] = {"questions": len(own), "english_questions": len(english),
                     "labelled_question_language": hit([split_letters(q, lang, identifier, m) for q in own], 0),
                     "english_labelled_english": hit([split_letters(q, lang, identifier, m) for q in english], 1)
                     if english else None,
                     "r_match_on_question_language": match(r_own),
                     "r_match_on_english": match(r_en) if english else None}
    need = float(W["known_min_accuracy"])
    ok = bool(out) and all(v["labelled_question_language"] is not None and v["labelled_question_language"] >= need
                           and (v["english_labelled_english"] is None or v["english_labelled_english"] >= need)
                           for v in out.values())
    return {"languages": out, "min_accuracy": need, "passed": ok}


def second_identifier(ctx):
    """GlotLID (the pinned file of design v9) or the reason it is not there."""
    from . import v9
    if not (ctx.cfg.get("v9") or {}).get("lid"):
        return None, {"status": "missing", "reason": "the config pins no second identifier (v9.lid)"}
    try:
        path = v9.glotlid_path(ctx.cfg)
    except Exception as error:   # noqa: BLE001 (any download / file problem: reported, the analysis continues)
        return None, {"status": "missing", "reason": f"{type(error).__name__}: {error}",
                      "action": "the node needs network access to $HF_ENDPOINT or huggingface.co for "
                                "cis-lmu/glotlid (one 780 MB file); the next report tries again"}
    try:
        return v9.GlotIdentifier(path), {"status": "ok", "file": str(path)}
    except Exception as error:   # noqa: BLE001 (fastText missing or the file does not load)
        return None, {"status": "missing", "reason": f"{type(error).__name__}: {error}",
                      "action": f"the file is there ({path}) but fastText could not load it; the run python needs "
                                "fasttext-wheel (run.sh setup installs it)"}


def lid_sheet(ctx, per_eval, L):
    """The sheet for the human check of r (Appendix D): per non-English language, sheet_per_language stored
    responses, half below and half at or above r = 0.5 where available, spread over the arms; chosen by a hash,
    so the same finished evaluations give the same sheet. Texts go to v13-lid-sheet.json (with an empty label),
    the automatic values to v13-lid-sheet-key.json."""
    from .records import read_rows
    from .tasks.langid import MATCH_THRESHOLD, body_text, language_metrics
    n, chars, seed = int(L["sheet_per_language"]), int(L["text_chars"]), L["seed"]
    order = lambda *x: hashlib.sha256(json.dumps([seed, *x]).encode()).hexdigest()  # noqa: E731
    chosen = {}
    for lang in sorted({v["lang"] for v in per_eval.values()}):
        pools = {}
        for id, v in per_eval.items():
            if v["lang"] != lang:
                continue
            for row in v["rows"]:
                if row[3] is not None:
                    pools.setdefault((row[3] >= MATCH_THRESHOLD, v["arm"]), []).append((order(id, row[0], row[1]), id,
                                                                                        row))
        for pool in pools.values():
            pool.sort()
        picked = []
        for above in (False, True):
            arms = sorted(a for flag, a in pools if flag == above)
            want, k = n // 2 if not above else n - len(picked), 0
            got = []
            while len(got) < want and any(k < len(pools[(above, a)]) for a in arms):
                for a in arms:
                    if k < len(pools[(above, a)]) and len(got) < want:
                        got.append(pools[(above, a)][k])
                k += 1
            picked += got
        if len(picked) < n:   # one side of the threshold has too few responses: fill from what is left
            taken = {(id, row[0], row[1]) for _, id, row in picked}
            rest = sorted(x for pool in pools.values() for x in pool if (x[1], x[2][0], x[2][1]) not in taken)
            picked += rest[:n - len(picked)]
        chosen[lang] = sorted(picked)
    texts = {}
    for lang, picked in chosen.items():
        for _, id, _ in picked:
            if id not in texts:
                texts[id] = {(r["id"], r.get("sample")): r["text"]
                             for r in read_rows(ctx.runs / PAIR / id / "eval.rows.jsonl.gz")}
    items, key, number = [], [], 0
    for lang, picked in chosen.items():
        for _, id, row in picked:
            number += 1
            body = body_text(texts[id][(row[0], row[1])])
            shown = body[:chars]
            r_shown = language_metrics(shown, lang, identifier=ctx.identifier)["r"]
            total = sum(row[4:8])
            items.append({"n": number, "language": lang, "text": shown, "cut": len(body) > chars,
                          "human_reasoning_in_question_language": None})
            key.append({"n": number, "language": lang, "evaluation": id, "arm": short(per_eval[id]["arm"]),
                        "item": row[0], "sample": row[1], "auto_r": row[3],
                        "auto_language_match": int(row[3] >= MATCH_THRESHOLD), "auto_r_shown_text": r_shown,
                        "auto_english_share": row[5] / total if total else None})
    out = ctx.runs / "analysis"
    protocol = ("For every item decide whether the reasoning shown is mostly (at least half of its letters) in the "
                "question language named in 'language', and write 1 (yes) or 0 (no) in "
                "'human_reasoning_in_question_language'. Numbers, formulas and the answer line do not count. "
                "'cut' marks a text shortened to the first characters. Agreement is the share of items whose label "
                "equals auto_language_match of the key (computed on the whole reasoning; auto_r_shown_text is r of "
                "the text shown); a language below 90% agreement leaves the primary analysis of r.")
    if not items:
        return {"status": "missing", "reason": "no finished evaluation with responses that carry r"}
    write_json(out / "v13-lid-sheet.json", {"protocol": protocol, "items": items})
    write_json(out / "v13-lid-sheet-key.json", {"key": key})
    per = {}
    for k in key:
        e = per.setdefault(k["language"], {"responses": 0, "below_threshold": 0})
        e["responses"] += 1
        e["below_threshold"] += 1 - k["auto_language_match"]
    return {"status": "written", "file": str(out / "v13-lid-sheet.json"), "key": str(out / "v13-lid-sheet-key.json"),
            "per_language": per, "human_check": "not done: a person fills the labels of the sheet"}


def stored_responses(ctx, tasks, glot="auto"):
    """The two analyses of stored evaluation responses: where the reasoning goes (tests D1, D2) and the check of
    the language measure. Returns (tests, measured). glot: a second identifier (tests), "auto" = the pinned
    GlotLID file of design v9, None = none."""
    V = ctx.cfg["v13"]
    S = V.get("stored") or {}
    W = S.get("where")
    if not W:
        return {}, None
    have = {t["id"] for t in tasks}
    ids = where_ids(ctx, have)
    low = set(V["low_resource_units"])
    measured = {"evaluations_registered": len(ids)}
    reason = None
    try:
        ctx.identifier.predict("The answer is twelve.")
        known = known_text(ctx, ctx.identifier, W)
    except Exception as error:   # noqa: BLE001 (lid.176 or fastText missing on this machine)
        known, reason = None, f"{type(error).__name__}: {error}"
        measured["status"] = {"status": "missing", "reason": reason,
                              "action": "the analysis needs the lid.176 model of the evaluations (config langid)"}
    per_eval = {}
    if known is not None:
        if glot == "auto":
            glot, second = second_identifier(ctx)
        else:
            second = {"status": "ok" if glot is not None else "missing", "reason": None if glot is not None
                      else "no second identifier given"}
        for arm, s, u, seed, id in ids:
            got = where_eval(ctx, id, ctx.identifier, glot, int(W["min_latin_letters"]))
            if got is not None:
                per_eval[id] = {**got, "arm": arm, "student": s, "unit": u, "seed": seed, "shares": _shares(got["rows"])}
        measured.update(known_text=known, evaluations_read=len(per_eval))
        table = {}
        for v in per_eval.values():
            if v["shares"]:
                table.setdefault(v["unit"], {}).setdefault(short(v["arm"]), []).append(v["shares"])
        measured["shares"] = {u: {a: {"n": len(rows), **{k: _mean([r[k] for r in rows]) for k in WHERE}}
                                  for a, rows in arms.items()} for u, arms in table.items()}
        # of the question-language share RLVR removes, the part that arrives in English
        moved = {}
        by = {(v["arm"], v["student"], v["unit"], v["seed"]): v["shares"] for v in per_eval.values() if v["shares"]}
        for u in sorted({k[2] for k in by}):
            pairs = [(by[("rl", s, u, seed)], by[("start", s, u, seed)]) for (arm, s, uu, seed) in by
                     if arm == "rl" and uu == u and ("start", s, u, seed) in by]
            if pairs:
                d = {k: _mean([a[k] - b[k] for a, b in pairs]) for k in WHERE}
                moved[u] = {"pairs": len(pairs), **{f"change_{k}": d[k] for k in WHERE},
                            "share_to_english": d["english"] / -d["target"] if d["target"] < 0 else None}
        measured["rl_minus_start"] = moved
        # the second identifier on the same responses
        if second["status"] == "ok":
            from .tasks.langid import MATCH_THRESHOLD
            langs = {}
            for v in per_eval.values():
                langs.setdefault(v["lang"], []).extend((r[3], r[8]) for r in v["rows"]
                                                       if r[3] is not None and r[8] is not None)
            agree = {}
            for lang, pairs in sorted(langs.items()):
                n = len(pairs)
                if not n:
                    continue
                ma, mb = [a >= MATCH_THRESHOLD for a, _ in pairs], [b >= MATCH_THRESHOLD for _, b in pairs]
                ag = sum(x == y for x, y in zip(ma, mb)) / n
                pa, pb = sum(ma) / n, sum(mb) / n
                pe = pa * pb + (1 - pa) * (1 - pb)
                agree[lang] = {"responses": n, "r_repo": 100 * sum(a for a, _ in pairs) / n,
                               "r_second": 100 * sum(b for _, b in pairs) / n,
                               "mean_abs_diff_pp": 100 * sum(abs(a - b) for a, b in pairs) / n,
                               "match_agreement": ag, "kappa": None if pe >= 1 else (ag - pe) / (1 - pe)}
            second = {**second, "languages": agree}
        measured["second_identifier"] = second
        measured["sheet"] = lid_sheet(ctx, per_eval, S["lid"]) if S.get("lid") else None
    rows = {}
    for arm, s, u, seed, id in ids:
        rows.setdefault((s, u, seed), {})[arm] = id

    def d(units):
        out, n = [], 0
        for (s, u, seed), arms in rows.items():
            if u not in units or not {"rl", "start"} <= set(arms):
                continue
            n += 1
            a, b = (per_eval.get(arms["rl"]) or {}).get("shares"), (per_eval.get(arms["start"]) or {}).get("shares")
            if a and b:
                out.append(((tag(s), u, seed), a["english"] - b["english"]))
        return out, n
    t = {"D1": _test(d(low), "greater", "english",
                     "English share of the reasoning after RLVR minus at the start, low-resource MGSM units"),
         "D2": _test(d(set(V["language_units"])), "greater", "english",
                     "English share of the reasoning after RLVR minus at the start, non-English MGSM units")}
    stop = (f"the labelling could not run ({reason})" if known is None else
            None if known["passed"] else
            f"the labelling is below {known['min_accuracy']:g} on text of known language: no verdict")
    if stop:
        for r in t.values():
            r["not_run"] = stop
    return t, measured


# ================================================================ analysis
def analyze(ctx, glot="auto"):
    V = ctx.cfg["v13"]
    tasks = build_queue(ctx)
    tests, measured = {}, {}
    for name, f in (("length limit", lambda: long_block(ctx)), ("length limit, stored", lambda: stored_block(ctx, tasks)),
                    ("reward format", lambda: reward_block(ctx)), ("decoding", lambda: probe_block(ctx)),
                    ("teacher", lambda: teacher_block(ctx)), ("relay pooled", lambda: relay_block(ctx)),
                    ("stored responses", lambda: stored_responses(ctx, tasks, glot))):
        t, m = f()
        tests.update(t)
        if m is not None:
            measured[name] = m
    families = {}
    for fam, names in FAMILIES.items():
        names = [k for k in names if k in tests]
        if not names:
            continue
        complete = all(tests[k]["complete"] for k in names)
        for k in names:   # a test that cannot give a verdict leaves the Holm family (its p is not used)
            if tests[k].get("not_informative") and complete:
                tests[k]["not_run"] = tests[k]["not_informative"]
        live = [k for k in names if not tests[k].get("not_run")]
        adjusted = holm({k: tests[k]["p"] for k in live if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            tests[k]["family"], tests[k]["p_holm"] = fam, adjusted.get(k)
            tests[k]["verdict"] = _verdict(tests[k], fam, complete)
            sd = tests[k].get("sd")
            tests[k]["mde_pp"] = mde(sd, tests[k]["pairs"], alpha=ALPHA / max(1, len(live)), alternative=(
                "two-sided" if tests[k]["alternative"] == "two-sided" else "greater")) if sd else None
        families[fam] = {"tests": names, "complete": complete, "alpha": ALPHA}
    return {"design": V.get("design"), "tests": tests, "families": families, "measured": measured,
            "dropped": V.get("dropped"),
            "note": "values in pp of the full-E_u evaluations (acc = last-number, strict_acc = answer-line scoring; "
                    "format = share of responses with the answer line; r = target-language ratio); entropy in nats "
                    "x 100; Holm within each family (alpha 0.05); the measured parts are not test families"}


# ================================================================ records
def v13_train_runs(ctx):
    """[(arm dict, train id, train task)] for every training run of v13."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    return [(dict(a, objective=a.get("objective") or "rl"), v13_run_id(a), tasks[v13_run_id(a)])
            for a in v13_runs(ctx.cfg)]


def records(ctx, path=None):
    """Export runs-grid/analysis/v13-records.jsonl and verify it. v6 series of every training run (train_batch with
    the training-batch rewards, heldout_eval curve points every 25 updates, heldout_eval_full), with r in every
    measured held-out point of an MGSM run; for the lenient-reward runs the reward the update trained on
    (train_reward, its name in reward) next to the strict and lenient scores of the same responses. The
    evaluation-only tasks are their own series: teacher_eval (one row per teacher evaluation) and probe_greedy /
    probe_sampled (one row per probe and decoding)."""
    cfg = ctx.cfg
    runs = v13_train_runs(ctx)
    R = cfg["v13"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v13")
    arms = {id: a for a, id, _ in runs}
    ups_cache = {}
    for row in rows:
        a = arms[row["run"]]
        row.update(control=a.get("control"), reward=a.get("reward") or ("strict" if a["method"] == "rl" else None),
                   rollout_max_new=a.get("rollout_max_new") or cfg["lengths"]["rollout"])
        if a.get("sequence"):
            row.update(sequence=short(a["sequence"]), stage=2, stage1_run=a["start"])
        if row["status"] != "measured":
            continue
        if row["series"] == "train_batch" and (a.get("reward") or a["language"]):
            if row["run"] not in ups_cache:
                ups_cache[row["run"]] = read_jsonl(ctx.runs / PAIR / row["run"] / "updates.jsonl")
            up = ups_cache[row["run"]][row["update"] - 1]
            if a.get("reward"):
                row["train_reward"] = _mean(up.get("rewards"))
            if a["language"]:
                rs = [x for x in (up.get("r") or []) if x is not None]
                row["train_r"] = 100 * sum(rs) / len(rs) if rs else None
        elif row["series"] == "heldout_eval" and a["language"]:
            pt = ((ctx.complete(f"{row['run']}/curve") or {}).get("points") or {}).get(str(row["update"])) or {}
            r = (pt.get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
        elif row["series"] == "heldout_eval_full" and a["language"]:
            r = ((ctx.complete(f"{row['run']}/eval") or {}).get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
    extra = []
    for x in v13_teacher_evals(cfg):
        id = v13_teacher_id(x["teacher"], x["condition"], x["unit"])
        base = {"run": id, "block": "v13-teacher", "arm": "teacher", "student": None, "teacher": tag(x["teacher"]),
                "unit": x["unit"], "seed": None, "series": "teacher_eval", "condition": x["condition"],
                "protocol": f"E_u, {cfg['eval']['samples']} samples, eval seed {cfg['eval']['eval_seed']}"}
        c = ctx.complete(id)
        if c is None:
            extra.append({**base, "status": "missing", "reason": "teacher evaluation not finished"})
            continue
        r = (c.get("language") or {}).get("r")
        extra.append({**base, "status": "measured", "acc": c["acc"], "strict_acc": c["strict_acc"],
                      "format": (c.get("combined") or {}).get("format"),
                      "truncated": (c.get("combined") or {}).get("truncated"),
                      **({"r": None if r is None else 100 * r} if x["unit"].startswith("mgsm-") else {})})
    for x in v13_probes(cfg):
        base = {"run": x["id"], "block": "v13-probe", "arm": short(x["arm"]), "student": tag(x["student"]),
                "teacher": None, "unit": x["unit"], "seed": x["seed"], "checkpoint_task": x["adapter"],
                "protocol": "E_u, 1 response per item"}
        c = ctx.complete(x["id"])
        for name in ("greedy", "sampled"):
            if c is None:
                extra.append({**base, "series": f"probe_{name}", "status": "missing", "reason": "probe not finished"})
                continue
            p = c["passes"][name]
            extra.append({**base, "series": f"probe_{name}", "status": "measured",
                          **{k: p.get(k) for k in ("acc", "strict_acc", "format", "truncated", "mean_tokens",
                                                   "entropy", "logprob", "top1", "responses")}})
    rows += extra
    with open(path, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=R, name="v13")
    values = ("acc", "strict_acc", "format", "r", "train_r", "train_reward", "entropy")
    for r in rows:
        a = arms.get(r["run"])
        if r["status"] == "missing" and any(r.get(k) is not None for k in values):
            check["problems"].append(f"{r['run']}: a missing {r['series']} point carries a value")
        if r["status"] != "measured":
            continue
        if a is not None and a["language"] and r["series"] != "train_batch" and r.get("r") is None:
            check["problems"].append(f"{r['run']}: measured {r['series']} point {r.get('update')} has no r")
        if r["series"] == "heldout_eval" and r.get("format") is None:
            check["problems"].append(f"{r['run']}: measured held-out point {r.get('update')} has no format share")
        if a is not None and a.get("reward") and r["series"] == "train_batch" and (
                r.get("train_reward") is None or r.get("train_lenient_reward") is None
                or abs(r["train_reward"] - r["train_lenient_reward"]) > 1e-9):
            check["problems"].append(f"{r['run']}: update {r.get('update')} was not trained on the lenient reward")
        if r["series"].startswith("probe_") and any(r.get(k) is None for k in ("acc", "entropy")):
            check["problems"].append(f"{r['run']}: measured {r['series']} row has no accuracy or entropy")
        if r["series"] == "teacher_eval" and r.get("acc") is None:
            check["problems"].append(f"{r['run']}: measured teacher evaluation has no accuracy")
    for a, id, t in runs:
        c = ctx.complete(id)
        if c is None:
            continue
        plan = json.loads((ctx.runs / PAIR / id / "plan.json").read_text())
        if (plan.get("reward") or "strict") != (a.get("reward") or "strict"):
            check["problems"].append(f"{id}: plan reward {plan.get('reward')!r}, registered {a.get('reward')!r}")
        if a.get("rollout_max_new") and plan["rollout"]["max_new"] != a["rollout_max_new"]:
            check["problems"].append(f"{id}: rollout cap {plan['rollout']['max_new']}, registered "
                                     f"{a['rollout_max_new']}")
        if a.get("sequence"):
            s1 = ctx.complete(a["start"])
            if s1 is None or plan.get("start", {}).get("sha256") != s1.get("adapter_sha256"):
                check["problems"].append(f"{id}: its start is not the final adapter of {a['start']}")
    check["teacher_evals"] = sum(r["series"] == "teacher_eval" and r["status"] == "measured" for r in rows)
    check["probes"] = sum(r["series"] == "probe_greedy" and r["status"] == "measured" for r in rows)
    check["ok"] = not check["problems"]
    return path, rows, check


# ================================================================ report
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["== design v13 (causes: the teachers themselves, decoding and entropy, the reward's answer-line "
             "requirement, the rollout length limit, the relay with one more student; stored responses)"]
    for fam, info in result["families"].items():
        lines.append(f"-- {fam} (Holm over {len(info['tests'])}, alpha {ALPHA}); "
                     f"{'complete' if info['complete'] else 'not complete'}")
        for k in info["tests"]:
            r = result["tests"][k]
            sf = (r.get("signflip") or {}).get("p")
            more = f" slope {g(r.get('slope'))} teacher spread {g(r.get('spread_pp'))} pp" if "slope" in r else ""
            lines.append(f"{k:3s} {r['verdict']:<46s} {r['metric']:<10s} {r['alternative']:<10s} "
                         f"estimate {f(r.get('mean'))} SD {g(r.get('sd'))} MDE {g(r.get('mde_pp'))} SE {g(r.get('se'))} "
                         f"p {g(r.get('p'), 4)} Holm {g(r.get('p_holm'), 4)} sign-flip {g(sf, 4)} "
                         f"pairs {r['pairs']}/{r['pairs_expected']}{more}  ({r['estimand']})")
    M = result["measured"]

    def levels(title, table, names):
        if not table:
            return
        lines.append(f"-- {title} (mean over finished evaluations, pp; tokens as a count; n = evaluations)")
        lines.append(f"   {'arm':<12s} {'unit':<14s} {'evaluation':<10s} " + " ".join(f"{x:>10s}" for x in FIELDS)
                     + "   n")
        for arm, per in table.items():
            if not isinstance(per, dict) or arm in ("drift",):
                continue
            for name in names:
                for u, fs in (per.get(name) or {}).items():
                    n = max((v["n"] for v in fs.values()), default=0)
                    lines.append(f"   {arm:<12s} {u:<14s} {name:<10s} "
                                 + " ".join(f"{g((fs.get(x) or {}).get('mean')):>10s}" for x in FIELDS) + f"   {n}")
    L = M.get("length limit")
    if L:
        levels("length limit: start, grid cap (control) and long cap (new)", L, ("start", "control", "new"))
        d = L["drift"]
        lines.append(f"   share of the drift the long cap removes (RLVR, low-resource units): {g(d['share_removed'])} "
                     f"(start - grid cap {f(d['start_minus_grid_cap'])}, long cap - grid cap "
                     f"{f(d['long_cap_minus_grid_cap'])}, pairs {d['pairs']})")
    if M.get("length limit, stored"):
        levels("length limit, stored design v7 runs: start, grid cap (control), 768-token cap (new)",
               M["length limit, stored"], ("start", "control", "new"))
    if M.get("reward format"):
        levels("reward format: start, answer-line reward (control), last-number reward (new), rkl OPD (rkl)",
               {"rl+lenient": M["reward format"]}, ("start", "control", "new", "rkl"))
    P = M.get("decoding")
    if P:
        cols = ("stored_acc", "sampled_acc", "greedy_acc", "sampled_entropy", "greedy_entropy", "sampled_truncated",
                "greedy_truncated", "stored_r", "greedy_r")
        lines.append("-- decoding probe by arm and domain (stored = final evaluation, 4 samples at temperature 1; "
                     "sampled, greedy = probe, 1 response per item; entropy in nats x 100)")
        lines.append(f"   {'arm':<8s} {'domain':<9s} " + " ".join(f"{c:>17s}" for c in cols) + "   n")
        for arm, per in P["levels"].items():
            for dom, e in per.items():
                lines.append(f"   {arm:<8s} {dom:<9s} " + " ".join(f"{g(e.get(c)):>17s}" for c in cols)
                             + f"   {e['n']}/{e['expected']}")
        for name, per in P["gap_closed"].items():
            lines.append(f"   {name}: " + "; ".join(
                f"{dom} temperature 1 {f(e['gap_temperature_1'])}, greedy {f(e['gap_greedy'])}, share closed "
                f"{g(e['share_closed'])} ({e['pairs']} pairs)" for dom, e in per.items()))
        e = P["entropy_against_accuracy"]
        lines.append(f"   entropy rise against accuracy change over the fkl runs: Spearman {g(e['spearman'])} "
                     f"({e['runs']} runs; exploratory)")
    T = M.get("teacher")
    if T:
        lines.append("-- the teachers themselves on E_u (T-def = the student's prompt; pp; tokens as a count)")
        lines.append(f"   {'teacher':<10s} {'prompt':<6s} {'unit':<14s} " + " ".join(f"{x:>10s}" for x in FIELDS))
        for row in T["table"]:
            cells = " ".join(f"{g(row.get(x)):>10s}" for x in FIELDS) if row["finished"] else "(not finished)"
            lines.append(f"   {row['teacher']:<10s} {row['condition']:<6s} {row['unit']:<14s} {cells}")
    R = M.get("relay pooled")
    if R:
        lines.append(f"-- relay, the v13 student alone (measured; students pooled in P1-P2b: "
                     f"{', '.join(R['students'])}): " + "; ".join(
                         f"{k} {f(v['mean'])} ({v['pairs']}/{v['pairs_expected']})"
                         for k, v in R["v13_student_alone"].items()))
    S = M.get("stored responses")
    if S:
        lines.append(f"-- stored responses: where the reasoning goes ({S.get('evaluations_read', 0)} of "
                     f"{S['evaluations_registered']} registered evaluations read; letters of the reasoning, pp)")
        if S.get("status"):
            lines.append(f"   DIAGNOSIS: {S['status']['reason']}. ACTION: {S['status']['action']}")
        K = S.get("known_text")
        if K:
            lines.append(f"   check on text of known language ({'passed' if K['passed'] else 'NOT passed'}, "
                         f"needed {K['min_accuracy']:g}): " + "; ".join(
                             f"{lang} questions labelled {lang} {g(v['labelled_question_language'])}, English "
                             f"questions labelled English {g(v['english_labelled_english'])}, r >= 0.5 on {lang} "
                             f"questions {g(v['r_match_on_question_language'])}, on English questions "
                             f"{g(v['r_match_on_english'])}" for lang, v in K["languages"].items()))
        for u, arms in (S.get("shares") or {}).items():
            for a, e in arms.items():
                lines.append(f"   {u:<10s} {a:<6s} " + "  ".join(f"{k} {g(e[k])}" for k in WHERE) + f"  n {e['n']}")
        for u, e in (S.get("rl_minus_start") or {}).items():
            lines.append(f"   {u:<10s} RLVR - start: " + "  ".join(f"{k} {f(e['change_' + k])}" for k in WHERE)
                         + f"  share of the lost question-language letters that became English "
                           f"{g(e['share_to_english'])} ({e['pairs']} pairs)")
        sec = S.get("second_identifier")
        if sec:
            if sec["status"] != "ok":
                lines.append(f"   second identifier (GlotLID): missing. DIAGNOSIS: {sec.get('reason')}. ACTION: "
                             f"{sec.get('action', 'none')}")
            else:
                lines.append("   second identifier (GlotLID) against r: " + "; ".join(
                    f"{lang} agreement {g(v['match_agreement'], 3)} kappa {g(v['kappa'], 3)} mean |diff| "
                    f"{g(v['mean_abs_diff_pp'])} pp ({v['responses']} responses)"
                    for lang, v in (sec.get("languages") or {}).items()))
        sh = S.get("sheet")
        if sh:
            lines.append("   sheet for the human check: " + (
                f"{sh['file']} (key {sh['key']}); " + "; ".join(
                    f"{lang} {v['responses']} responses, {v['below_threshold']} below r 0.5"
                    for lang, v in sh["per_language"].items()) + f"; {sh['human_check']}"
                if sh["status"] == "written" else f"not written ({sh['reason']})"))
    return "\n".join(lines)


def write_v13(ctx, path=None):
    result = analyze(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    out = Path(path) if path else ctx.runs / "analysis" / "v13.json"
    write_json(out, result)
    return out, result
