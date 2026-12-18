"""Registered analysis and intermediate records of design v14 (docs/DESIGN-v14-prescription-2026-12-18.md): an
out-of-sample test of the prescription the manuscript draws from designs v3-v13.

The prescription (registered before any v14 run)
  accuracy   at equal training GPU time, sampled-token reverse-KL OPD and RLVR reach the same accuracy (within 1 pp)
             for the 1.7B-8B Qwen3 students; the 0.6B student is the exception (OPD higher)
  properties RLVR moves the reasoning of a low-resource question language toward English and teaches the answer
             line its reward checks; OPD keeps the question language and follows the teacher
  rule       keep the question language (low-resource MGSM units)    -> reverse-KL OPD
             keep the answer line (math units)                         -> RLVR (at the same GPU time)
             keep both (low-resource MGSM units, answer line too)      -> OPD then RLVR
             no property at stake (code, high-resource MGSM units)     -> either (accuracy equivalent)

Conditions: nine units no grid run trained on (v14.units: low th, sw; high es, zh; math prealgebra,
counting_and_probability, geometry; code kc-leetcode, kc-taco), from the grid handoffs.
End points (full E_u, grid evaluation settings)
  start  start/S/s<seed>/<u>                       rkl   opd/S/T/T-def+rkl_sample/u/s<seed>/eval
  u128   rl+u128/S/u/s<seed>/eval                  rlg   rl+gpu/S/u/s<seed>/eval (stopped at rkl's GPU-seconds)
  rkl>rl rl+after-rkl_sample/S/u/s<seed>/eval      rkl>rkl opd/S/T/T-def+rkl_sample+after-rkl_sample/u/s<seed>/eval
  rlg>rl rl+after-rl+gpu/S/u/s<seed>/eval          teacher teacher/T/T-def/<u>

Families (Holm within each family, alpha 0.05; a pair = (student, unit, seed), both end points from the same handoff
start; verdicts only when every registered pair of every test of the family is present; missing pairs are counted,
never filled; sensitivity: exact sign-flip test on (student, seed) cluster means when there are at most 22 clusters)

  accuracy      A1  TOST: |acc(rkl) - acc(rlg)| < margins_pp.acc, 1.7B-8B students, every v14 unit and seed
  prescription  P1  language kept -> rkl over rlg, low units: [acc(rkl) - acc(rlg) > -1 pp] and [r(rkl) - r(rlg) > 0]
                P2  answer line kept -> rlg over rkl, math units: [acc(rlg) - acc(rkl) > -1 pp] and
                    [format(rlg) - format(rkl) > 0]
                P3  both kept -> rkl>rl, low units: accuracy not below rkl>rkl and rlg>rl by 1 pp, r not below rkl>rkl
                    by margins_pp.r, format not below rlg>rl by margins_pp.format, and better than the alternative
                    that loses the property: r above rlg>rl, format above rkl>rkl
                (each P is an intersection-union test: p = the largest p of its components)
  directions    D1  English share of the reasoning (design v13 rule) after rlg minus after rkl > 0, low units
                D2  [r(rlg) - r(rkl)] on the low units minus on the high units < 0, per (student, seed), common seeds;
                    no verdict unless the resource classes hold on the start evaluations (resource_check)
                D3  strict_acc(rlg) - strict_acc(rkl) > 0, math units
                D4  item-level correlation with the teacher (per-item accuracy over E_u) after rkl minus after
                    rlg > 0, every main pair
                D5  accuracy on the items the teacher answers wrong in all samples, rkl minus rlg < 0 (units with at
                    least follow.min_failed_items such items)
                D6  acc(rkl) - acc(rlg) > +margins_pp.acc for the 0.6B student (the exception), every unit

Measured only (no verdicts): every property of every end point by unit class and student; the teacher on the v14
units; rlg updates and GPU-seconds against their target; the prescription table (what each rule choice gains and
loses against each alternative, per class).
"""
from __future__ import annotations

import json
from pathlib import Path

from .domains import eval_record
from .grid import (PAIR, build_queue, tag, v13_teacher_id, v14_run_id, v14_runs, v14_teacher_evals, v14_units)
from .stats import holm, mde, pearson
from .util import model_size, read_jsonl, write_json
from .v6 import check_records, export_records
from .v8 import _mean, test_result
from .v9 import _noninf, _verdict

ALPHA = 0.05
FIELDS = ("acc", "strict_acc", "format", "c", "truncated", "tokens", "r")
FAMILIES = {"accuracy": ("A1",),
            "prescription": ("P1", "P2", "P3"),
            "directions": ("D1", "D2", "D3", "D4", "D5", "D6")}
POINTS = ("start", "rkl", "u128", "rlg", "rkl>rl", "rkl>rkl", "rlg>rl")
ARM_POINT = {"rkl_sample": "rkl", "rl+u128": "u128", "rl+gpu": "rlg", "rkl_sample>rl": "rkl>rl",
             "rkl_sample>rkl_sample": "rkl>rkl", "rl+gpu>rl": "rlg>rl"}


# ================================================================ layout and values
def layout(cfg):
    """{"runs": {(point, student, unit, seed): run dict}, "keys": {"main": [...], "small": [...]}, "units": {class:
    [...], "all": [...]}, "seeds": main seeds, "classes": {unit: class}}."""
    V = cfg["v14"]
    runs = {(ARM_POINT[a["arm"]], a["student"], a["unit"], a["seed"]): a for a in v14_runs(cfg)}
    keys = {"main": sorted({(a["student"], a["unit"], a["seed"]) for a in runs.values() if a["group"] == "main"
                            and a["block"] != "v14-relay"}, key=_order(cfg)),
            "small": sorted({(a["student"], a["unit"], a["seed"]) for a in runs.values() if a["group"] == "small"},
                            key=_order(cfg))}
    U = {c: list(V["units"].get(c, [])) for c in ("low", "high", "math", "code")}
    U["all"] = v14_units(cfg)
    U["mgsm"] = U["low"] + U["high"]
    return {"runs": runs, "keys": keys, "units": U, "seeds": list(V["seeds"]),
            "classes": {u: c for c in ("low", "high", "math", "code") for u in U[c]}}


def _order(cfg):
    units = v14_units(cfg)
    return lambda k: (model_size(k[0]), units.index(k[1]), k[2])


def eval_id(L, point, s, u, seed):
    if point == "start":
        return f"start/{tag(s)}/s{seed}/{u}"
    a = L["runs"].get((point, s, u, seed))
    return None if a is None else f"{v14_run_id(a)}/eval"


def value(ctx, L, point, key, field):
    """One property of one end point (pp; tokens as a count), None when its evaluation is not finished."""
    id = eval_id(L, point, *key)
    if id is None:
        return None
    cache = ctx.__dict__.setdefault("_v14_records", {})
    if id not in cache:
        cache[id] = eval_record(ctx, id)
    rec = cache[id]
    return None if rec is None else rec.get(field)


def contrast(ctx, L, a, b, keys, field, shift=0.):
    """[((student tag, unit, seed), value(a) - value(b))] over the keys where both are finished, and len(keys)."""
    out = []
    for key in keys:
        x, y = value(ctx, L, a, key, field), value(ctx, L, b, key, field)
        if x is not None and y is not None:
            out.append(((tag(key[0]), key[1], key[2]), x - y + shift))
    return out, len(keys)


def keys_in(L, group, units):
    return [k for k in L["keys"][group] if k[1] in units]


# ================================================================ item-level values (teacher following)
def item_acc(ctx, id):
    """{item id: mean lenient score over its samples} of a finished evaluation (rows file), None if not finished."""
    cache = ctx.__dict__.setdefault("_v14_items", {})
    if id in cache:
        return cache[id]
    from .records import read_rows
    path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
    if ctx.complete(id) is None or not path.exists():
        return None
    per = {}
    for r in read_rows(path):
        if r.get("lenient") is not None:
            per.setdefault(r["id"], []).append(float(r["lenient"]))
    cache[id] = {k: sum(v) / len(v) for k, v in per.items()}
    return cache[id]


def teacher_id(cfg, unit):
    return v13_teacher_id(cfg["v14"]["teacher"], "T-def", unit)


def follow_values(ctx, L, point, key):
    """(Pearson correlation over the items of the student's and the teacher's per-item accuracy in pp x 100, the
    student's accuracy in pp on the items the teacher answers wrong in every sample, their number); None parts when an
    evaluation is not finished or the correlation is undefined."""
    s, u, seed = key
    t = item_acc(ctx, teacher_id(ctx.cfg, u))
    sid = eval_id(L, point, s, u, seed)
    st = item_acc(ctx, sid) if sid else None
    if t is None or st is None:
        return None, None, None
    items = [k for k in t if k in st]
    xs, ys = [st[k] for k in items], [t[k] for k in items]
    corr = pearson(xs, ys) if len(items) > 2 and len(set(xs)) > 1 and len(set(ys)) > 1 else None
    failed = [k for k in items if t[k] == 0]
    return (None if corr is None else 100 * corr,
            100 * sum(st[k] for k in failed) / len(failed) if failed else None, len(failed))


def failed_units(ctx, L, minimum):
    """{unit: number of E_u items the teacher answers wrong in every sample} (None while its evaluation runs)."""
    out = {}
    for u in L["units"]["all"]:
        t = item_acc(ctx, teacher_id(ctx.cfg, u))
        out[u] = None if t is None else sum(v == 0 for v in t.values())
    return out


# ================================================================ English share (design v13 rule)
def english_share(ctx, id, identifier, min_latin):
    from .v13 import _shares, where_eval
    got = where_eval(ctx, id, identifier, None, min_latin)
    if got is None:
        return None
    sh = _shares(got["rows"])
    return None if sh is None else sh["english"]


# ================================================================ registered tests
def _component(name, d, expected, kind, margin=None):
    """One component of an intersection-union test: kind 'noninf' (mean > -margin) or 'greater'."""
    r = _noninf(d, expected, margin) if kind == "noninf" else test_result(d, expected, "greater")
    return {"name": name, "kind": kind, "margin_pp": margin, "mean": r.get("mean"), "se": r.get("se"),
            "sd": r.get("sd"), "p": r.get("p"), "pairs": r["pairs"], "pairs_expected": r["pairs_expected"],
            "complete": r["complete"], "signflip_p": (r.get("signflip") or {}).get("p")}


def _iut(components, estimand, metric):
    """Intersection-union test: supported only if every component is; p = the largest component p."""
    complete = bool(components) and all(c["complete"] for c in components)
    ps = [c["p"] for c in components]
    p = max(ps) if ps and all(x is not None for x in ps) else None
    pairs = min((c["pairs"] for c in components), default=0)
    expected = max((c["pairs_expected"] for c in components), default=0)
    return {"components": components, "p": p, "mean": None, "sd": None, "se": None, "alternative": "greater",
            "pairs": pairs, "pairs_expected": expected, "missing": expected - pairs, "complete": complete,
            "signflip": None, "metric": metric, "estimand": estimand, "iut": True}


def registered_tests(ctx, L):
    V = ctx.cfg["v14"]
    M = V["margins_pp"]
    m_acc, m_r, m_f = float(M["acc"]), float(M["r"]), float(M["format"])
    U = L["units"]
    main, low, math = L["keys"]["main"], keys_in(L, "main", U["low"]), keys_in(L, "main", U["math"])
    t = {}
    d, n = contrast(ctx, L, "rkl", "rlg", main, "acc")
    t["A1"] = {**test_result(d, n, "tost", margin=m_acc), "metric": "acc",
               "estimand": "lenient acc(rkl) - acc(rlg) (RLVR at the reverse-KL run's training GPU-seconds), "
                           "1.7B-8B students, every v14 unit"}
    c = [_component("acc rkl - rlg", *contrast(ctx, L, "rkl", "rlg", low, "acc"), "noninf", m_acc),
         _component("r rkl - rlg", *contrast(ctx, L, "rkl", "rlg", low, "r"), "greater")]
    t["P1"] = _iut(c, "language kept: rkl over rlg on the low-resource units (accuracy non-inferior and r higher)",
                   "acc, r")
    c = [_component("acc rlg - rkl", *contrast(ctx, L, "rlg", "rkl", math, "acc"), "noninf", m_acc),
         _component("format rlg - rkl", *contrast(ctx, L, "rlg", "rkl", math, "format"), "greater")]
    t["P2"] = _iut(c, "answer line kept: rlg over rkl on the math units (accuracy non-inferior and answer-line share "
                      "higher)", "acc, format")
    relay = [k for k in low if (("rkl>rl",) + k) in L["runs"]]
    c = [_component("acc rkl>rl - rkl>rkl", *contrast(ctx, L, "rkl>rl", "rkl>rkl", relay, "acc"), "noninf", m_acc),
         _component("acc rkl>rl - rlg>rl", *contrast(ctx, L, "rkl>rl", "rlg>rl", relay, "acc"), "noninf", m_acc),
         _component("r rkl>rl - rkl>rkl", *contrast(ctx, L, "rkl>rl", "rkl>rkl", relay, "r"), "noninf", m_r),
         _component("format rkl>rl - rlg>rl", *contrast(ctx, L, "rkl>rl", "rlg>rl", relay, "format"), "noninf", m_f),
         _component("r rkl>rl - rlg>rl", *contrast(ctx, L, "rkl>rl", "rlg>rl", relay, "r"), "greater"),
         _component("format rkl>rl - rkl>rkl", *contrast(ctx, L, "rkl>rl", "rkl>rkl", relay, "format"), "greater")]
    t["P3"] = _iut(c, "both kept: OPD then RLVR over OPD twice and RLVR twice on the low-resource units "
                      "(accuracy, r and answer line not below either by the margins; r above RLVR twice and answer "
                      "line above OPD twice)", "acc, r, format")
    t.update(direction_tests(ctx, L))
    return t


def direction_tests(ctx, L):
    V = ctx.cfg["v14"]
    U = L["units"]
    main, low, math = L["keys"]["main"], keys_in(L, "main", U["low"]), keys_in(L, "main", U["math"])
    t = {}
    # D1 English share
    W = V.get("where") or {}
    reason = None
    try:
        ctx.identifier.predict("The answer is twelve.")
    except Exception as error:   # noqa: BLE001 (lid.176 or fastText missing on this machine)
        reason = f"{type(error).__name__}: {error}"
    d = []
    if reason is None:
        for key in low:
            a, b = eval_id(L, "rlg", *key), eval_id(L, "rkl", *key)
            x = english_share(ctx, a, ctx.identifier, int(W.get("min_latin_letters", 3))) if a else None
            y = english_share(ctx, b, ctx.identifier, int(W.get("min_latin_letters", 3))) if b else None
            if x is not None and y is not None:
                d.append(((tag(key[0]), key[1], key[2]), x - y))
    t["D1"] = {**test_result(d, len(low), "greater"), "metric": "english",
               "estimand": "English share of the reasoning letters after rlg minus after rkl, low-resource units"}
    if reason:
        t["D1"]["not_run"] = f"the language labelling could not run ({reason})"
    # D2 resource dependence, per (student, seed) over the seeds both classes have
    seeds = [s for s in L["seeds"]]
    students = sorted({k[0] for k in main}, key=model_size)
    d, n = [], 0
    for s in students:
        for seed in seeds:
            n += 1
            parts = {}
            for cls in ("low", "high"):
                xs = [value(ctx, L, "rlg", (s, u, seed), "r") for u in U[cls]]
                ys = [value(ctx, L, "rkl", (s, u, seed), "r") for u in U[cls]]
                if any(x is None for x in xs + ys):
                    break
                parts[cls] = _mean(xs) - _mean(ys)
            if len(parts) == 2:
                d.append(((tag(s), "low-high", seed), parts["low"] - parts["high"]))
    t["D2"] = {**test_result(d, n, "less"), "metric": "r",
               "estimand": "[r(rlg) - r(rkl)] on the low-resource units minus on the high-resource units, per "
                           "(student, seed)"}
    check = resource_check(ctx, L)
    t["D2"]["resource_check"] = check
    if check["holds"] is False:
        t["D2"]["not_run"] = (f"resource classes not confirmed on the start evaluations (gap low - high "
                              f"{check['mean']:+.2f} pp < {check['min_gap_pp']:g})")
    elif check["holds"] is None:
        t["D2"]["complete"] = False
    # D3 strict accuracy, math
    d, n = contrast(ctx, L, "rlg", "rkl", math, "strict_acc")
    t["D3"] = {**test_result(d, n, "greater"), "metric": "strict_acc",
               "estimand": "strict acc(rlg) - strict acc(rkl), math units"}
    # D4 / D5 following the teacher
    minimum = int(V["follow"]["min_failed_items"])
    fails = failed_units(ctx, L, minimum)
    corr, low_acc = [], []
    for key in main:
        a, b = follow_values(ctx, L, "rkl", key), follow_values(ctx, L, "rlg", key)
        k = (tag(key[0]), key[1], key[2])
        if a[0] is not None and b[0] is not None:
            corr.append((k, a[0] - b[0]))
        if a[1] is not None and b[1] is not None and a[2] >= minimum:
            low_acc.append((k, a[1] - b[1]))
    t["D4"] = {**test_result(corr, len(main), "greater"), "metric": "corr x100",
               "estimand": "item-level correlation of the student's and the teacher's per-item accuracy (x100), "
                           "after rkl minus after rlg, every main pair"}
    if any(v is None for v in fails.values()):
        expected5, done5 = len(main), False
    else:
        expected5, done5 = sum(1 for k in main if fails[k[1]] >= minimum), True
    t["D5"] = {**test_result(low_acc, expected5, "less"), "metric": "acc",
               "estimand": f"accuracy on the items the teacher gets wrong in every sample, rkl minus rlg (units with "
                           f">= {minimum} such items)", "teacher_failed_items": fails}
    if not done5:
        t["D5"]["complete"] = False
    elif expected5 == 0:
        t["D5"]["not_run"] = f"no unit has {minimum} items the teacher always gets wrong"
    # D6 the 0.6B exception
    m = float(V["margins_pp"]["acc"])
    small = L["keys"]["small"]
    d, n = contrast(ctx, L, "rkl", "rlg", small, "acc", shift=-m)
    r = test_result(d, n, "greater")
    t["D6"] = {**r, "mean": None if r.get("mean") is None else r["mean"] + m, "shift_pp": m, "metric": "acc",
               "estimand": f"acc(rkl) - acc(rlg) - {m:g} pp > 0, the 0.6B student (the exception), every v14 unit"}
    return t


def resource_check(ctx, L):
    """Start accuracy gap to mgsm-en (grid start evaluation of the same student and seed), mean over the low units
    minus mean over the high units, per (student, seed) of the main group at the seeds both classes have."""
    V = ctx.cfg["v14"]
    gaps, n = [], 0
    students = sorted({k[0] for k in L["keys"]["main"]}, key=model_size)
    for s in students:
        for seed in L["seeds"]:
            n += 1
            en = (eval_record(ctx, f"start/{tag(s)}/s{seed}/mgsm-en") or {}).get("acc")
            parts = {}
            for cls in ("low", "high"):
                xs = [value(ctx, L, "start", (s, u, seed), "acc") for u in L["units"][cls]]
                if en is None or any(x is None for x in xs):
                    break
                parts[cls] = en - _mean(xs)
            if len(parts) == 2:
                gaps.append(parts["low"] - parts["high"])
    need = float(V["resource_check"]["min_gap_pp"])
    mean = _mean(gaps)
    holds = None if len(gaps) < n or not n else mean >= need
    return {"mean": mean, "pairs": len(gaps), "pairs_expected": n, "min_gap_pp": need, "holds": holds}


# ================================================================ measured
def levels(ctx, L, students=None, group="main"):
    """{end point: {class: {field: {"mean", "n", "expected"}}}}."""
    out = {}
    for point in POINTS:
        per = {}
        for cls in ("low", "high", "math", "code"):
            keys = [k for k in keys_in(L, group, L["units"][cls]) if (students is None or k[0] in students)
                    and (point == "start" or (point,) + k in L["runs"])]
            if not keys:
                continue
            per[cls] = {}
            for field in FIELDS:
                xs = [value(ctx, L, point, k, field) for k in keys]
                per[cls][field] = {"mean": _mean(xs), "n": sum(x is not None for x in xs), "expected": len(keys)}
        if per:
            out[point] = per
    return out


def by_unit(ctx, L):
    """{unit: {"rlg - rkl": {acc, strict_acc, format, r}, "rkl - start", "rlg - start": ...}}, main pairs."""
    out = {}
    for u in L["units"]["all"]:
        keys = keys_in(L, "main", [u])
        e = {}
        for a, b in (("rkl", "rlg"), ("rkl", "start"), ("rlg", "start"), ("u128", "rlg")):
            row = {}
            for field in ("acc", "strict_acc", "format", "r"):
                d, n = contrast(ctx, L, a, b, keys, field)
                if d:
                    row[field] = {"mean": _mean([x for _, x in d]), "pairs": len(d), "expected": n}
            e[f"{a} - {b}"] = row
        out[u] = e
    return out


def gpu_match(ctx, L):
    """Per student: updates of the rl+gpu runs (median, range), extended / capped runs, measured GPU-seconds over
    the target (median)."""
    tasks = {t["id"]: t for t in build_queue(ctx) if t["kind"] == "train"}
    per = {}
    for (point, s, u, seed), a in L["runs"].items():
        if point != "rlg":
            continue
        id = v14_run_id(a)
        plan = ctx.runs / PAIR / id / "plan.json"
        if ctx.complete(id) is None or not plan.exists():
            continue
        m = json.loads(plan.read_text()).get("match_gpu") or {}
        ups = read_jsonl(ctx.runs / PAIR / id / "updates.jsonl")
        spent = sum(float(r.get("seconds", 0.)) for r in ups) * tasks[id]["gpus"]
        e = per.setdefault(tag(s), {"updates": [], "extended": 0, "capped": 0, "ratio": []})
        e["updates"].append(m.get("updates"))
        e["extended"] += bool(m.get("extended"))
        e["capped"] += bool(m.get("capped"))
        if m.get("target_gpu_seconds"):
            e["ratio"].append(spent / m["target_gpu_seconds"])
    out = {}
    for s, e in per.items():
        ks, rs = sorted(x for x in e["updates"] if x is not None), sorted(e["ratio"])
        out[s] = {"runs": len(e["updates"]), "median_updates": ks[len(ks) // 2] if ks else None,
                  "min_updates": ks[0] if ks else None, "max_updates": ks[-1] if ks else None,
                  "extended": e["extended"], "capped": e["capped"],
                  "median_spent_over_target": rs[len(rs) // 2] if rs else None}
    return out


def teacher_table(ctx, L):
    rows = []
    for x in v14_teacher_evals(ctx.cfg):
        rec = eval_record(ctx, v13_teacher_id(x["teacher"], x["condition"], x["unit"]))
        rows.append({"teacher": tag(x["teacher"]), "unit": x["unit"], "class": L["classes"][x["unit"]],
                     "finished": rec is not None, **({k: rec.get(k) for k in FIELDS} if rec else {})})
    return rows


# ================================================================ analysis
def analyze(ctx):
    V = ctx.cfg["v14"]
    L = layout(ctx.cfg)
    tests = registered_tests(ctx, L)
    families = {}
    for fam, names in FAMILIES.items():
        names = [k for k in names if k in tests]
        complete = all(tests[k]["complete"] for k in names if not tests[k].get("not_run"))
        live = [k for k in names if not tests[k].get("not_run")]
        adjusted = holm({k: tests[k]["p"] for k in live if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            r = tests[k]
            r["family"], r["p_holm"] = fam, adjusted.get(k)
            r["verdict"] = _verdict(r, fam, complete)
            if r.get("iut") and r["verdict"] in ("supported", "not supported"):
                r["verdict"] = "rule holds" if r["verdict"] == "supported" else "rule not shown"
            sd = r.get("sd")
            r["mde_pp"] = mde(sd, r["pairs"], alpha=ALPHA / max(1, len(live)), alternative=(
                "two-sided" if r["alternative"] == "two-sided" else "greater")) if sd and r["pairs"] > 1 else None
            for c in r.get("components", []):
                c["mde_pp"] = mde(c["sd"], c["pairs"], alpha=ALPHA / max(1, len(live))) \
                    if c.get("sd") and c["pairs"] > 1 else None
        families[fam] = {"tests": names, "complete": complete, "alpha": ALPHA}
    students = sorted({k[0] for k in L["keys"]["main"]}, key=model_size)
    measured = {"levels": levels(ctx, L),
                "levels_per_student": {tag(s): levels(ctx, L, students=[s]) for s in students},
                "levels_small": levels(ctx, L, group="small"),
                "by_unit": by_unit(ctx, L), "gpu_match": gpu_match(ctx, L), "teacher": teacher_table(ctx, L)}
    return {"design": V.get("design"), "units": {c: L["units"][c] for c in ("low", "high", "math", "code")},
            "margins_pp": {k: v for k, v in V["margins_pp"].items() if k != "note"},
            "tests": tests, "families": families, "measured": measured, "dropped": V.get("dropped"),
            "note": "values in pp of the full-E_u evaluations (acc = last-number, strict_acc = answer-line scoring; "
                    "format = share of responses with the answer line; r = target-language ratio); Holm within "
                    "each family (alpha 0.05); P1-P3 are intersection-union tests (p = largest component p); the "
                    "measured parts are not test families"}


# ================================================================ records
def v14_train_runs(ctx):
    """[(arm dict, train id, train task)] for every training run of v14."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    return [(dict(a, objective=a.get("objective") or "rl"), v14_run_id(a), tasks[v14_run_id(a)])
            for a in v14_runs(ctx.cfg)]


def records(ctx, path=None):
    """Export runs-grid/analysis/v14-records.jsonl and verify it: v6 series of every training run (train_batch,
    heldout_eval every 25 updates, heldout_eval_full) with r in every measured held-out point of an MGSM run, the arm,
    group and (relay) the stage-1 run per row; the teacher evaluations as the series teacher_eval. Checks also that
    every rl+gpu plan matched its own reverse-KL and rl+u128 runs and that every relay started from the final adapter
    of its stage-1 run."""
    cfg = ctx.cfg
    runs = v14_train_runs(ctx)
    R = cfg["v14"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v14")
    arms = {id: a for a, id, _ in runs}
    for row in rows:
        a = arms[row["run"]]
        row.update(v14_arm=a["arm"], group=a["group"])
        if a.get("sequence"):
            row.update(sequence=a["sequence"], stage=2, stage1_run=a["start"])
        if row["status"] != "measured" or not a["language"]:
            continue
        if row["series"] == "heldout_eval":
            pt = ((ctx.complete(f"{row['run']}/curve") or {}).get("points") or {}).get(str(row["update"])) or {}
            r = (pt.get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
        elif row["series"] == "heldout_eval_full":
            r = ((ctx.complete(f"{row['run']}/eval") or {}).get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
    for x in v14_teacher_evals(cfg):
        id = v13_teacher_id(x["teacher"], x["condition"], x["unit"])
        base = {"run": id, "block": "v14-teacher", "arm": "teacher", "student": None, "teacher": tag(x["teacher"]),
                "unit": x["unit"], "seed": None, "series": "teacher_eval", "condition": x["condition"],
                "protocol": f"E_u, {cfg['eval']['samples']} samples, eval seed {cfg['eval']['eval_seed']}"}
        c = ctx.complete(id)
        if c is None:
            rows.append({**base, "status": "missing", "reason": "teacher evaluation not finished"})
            continue
        r = (c.get("language") or {}).get("r")
        rows.append({**base, "status": "measured", "acc": c["acc"], "strict_acc": c["strict_acc"],
                     "format": (c.get("combined") or {}).get("format"),
                     **({"r": None if r is None else 100 * r} if x["unit"].startswith("mgsm-") else {})})
    with open(path, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=R, name="v14")
    for r in rows:
        a = arms.get(r["run"])
        if r["status"] == "missing" and any(r.get(k) is not None for k in ("acc", "strict_acc", "format", "r")):
            check["problems"].append(f"{r['run']}: a missing {r['series']} point carries a value")
        if r["status"] != "measured":
            continue
        if a is not None and a["language"] and r["series"] != "train_batch" and r.get("r") is None:
            check["problems"].append(f"{r['run']}: measured {r['series']} point {r.get('update')} has no r")
        if r["series"] == "heldout_eval" and r.get("format") is None:
            check["problems"].append(f"{r['run']}: measured held-out point {r.get('update')} has no format share")
        if r["series"] == "teacher_eval" and r.get("acc") is None:
            check["problems"].append(f"{r['run']}: measured teacher evaluation has no accuracy")
    for a, id, t in runs:
        c = ctx.complete(id)
        if c is None:
            continue
        plan = json.loads((ctx.runs / PAIR / id / "plan.json").read_text())
        if a["arm"] == "rl+gpu":
            m = plan.get("match_gpu") or {}
            if m.get("opd") != a["opd"] or m.get("rl") != a["rl_source"]:
                check["problems"].append(f"{id}: GPU-time target not read from {a['opd']} and {a['rl_source']}")
        if a.get("sequence"):
            s1 = ctx.complete(a["start"])
            if s1 is None or plan.get("start", {}).get("sha256") != s1.get("adapter_sha256") \
                    or c.get("start_policy_hash") != s1.get("final_policy_hash"):
                check["problems"].append(f"{id}: its start is not the final adapter of {a['start']}")
    check["teacher_evals"] = sum(r["series"] == "teacher_eval" and r["status"] == "measured" for r in rows)
    check["ok"] = not check["problems"]
    return path, rows, check


# ================================================================ report and files
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["== design v14 (out-of-sample test of the prescription: reverse-KL OPD and RLVR at equal training "
             "GPU time on nine units no earlier design trained on; rule: keep the question language -> OPD, keep "
             "the answer line -> RLVR, both -> OPD then RLVR)"]
    U = result["units"]
    lines.append("-- units: " + "; ".join(f"{c} {', '.join(U[c])}" for c in ("low", "high", "math", "code"))
                 + f"; margins {', '.join(f'{k} {v:g} pp' for k, v in result['margins_pp'].items())}")
    for fam, info in result["families"].items():
        lines.append(f"-- {fam} (Holm over {len([k for k in info['tests'] if not result['tests'][k].get('not_run')])}"
                     f", alpha {ALPHA}); {'complete' if info['complete'] else 'not complete'}")
        for k in info["tests"]:
            r = result["tests"][k]
            sf = (r.get("signflip") or {}).get("p")
            lines.append(f"{k:3s} {r['verdict']:<46s} {r['metric']:<14s} {r['alternative']:<11s} "
                         f"estimate {f(r.get('mean'))} SD {g(r.get('sd'))} MDE {g(r.get('mde_pp'))} SE {g(r.get('se'))} "
                         f"p {g(r.get('p'), 4)} Holm {g(r.get('p_holm'), 4)} sign-flip {g(sf, 4)} "
                         f"pairs {r['pairs']}/{r['pairs_expected']}  ({r['estimand']})")
            for c in r.get("components", []):
                lines.append(f"      {c['name']:<26s} {c['kind']:<7s}"
                             + (f" margin {c['margin_pp']:g}" if c["margin_pp"] is not None else " margin -")
                             + f"  mean {f(c['mean'])} SD {g(c['sd'])} MDE {g(c.get('mde_pp'))} p {g(c['p'], 4)} "
                               f"pairs {c['pairs']}/{c['pairs_expected']}")
            if k == "D2" and r.get("resource_check"):
                rc = r["resource_check"]
                lines.append(f"      resource check (start gap to mgsm-en, low minus high): {f(rc['mean'])} pp, "
                             f"needed {rc['min_gap_pp']:g}, pairs {rc['pairs']}/{rc['pairs_expected']}: "
                             + {True: "holds", False: "does NOT hold", None: "no verdict yet"}[rc["holds"]])
    M = result["measured"]
    lines.append("-- end points by unit class, 1.7B-8B students (mean over finished evaluations, pp; tokens as a "
                 "count; n finished / registered)")
    lines.append(f"   {'end point':<9s} {'class':<6s} " + " ".join(f"{x:>10s}" for x in FIELDS) + "   n")
    for point, per in M["levels"].items():
        for cls, e in per.items():
            cells = " ".join(f"{g(e[x]['mean'], 0 if x == 'tokens' else 1):>10s}" for x in FIELDS)
            lines.append(f"   {point:<9s} {cls:<6s} {cells}   {e['acc']['n']}/{e['acc']['expected']}")
    for S, table in M["levels_per_student"].items():
        parts = []
        for point in ("rkl", "rlg"):
            for cls, e in (table.get(point) or {}).items():
                parts.append(f"{point} {cls} acc {g(e['acc']['mean'], 1)} strict {g(e['strict_acc']['mean'], 1)}"
                             f" format {g(e['format']['mean'], 1)}"
                             + (f" r {g(e['r']['mean'], 1)}" if cls in ("low", "high") else ""))
        lines.append(f"   {S:<6s} " + "; ".join(parts))
    if M.get("levels_small"):
        lines.append("   0.6b (exception): " + "; ".join(
            f"{point} {cls} acc {g(e['acc']['mean'], 1)} ({e['acc']['n']}/{e['acc']['expected']})"
            for point, per in M["levels_small"].items() if point in ("rkl", "rlg") for cls, e in per.items()))
    lines.append("-- differences by unit (main pairs; pp; pairs)")
    for u, e in M["by_unit"].items():
        lines.append(f"   {u:<25s} " + "  |  ".join(
            f"{name}: " + " ".join(f"{fld} {f(v['mean'])}" for fld, v in row.items()) + (
                f" ({next(iter(row.values()))['pairs']})" if row else "") for name, row in e.items() if row))
    if M.get("gpu_match"):
        lines.append("-- rl+gpu against its target (training GPU-seconds of the reverse-KL run): " + "; ".join(
            f"{s} updates median {e['median_updates']} ({e['min_updates']}-{e['max_updates']}), extended "
            f"{e['extended']}, capped {e['capped']}, GPU-s spent/target median {g(e['median_spent_over_target'])} "
            f"(runs {e['runs']})" for s, e in M["gpu_match"].items()))
    lines.append("-- the teacher itself on the v14 units (T-def; pp; tokens as a count)")
    for row in M["teacher"]:
        cells = " ".join(f"{x} {g(row.get(x), 1)}" for x in FIELDS) if row["finished"] else "(not finished)"
        lines.append(f"   {row['teacher']:<8s} {row['unit']:<25s} {row['class']:<5s} {cells}")
    if result.get("dropped"):
        lines.append("-- left out of v14 (recorded, not run): " + "; ".join(
            f"{k}: {v}" for k, v in result["dropped"].items()))
    if result.get("records"):
        c = result["records"]
        lines.append(f"v14 records: {c['runs']} runs, {c['finished']} finished, {c['curves']} held-out curves, "
                     f"{c.get('teacher_evals', 0)} teacher evaluations, {c['missing']} not finished; "
                     f"{'ok' if c['ok'] else 'PROBLEMS ' + str(len(c['problems']))}")
    return "\n".join(lines)


def write_v14(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v14.json"
    result = analyze(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
