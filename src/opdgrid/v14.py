"""Registered analysis and intermediate records of design v14 (docs/DESIGN-v14-prescription-2026-12-18.md): an
out-of-sample test of the prescription the manuscript draws from designs v3-v13.

The prescription (registered before any v14 run; accuracy = last-number scoring)
  accuracy   at equal training GPU time, sampled-token reverse-KL OPD and RLVR reach the same last-number accuracy
             (within 1 pp) for the 1.7B-8B Qwen3 students; the 0.6B student is the exception (OPD higher)
  properties RLVR moves the reasoning of a low-resource question language toward English and teaches the answer
             line its reward checks; OPD keeps the question language and follows the teacher
  rule       keep the question language (low-resource MGSM units)    -> reverse-KL OPD
             keep the answer line (math units)                         -> RLVR (at the same GPU time)
             keep both (low-resource MGSM units)                       -> OPD then RLVR
             no property at stake (code, high-resource MGSM units)     -> either (accuracy equivalent)

Conditions: nine units no grid run trained on (v14.units: low th, sw; high es, zh; math prealgebra,
counting_and_probability, geometry; code kc-leetcode, kc-taco), from the grid handoffs. The MGSM units are new
languages of the grid MGSM problems; th and sw run only at seeds no design used there (87-127 and the new seeds
581-651; the 0.6B exception at 87-127 and 541-571), because design v9 trained plain RLVR on them at seeds 501-531.
End points (full E_u, grid evaluation settings)
  start  start/S/s<seed>/<u>                       rkl     opd/S/T/T-def+rkl_sample/u/s<seed>/eval
  rlg    rl+gpu/S/u/s<seed>/eval (RLVR stopped at rkl's training GPU-seconds)
  rkl>rl rl+after-rkl_sample/S/u/s<seed>/eval      rkl>rkl opd/S/T/T-def+rkl_sample+after-rkl_sample/u/s<seed>/eval
  rlg>rl rl+after-rl+gpu/S/u/s<seed>/eval          teacher teacher/T/T-def/<u>
  (the two stage-2 RLVR runs stop at the training GPU-seconds of the rkl>rkl stage 2)

Inference unit: the (student, seed) cluster, i.e. one handoff. A pair = (student, unit, seed); the pairs of a test
are averaged within their cluster (equal weight per unit) and the cluster means are tested with two co-primary
tests: the one-sample t (or TOST / non-inferiority t) and the sign-flip test (exact up to 2^signflip.exact_max
patterns, else Monte Carlo); the registered p is the larger of the two. The pair-level t is printed only. Verdicts
only when every registered pair of every test of the family is present; missing pairs are counted, never filled.
Each test also prints its estimate per unit, so the manuscript names the units it holds on.

  accuracy      A1  TOST |acc(rkl) - acc(rlg)| < margins_pp.acc, 1.7B-8B, nine units, seeds 87-127 and 581-651
                    (36 clusters)
                A2  the same with strict (answer-line) accuracy
  prescription  P1  language kept -> rkl over rlg: [acc(rkl) - acc(rlg) > -1, th and sw] and [r(rkl) - r(rlg) > 0,
                    confirm.r_units (th)]
                P2  answer line kept -> rlg over rkl, math units (seeds 87-127, 501-531 and 581-651, 48 clusters):
                    [acc(rlg) - acc(rkl) > -1] and [format(rlg) - format(rkl) > 0]
                P3  both kept -> rkl>rl, th and sw, seeds 87-127 and 581-651: accuracy not below rkl>rkl and rlg>rl by
                    1 pp; r
                    (th) above rlg>rl and keeping at least keep_share of rkl's r advantage over rlg against rkl>rkl;
                    if the start answer-line share leaves room (format_room): answer line above rkl>rkl and keeping
                    at least keep_share of rlg's answer-line advantage over rkl against rlg>rl
                (each P is an intersection-union test: p = the largest component p)
  directions    D4  item-level correlation of the student's change [arm - start] with the teacher's advantage
                    [teacher - start] over the E_u items, rkl minus rlg > 0, seeds 87-127, nine units
                D5  [accuracy on the items the teacher always gets wrong - on the items it always gets right],
                    rkl minus rlg < 0 (units with follow.min_items of each kind)
                D6  0.6B cluster means of acc(rkl) - acc(rlg) (8 seeds) minus the 1.7B-8B cluster means (A1) > 0
                    (Welch t and label permutation)
  teacher lang. E1  r(rkl) - r(rkl with the T-en teacher) > 0 on th (a replication of v8 V4, v9 S1/S2/O5 on a new
                    language); E2 item-level co-movement of the student's r change with the teacher's > 0
  entropy       C1, C2  forward-KL accuracy at the RLVR / reverse-KL entropy minus that arm's accuracy, both sides
                    temperature-scaled (the arm at temperatures 0.6 and 1), > -1 pp; the math part printed with its
                    95% interval only
  length        L1b r(RLVR, 2048-token rollout cap) - r(RLVR, grid cap) < 14.76 pp (upper bound), 44 new mgsm-bn pairs
  success       the prescription is confirmed as a whole only if A1 is equivalent and P1, P2, P3 hold

Exploratory (p printed, no verdict): D2 resource dependence; the r components on sw (lid.176, GlotLID and the smaller
of the two). Measured from earlier runs (no GPU): the power inputs of design section 6.3 (cluster SDs of the
contrasts that stand in for the v14 components, the E2 statistic on the design v8 T-en pairs). Measured only: English share of
the reasoning (rlg - rkl, design v13 rule), strict accuracy of rlg - rkl in math, A1 and A2 split into the MGSM and
the other units, every property of every end point by unit class and student; what RLVR added to the start next to
every accuracy verdict (margin / gain); the teacher on the v14 units; rlg and stage-2 RLVR GPU-seconds against their
targets.
"""
from __future__ import annotations

from itertools import combinations
import json
import math
from pathlib import Path
import random

from .domains import eval_record
from .grid import (PAIR, build_queue, tag, v4_arm_id, v13_teacher_id, v14_relay_id, v14_run_id, v14_runs,
                   v14_teacher_evals, v14_temp_probes, v14_units)
from .stats import holm, mde, noninferiority, normal_cdf, paired_t, pearson, t_sf
from .util import model_size, read_json, write_json
from .v5 import tost
from .v6 import check_records, export_records
from .v8 import _mean
from .v9 import _verdict

ALPHA = 0.05
FIELDS = ("acc", "strict_acc", "format", "c", "truncated", "tokens", "r")
FAMILIES = {"accuracy": ("A1", "A2"),
            "prescription": ("P1", "P2", "P3"),
            "directions": ("D4", "D5", "D6"),
            "teacher language": ("E1", "E2"),     # addition E
            "entropy": ("C1", "C2"),               # addition C (the math part is measured: C3)
            "length": ("L1b",)}                    # addition D
EXPLORATORY = ("D2", "P1-sw", "P3-sw")
POINTS = ("start", "rkl", "rlg", "rkl>rl", "rkl>rkl", "rlg>rl")
ARM_POINT = {"rkl_sample": "rkl", "rl+gpu": "rlg", "rkl_sample>rl": "rkl>rl",
             "rkl_sample>rkl_sample": "rkl>rkl", "rl+gpu>rl": "rlg>rl",
             "rkl_ten": "rkl_ten", "rl_cap": "rl_cap", "rl_len": "rl_len"}   # additions E and D


# ================================================================ layout and values
def layout(cfg):
    """{"runs": {(point, student, unit, seed): run dict}, "keys": {"main": [...], "small": [...]}, "units": {class:
    [...], "all": [...]}, "seeds": main seeds, "classes": {unit: class}}."""
    V = cfg["v14"]
    runs = {(ARM_POINT[a["arm"]], a["student"], a["unit"], a["seed"]): a for a in v14_runs(cfg)}
    keys = {"main": sorted({(a["student"], a["unit"], a["seed"]) for a in runs.values() if a["group"] == "main"
                            and a["block"] != "v14-relay"}, key=_order(cfg)),
            "small": sorted({(a["student"], a["unit"], a["seed"]) for a in runs.values() if a["group"] == "small"},
                            key=_order(cfg)),
            "ten": sorted({(a["student"], a["unit"], a["seed"]) for a in runs.values() if a["group"] == "ten"},
                          key=_order(cfg)),
            "long": sorted({(a["student"], a["unit"], a["seed"]) for a in runs.values() if a["group"] == "long"},
                           key=lambda k: (model_size(k[0]), k[2]))}
    U = {c: list(V["units"].get(c, [])) for c in ("low", "high", "math", "code")}
    U["all"] = v14_units(cfg)
    U["mgsm"] = U["low"] + U["high"]
    U["other"] = U["math"] + U["code"]
    U["r"] = list((V.get("confirm") or {}).get("r_units") or U["low"])
    U["r_explore"] = [u for u in U["low"] if u not in U["r"]]
    U["two"] = list((V.get("confirm") or {}).get("two_identifiers") or [])
    U["explore_two"] = list((V.get("confirm") or {}).get("explore_identifiers") or [])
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
    """One property of one end point (pp; tokens as a count), None when its evaluation is not finished. field
    "r_glot": r of the same responses with the second identifier (GlotLID; addition B)."""
    id = eval_id(L, point, *key)
    if id is None:
        return None
    if field == "r_glot":
        got = glot_r(ctx, id)
        return None if got is None else got["r"]
    cache = ctx.__dict__.setdefault("_v14_records", {})
    if id not in cache:
        cache[id] = eval_record(ctx, id)
    rec = cache[id]
    return None if rec is None else rec.get(field)


def combo(ctx, L, terms, keys, field):
    """[((student tag, unit, seed), sum of weight x value(point))] over the keys where every term is finished;
    terms = [(weight, point)]."""
    out = []
    for key in keys:
        vals = [value(ctx, L, p, key, field) for _, p in terms]
        if all(v is not None for v in vals):
            out.append(((tag(key[0]), key[1], key[2]), sum(w * v for (w, _), v in zip(terms, vals))))
    return out


def r_combo(ctx, L, terms, keys):
    """combo() of r, where a unit of confirm.two_identifiers enters with the smaller of its lid.176 and GlotLID
    values (addition B) and is missing when either is missing."""
    out = []
    for key in keys:
        got = combo(ctx, L, terms, [key], "r")
        if key[1] in L["units"]["two"] and got:
            other = combo(ctx, L, terms, [key], "r_glot")
            got = [(got[0][0], min(got[0][1], other[0][1]))] if other else []
        out += got
    return out


def contrast(ctx, L, a, b, keys, field):
    """[((student tag, unit, seed), value(a) - value(b))] over the keys where both are finished, and len(keys)."""
    return combo(ctx, L, [(1., a), (-1., b)], keys, field), len(keys)


def keys_in(L, group, units, seeds=None):
    return [k for k in L["keys"][group] if k[1] in units and (seeds is None or k[2] in seeds)]


# ================================================================ cluster-level tests
def signflip_p(means, alternative, shift=0., S=None):
    """Sign-flip test of mean(cluster means) - shift: exact when 2^k <= 2^S["exact_max"], else S["draws"] Monte
    Carlo sign patterns (seed S["seed"]), p = (1 + hits) / (1 + draws)."""
    import numpy as np
    S = S or {}
    m = np.asarray([x - shift for x in means], float)
    k = len(m)
    if k < 2:
        return None, None
    obs = m.mean()

    def hits_of(signs):
        stats = (signs @ m) / k
        if alternative == "greater":
            return int(np.sum(stats >= obs - 1e-12))
        if alternative == "less":
            return int(np.sum(stats <= obs + 1e-12))
        return int(np.sum(np.abs(stats) >= abs(obs) - 1e-12))

    if k <= int(S.get("exact_max", 20)):
        hits, total = 0, 0
        for start in range(0, 2 ** k, 1 << 16):
            codes = np.arange(start, min(2 ** k, start + (1 << 16)), dtype=np.int64)[:, None]
            hits += hits_of(1 - 2 * ((codes >> np.arange(k)) & 1))
            total += len(codes)
        return hits / total, "exact"
    rng = np.random.default_rng(int(S.get("seed", 0)))
    draws, hits, done = int(S.get("draws", 100000)), 0, 0
    while done < draws:
        size = min(1 << 16, draws - done)
        hits += hits_of(rng.choice((-1., 1.), size=(size, k)))
        done += size
    return (1 + hits) / (1 + draws), "monte-carlo"


def clusters_of(diffs):
    """{(student tag, seed): [pair values]} and {unit: [pair values]}."""
    cl, units = {}, {}
    for (s, u, seed), d in diffs:
        cl.setdefault((s, seed), []).append(d)
        units.setdefault(u, []).append(d)
    return cl, units


def clustered(diffs, expected, kind, margin=None, S=None):
    """Co-primary cluster-level test of pair values: kind greater / less / two-sided, noninf (mean > -margin), below
    (mean < margin, an upper bound) or tost (|mean| < margin). p = max(cluster t p, sign-flip p). Pair-level t
    printed only; estimate per unit."""
    cl, by_unit = clusters_of(diffs)
    means = [sum(v) / len(v) for v in cl.values()]
    xs = [d for _, d in diffs]
    alt = {"tost": "equivalence", "noninf": "non-inferiority", "below": "less"}.get(kind, kind)
    out = {"pairs": len(xs), "pairs_expected": expected, "missing": expected - len(xs),
           "complete": len(xs) == expected and expected > 0, "alternative": alt, "margin": margin,
           "clusters": len(means), "mean": _mean(means), "sd": None, "se": None, "p": None, "p_t": None,
           "p_signflip": None, "signflip_method": None,
           "by_unit": {u: {"mean": sum(v) / len(v), "pairs": len(v)} for u, v in by_unit.items()}}
    if xs:
        pt = (paired_t([x - margin for x in xs], "less") if kind == "below" else
              paired_t(xs, "two-sided" if kind == "tost" else ("greater" if kind == "noninf" else kind))) \
            if len(xs) >= 2 else {}
        out.update(pair_mean=sum(xs) / len(xs), pair_sd=pt.get("sd"), pair_p=pt.get("p"))
    if len(means) < 2:
        return out
    base = paired_t(means, "greater")
    out.update(sd=base["sd"], se=base["se"])
    if kind == "tost":
        r = tost(means, margin)
        p_t = r["p"]
        a, _ = signflip_p(means, "greater", -margin, S)
        b, how = signflip_p(means, "less", margin, S)
        p_sf = max(a, b)
        out.update(p_lower=r["p_lower"], p_upper=r["p_upper"])
    elif kind == "noninf":
        p_t = noninferiority(means, margin)["p"]
        p_sf, how = signflip_p(means, "greater", -margin, S)
    elif kind == "below":
        p_t = paired_t([m - margin for m in means], "less")["p"]
        p_sf, how = signflip_p(means, "less", margin, S)
    else:
        p_t = paired_t(means, kind)["p"]
        p_sf, how = signflip_p(means, kind, 0., S)
    out.update(p_t=p_t, p_signflip=p_sf, signflip_method=how,
               p=None if p_t is None or p_sf is None else max(p_t, p_sf))
    return out


def two_sample(a, b, expected, S=None):
    """H1: mean(a) - mean(b) > 0 over two sets of cluster means (D6). Co-primary: Welch t and the label permutation
    test (exact when the number of splits is at most 2^S["exact_max"], else Monte Carlo); p = the larger."""
    S = S or {}
    out = {"alternative": "greater", "pairs": expected[0], "pairs_expected": expected[1],
           "missing": expected[1] - expected[0], "complete": expected[0] == expected[1] and expected[1] > 0,
           "clusters": len(a) + len(b), "clusters_small": len(a), "clusters_main": len(b), "margin": None,
           "mean": None, "sd": None, "se": None, "p": None, "p_t": None, "p_signflip": None, "signflip_method": None}
    if len(a) < 2 or len(b) < 2:
        return out
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    se = math.sqrt(va / len(a) + vb / len(b))
    diff = ma - mb
    if se == 0:
        p_t = 0. if diff > 0 else 1.
        df = None
    else:
        df = (va / len(a) + vb / len(b)) ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
        p_t = t_sf(diff / se, df)
    pool, n = list(a) + list(b), len(a)
    total = sum(pool)
    splits = math.comb(len(pool), n)
    stat = lambda idx: sum(pool[i] for i in idx) / n - (total - sum(pool[i] for i in idx)) / (len(pool) - n)  # noqa: E731
    if splits <= 2 ** int(S.get("exact_max", 20)):
        hits = sum(stat(idx) >= diff - 1e-12 for idx in combinations(range(len(pool)), n))
        p_perm, how = hits / splits, "exact"
    else:
        rng = random.Random(int(S.get("seed", 0)))
        draws = int(S.get("draws", 100000))
        hits = sum(stat(rng.sample(range(len(pool)), n)) >= diff - 1e-12 for _ in range(draws))
        p_perm, how = (1 + hits) / (1 + draws), "monte-carlo"
    out.update(mean=diff, se=se, df=df, sd=math.sqrt((va + vb) / 2), mean_small=ma, mean_main=mb, p_t=p_t,
               p_signflip=p_perm, signflip_method=how, p=max(p_t, p_perm))
    return out


def _mde_two(se, alpha, power=0.8):
    """Normal-approximation detectable difference of a one-sided two-sample test with standard error se."""
    if not se:
        return None
    lo, hi = -10., 10.
    for _ in range(80):
        mid = (lo + hi) / 2
        if normal_cdf(mid) < 1 - alpha:
            lo = mid
        else:
            hi = mid
    z_a = (lo + hi) / 2
    lo, hi = -10., 10.
    for _ in range(80):
        mid = (lo + hi) / 2
        if normal_cdf(mid) < power:
            lo = mid
        else:
            hi = mid
    return (z_a + (lo + hi) / 2) * se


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
    """(Pearson correlation x 100 over the items of [student - start] and [teacher - start] per-item accuracy;
    the student's accuracy on the items the teacher always gets wrong minus on those it always gets right, pp; the
    numbers of those two kinds of items). None parts when an evaluation is not finished or a value is undefined."""
    s, u, seed = key
    t = item_acc(ctx, teacher_id(ctx.cfg, u))
    sid = eval_id(L, point, s, u, seed)
    st = item_acc(ctx, sid) if sid else None
    z = item_acc(ctx, eval_id(L, "start", s, u, seed))
    if t is None or st is None or z is None:
        return None, None, 0, 0
    items = [k for k in t if k in st and k in z]
    xs, ys = [st[k] - z[k] for k in items], [t[k] - z[k] for k in items]
    corr = pearson(xs, ys) if len(items) > 2 and len(set(xs)) > 1 and len(set(ys)) > 1 else None
    wrong, right = [k for k in items if t[k] == 0], [k for k in items if t[k] == 1]
    gap = (100 * (sum(st[k] for k in wrong) / len(wrong) - sum(st[k] for k in right) / len(right))
           if wrong and right else None)
    return None if corr is None else 100 * corr, gap, len(wrong), len(right)


def teacher_items(ctx, L):
    """{unit: (items the teacher always gets wrong, items it always gets right)} (None while its evaluation runs)."""
    out = {}
    for u in L["units"]["all"]:
        t = item_acc(ctx, teacher_id(ctx.cfg, u))
        out[u] = None if t is None else (sum(v == 0 for v in t.values()), sum(v == 1 for v in t.values()))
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
def _component(name, r, kind, margin=None):
    return {"name": name, "kind": kind, "margin_pp": margin, "mean": r.get("mean"), "se": r.get("se"),
            "sd": r.get("sd"), "p": r.get("p"), "p_t": r.get("p_t"), "p_signflip": r.get("p_signflip"),
            "clusters": r.get("clusters"), "pairs": r["pairs"], "pairs_expected": r["pairs_expected"],
            "complete": r["complete"], "by_unit": r.get("by_unit")}


def _iut(components, estimand, metric, extra=None):
    """Intersection-union test: supported only if every component is; p = the largest component p."""
    complete = bool(components) and all(c["complete"] for c in components)
    ps = [c["p"] for c in components]
    p = max(ps) if ps and all(x is not None for x in ps) else None
    pairs = sum(c["pairs"] for c in components)
    expected = sum(c["pairs_expected"] for c in components)
    return {"components": components, "p": p, "mean": None, "sd": None, "se": None, "alternative": "greater",
            "pairs": pairs, "pairs_expected": expected, "missing": expected - pairs, "complete": complete,
            "clusters": max((c["clusters"] or 0 for c in components), default=0),
            "metric": metric, "estimand": estimand, "iut": True, **(extra or {})}


def gain(ctx, L, keys, field):
    """What RLVR (rlg) added to the start on these pairs (cluster mean, pp)."""
    d, _ = contrast(ctx, L, "rlg", "start", keys, field)
    cl, _ = clusters_of(d)
    return _mean([sum(v) / len(v) for v in cl.values()])


def format_room(ctx, L, keys):
    """Mean start answer-line share on these (low-unit) pairs and whether it leaves room (<= max_start_format);
    holds None until every start evaluation is finished."""
    V = ctx.cfg["v14"]
    need = float((V.get("format_room") or {}).get("max_start_format", 100.))
    xs = [value(ctx, L, "start", k, "format") for k in keys]
    if not keys or any(x is None for x in xs):
        return {"mean": _mean(xs), "max_start_format": need, "starts": sum(x is not None for x in xs),
                "starts_expected": len(keys), "room": None}
    m = sum(xs) / len(xs)
    return {"mean": m, "max_start_format": need, "starts": len(xs), "starts_expected": len(keys), "room": m <= need}


def registered_tests(ctx, L):
    V = ctx.cfg["v14"]
    S = V.get("signflip") or {}
    M = V["margins_pp"]
    m_acc, keep = float(M["acc"]), float(M["keep_share"])
    U, seeds = L["units"], L["seeds"]
    gate = identifier_gate(ctx, L)
    r_units = [u for u in U["r"] if gate[u]["passed"]]
    r_open = any(v["passed"] is None for v in gate.values())   # a unit whose identifier check could not run
    conf = keys_in(L, "main", U["all"], seeds)
    low = keys_in(L, "main", U["low"], seeds)
    low_r = keys_in(L, "main", r_units, seeds)
    math_k = keys_in(L, "main", U["math"])
    t = {}
    for name, field in (("A1", "acc"), ("A2", "strict_acc")):
        d, n = contrast(ctx, L, "rkl", "rlg", conf, field)
        t[name] = {**clustered(d, n, "tost", m_acc, S), "metric": field,
                   "estimand": f"{'last-number' if field == 'acc' else 'strict (answer-line)'} acc(rkl) - acc(rlg) "
                               f"(RLVR stopped at the reverse-KL run's training GPU-seconds), 1.7B-8B, every v14 unit, "
                               f"seeds {', '.join(map(str, seeds))}",
                   "rlvr_gain": gain(ctx, L, conf, field)}
    # P1 language kept
    c = [_component("acc rkl - rlg", clustered(*contrast(ctx, L, "rkl", "rlg", low, "acc"), "noninf", m_acc, S),
                    "noninf", m_acc),
         _component("r rkl - rlg", clustered(r_combo(ctx, L, [(1., "rkl"), (-1., "rlg")], low_r), len(low_r),
                                             "greater", None, S), "greater")]
    t["P1"] = _iut(c, f"language kept: rkl over rlg on the low-resource units (last-number accuracy non-inferior on "
                      f"{', '.join(U['low'])}; r higher on {', '.join(r_units) or 'no unit'})", "acc, r",
                   {"rlvr_gain": gain(ctx, L, low, "acc"), "identifier_gate": gate})
    # P2 answer line kept
    c = [_component("acc rlg - rkl", clustered(*contrast(ctx, L, "rlg", "rkl", math_k, "acc"), "noninf", m_acc, S),
                    "noninf", m_acc),
         _component("format rlg - rkl", clustered(*contrast(ctx, L, "rlg", "rkl", math_k, "format"), "greater",
                                                  None, S), "greater")]
    t["P2"] = _iut(c, "answer line kept: rlg over rkl on the math units (last-number accuracy non-inferior and "
                      "answer-line share higher)", "acc, format", {"rlvr_gain": gain(ctx, L, math_k, "acc")})
    # P3 both kept
    relay = [k for k in low if (("rkl>rl",) + k) in L["runs"]]
    relay_r = [k for k in relay if k[1] in r_units]
    room = format_room(ctx, L, relay)
    c = [_component("acc rkl>rl - rkl>rkl", clustered(*contrast(ctx, L, "rkl>rl", "rkl>rkl", relay, "acc"), "noninf",
                                                      m_acc, S), "noninf", m_acc),
         _component("acc rkl>rl - rlg>rl", clustered(*contrast(ctx, L, "rkl>rl", "rlg>rl", relay, "acc"), "noninf",
                                                     m_acc, S), "noninf", m_acc),
         _component(f"r rkl>rl - rkl>rkl + {keep:g}(rkl - rlg)",
                    clustered(r_combo(ctx, L, [(1., "rkl>rl"), (-1., "rkl>rkl"), (keep, "rkl"), (-keep, "rlg")],
                                      relay_r), len(relay_r), "greater", None, S), "greater"),
         _component("r rkl>rl - rlg>rl", clustered(r_combo(ctx, L, [(1., "rkl>rl"), (-1., "rlg>rl")], relay_r),
                                                   len(relay_r), "greater", None, S), "greater")]
    if room["room"] is not False:   # undecided (None) keeps them, so the test waits for the starts
        c += [_component("format rkl>rl - rkl>rkl", clustered(*contrast(ctx, L, "rkl>rl", "rkl>rkl", relay, "format"),
                                                              "greater", None, S), "greater"),
              _component(f"format rkl>rl - rlg>rl + {keep:g}(rlg - rkl)",
                         clustered(combo(ctx, L, [(1., "rkl>rl"), (-1., "rlg>rl"), (keep, "rlg"), (-keep, "rkl")],
                                         relay, "format"), len(relay), "greater", None, S), "greater")]
    t["P3"] = _iut(c, f"both kept: OPD then RLVR over OPD twice and RLVR twice (stage 2 at equal GPU-seconds), "
                      f"{', '.join(U['low'])}: last-number accuracy not below either by {m_acc:g} pp; r ({', '.join(r_units)}) "
                      f"above RLVR twice and keeping {keep:g} of rkl's r advantage against OPD twice; answer line "
                      f"above OPD twice and keeping {keep:g} of rlg's advantage against RLVR twice (only if the start "
                      f"share leaves room)", "acc, r, format", {"format_room": room})
    if r_open:   # the identifier check of an r unit could not run (a missing tool): no verdict, never a dropped unit
        for k in ("P1", "P3"):
            t[k]["complete"] = False
            t[k]["identifier_open"] = "the identifier check of an r unit could not run; no verdict until it can"
    if room["room"] is None:
        t["P3"]["complete"] = False
    elif room["room"] is False:
        t["P3"]["format_dropped"] = (f"start answer-line share {room['mean']:.1f} > {room['max_start_format']:g} on "
                                     f"the relay units: the answer-line components were left out before the trained "
                                     f"arms were read; the 'both' rule is tested on language and accuracy only")
    t.update(direction_tests(ctx, L))
    t.update(teacher_language_tests(ctx, L, r_units, r_open))
    t.update(entropy_tests(ctx))
    t.update(length_tests(ctx, L))
    return t


def direction_tests(ctx, L):
    V = ctx.cfg["v14"]
    S = V.get("signflip") or {}
    U, seeds = L["units"], L["seeds"]
    conf = keys_in(L, "main", U["all"], seeds)
    t = {}
    # D4 / D5 following the teacher
    minimum = int(V["follow"]["min_items"])
    kinds = teacher_items(ctx, L)
    corr, gaps = [], []
    for key in conf:
        a, b = follow_values(ctx, L, "rkl", key), follow_values(ctx, L, "rlg", key)
        k = (tag(key[0]), key[1], key[2])
        if a[0] is not None and b[0] is not None:
            corr.append((k, a[0] - b[0]))
        if a[1] is not None and b[1] is not None and min(a[2], a[3]) >= minimum:
            gaps.append((k, a[1] - b[1]))
    t["D4"] = {**clustered(corr, len(conf), "greater", None, S), "metric": "corr x100",
               "estimand": "item-level correlation of the student's change [arm - start] with the teacher's "
                           "advantage [teacher - start] (per-item accuracy, x100), rkl minus rlg, seeds 87-127, every "
                           "v14 unit"}
    if any(v is None for v in kinds.values()):
        expected5, done5 = len(conf), False
    else:
        expected5, done5 = sum(1 for k in conf if min(kinds[k[1]]) >= minimum), True
    t["D5"] = {**clustered(gaps, expected5, "less", None, S), "metric": "acc gap",
               "estimand": f"[accuracy on the items the teacher always gets wrong - on those it always gets right], "
                           f"rkl minus rlg (units with >= {minimum} items of each kind)", "teacher_items": kinds}
    if not done5:
        t["D5"]["complete"] = False
    elif expected5 == 0:
        t["D5"]["not_run"] = f"no unit has {minimum} items the teacher always gets wrong and {minimum} it always gets right"
    # D6 the 0.6B exception as an interaction with the 1.7B-8B students
    small = L["keys"]["small"]
    ds, ns = contrast(ctx, L, "rkl", "rlg", small, "acc")
    dm, nm = contrast(ctx, L, "rkl", "rlg", conf, "acc")
    cs, _ = clusters_of(ds)
    cm, _ = clusters_of(dm)
    t["D6"] = {**two_sample([sum(v) / len(v) for v in cs.values()], [sum(v) / len(v) for v in cm.values()],
                            (len(ds) + len(dm), ns + nm), S), "metric": "acc",
               "estimand": "0.6B (student, seed) cluster means of acc(rkl) - acc(rlg) minus the 1.7B-8B cluster means "
                           "(A1), every v14 unit"}
    return t


def exploratory_tests(ctx, L):
    """Printed with p, no verdict: D2 resource dependence; the r components on the units outside confirm.r_units."""
    V = ctx.cfg["v14"]
    S = V.get("signflip") or {}
    keep = float(V["margins_pp"]["keep_share"])
    U, seeds = L["units"], L["seeds"]
    main = L["keys"]["main"]
    t = {}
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
    t["D2"] = {**clustered(d, n, "less", None, S), "metric": "r",
               "estimand": "[r(rlg) - r(rkl)] on the low-resource units minus on the high-resource units, per "
                           "(student, seed)", "resource_check": resource_check(ctx, L)}
    gate = identifier_gate(ctx, L)
    explore = U["r_explore"] + [u for u in U["r"] if gate[u]["passed"] is False]
    if explore:
        U = dict(U, r_explore=explore)
        ex = keys_in(L, "main", U["r_explore"], seeds)
        t["P1-sw"] = {**clustered(*contrast(ctx, L, "rkl", "rlg", ex, "r"), "greater", None, S), "metric": "r",
                      "estimand": f"r(rkl) - r(rlg) on {', '.join(U['r_explore'])} (lid.176; the identifiers disagree there)",
                      "identifiers": _explore_identifiers(ctx, L, [(1., "rkl"), (-1., "rlg")], ex, S)}
        rel = [k for k in ex if (("rkl>rl",) + k) in L["runs"]]
        terms = [(1., "rkl>rl"), (-1., "rkl>rkl"), (keep, "rkl"), (-keep, "rlg")]
        t["P3-sw"] = {**clustered(combo(ctx, L, terms, rel, "r"), len(rel), "greater", None, S), "metric": "r",
                      "estimand": f"r(rkl>rl) - r(rkl>rkl) + {keep:g}[r(rkl) - r(rlg)] on {', '.join(U['r_explore'])}",
                      "identifiers": _explore_identifiers(ctx, L, terms, rel, S)}
    for r in t.values():
        r["verdict"] = "exploratory (no verdict)"
    return t


def _explore_identifiers(ctx, L, terms, keys, S):
    """An exploratory r contrast on the units of confirm.explore_identifiers read with GlotLID and with the smaller
    of the lid.176 and GlotLID values per pair (None when no such unit is among the keys)."""
    two = [k for k in keys if k[1] in L["units"]["explore_two"]]
    if not two:
        return None
    a, b = dict(combo(ctx, L, terms, two, "r")), dict(combo(ctx, L, terms, two, "r_glot"))
    out = {}
    for name, d in (("GlotLID", list(b.items())), ("smaller", [(k, min(a[k], b[k])) for k in a if k in b])):
        r = clustered(d, len(two), "greater", None, S)
        out[name] = {x: r.get(x) for x in ("mean", "sd", "p", "p_t", "p_signflip", "clusters", "pairs",
                                            "pairs_expected")}
    return out


def resource_check(ctx, L):
    """Start accuracy gap to mgsm-en (grid start evaluation of the same student and seed), mean over the low units
    minus mean over the high units, per (student, seed) of the main group at seeds 87-127."""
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


# ================================================================ addition B: the language identifiers
GLOT_VERSION = 1


def second_identifier(ctx):
    """(GlotLID identifier or None, status) - the pinned file of design v9, found once per context."""
    if "_v14_glot" not in ctx.__dict__:
        from .v13 import second_identifier as find
        ctx.__dict__["_v14_glot"] = find(ctx)
    return ctx.__dict__["_v14_glot"]


def _rows(ctx, id):
    from .records import read_rows
    path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
    if ctx.complete(id) is None or not path.exists():
        return None, None
    return path, read_rows(path)


def item_r(ctx, id):
    """{item id: mean r over its samples (pp)} from the stored rows (the r of the evaluation: script letters for
    th and bn, lid.176 for sw), None while the evaluation runs."""
    cache = ctx.__dict__.setdefault("_v14_item_r", {})
    if id not in cache:
        _, rows = _rows(ctx, id)
        if rows is None:
            return None
        per = {}
        for r in rows:
            if r.get("r") is not None:
                per.setdefault(r["id"], []).append(100 * float(r["r"]))
        cache[id] = {k: sum(v) / len(v) for k, v in per.items()}
    return cache[id]


def glot_r(ctx, id):
    """r of one finished MGSM evaluation with GlotLID: {"r": pp (per set, then the mean of the sets, as the
    evaluation's r), "items": {item: pp}}; the same text cleaning as design v13's second-identifier check. Cached
    under runs-grid/analysis/v14-glot by the sha256 of the rows file. None while the evaluation runs or when GlotLID
    or fastText is missing."""
    import hashlib
    from .tasks.langid import body_text, clean, lid_ratio
    from .util import language_of, sha256_file
    cache = ctx.__dict__.setdefault("_v14_glot_r", {})
    if id in cache:
        return cache[id]
    if ctx.complete(id) is None:
        return None
    glot, _ = second_identifier(ctx)
    path, rows = _rows(ctx, id) if glot is not None else (None, None)
    if rows is None:
        return None
    sha = sha256_file(path)
    disk = ctx.runs / "analysis" / "v14-glot" / (hashlib.sha256(id.encode()).hexdigest()[:24] + ".json")
    got = read_json(disk) if disk.exists() else None
    if not got or got.get("rows_sha256") != sha or got.get("version") != GLOT_VERSION:
        lang = language_of(rows[0]["unit"])
        got = {"rows_sha256": sha, "version": GLOT_VERSION, "lang": lang,
               "rows": [[r["id"], str(r.get("set")), lid_ratio(clean(body_text(r["text"])), lang, glot)] for r in rows]}
        write_json(disk, got)
    sets, items = {}, {}
    for item, part, v in got["rows"]:
        if v is not None:
            sets.setdefault(part, []).append(100 * v)
            items.setdefault(item, []).append(100 * v)
    cache[id] = {"r": sum(sum(v) / len(v) for v in sets.values()) / len(sets) if sets else None,
                 "items": {k: sum(v) / len(v) for k, v in items.items()}}
    return cache[id]


def identifier_gate(ctx, L):
    """Addition B, decided on question text only (before any trained arm is read): for each r unit and each
    identifier it is read with (the evaluation's own r; GlotLID too on confirm.two_identifiers), the share of the
    first known_items E_u questions with r >= 0.5 must be at least known_min_accuracy and the share of the English
    questions (mgsm-en) at most 1 - known_min_accuracy. {unit: {"identifiers": {...}, "passed": True / False /
    None (an identifier could not run)}}."""
    from .tasks.langid import language_metrics
    from .util import language_of
    if "_v14_gate" in ctx.__dict__:
        return ctx.__dict__["_v14_gate"]
    C = ctx.cfg["v14"].get("confirm") or {}
    K, need = int(C.get("known_items", 250)), float(C.get("known_min_accuracy", 0.9))
    try:
        english = [p["question"] for p in ctx.dataset.eval_problems("mgsm-en", limit=K)]
    except (RuntimeError, KeyError):
        english = []
    out = {}
    for u in L["units"]["r"]:
        lang = language_of(u)
        per = {}
        names = [("r", None)] + ([("glot", "glot")] if u in L["units"]["two"] else [])
        if getattr(ctx.dataset, "mgsm", ...) is None:
            per = {name: {"status": "missing", "reason": f"no processed data for {u}"} for name, _ in names}
            out[u] = {"identifiers": per, "passed": None, "min_accuracy": need, "items": 0}
            continue
        own = [p["question"] for p in ctx.dataset.eval_problems(u, limit=K)]
        for name, which in names:
            try:
                ident = ctx.identifier if which is None else second_identifier(ctx)[0]
                if ident is None:
                    raise RuntimeError(second_identifier(ctx)[1].get("reason") or "GlotLID missing")
                hit = lambda qs: (sum((language_metrics(q, lang, identifier=ident)["r"] or 0) >= 0.5 for q in qs)  # noqa: E731
                                  / len(qs)) if qs else None
                a, b = hit(own), hit(english)
            except Exception as error:   # noqa: BLE001 (lid.176, GlotLID or fastText missing on this machine)
                per[name] = {"status": "missing", "reason": f"{type(error).__name__}: {error}"}
                continue
            per[name] = {"status": "ok", "question_language": a, "english": b,
                         "passed": a is not None and a >= need and (b is None or b <= 1 - need)}
        passed = None if any(v["status"] != "ok" for v in per.values()) else all(v["passed"] for v in per.values())
        out[u] = {"identifiers": per, "passed": passed, "min_accuracy": need, "items": len(own)}
    ctx.__dict__["_v14_gate"] = out
    return out


# ================================================================ addition E: the teacher's reasoning language
def teacher_shift(ctx, L, u):
    """r(teacher T-def) - r(teacher T-en) on unit u (pp; the smaller of the two identifiers on a two-identifier
    unit), None while either teacher evaluation runs (or GlotLID is missing there)."""
    V = ctx.cfg["v14"]
    a, b = (v13_teacher_id(V["teacher"], c, u) for c in ("T-def", V["teacher_language"]["condition"]))
    ra, rb = (eval_record(ctx, a) or {}).get("r"), (eval_record(ctx, b) or {}).get("r")
    if ra is None or rb is None:
        return None
    d = ra - rb
    if u in L["units"]["two"]:
        ga, gb = glot_r(ctx, a), glot_r(ctx, b)
        if ga is None or gb is None or ga["r"] is None or gb["r"] is None:
            return None
        d = min(d, ga["r"] - gb["r"])
    return d


def _follow_corr(teacher, student):
    """100 x Pearson correlation over the items of the teacher's and the student's per-item change; 0 when either
    change has no spread (registered: no co-movement), None with fewer than 3 common items."""
    items = [k for k in teacher if k in student]
    if len(items) < 3:
        return None
    xs, ys = [teacher[k] for k in items], [student[k] for k in items]
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return 0.
    return 100 * pearson(xs, ys)


def item_follow(ctx, L, key):
    """E2 value of one pair: correlation over the E_u items of [teacher T-def - teacher T-en] per-item r with
    [rkl - rkl T-en] per-item r; on a two-identifier unit the smaller of the two identifiers' values."""
    V = ctx.cfg["v14"]
    s, u, seed = key
    ids = [v13_teacher_id(V["teacher"], c, u) for c in ("T-def", V["teacher_language"]["condition"])] + \
        [eval_id(L, "rkl", s, u, seed), eval_id(L, "rkl_ten", s, u, seed)]
    if None in ids:
        return None
    values = []
    for get in [item_r] + ([lambda c, i: (glot_r(c, i) or {}).get("items")] if u in L["units"]["two"] else []):
        got = [get(ctx, i) for i in ids]
        if any(x is None for x in got):
            return None
        ta, tb, sa, sb = got
        values.append(_follow_corr({k: ta[k] - tb[k] for k in ta if k in tb},
                                   {k: sa[k] - sb[k] for k in sa if k in sb}))
    return None if any(v is None for v in values) else min(values)


def teacher_language_tests(ctx, L, r_units, r_open):
    """E1: r(rkl) - r(rkl T-en) > 0; E2: item-level co-movement of the student's r change with the teacher's r change
    > 0; on the teacher_language units that are r units (addition B) and pass the manipulation check."""
    V = ctx.cfg["v14"]
    E = V.get("teacher_language")
    if not E:
        return {}
    S = V.get("signflip") or {}
    need = float(E["min_teacher_shift_pp"])
    shift = {u: teacher_shift(ctx, L, u) for u in E["units"]}
    decided = not r_open and all(v is not None for v in shift.values())
    units = [u for u in E["units"] if u in r_units and shift[u] is not None and shift[u] >= need]
    keys = [k for k in L["keys"]["ten"] if k[1] in units]
    e1 = r_combo(ctx, L, [(1., "rkl"), (-1., "rkl_ten")], keys)
    e2 = []
    for key in keys:
        v = item_follow(ctx, L, key)
        if v is not None:
            e2.append(((tag(key[0]), key[1], key[2]), v))
    check = {"min_teacher_shift_pp": need, "shift_pp": shift, "units": units}
    t = {"E1": {**clustered(e1, len(keys), "greater", None, S), "metric": "r", "manipulation": check,
                "estimand": "r after reverse-KL OPD with the default teacher prompt minus with the English-reasoning "
                            "teacher prompt (same student, start, items, plan and budget), " + (", ".join(units) or "no unit")},
         "E2": {**clustered(e2, len(keys), "greater", None, S), "metric": "corr x100",
                "estimand": "item-level correlation of the teacher's per-item r change [T-def - T-en] with the "
                            "student's per-item r change [rkl - rkl T-en] (x100; 0 when either has no spread)"}}
    for r in t.values():
        if not decided:
            r["complete"] = False
        elif not units:
            r["not_run"] = (f"no teacher_language unit passed the manipulation check (teacher r shift >= {need:g} pp) "
                            "and the identifier check")
    return t


# ================================================================ addition C: entropy at matched level
def at_entropy(points, target):
    """Accuracy interpolated linearly in entropy at `target` over [(entropy, accuracy)]; None when the target lies
    outside the measured entropies (registered: such a pair leaves the test and is counted, never clamped)."""
    pts = sorted(points)
    if not pts or target < pts[0][0] or target > pts[-1][0]:
        return None
    for (h0, a0), (h1, a1) in zip(pts, pts[1:]):
        if h0 <= target <= h1:
            return a0 if h1 == h0 else a0 + (a1 - a0) * (target - h0) / (h1 - h0)
    return pts[0][1]


def temp_curve(ctx, x, stored):
    """[(temperature, entropy nats x 100, accuracy pp)] of one adapter: its v14 temperature passes and temperature 1,
    whose entropy is that of the v14 pass t1 or, when x["t1_probe"] is set, of the design v13 probe's sampled pass
    (temperature 1, one response per item) and whose accuracy is the stored final evaluation `stored` (4 samples
    per item). None while anything it reads is unfinished."""
    c = ctx.complete(x["id"])
    if c is None or stored is None:
        return None
    pts = {float(p["temperature"]): (100 * p["entropy"], 100 * p["acc"]) for p in c["passes"].values()
           if p.get("temperature") is not None and p.get("entropy") is not None}
    h1 = pts[1.0][0] if 1.0 in pts else None
    if x.get("t1_probe"):
        sampled = ((ctx.complete(x["t1_probe"]) or {}).get("passes") or {}).get("sampled") or {}
        h1 = None if sampled.get("entropy") is None else 100 * sampled["entropy"]
    if h1 is None:
        return None
    pts[1.0] = (h1, stored)
    return sorted((t, h, a) for t, (h, a) in pts.items())


def entropy_tests(ctx):
    """C1 / C2: entropy-accuracy curves of forward KL against RLVR / reverse KL, both temperature-scaled. Per pair
    (student, grid unit, seed) and per temperature t of the comparison arm: forward-KL accuracy interpolated at the
    arm's entropy at t minus the arm's accuracy at t; the pair value is the mean over the arm's temperatures; > -margin.
    A pair with a target entropy outside the forward-KL range leaves the test (counted). The math part (first-draft
    C3) is printed with its 95% interval (no test)."""
    from .domains import domain_units
    from .stats import t_ppf
    V = ctx.cfg["v14"]
    P = V.get("temperature")
    if not P:
        return {}
    S, margin = V.get("signflip") or {}, float(P["margin_pp"])
    probes = {(x["arm"], x["student"], x["unit"], x["seed"]): x for x in v14_temp_probes(ctx.cfg)}
    keys = sorted({k[1:] for k in probes}, key=lambda k: (model_size(k[0]), k[1], k[2]))
    measured_units = set(domain_units(ctx.cfg).get(P.get("measured_units") or "math", []))
    T = P["teacher"]
    stored = {"rl": lambda s, u, seed: v4_arm_id("rl", s, None, u, seed) + "/eval",
              "rkl_sample": lambda s, u, seed: v4_arm_id("opd", s, T, u, seed, objective="rkl_sample") + "/eval",
              "fkl": lambda s, u, seed: f"opd/{tag(s)}/{tag(T)}/T-def/{u}/s{seed}/eval"}
    arms = [a for a in ("rl", "rkl_sample") if a in P["arms"]]
    if "fkl" not in P["arms"]:
        raise ValueError("v14.temperature.arms needs fkl (the arm whose temperature is varied)")
    if any(1.0 not in [float(x) for x in P["arms"][a]] for a in P["arms"]):
        raise ValueError("v14.temperature.arms: every arm needs temperature 1 (the stored final evaluation)")
    gaps, out_of_range, at_t1 = ({a: [] for a in arms} for _ in range(3))
    for key in keys:
        k = (tag(key[0]), key[1], key[2])
        acc_f = (eval_record(ctx, stored["fkl"](*key)) or {}).get("acc")
        f = temp_curve(ctx, probes[("fkl",) + key], acc_f)
        for arm in arms:
            acc = (eval_record(ctx, stored[arm](*key)) or {}).get("acc")
            other = temp_curve(ctx, probes[(arm,) + key], acc)
            if f is None or other is None:
                continue
            at = [at_entropy([(h, a) for _, h, a in f], h) for _, h, _ in other]
            if any(x is None for x in at):
                out_of_range[arm].append(k)
                continue
            gaps[arm].append((k, sum(x - a for x, (_, _, a) in zip(at, other)) / len(other)))
            at_t1[arm].append((k, acc_f - acc))
    t = {}
    for name, arm, what in (("C1", "rl", "RLVR"), ("C2", "rkl_sample", "reverse-KL OPD")):
        if arm not in arms:
            continue
        expected = len(keys) - len(out_of_range[arm])
        t[name] = {**clustered(gaps[arm], expected, "noninf", margin, S), "metric": "acc",
                   "out_of_range": len(out_of_range[arm]),
                   "estimand": f"forward-KL accuracy at the {what} entropy minus {what} accuracy, both "
                               f"temperature-scaled (mean over the {what} temperatures "
                               f"{', '.join(f'{float(x):g}' for x in P['arms'][arm])}), grid units"}
        cl, _ = clusters_of(at_t1[arm])
        t[name]["gap_at_temperature_1"] = _mean([sum(v) / len(v) for v in cl.values()])
        part = [x for x in gaps[arm] if x[0][1] in measured_units]
        cm, _ = clusters_of(part)
        means = [sum(v) / len(v) for v in cm.values()]
        m = _mean(means)
        sd = (sum((x - m) ** 2 for x in means) / (len(means) - 1)) ** .5 if len(means) > 1 else None
        half = t_ppf(0.975, len(means) - 1) * sd / len(means) ** .5 if sd is not None else None
        t[name]["measured_part"] = {"units": sorted(measured_units), "mean": m, "clusters": len(means),
                                    "pairs": len(part), "ci95": None if half is None else [m - half, m + half]}
    return t


# ================================================================ addition D: the rollout cap, new pairs
def length_tests(ctx, L):
    """L1b (upper bound): r(rl, 2048-token rollout cap) - r(rl, grid cap) < long.bound_pp on the new mgsm-bn pairs;
    next to it the drift r(rl, grid cap) - r(start) on the same pairs and the share of it the long cap removes
    (measured)."""
    V = ctx.cfg["v14"]
    if not V.get("long"):
        return {}
    S = V.get("signflip") or {}
    bound = float(V["long"]["bound_pp"])
    keys = L["keys"]["long"]
    d, n = contrast(ctx, L, "rl_len", "rl_cap", keys, "r")
    drift, _ = contrast(ctx, L, "rl_cap", "start", keys, "r")
    r = {**clustered(d, n, "below", bound, S), "metric": "r", "bound_pp": bound,
         "estimand": f"r after RLVR with a {V['long']['rollout_max_new']}-token rollout cap minus with the grid cap "
                     f"< {bound:g} pp (the long cap removes less than half the v13 drift), {V['long']['unit']}, new "
                     f"(student, seed) pairs"}
    dm = _mean([x for _, x in drift])
    r["drift"] = {"mean": dm, "pairs": len(drift)}
    r["share_removed"] = (r["mean"] / -dm) if r.get("mean") is not None and dm and dm < 0 else None
    return {"L1b": r}


# ================================================================ addition F: the relay on matching pairs
def relay_contrast(ctx):
    """Measured after the results (no verdict): on the pairs of v13 P1 (relay_contrast students, units, seeds), the
    stage-1 contrasts that match the stage-2 ones, with their per-pair difference."""
    V = ctx.cfg["v14"]
    F = V.get("relay_contrast")
    if not F:
        return None
    S, T = V.get("signflip") or {}, F["teacher"]
    ids = {"start": lambda s, u, seed: f"start/{tag(s)}/s{seed}/{u}",
           "rl": lambda s, u, seed: v4_arm_id("rl", s, None, u, seed) + "/eval",
           "rkl": lambda s, u, seed: v4_arm_id("opd", s, T, u, seed, objective="rkl_sample") + "/eval",
           "rkl>rl": lambda s, u, seed: v14_relay_id("rl", s, T, u, seed, "rkl_sample") + "/eval",
           "rkl>rkl": lambda s, u, seed: v14_relay_id("rkl_sample", s, T, u, seed, "rkl_sample") + "/eval"}
    keys = [(s, u, seed) for s in F["students"] for u in F["units"] for seed in F["seeds"]]
    rows = {}
    for key in keys:
        v = {k: (eval_record(ctx, f(*key)) or {}).get("r") for k, f in ids.items()}
        rows[(tag(key[0]), key[1], key[2])] = v
    out = {}
    for name, a, b, c, d in (("stage 2: r(rkl>rl) - r(rkl>rkl) [v13 P1]", "rkl>rl", "rkl>rkl", None, None),
                             ("stage 1: r(rl) - r(rkl)", "rl", "rkl", None, None),
                             ("matched difference: [rkl>rl - rkl>rkl] - [rl - rkl]", "rkl>rl", "rkl>rkl", "rl", "rkl"),
                             ("RLVR after OPD: r(rkl>rl) - r(rkl)", "rkl>rl", "rkl", None, None),
                             ("RLVR after SFT: r(rl) - r(start)", "rl", "start", None, None),
                             ("matched difference: [rkl>rl - rkl] - [rl - start]", "rkl>rl", "rkl", "rl", "start")):
        diffs = []
        for k, v in rows.items():
            parts = [v[x] for x in (a, b, c, d) if x is not None]
            if any(x is None for x in parts):
                continue
            diffs.append((k, v[a] - v[b] - ((v[c] - v[d]) if c else 0.)))
        r = clustered(diffs, len(keys), "two-sided", None, S)
        out[name] = {k: r.get(k) for k in ("mean", "sd", "se", "p_t", "p_signflip", "clusters", "pairs",
                                           "pairs_expected")}
    return {"note": F.get("note"), "contrasts": out}


# ================================================================ power inputs from earlier runs
def _sd(v):
    if len(v) < 2:
        return None
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** .5


def _spread(diffs, expected):
    """Cluster mean and SD of pair values (the SD of the (student, seed) cluster means, computed from the pairs, not
    pair SD / sqrt(units)), the pair SD and per-unit mean and pair SD."""
    cl, units = clusters_of(diffs)
    means = [sum(v) / len(v) for v in cl.values()]
    xs = [d for _, d in diffs]
    return {"pairs": len(xs), "pairs_expected": expected, "clusters": len(means), "mean": _mean(means),
            "cluster_sd": _sd(means), "pair_sd": _sd(xs),
            "by_unit": {u: {"mean": sum(v) / len(v), "pair_sd": _sd(v), "pairs": len(v)} for u, v in units.items()}}


def power_inputs(ctx):
    """Measured on finished runs of earlier designs, no GPU, no verdict: the inputs of the power table of design
    section 6.3. (1) design v10 pairs (reverse KL against RLVR stopped at its GPU-seconds, seeds 87-127): cluster SDs
    of the contrasts that stand in for A1, A2, P1, P2 and D6; (2) the relays of designs v12 and v13 (0.6B, 1.7B, 4B,
    seeds 87-127; stage 2 at equal responses there, not equal GPU-seconds): the P3 components; (3) the design v8
    T-en pairs (rkl with the default and the English-reasoning teacher, de, ja, bn) with the design v13 teacher
    evaluations: E1 per unit and the E2 item correlation (the same statistic as E2)."""
    cfg = ctx.cfg
    out = {}
    cache = {}

    def get(id, field):
        if id not in cache:
            cache[id] = eval_record(ctx, id)
        return (cache[id] or {}).get(field)

    def pairs(terms, keys, field):
        d = []
        for key in keys:
            vals = [get(f(*key), field) for _, f in terms]
            if all(v is not None for v in vals):
                d.append(((tag(key[0]), key[1], key[2]), sum(w * v for (w, _), v in zip(terms, vals))))
        return _spread(d, len(keys))

    units = list(cfg["grid"]["units"])
    lang = [u for u in units if u.startswith("mgsm-") and u != "mgsm-en"]
    from .domains import domain_units
    math_units = list(domain_units(cfg).get("math", []))
    G = (cfg.get("v10") or {}).get("gpu")
    main = set(cfg["v14"]["students"])
    if G:
        T = G["teacher"]
        rkl = lambda s, u, seed: v4_arm_id("opd", s, T, u, seed, objective="rkl_sample") + "/eval"  # noqa: E731
        rlg = lambda s, u, seed: v4_arm_id("rl", s, None, u, seed, variant=G["variant"]) + "/eval"  # noqa: E731
        keys = lambda students, us: [(s, u, seed) for s in students for u in us for seed in G["seeds"]]  # noqa: E731
        M = [s for s in G["students"] if s in main]
        small = [s for s in G["students"] if s in (cfg["v14"].get("small") or {}).get("students", [])]
        for name, terms, ks, field in (
                ("A1: acc rkl - rl+gpu, 1.7B-8B, grid units", [(1., rkl), (-1., rlg)], keys(M, units), "acc"),
                ("A2: strict rkl - rl+gpu, 1.7B-8B, grid units", [(1., rkl), (-1., rlg)], keys(M, units), "strict_acc"),
                ("P1 acc: rkl - rl+gpu, 1.7B-8B, de ja bn", [(1., rkl), (-1., rlg)], keys(M, lang), "acc"),
                ("P1 r: rkl - rl+gpu, 1.7B-8B, de ja bn", [(1., rkl), (-1., rlg)], keys(M, lang), "r"),
                ("P2 acc: rl+gpu - rkl, 1.7B-8B, math", [(1., rlg), (-1., rkl)], keys(M, math_units), "acc"),
                ("P2 format: rl+gpu - rkl, 1.7B-8B, math", [(1., rlg), (-1., rkl)], keys(M, math_units), "format"),
                ("D6: acc rkl - rl+gpu, 0.6B, grid units", [(1., rkl), (-1., rlg)], keys(small, units), "acc")):
            out[name] = pairs(terms, ks, field)
    F = cfg["v14"].get("relay_contrast")
    if F:
        T = F["teacher"]
        ids = {"rl": lambda s, u, seed: v4_arm_id("rl", s, None, u, seed) + "/eval",
               "rkl": lambda s, u, seed: v4_arm_id("opd", s, T, u, seed, objective="rkl_sample") + "/eval",
               "rkl>rl": lambda s, u, seed: v14_relay_id("rl", s, T, u, seed, "rkl_sample") + "/eval",
               "rkl>rkl": lambda s, u, seed: v14_relay_id("rkl_sample", s, T, u, seed, "rkl_sample") + "/eval",
               "rl>rl": lambda s, u, seed: v14_relay_id("rl", s, T, u, seed, "rl") + "/eval"}
        keys = lambda us: [(s, u, seed) for s in F["students"] for u in us for seed in F["seeds"]]  # noqa: E731
        keep = float(cfg["v14"]["margins_pp"]["keep_share"])
        for name, terms, us, field in (
                ("P3 acc: rkl>rl - rkl>rkl, grid units", [(1., "rkl>rl"), (-1., "rkl>rkl")], units, "acc"),
                ("P3 acc: rkl>rl - rl>rl, grid units", [(1., "rkl>rl"), (-1., "rl>rl")], units, "acc"),
                (f"P3 r keep: rkl>rl - rkl>rkl + {keep:g}(rkl - rl), de ja bn",
                 [(1., "rkl>rl"), (-1., "rkl>rkl"), (keep, "rkl"), (-keep, "rl")], lang, "r"),
                ("P3 r above: rkl>rl - rl>rl, de ja bn", [(1., "rkl>rl"), (-1., "rl>rl")], lang, "r"),
                ("P3 format: rkl>rl - rkl>rkl, math", [(1., "rkl>rl"), (-1., "rkl>rkl")], math_units, "format"),
                (f"P3 format keep: rkl>rl - rl>rl + {keep:g}(rl - rkl), math",
                 [(1., "rkl>rl"), (-1., "rl>rl"), (keep, "rl"), (-keep, "rkl")], math_units, "format")):
            out[name] = pairs([(w, ids[a]) for w, a in terms], keys(us), field)
    V8 = cfg.get("v8")
    if V8:
        T = V8["teacher"]
        st = lambda c: lambda s, u, seed: f"opd/{tag(s)}/{tag(T)}/{c}+rkl_sample/{u}/s{seed}/eval"  # noqa: E731
        keys = [(s, u, seed) for s in V8["students"] for u in V8["units"] for seed in V8["cross"]["seeds"]]
        out["E1: r rkl T-def - rkl T-en, v8 pairs"] = pairs([(1., st("T-def")), (-1., st("T-en"))], keys, "r")
        d = []
        for s, u, seed in keys:
            got = [item_r(ctx, i) for i in (v13_teacher_id(T, "T-def", u), v13_teacher_id(T, "T-en", u),
                                            st("T-def")(s, u, seed), st("T-en")(s, u, seed))]
            if any(x is None for x in got):
                continue
            ta, tb, sa, sb = got
            v = _follow_corr({k: ta[k] - tb[k] for k in ta if k in tb}, {k: sa[k] - sb[k] for k in sa if k in sb})
            if v is not None:
                d.append(((tag(s), u, seed), v))
        out["E2: item correlation teacher / student r change (x100), v8 pairs"] = _spread(d, len(keys))
    return out


# ================================================================ measured
def levels(ctx, L, students=None, group="main", seeds=None):
    """{end point: {class: {field: {"mean", "n", "expected"}}}}."""
    out = {}
    for point in POINTS:
        per = {}
        for cls in ("low", "high", "math", "code"):
            keys = [k for k in keys_in(L, group, L["units"][cls], seeds) if (students is None or k[0] in students)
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
    """{unit: {"rkl - rlg": {acc, strict_acc, format, r}, "rkl - start", "rlg - start": ...}}, main pairs."""
    out = {}
    for u in L["units"]["all"]:
        keys = keys_in(L, "main", [u])
        e = {}
        for a, b in (("rkl", "rlg"), ("rkl", "start"), ("rlg", "start")):
            row = {}
            for field in ("acc", "strict_acc", "format", "r"):
                d, n = contrast(ctx, L, a, b, keys, field)
                if d:
                    row[field] = {"mean": _mean([x for _, x in d]), "pairs": len(d), "expected": n}
            e[f"{a} - {b}"] = row
        out[u] = e
    return out


def measured_tests(ctx, L):
    """Measured only (cluster means, no verdict): the parts of A1 and A2, strict rlg - rkl in math (first-draft D3)
    and the English share of the reasoning rlg - rkl per low unit (first-draft D1)."""
    V = ctx.cfg["v14"]
    U, seeds = L["units"], L["seeds"]
    out = {}
    for part in ("mgsm", "other"):
        keys = keys_in(L, "main", U[part], seeds)
        for field in ("acc", "strict_acc"):
            d, n = contrast(ctx, L, "rkl", "rlg", keys, field)
            cl, _ = clusters_of(d)
            out[f"{'A1' if field == 'acc' else 'A2'} {part}"] = {
                "mean": _mean([sum(v) / len(v) for v in cl.values()]), "pairs": len(d), "pairs_expected": n,
                "rlvr_gain": gain(ctx, L, keys, field)}
    d, n = contrast(ctx, L, "rlg", "rkl", keys_in(L, "main", U["math"]), "strict_acc")
    cl, _ = clusters_of(d)
    out["strict rlg - rkl, math"] = {"mean": _mean([sum(v) / len(v) for v in cl.values()]), "pairs": len(d),
                                     "pairs_expected": n}
    W = V.get("where") or {}
    try:
        ctx.identifier.predict("The answer is twelve.")
        reason = None
    except Exception as error:   # noqa: BLE001 (lid.176 or fastText missing on this machine)
        reason = f"{type(error).__name__}: {error}"
    for u in U["low"]:
        keys = keys_in(L, "main", [u], seeds)
        row = {"pairs_expected": len(keys)}
        if reason:
            row.update(pairs=0, mean=None, reason=f"the language labelling could not run ({reason})")
        else:
            d = []
            for key in keys:
                a, b = eval_id(L, "rlg", *key), eval_id(L, "rkl", *key)
                x = english_share(ctx, a, ctx.identifier, int(W.get("min_latin_letters", 3))) if a else None
                y = english_share(ctx, b, ctx.identifier, int(W.get("min_latin_letters", 3))) if b else None
                if x is not None and y is not None:
                    d.append(x - y)
            row.update(pairs=len(d), mean=_mean(d))
        out[f"English share rlg - rkl, {u}"] = row
    return out


def gpu_match(ctx, L):
    """Per arm and student: updates of the runs that stop at a GPU-time target (median, range), runs that used
    every scheduled step before reaching it (capped), measured GPU-seconds over the target (median)."""
    per = {}
    for (point, s, u, seed), a in L["runs"].items():
        if not a.get("gpu_source"):
            continue
        c = ctx.complete(v14_run_id(a))
        if c is None or not c.get("gpu_budget"):
            continue
        b = c["gpu_budget"]
        e = per.setdefault(f"{point} {tag(s)}", {"updates": [], "capped": 0, "ratio": []})
        e["updates"].append(c.get("updates"))
        e["capped"] += bool(b.get("capped"))
        if b.get("target_gpu_seconds"):
            e["ratio"].append(b["spent_gpu_seconds"] / b["target_gpu_seconds"])
    out = {}
    for k, e in per.items():
        ks, rs = sorted(x for x in e["updates"] if x is not None), sorted(e["ratio"])
        out[k] = {"runs": len(e["updates"]), "median_updates": ks[len(ks) // 2] if ks else None,
                  "min_updates": ks[0] if ks else None, "max_updates": ks[-1] if ks else None,
                  "capped": e["capped"], "median_spent_over_target": rs[len(rs) // 2] if rs else None}
    return out


def teacher_table(ctx, L):
    rows = []
    for x in v14_teacher_evals(ctx.cfg):
        rec = eval_record(ctx, v13_teacher_id(x["teacher"], x["condition"], x["unit"]))
        rows.append({"teacher": tag(x["teacher"]), "condition": x["condition"], "unit": x["unit"],
                     "class": L["classes"][x["unit"]],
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
        if not names:   # an addition that is not in this config
            continue
        live = [k for k in names if not tests[k].get("not_run")]
        # a test left out by a registered design rule (D5: the teacher evaluation gives no unit) leaves the family;
        # anything else that stops a test (an unfinished evaluation, a missing tool) leaves the family without verdicts
        complete = all(tests[k]["complete"] for k in live)
        adjusted = holm({k: tests[k]["p"] for k in live if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            r = tests[k]
            r["family"], r["p_holm"] = fam, adjusted.get(k)
            r["verdict"] = _verdict(r, fam, complete)
            if r.get("iut") and r["verdict"] in ("supported", "not supported"):
                r["verdict"] = "rule holds" if r["verdict"] == "supported" else "rule not shown"
            a = ALPHA / max(1, len(live))
            if k == "D6":
                r["mde_pp"] = _mde_two(r.get("se"), a)
            else:
                r["mde_pp"] = mde(r["sd"], r["clusters"], alpha=a, alternative=(
                    "two-sided" if r["alternative"] == "equivalence" else "greater")) \
                    if r.get("sd") and (r.get("clusters") or 0) > 1 else None
            for c in r.get("components", []):
                c["mde_pp"] = mde(c["sd"], c["clusters"], alpha=a) if c.get("sd") and (c.get("clusters") or 0) > 1 \
                    else None
        families[fam] = {"tests": names, "complete": complete, "alpha": ALPHA}
    success = None
    if families["accuracy"]["complete"] and families["prescription"]["complete"]:
        held = {k: (tests[k]["verdict"].startswith("equivalent") if k == "A1" else tests[k]["verdict"] == "rule holds")
                for k in ("A1", "P1", "P2", "P3")}
        success = {"confirmed": all(held.values()), "held": [k for k, v in held.items() if v],
                   "not_held": [k for k, v in held.items() if not v]}
    students = sorted({k[0] for k in L["keys"]["main"]}, key=model_size)
    measured = {"tests": measured_tests(ctx, L), "levels": levels(ctx, L, seeds=L["seeds"]),
                "levels_per_student": {tag(s): levels(ctx, L, students=[s], seeds=L["seeds"]) for s in students},
                "levels_small": levels(ctx, L, group="small"),
                "by_unit": by_unit(ctx, L), "gpu_match": gpu_match(ctx, L), "teacher": teacher_table(ctx, L),
                "relay_contrast": relay_contrast(ctx), "power_inputs": power_inputs(ctx)}
    return {"design": V.get("design"), "units": {c: L["units"][c] for c in ("low", "high", "math", "code")},
            "r_units": L["units"]["r"], "seeds": L["seeds"],
            "margins_pp": {k: v for k, v in V["margins_pp"].items() if k != "note"},
            "tests": tests, "families": families, "success": success, "success_rule": V.get("success"),
            "exploratory": exploratory_tests(ctx, L), "measured": measured, "dropped": V.get("dropped"),
            "note": "values in pp of the full-E_u evaluations (acc = last-number, strict_acc = answer-line scoring; "
                    "format = share of responses with the answer line; r = target-language ratio); inference unit = "
                    "(student, seed) cluster, p = max(cluster t, sign-flip); Holm within each family (alpha 0.05); "
                    "P1-P3 are intersection-union tests (p = largest component p); exploratory and measured parts "
                    "are not test families"}


# ================================================================ records
def v14_train_runs(ctx):
    """[(arm dict, train id, train task)] for every training run of v14."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    return [(dict(a, objective=a.get("objective") or "rl"), v14_run_id(a), tasks[v14_run_id(a)])
            for a in v14_runs(ctx.cfg)]


def records(ctx, path=None):
    """Export runs-grid/analysis/v14-records.jsonl and verify it: v6 series of every training run (train_batch,
    heldout_eval every 25 updates where a curve is registered, heldout_eval_full) with r in every measured held-out
    point of an MGSM run, the arm, group and (relay) the stage-1 run per row; the held-out points of runs without a
    registered curve say "not registered" (no values); the teacher evaluations as the series teacher_eval. Checks
    also that every GPU-time stop read its target from its own source run and stopped there (or used every step),
    and that every relay started from the final adapter of its stage-1 run."""
    cfg = ctx.cfg
    runs = v14_train_runs(ctx)
    R = cfg["v14"]["record"]
    curves = {t["id"] for t in build_queue(ctx) if t["block"].startswith("v14") and t["params"].get("curve")}
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v14")
    arms = {id: a for a, id, _ in runs}
    for row in rows:
        a = arms[row["run"]]
        row.update(v14_arm=a["arm"], group=a["group"])
        if a.get("sequence"):
            row.update(sequence=a["sequence"], stage=2, stage1_run=a["start"])
        if row["series"] == "heldout_eval" and f"{row['run']}/curve" not in curves and "update" in row:
            row.update(status="not registered", reason="no held-out curve is registered for this run (adapters kept)")
            for key in ("acc", "strict_acc", "format", "truncated", "mean_tokens", "items", "responses"):
                row.pop(key, None)
            continue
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
        if r["status"] != "measured" and any(r.get(k) is not None for k in ("acc", "strict_acc", "format", "r")):
            check["problems"].append(f"{r['run']}: a {r['status']} {r['series']} point carries a value")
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
        plan = read_json(ctx.runs / PAIR / id / "plan.json")
        if a.get("gpu_source"):
            b, done = plan.get("gpu_budget") or {}, c.get("gpu_budget") or {}
            if b.get("source") != a["gpu_source"]:
                check["problems"].append(f"{id}: GPU-time target not read from {a['gpu_source']}")
            elif not done or done.get("target_gpu_seconds") != b.get("target_gpu_seconds"):
                check["problems"].append(f"{id}: COMPLETE.json has no GPU-time stop record matching its plan")
            elif not done.get("reached") and c.get("updates") != len(plan.get("steps", [])):
                check["problems"].append(f"{id}: stopped before its GPU-time target with steps left")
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
             "GPU time on nine units no grid run trained on; rule: keep the question language -> OPD, keep "
             "the answer line -> RLVR, both -> OPD then RLVR; accuracy = last-number scoring)"]
    U = result["units"]
    lines.append("-- units: " + "; ".join(f"{c} {', '.join(U[c])}" for c in ("low", "high", "math", "code"))
                 + f"; r tests on {', '.join(result['r_units'])}; margins "
                 + ", ".join(f"{k} {v:g}" for k, v in result["margins_pp"].items())
                 + "; inference unit (student, seed) cluster, p = max(cluster t, sign-flip)")

    def unit_text(r):
        bu = r.get("by_unit") or {}
        return " ".join(f"{u} {f(v['mean'])}" for u, v in bu.items())

    def test_line(k, r):
        out = [f"{k:5s} {r['verdict']:<46s} {r['metric']:<14s} {r['alternative']:<15s} "
               f"estimate {f(r.get('mean'))} SD {g(r.get('sd'))} MDE {g(r.get('mde_pp'))} SE {g(r.get('se'))} "
               f"p {g(r.get('p'), 4)} (t {g(r.get('p_t'), 4)}, sign-flip {g(r.get('p_signflip'), 4)}) "
               f"Holm {g(r.get('p_holm'), 4)} clusters {r.get('clusters')} pairs {r['pairs']}/{r['pairs_expected']}"
               f"  ({r['estimand']})"]
        if r.get("pair_mean") is not None:
            out.append(f"      pair level (printed only): mean {f(r['pair_mean'])} SD {g(r.get('pair_sd'))} "
                       f"p {g(r.get('pair_p'), 4)}; by unit: {unit_text(r)}")
        if r.get("rlvr_gain") is not None:
            m = result["margins_pp"]["acc"]
            out.append(f"      RLVR gain over the start on these pairs {f(r['rlvr_gain'])} pp; accuracy margin / gain "
                       + (g(m / r["rlvr_gain"]) if r["rlvr_gain"] and r["rlvr_gain"] > 0 else "- (no gain)"))
        if k == "D6" and r.get("mean_small") is not None:
            out.append(f"      0.6B {f(r['mean_small'])} ({r['clusters_small']} clusters) vs 1.7B-8B "
                       f"{f(r['mean_main'])} ({r['clusters_main']} clusters)")
        for c in r.get("components", []):
            out.append(f"      {c['name']:<34s} {c['kind']:<7s}"
                       + (f" margin {c['margin_pp']:g}" if c["margin_pp"] is not None else " margin -")
                       + f"  mean {f(c['mean'])} SD {g(c['sd'])} MDE {g(c.get('mde_pp'))} p {g(c['p'], 4)} "
                         f"(t {g(c.get('p_t'), 4)}, sign-flip {g(c.get('p_signflip'), 4)}) clusters {c.get('clusters')} "
                         f"pairs {c['pairs']}/{c['pairs_expected']}; by unit: "
                       + " ".join(f"{u} {f(v['mean'])}" for u, v in (c.get("by_unit") or {}).items()))
        if r.get("format_room"):
            fr = r["format_room"]
            out.append(f"      answer-line room (start share on the relay units, read before the trained arms): "
                       f"{g(fr['mean'], 1)} (limit {fr['max_start_format']:g}; {fr['starts']}/{fr['starts_expected']}): "
                       + {True: "components kept", False: "components DROPPED", None: "not decided yet"}[fr["room"]])
        if r.get("identifier_gate"):
            out.append("      identifier check on question text (r >= 0.5 on the unit's questions / on English "
                       "questions): " + "; ".join(
                           f"{u} " + ", ".join(f"{n} {g(v.get('question_language'))}/{g(v.get('english'))}"
                                               if v["status"] == "ok" else f"{n} missing ({v['reason']})"
                                               for n, v in e["identifiers"].items())
                           + {True: " passed", False: " FAILED (left out of the r components)",
                              None: " not decided"}[e["passed"]] for u, e in r["identifier_gate"].items()))
        if r.get("manipulation"):
            m = r["manipulation"]
            out.append(f"      manipulation check (teacher r T-def - T-en >= {m['min_teacher_shift_pp']:g} pp): "
                       + "; ".join(f"{u} {f(v)}" for u, v in m["shift_pp"].items())
                       + f"; units in the test: {', '.join(m['units']) or 'none'}")
        if "out_of_range" in r:
            mp = r.get("measured_part") or {}
            ci = mp.get("ci95")
            out.append(f"      pairs left out (a target entropy outside the forward-KL temperatures): "
                       f"{r['out_of_range']}; the same gap at temperature 1 (stored evaluations, not matched): "
                       f"{f(r.get('gap_at_temperature_1'))}; {', '.join(mp.get('units') or [])} only (measured, "
                       f"former C3): {f(mp.get('mean'))} 95% interval "
                       + ("-" if not ci else f"[{f(ci[0])}, {f(ci[1])}]") + f" ({mp.get('clusters')} clusters)")
        if r.get("identifiers"):
            out.append("      sw with the other identifier: " + "; ".join(
                f"{n} {f(v.get('mean'))} (p {g(v.get('p'), 4)}, clusters {v.get('clusters')}, pairs "
                f"{v.get('pairs')}/{v.get('pairs_expected')})" for n, v in r["identifiers"].items()))
        if r.get("drift"):
            out.append(f"      drift r(grid cap) - r(start) on these pairs {f(r['drift']['mean'])} ({r['drift']['pairs']}); "
                       f"share the long cap removes {g(r.get('share_removed'))}; registered bound {g(r.get('bound_pp'))} pp")
        if r.get("resource_check"):
            rc = r["resource_check"]
            out.append(f"      resource check (start gap to mgsm-en, low minus high): {f(rc['mean'])} pp, "
                       f"needed {rc['min_gap_pp']:g}, pairs {rc['pairs']}/{rc['pairs_expected']}: "
                       + {True: "holds", False: "does NOT hold", None: "no verdict yet"}[rc["holds"]])
        return out

    for fam, info in result["families"].items():
        lines.append(f"-- {fam} (Holm over {len([k for k in info['tests'] if not result['tests'][k].get('not_run')])}"
                     f", alpha {ALPHA}); {'complete' if info['complete'] else 'not complete'}")
        for k in info["tests"]:
            lines += test_line(k, result["tests"][k])
    s = result.get("success")
    lines.append("-- prescription as a whole (A1 equivalent and P1, P2, P3 hold): " + (
        "no verdict until the accuracy and prescription families are complete" if s is None else
        ("CONFIRMED out of sample" if s["confirmed"] else
         f"NOT confirmed as a whole; held: {', '.join(s['held']) or 'none'}; not held: {', '.join(s['not_held'])}")))
    lines.append("-- exploratory (p printed, no verdict)")
    for k, r in result["exploratory"].items():
        lines += test_line(k, r)
    M = result["measured"]
    lines.append("-- measured only: " + "; ".join(
        f"{k} {f(v.get('mean'))} ({v.get('pairs')}/{v.get('pairs_expected')}"
        + (f", RLVR gain {f(v['rlvr_gain'])}" if v.get("rlvr_gain") is not None else "")
        + (f", {v['reason']}" if v.get("reason") else "") + ")" for k, v in M["tests"].items()))
    lines.append("-- end points by unit class, 1.7B-8B students, seeds of the registered tests (mean over finished "
                 "evaluations, pp; tokens as a count; n finished / registered)")
    lines.append(f"   {'end point':<9s} {'class':<6s} " + " ".join(f"{x:>10s}" for x in FIELDS) + "   n")
    for point, per in M["levels"].items():
        for cls, e in per.items():
            cells = " ".join(f"{g(e[x]['mean'], 0 if x == 'tokens' else 1):>10s}" for x in FIELDS)
            lines.append(f"   {point:<9s} {cls:<6s} {cells}   {e['acc']['n']}/{e['acc']['expected']}")
    for S, table in M["levels_per_student"].items():
        parts = []
        for point in ("start", "rkl", "rlg"):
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
        lines.append("-- RLVR runs against their GPU-time target (training GPU-seconds of the OPD run they are matched "
                     "to): " + "; ".join(
                         f"{k} updates median {e['median_updates']} ({e['min_updates']}-{e['max_updates']}), capped "
                         f"{e['capped']}, GPU-s spent/target median {g(e['median_spent_over_target'])} (runs {e['runs']})"
                         for k, e in M["gpu_match"].items()))
    lines.append("-- the teacher itself on the v14 units (pp; tokens as a count)")
    for row in M["teacher"]:
        cells = " ".join(f"{x} {g(row.get(x), 1)}" for x in FIELDS) if row["finished"] else "(not finished)"
        lines.append(f"   {row['teacher']:<8s} {row.get('condition', 'T-def'):<5s} {row['unit']:<25s} {row['class']:<5s} {cells}")
    rc = M.get("relay_contrast")
    if rc:
        lines.append("-- relay on matching pairs (measured after the results were seen; no verdict; r, pp; existing "
                     "v3-v13 runs)")
        for name, v in rc["contrasts"].items():
            lines.append(f"   {name:<52s} {f(v['mean'])} SE {g(v['se'])} (t p {g(v['p_t'], 4)}, sign-flip "
                         f"{g(v['p_signflip'], 4)}) clusters {v['clusters']} pairs {v['pairs']}/{v['pairs_expected']}")
    pi = M.get("power_inputs")
    if pi:
        lines.append("-- power inputs from earlier runs (measured, no verdict; SD of the (student, seed) cluster means "
                     "computed from the pairs; pp, E2 x100)")
        for name, v in pi.items():
            lines.append(f"   {name:<62s} mean {f(v['mean'])} cluster SD {g(v['cluster_sd'])} pair SD "
                         f"{g(v['pair_sd'])} clusters {v['clusters']} pairs {v['pairs']}/{v['pairs_expected']}; by unit: "
                         + " ".join(f"{u} {f(e['mean'])} (SD {g(e['pair_sd'])})" for u, e in v["by_unit"].items()))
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
