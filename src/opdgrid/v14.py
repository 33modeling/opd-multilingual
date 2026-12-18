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
languages of the grid MGSM problems; th and sw run only at seeds 87-127 (design v9 trained plain RLVR on them at
seeds 501-531).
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

  accuracy      A1  TOST |acc(rkl) - acc(rlg)| < margins_pp.acc, 1.7B-8B, nine units, seeds 87-127 (12 clusters)
                A2  the same with strict (answer-line) accuracy
  prescription  P1  language kept -> rkl over rlg: [acc(rkl) - acc(rlg) > -1, th and sw] and [r(rkl) - r(rlg) > 0,
                    confirm.r_units (th)]
                P2  answer line kept -> rlg over rkl, math units (seeds 87-127 and 501-531, 24 clusters):
                    [acc(rlg) - acc(rkl) > -1] and [format(rlg) - format(rkl) > 0]
                P3  both kept -> rkl>rl, th and sw, seeds 87-127: accuracy not below rkl>rkl and rlg>rl by 1 pp; r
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
  success       the prescription is confirmed as a whole only if A1 is equivalent and P1, P2, P3 hold

Exploratory (p printed, no verdict): D2 resource dependence; the r components on sw. Measured only: English share of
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
from .grid import (PAIR, build_queue, tag, v13_teacher_id, v14_run_id, v14_runs, v14_teacher_evals, v14_units)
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
            "directions": ("D4", "D5", "D6")}
EXPLORATORY = ("D2", "P1-sw", "P3-sw")
POINTS = ("start", "rkl", "rlg", "rkl>rl", "rkl>rkl", "rlg>rl")
ARM_POINT = {"rkl_sample": "rkl", "rl+gpu": "rlg", "rkl_sample>rl": "rkl>rl",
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
    U["other"] = U["math"] + U["code"]
    U["r"] = list((V.get("confirm") or {}).get("r_units") or U["low"])
    U["r_explore"] = [u for u in U["low"] if u not in U["r"]]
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


def combo(ctx, L, terms, keys, field):
    """[((student tag, unit, seed), sum of weight x value(point))] over the keys where every term is finished;
    terms = [(weight, point)]."""
    out = []
    for key in keys:
        vals = [value(ctx, L, p, key, field) for _, p in terms]
        if all(v is not None for v in vals):
            out.append(((tag(key[0]), key[1], key[2]), sum(w * v for (w, _), v in zip(terms, vals))))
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
    """Co-primary cluster-level test of pair values: kind greater / less / two-sided, noninf (mean > -margin) or tost
    (|mean| < margin). p = max(cluster t p, sign-flip p). Pair-level t printed only; estimate per unit."""
    cl, by_unit = clusters_of(diffs)
    means = [sum(v) / len(v) for v in cl.values()]
    xs = [d for _, d in diffs]
    alt = {"tost": "equivalence", "noninf": "non-inferiority"}.get(kind, kind)
    out = {"pairs": len(xs), "pairs_expected": expected, "missing": expected - len(xs),
           "complete": len(xs) == expected and expected > 0, "alternative": alt, "margin": margin,
           "clusters": len(means), "mean": _mean(means), "sd": None, "se": None, "p": None, "p_t": None,
           "p_signflip": None, "signflip_method": None,
           "by_unit": {u: {"mean": sum(v) / len(v), "pairs": len(v)} for u, v in by_unit.items()}}
    if xs:
        pt = paired_t(xs, "two-sided" if kind == "tost" else ("greater" if kind == "noninf" else kind)) \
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
    conf = keys_in(L, "main", U["all"], seeds)
    low = keys_in(L, "main", U["low"], seeds)
    low_r = keys_in(L, "main", U["r"], seeds)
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
         _component("r rkl - rlg", clustered(*contrast(ctx, L, "rkl", "rlg", low_r, "r"), "greater", None, S),
                    "greater")]
    t["P1"] = _iut(c, f"language kept: rkl over rlg on the low-resource units (last-number accuracy non-inferior on "
                      f"{', '.join(U['low'])}; r higher on {', '.join(U['r'])})", "acc, r",
                   {"rlvr_gain": gain(ctx, L, low, "acc")})
    # P2 answer line kept
    c = [_component("acc rlg - rkl", clustered(*contrast(ctx, L, "rlg", "rkl", math_k, "acc"), "noninf", m_acc, S),
                    "noninf", m_acc),
         _component("format rlg - rkl", clustered(*contrast(ctx, L, "rlg", "rkl", math_k, "format"), "greater",
                                                  None, S), "greater")]
    t["P2"] = _iut(c, "answer line kept: rlg over rkl on the math units (last-number accuracy non-inferior and "
                      "answer-line share higher)", "acc, format", {"rlvr_gain": gain(ctx, L, math_k, "acc")})
    # P3 both kept
    relay = [k for k in low if (("rkl>rl",) + k) in L["runs"]]
    relay_r = [k for k in relay if k[1] in U["r"]]
    room = format_room(ctx, L, relay)
    c = [_component("acc rkl>rl - rkl>rkl", clustered(*contrast(ctx, L, "rkl>rl", "rkl>rkl", relay, "acc"), "noninf",
                                                      m_acc, S), "noninf", m_acc),
         _component("acc rkl>rl - rlg>rl", clustered(*contrast(ctx, L, "rkl>rl", "rlg>rl", relay, "acc"), "noninf",
                                                     m_acc, S), "noninf", m_acc),
         _component(f"r rkl>rl - rkl>rkl + {keep:g}(rkl - rlg)",
                    clustered(combo(ctx, L, [(1., "rkl>rl"), (-1., "rkl>rkl"), (keep, "rkl"), (-keep, "rlg")],
                                    relay_r, "r"), len(relay_r), "greater", None, S), "greater"),
         _component("r rkl>rl - rlg>rl", clustered(*contrast(ctx, L, "rkl>rl", "rlg>rl", relay_r, "r"), "greater",
                                                   None, S), "greater")]
    if room["room"] is not False:   # undecided (None) keeps them, so the test waits for the starts
        c += [_component("format rkl>rl - rkl>rkl", clustered(*contrast(ctx, L, "rkl>rl", "rkl>rkl", relay, "format"),
                                                              "greater", None, S), "greater"),
              _component(f"format rkl>rl - rlg>rl + {keep:g}(rlg - rkl)",
                         clustered(combo(ctx, L, [(1., "rkl>rl"), (-1., "rlg>rl"), (keep, "rlg"), (-keep, "rkl")],
                                         relay, "format"), len(relay), "greater", None, S), "greater")]
    t["P3"] = _iut(c, f"both kept: OPD then RLVR over OPD twice and RLVR twice (stage 2 at equal GPU-seconds), "
                      f"{', '.join(U['low'])}: last-number accuracy not below either by {m_acc:g} pp; r ({', '.join(U['r'])}) "
                      f"above RLVR twice and keeping {keep:g} of rkl's r advantage against OPD twice; answer line "
                      f"above OPD twice and keeping {keep:g} of rlg's advantage against RLVR twice (only if the start "
                      f"share leaves room)", "acc, r, format", {"format_room": room})
    if room["room"] is None:
        t["P3"]["complete"] = False
    elif room["room"] is False:
        t["P3"]["format_dropped"] = (f"start answer-line share {room['mean']:.1f} > {room['max_start_format']:g} on "
                                     f"the relay units: the answer-line components were left out before the trained "
                                     f"arms were read; the 'both' rule is tested on language and accuracy only")
    t.update(direction_tests(ctx, L))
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
    if U["r_explore"]:
        ex = keys_in(L, "main", U["r_explore"], seeds)
        t["P1-sw"] = {**clustered(*contrast(ctx, L, "rkl", "rlg", ex, "r"), "greater", None, S), "metric": "r",
                      "estimand": f"r(rkl) - r(rlg) on {', '.join(U['r_explore'])} (lid.176; the identifiers disagree there)"}
        rel = [k for k in ex if (("rkl>rl",) + k) in L["runs"]]
        t["P3-sw"] = {**clustered(combo(ctx, L, [(1., "rkl>rl"), (-1., "rkl>rkl"), (keep, "rkl"), (-keep, "rlg")],
                                        rel, "r"), len(rel), "greater", None, S), "metric": "r",
                      "estimand": f"r(rkl>rl) - r(rkl>rkl) + {keep:g}[r(rkl) - r(rlg)] on {', '.join(U['r_explore'])}"}
    for r in t.values():
        r["verdict"] = "exploratory (no verdict)"
    return t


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
                "by_unit": by_unit(ctx, L), "gpu_match": gpu_match(ctx, L), "teacher": teacher_table(ctx, L)}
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
