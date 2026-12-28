"""Analysis of design v21 (tasks and runners: v21.py; registration: configs/prereg-v21.json; text: docs/v21.md).

A = last number right, C = the number after the last "####" right, F = marker present, L = r >= 0.5 (a response without
letters has L = 0), T = ended within 512 tokens. J = A and L, J_line = C and L on the same response. MGSM and MSVAMP are
averaged first, then each other. A value that does not exist is None and is printed as "-"."""
from __future__ import annotations

import csv
from functools import lru_cache
import gzip
from itertools import product
from pathlib import Path
import random
import unicodedata

from . import stats
from .grid import PAIR, build_queue, tag
from .records import read_rows
from .util import language_of, read_json, read_jsonl, write_json
from .v14 import clustered
from .v21 import STAGE1, credit, name, plain_long_eval, points, prompt_eval_id

ALPHA = 0.05
LINES = ("default", "control_language", "solve_native")
SHOW = ("J", "J_line", "A", "C", "L", "r", "F", "no_letters", "T", "truncated", "tokens")
QUESTIONS = ("explanation_mostly_in_question_language", "solution_readable", "calculation_valid")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _f(x, d=2):
    return "-" if x is None else f"{x:.{d}f}"


# ================================================================ one evaluation
def flags(row):
    r = row.get("r")
    L = int(r is not None and r >= 0.5)
    return {"A": int(row["lenient"]), "C": int(row["strict"]), "F": int(row["format"]), "r": r, "L": L,
            "no_letters": int(r is None), "T": int(not row["truncated"] and row["tokens"] <= 512),
            "truncated": int(row["truncated"]), "tokens": row["tokens"]}


def summarize(rows, thresholds=(0.5,)):
    sets = {}
    for row in rows:
        sets.setdefault(str(row.get("set")), []).append((row, flags(row)))
    per = []
    for xs in sets.values():
        n, m = len(xs), {}
        for k in ("A", "C", "F", "L", "no_letters", "T", "truncated"):
            m[k] = 100 * sum(f[k] for _, f in xs) / n
        lettered = [f["r"] for _, f in xs if f["r"] is not None]
        m["r"] = 100 * sum(lettered) / len(lettered) if lettered else None
        m["tokens"] = sum(f["tokens"] for _, f in xs) / n
        for k, a in (("J", "A"), ("J_line", "C")):
            m[k] = 100 * sum(f[a] and f["L"] for _, f in xs) / n
        for a, l in product((1, 0), (1, 0)):
            m[f"cell_A{a}L{l}"] = 100 * sum(f["A"] == a and f["L"] == l for _, f in xs) / n
        for a, l in product((1, 0), (1, 0)):
            m[f"marker{a}_cut{l}"] = 100 * sum(f["F"] == a and f["truncated"] == l for _, f in xs) / n
        for t in thresholds:
            m[f"J@{t:g}"] = 100 * sum(f["A"] and f["r"] is not None and f["r"] >= t for _, f in xs) / n
        where = [unicodedata.normalize("NFKC", w["text"]) for w, f in xs if f["F"] and w.get("text")]
        where = [w.rfind("####") / len(w) for w in where if w.rfind("####") >= 0]
        m["marker_position"] = 100 * sum(where) / len(where) if where else None
        low = None if m["r"] is None else max(0., m["A"] - m["no_letters"] - 2 * (100 - m["r"]))
        m["lower_bound"] = low
        m["_ok"] = (abs(sum(m[f"cell_A{a}L{l}"] for a in (0, 1) for l in (0, 1)) - 100) < 1e-6
                    and m["J"] <= min(m["A"], m["L"]) + 1e-9 and (low is None or m["J"] >= low - 1e-6))
        per.append(m)
    out = {k: _mean([m[k] for m in per]) for k in per[0] if k != "_ok"}
    return {**out, "responses": len(rows), "lettered": sum(f["r"] is not None for xs in sets.values() for _, f in xs),
            "checks_ok": all(m["_ok"] for m in per)}


def value(ctx, id):
    """Summary of a finished evaluation; None when it is missing or was skipped."""
    cache = ctx.__dict__.setdefault("_v21_values", {})
    if cache.get(id) is None:
        c = ctx.complete(id)
        path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
        if c is None or c.get("skipped") or not path.exists():
            return None
        rows = read_rows(path)
        cache[id] = summarize(rows, ctx.cfg["v21"]["thresholds"]) if rows else None
    return cache[id]


def get(ctx, id, field):
    return (value(ctx, id) or {}).get(field)


def updates(ctx, id):
    cache = ctx.__dict__.setdefault("_v21_updates", {})
    if id not in cache:
        c, path = ctx.complete(id), ctx.runs / PAIR / id / "updates.jsonl"
        if c is None or c.get("skipped") or not path.exists():
            return None
        cache[id] = read_jsonl(path)
    return cache[id]


# ================================================================ paired values
def paired(ctx, cells, f):
    """[((student tag, unit, seed), value)] of the cells where every evaluation exists."""
    out = []
    for s, u, seed in cells:
        try:
            out.append(((tag(s), u, seed), f(s, u, seed)))
        except TypeError:       # None in the arithmetic: an evaluation is missing
            continue
    return out


@lru_cache(maxsize=None)
def _unit_mde(n, power):
    """Smallest detectable difference for a pair SD of 1: it depends on n and the power only (about 0.3 s each)."""
    return stats.mde(1., n, power=power, alternative="two-sided")


def _clusters_needed(sd, power, effect, most=2000):
    """The smallest number of clusters whose detectable difference is at most `effect`, that is, whose power at
    `effect` is at least `power`; None above `most`. The power grows with n, so a bisection finds it."""
    def enough(n):
        return stats.nct_sf(stats.t_ppf(0.975, n - 1), n - 1, effect / sd * n ** 0.5) >= power
    if not enough(most):
        return None
    low, high = 1, most
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if enough(mid) else (mid, high)
    return high


def estimate(xs, expected, S=None, effect=1.0, power=0.8):
    """Two-sided clustered test plus 95% interval, smallest detectable difference and clusters needed for `effect`."""
    t = clustered(xs, expected, "two-sided", None, S or {})
    n, sd = t["clusters"], t.get("sd")
    t.update(ci95=None, mde=None, clusters_needed=None)
    if n > 1 and sd is not None:
        h = stats.t_ppf(0.975, n - 1) * t["se"]
        t.update(ci95=[t["mean"] - h, t["mean"] + h])
        if sd > 0:
            t["mde"] = _unit_mde(n, power) * sd
            t["clusters_needed"] = _clusters_needed(sd, power, effect)
    return t


def analyze(ctx):
    V = ctx.cfg["v21"]
    T, main, signflip = V["teacher"], V["main_unit"], V.get("signflip")
    est = lambda xs, n: estimate(xs, n, signflip, V["power"]["effect_pp"], V["power"]["power"])  # noqa: E731
    grid_ = lambda units, seeds: [(s, u, x) for u in units for s in V["students"] for x in seeds]  # noqa: E731
    bn, new_bn = grid_([main], V["seeds"]), grid_([main], V["confirm_seeds"])
    P = lambda s, u, seed: points(s, T, u, seed)  # noqa: E731
    g = lambda id, k: get(ctx, id, k)  # noqa: E731
    final = lambda k: lambda s, u, x: g(P(s, u, x)["OR"][1], k) - g(P(s, u, x)["RO"][1], k)  # noqa: E731
    tests, families = {}, {}

    def family(fam, members, complete=True):
        for n, (xs, expected, text) in members.items():
            tests[n] = dict(est(xs, expected), family=fam, estimand=text)
        # expected 0: every gate or probe of the family is finished and none gave a usable cell
        done = complete and all(tests[n]["complete"] or tests[n]["pairs_expected"] == 0 for n in members)
        adj = stats.holm({n: tests[n]["p"] for n in members}) if done else {}
        for n in members:
            t = tests[n]
            t["p_holm"] = adj.get(n)
            t["verdict"] = (f"incomplete ({t['pairs']}/{t['pairs_expected']} pairs)" if not done else "no test"
                            if t["p_holm"] is None else "no difference shown" if t["p_holm"] >= ALPHA else
                            "higher" if t["mean"] > 0 else "lower")
        families[fam] = {"tests": list(members), "complete": done, "alpha": ALPHA, "holm": len(members)}

    # ---- final joint success, new seeds
    family("confirm", {"J-final": (paired(ctx, new_bn, final("J")), len(new_bn),
                                   f"J(OPD then RLVR) - J(RLVR then OPD) on {main[5:]}, seeds 661-731")})
    # ---- what the first stage contains
    src = lambda a, rl, x: name(f"src-{a}" + ("+rl" if rl else ""), *x) + "/eval"  # noqa: E731

    def stage(arm, rl, x):
        p = P(*x)
        return {"S": p["R" if rl else "S"][1], "O-R": p["OR" if rl else "O"][1]}.get(arm) or src(arm, rl, x)
    contrast = lambda a, b, k: lambda *x: g(stage(a, True, x), k) - g(stage(b, True, x), k)  # noqa: E731
    SRC = {"objective": ("fkl", "ce", "teacher distribution - right token, on teacher solutions"),
           "context": ("ofkl", "fkl", "student responses - teacher solutions, forward KL"),
           "direction": ("O-R", "ofkl", "reverse - forward KL, on student responses")}
    family("source", {f"source-{k}": (paired(ctx, bn, contrast(a, b, "r")), len(bn), f"r after RLVR: {text}")
                      for k, (a, b, text) in SRC.items()})
    # ---- matched starts
    gates = {x: ctx.complete(name("match", *x)) for x in bn}
    ok = [x for x in bn if (gates[x] or {}).get("passed")]
    side = lambda k, w: lambda *x: (g(name("match-opd+rl", *x) + w, k) - g(name("match-sft+rl", *x) + w, k))  # noqa: E731
    family("match", {"match-r": (paired(ctx, ok, side("r", "/eval")), len(ok),
                                 "r after RLVR: OPD state - extra-SFT state with the same r and accuracy")},
           complete=all(gates.values()))
    # ---- one update
    steps = {k: {x: ctx.complete(name(f"step-{k}", *x)) for x in bn} for k in ("credit", "source")}

    def branch(kind, a, b, how, field):
        def f(*x):
            c = steps[kind][x]
            by = {}
            for s in c["steps"]:
                by.setdefault(s["group"], {})[s["branch"]] = (s[how] or {}).get(field)
            d = [y[a] - y[b] for y in by.values() if y.get(a) is not None and y.get(b) is not None]
            return sum(d) / len(d) if d else None
        return f
    # a probe without a usable group gives no pair, and the family says so
    pairs_step = [z for z in paired(ctx, bn, branch("credit", "original", "no-language-mean", "resampled", "match"))
                  if z[1] is not None]
    usable = sum(1 for c in steps["credit"].values() if c and c["groups_used"])
    family("step", {"step-match": (pairs_step, usable, "change of the matching share after one update: original - without "
                                   "the mean advantage per language")}, complete=all(steps["credit"].values()))
    # ---- instructions
    pe = lambda order, line, k, x: plain_long_eval(x[1], line, k, *P(*x)[order])  # noqa: E731

    def order_gap(line, cap, k="J"):
        return lambda *x: g(pe("OR", line, cap, x), k) - g(pe("RO", line, cap, x), k)
    family("prompt", {"prompt-J": (paired(ctx, bn, lambda *x: order_gap("default", 768)(*x)
                                         - order_gap("control_language", 768)(*x)), len(bn),
                                  "J(OR) - J(RO) with the default instruction minus the same with 'answer in the "
                                  "question's language', 768 tokens")})
    # ---- reward rules
    cap = V["credit"]["rollout_max_new"]
    rules = {"plain": lambda x, k: f"rl+len{cap}/{tag(x[0])}/{x[1]}/s{x[2]}/eval" if k == 768 else
             prompt_eval_id(f"rl+len{cap}/{tag(x[0])}/{x[1]}/s{x[2]}", "default", k),
             **{r: (lambda x, k, r=r: name(f"credit-{r}", *x) + ("/eval" if k == 768 else f"/eval{k}"))
                for r in V["credit"]["rules"]}}
    rd = lambda a, b, k="J", c=768: lambda *x: g(rules[a](x, c), k) - g(rules[b](x, c), k)  # noqa: E731
    family("credit", {f"credit-{a}": (paired(ctx, bn, rd(a, b)), len(bn), f"J: {a} - {b}") for a, b in
                      (("bounded-lang", "plain"), ("pooled-time", "bounded-lang"), ("matched-time", "pooled-time"))})
    # ---- 2048 responses
    longs = lambda k, x: name("long-" + k, *x)  # noqa: E731
    ends = [*V["long"]["points"], V["long"]["budget"]]
    at = lambda id, k: f"{id}/eval" if k == V["long"]["budget"] else f"{id}/at{k}"  # noqa: E731

    def kept(k, field="r"):
        return lambda *x: ((g(at(longs("opd+rl", x), k), field) - g(P(*x)["O"][1], field))
                           - (g(at(longs("rl", x), k), field) - g(P(*x)["S"][1], field)))
    family("long", {"long-r": (paired(ctx, bn, kept(ends[-1])), len(bn),
                               "[r after 2048 responses - r(OPD)] - [r after 2048 responses - r(SFT)]")})

    # ================================================ measured without a test
    M = {}
    both = [("581-651", V["seeds"]), ("661-731", V["confirm_seeds"])]
    M["joint"] = {}
    for label, seeds in both:
        for u in V["units"]:
            all_ = grid_([u], seeds)
            row = {k: est(paired(ctx, all_, final(k)), len(all_)) for k in ("J", "J_line")}
            row["by_student"] = {tag(s): est(paired(ctx, [x for x in all_ if x[0] == s], final("J")), len(seeds))
                                 for s in V["students"]}
            pooled = {}
            for (s, _, seed), d in paired(ctx, all_, final("J")):
                pooled.setdefault(seed, []).append(d)
            full = [sum(v) / len(v) for v in pooled.values() if len(v) == len(V["students"])]
            row["seeds_as_units"] = est([(("both", u, i), d) for i, d in enumerate(full)], len(seeds))
            row["thresholds"] = {f"{t:g}": est(paired(ctx, all_, final(f"J@{t:g}")), len(all_)) for t in V["thresholds"]}
            M["joint"][f"{u} {label}"] = row
    level = lambda ids: {"evaluations": sum(value(ctx, i) is not None for i in ids),  # noqa: E731
                         **{k: _mean([g(i, k) for i in ids]) for k in
                            (*SHOW, "cell_A1L1", "cell_A1L0", "cell_A0L1", "cell_A0L0", "marker1_cut1", "marker1_cut0",
                             "marker0_cut1", "marker0_cut0", "marker_position", "lower_bound", "lettered")}}
    M["points"] = {f"{tag(s)} {u} {label} {p}": level([P(s, u, x)[p][1] for x in seeds])
                   for label, seeds in both for u in V["units"] for s in V["students"] for p in ("S", "O", "R", "OR", "RO")}
    M["source"] = {f"{tag(s)} {u} {a}{'+rl' if rl else ''}": level([stage(a, rl, (s, u, x)) for x in V["seeds"]])
                   for u in V["units"] for s in V["students"] for a in ("S", *STAGE1, "O-R") for rl in (0, 1)}
    M["source_contrasts"] = {
        f"{u} {k} {field}{'' if after else ' before RLVR'}": est(paired(ctx, grid_([u], V["seeds"]), (
            lambda *x, a=a, b=b, field=field, after=after: g(stage(a, after, x), field) - g(stage(b, after, x), field))),
            len(V["students"]) * len(V["seeds"]))
        for u in V["units"] for k, (a, b, _) in SRC.items() for field in ("r", "J", "A") for after in (True, False)}
    M["step"] = {}
    for kind, names in (("credit", ("original", "no-language-mean")),
                        ("source", ("teacher-ce", "teacher-fkl", "student-fkl", "student-rkl"))):
        found = [c for c in steps[kind].values() if c]
        groups = {(i, y["group"]): y for i, c in enumerate(found) for y in c["groups"]}
        for b in names:
            rows = [(groups[i, y["group"]], y) for i, c in enumerate(found) for y in c["steps"] if y["branch"] == b]
            signs = {"all": rows}
            if kind == "credit":
                signs.update({"beta<0": [z for z in rows if z[0]["beta"] < 0], "beta>0": [z for z in rows if z[0]["beta"] > 0]})
            for sign, zs in signs.items():
                M["step"][f"{kind} {b} {sign}"] = {
                    "groups": len(zs), **{f"{h}_{k}": _mean([(y[h] or {}).get(k) for _, y in zs])
                                          for h in ("resampled", "weighted") for k in ("match", "acc", "joint")},
                    **{k: _mean([y[k] for _, y in zs]) for k in ("gradient_norm", "update_norm", "ess")}}
    M["match"] = {"cells": len(bn), "decided": sum(g_ is not None for g_ in gates.values()), "matched": len(ok),
                  "no_match": sum(g_ is not None and not g_["passed"] for g_ in gates.values()),
                  "nearest_pp": {f"{tag(s)} s{x}": (gates[s, u, x] or {}).get("nearest_pp") for s, u, x in bn},
                  "curve": {}}
    for sd in ("opd", "sft"):
        for k in (0, *V["match"]["points"], 512):
            ids = [name(f"match-{sd}+rl", *x) + ("/eval" if k == 512 else f"/at{k}") for x in ok]
            M["match"]["curve"][f"{sd} {k}"] = {**level(ids), **group_rates(ctx, [name(f"match-{sd}+rl", *x) for x in ok], k)}
    M["prompt"] = {f"{u} {line} {c}": {
        **{f"{o} {tag(s)}": level([pe(o, line, c, (s, u, x)) for x in V["seeds"]]) for o in ("OR", "RO") for s in V["students"]},
        "gap_J": est(paired(ctx, grid_([u], V["seeds"]), order_gap(line, c)), len(V["students"]) * len(V["seeds"]))}
        for u in V["units"] for line in LINES for c in V["prompt"]["limits"]}
    M["credit"] = {f"{r} {c}": {**level([rules[r](x, c) for x in bn]),
                                **(rule_groups(ctx, [rules[r](x, 768)[:-5] for x in bn]) if c == 768 else {})}
                   for r in rules for c in V["credit"]["limits"]}
    M["rule_check"] = rule_check()
    M["long"] = {"kept_r": {str(k): est(paired(ctx, bn, kept(k)), len(bn)) for k in ends},
                 "levels": {f"{r} {k}": level([at(longs(r, x), k) for x in bn]) for r in ("rl", "opd+rl") for k in ends},
                 "recovery": {}}
    for k in (*V["long"]["recover_points"], 512):
        ids = [longs("rl+opd", x) for x in bn]
        spent = [cost(ctx, i, 2, until=k) for i in ids]
        M["long"]["recovery"][str(k)] = {**level([f"{i}/eval" if k == 512 else f"{i}/at{k}" for i in ids]),
                                         "teacher_tokens": _mean([c and c["teacher_tokens"] for c in spent])}
    M["reward_language"] = {f"{u}": {"runs": len(z), **credit_log(z)} for u in V["units"]
                            for z in [[y for s in V["students"] for x in V["seeds"]
                                       for y in [updates(ctx, P(s, u, x)["R"][0])] if y]]}
    M["cost"] = cost_tables(ctx, grid_, P, stage)
    M["languages"] = {"teacher": {u: ctx.complete(f"teacher/{tag(T)}/T-def/{u}") and {
        k: ctx.complete(f"teacher/{tag(T)}/T-def/{u}").get(k) for k in ("acc", "strict_acc")} for u in V["teacher_units"]},
        "targets": target_rates(ctx, T)}
    # last, when every evaluation of the analysis has been read
    M["checks_failed"] = sorted(i for i, v in ctx.__dict__.get("_v21_values", {}).items() if v and not v["checks_ok"])
    return {"design": V["design"], "tests": tests, "families": families, "measured": M,
            "note": "percent and percentage points; unit of inference = student x seed; seeds 581-651 were seen before "
                    "this registration (exploratory), 661-731 were not"}


# ================================================================ training logs
def groups_of(rows, start=0, stop=None):
    """Every group of four an RLVR run sampled, kept or thrown away, with its position in responses."""
    used = 0
    for row in rows:
        tries = row.get("tries") or []
        for j, t in enumerate(tries):
            if used >= start and (stop is None or used < stop):
                yield t, j == len(tries) - 1
            used += len(t["rewards"])


def credit_log(runs):
    """Eq. (3) on every sampled group: how often reward and language vary together, and the sign of beta."""
    out = {"groups": 0, "discarded": 0, "one_language": 0, "one_reward": 0, "both_mixed": 0, "beta_negative": 0,
           "beta_positive": 0}
    values = {k: [] for k in ("p", "c1", "c0", "sd", "beta")}
    for rows in runs:
        for t, used in groups_of(rows):
            reward = t.get("strict_rewards") or t["rewards"]
            v = credit(reward, [1 - c for c in t["c"]])
            out["groups"] += 1
            out["discarded"] += not used
            out["one_language"] += v["p"] in (0, 1)
            out["one_reward"] += v["sd"] == 0
            out["both_mixed"] += 0 < v["p"] < 1 and v["sd"] > 0
            out["beta_negative"] += 0 < v["p"] < 1 and v["beta"] < -1e-9
            out["beta_positive"] += 0 < v["p"] < 1 and v["beta"] > 1e-9
            for k in values:
                values[k].append(v[k])
    return {**out, **{f"mean_{k}": _mean(v) for k, v in values.items()}}


def group_rates(ctx, ids, k):
    """Share of groups with both languages in the 128 responses before point k, and the updates made by then."""
    runs = [r for r in (updates(ctx, i) for i in ids) if r]
    if not runs or not k:
        return {"mixed_language_groups": None, "updates": 0 if runs else None}
    ts = [t for r in runs for t, _ in groups_of(r, k - 128, k)]
    done = []
    for r in runs:
        used = n = 0
        for row in r:
            used += row["responses"]
            n += used <= k
        done.append(n)
    return {"mixed_language_groups": 100 * sum(0 < sum(t["c"]) < len(t["c"]) for t in ts) / len(ts) if ts else None,
            "updates": _mean(done)}


def _rule_sample(c, l, t):
    return {"score": {"strict": c, "language_match": l}, "truncated": not t, "response_ids": [0] * (1 if t else 513)}


def _rule(group, key, _cache={}):
    k = (tuple(group), key)
    if k not in _cache:
        from .v17 import components
        a, d = components([_rule_sample(*x) for x in group], key)
        _cache[k] = (a.tolist(), d["timing_adv"])
    return _cache[k]


def rule_groups(ctx, ids):
    """How often the two completion rules would have differed on the groups these runs sampled."""
    n = mixed = differ = 0
    for rows in (updates(ctx, i) for i in ids):
        for t, _ in groups_of(rows or []):
            reward = t.get("strict_rewards") or t["rewards"]
            if len(reward) != 4:
                continue
            group = [(int(c), 1 - int(x), int(not cut and k <= 512)) for c, x, cut, k in
                     zip(reward, t["c"], t["truncated"], t["response_tokens"])]
            n += 1
            mixed += 0 < sum(reward) < 4
            differ += _differ(group)
    return {"groups": n, "mixed_reward_groups": 100 * mixed / n if n else None, "rules_differ": 100 * differ / n if n else None}


def _differ(group):
    return any(abs(a - b) > 1e-6 for a, b in zip(_rule(group, "pooled-time")[1], _rule(group, "matched-time")[1]))


def rule_check():
    """All 4,096 groups of four (right, language, in time): the algebra of the two completion rules, not a result of
    training."""
    out = {"groups": 0, "mixed_reward": 0, "sign_kept_pooled": 0, "sign_kept_split": 0, "differ": 0, "split_sums_zero": 0}
    for group in product(product((0, 1), repeat=3), repeat=4):
        out["groups"] += 1
        right = [x[0] for x in group]
        if 0 < sum(right) < 4:
            out["mixed_reward"] += 1
            for key, k in (("pooled-time", "pooled"), ("matched-time", "split")):
                out[f"sign_kept_{k}"] += all((a > 0) == bool(c) and a != 0 for a, c in zip(_rule(group, key)[0], right))
        if _differ(group):
            out["differ"] += 1
            part = _rule(group, "matched-time")[1]
            out["split_sums_zero"] += all(abs(sum(p for p, x in zip(part, group) if x[1] == l)) < 1e-5 for l in (0, 1))
    return out


# ================================================================ cost
def prompt_lengths(ctx):
    """{(unit, item): prompt tokens} from the runs that recorded them (v21); earlier runs of the same item use it."""
    cache = ctx.__dict__.setdefault("_v21_prompts", {})
    if not cache:
        for t in build_queue(ctx):
            if t["kind"] == "train" and t["params"].get("record_cost"):
                for row in updates(ctx, t["id"]) or []:
                    for x in row.get("tries") or [row]:
                        if x.get("prompt_tokens"):
                            cache[row["unit"], x["item"]] = x["prompt_tokens"]
        cache[None] = 0
    return cache


def cost(ctx, id, gpus, until=None):
    """What one training run spent. Input tokens are None when a problem's prompt length was never recorded."""
    rows = updates(ctx, id)
    if rows is None:
        return None
    lengths = prompt_lengths(ctx)
    out = {k: 0 for k in ("responses", "discarded", "input_tokens", "output_tokens", "teacher_tokens", "backward",
                          "updates", "gpu_seconds")}
    for row in rows:
        if until is not None and out["responses"] >= until:
            break
        out["updates"] += 1
        out["gpu_seconds"] += float(row.get("seconds", 0.)) * gpus
        out["responses"] += row["responses"]
        fixed = row.get("method") == "fixed"
        tries = row.get("tries") or [row]
        for t in tries:
            prompt = t.get("prompt_tokens") or lengths.get((row["unit"], t["item"]))
            out["input_tokens"] = None if prompt is None or out["input_tokens"] is None else out["input_tokens"] + prompt
            out["output_tokens"] += 0 if fixed else sum(t["response_tokens"])
        out["discarded"] += sum(len(t["rewards"]) for t in tries[:-1]) if row.get("tries") else 0
        if row.get("method") == "opd" or row.get("objective") in ("fkl", "rkl_sample", "rkl_full"):
            out["teacher_tokens"] += sum(row.get("target_tokens") or row["response_tokens"])
        out["backward"] += 0 if row.get("zero_advantage") else (row.get("sequences") or len(row.get("response_tokens") or []))
    return out


def evaluation_seconds(ctx, id):
    """Wall seconds of an evaluation (eval.json), None when it was continued after a kill: the file then holds the last
    session only."""
    path = ctx.runs / PAIR / id / "eval.json"
    r = read_json(path) if ctx.complete(id) is not None and path.exists() else {}
    return None if r.get("resumed") else r.get("seconds")


def cost_tables(ctx, grid_, P, stage):
    V = ctx.cfg["v21"]
    tasks = {t["id"]: t for t in build_queue(ctx)}
    out = {"spent": {}, "same_responses": {}, "same_gpu_seconds": {}}
    for u in V["units"]:
        for s in V["students"]:
            table, chains = {}, {}
            for x in V["seeds"]:
                p, c = P(s, u, x), (s, u, x)
                S = p["S"][1]
                chain = {"O->R": [p["O"], p["OR"]], "R->O": [p["R"], p["RO"]]}
                for k, first, second in (("R->R", p["R"], name("rl-rl", *c)), ("O->O", p["O"], name("opd-opd", *c)),
                                         ("SFT->R", (name("src-ce", *c), stage("ce", False, c)), name("src-ce+rl", *c))):
                    chain[k] = [first, (second, f"{second}/eval")]
                for k, stages in chain.items():
                    spent = [cost(ctx, i, tasks[i]["gpus"]) for i, _ in stages]
                    if None in spent:
                        continue
                    total = {f: None if None in (spent[0][f], spent[1][f]) else spent[0][f] + spent[1][f] for f in spent[0]}
                    seconds = evaluation_seconds(ctx, stages[1][1])
                    table.setdefault(k, []).append({**total, "evaluation_seconds": seconds})
                    chains.setdefault(x, {})[k] = ([(0, S)] + [(sum(y["gpu_seconds"] for y in spent[:i + 1]), e)
                                                              for i, (_, e) in enumerate(stages)], total["responses"])
            out["spent"][f"{tag(s)} {u}"] = {k: {"runs": len(v), **{f: _mean([y[f] for y in v]) for f in v[0]}}
                                              for k, v in table.items()}
            out["same_responses"][f"{tag(s)} {u}"] = {k: _mean([get(ctx, chains[x][k][0][-1][1], "J") for x in chains
                                                                 if k in chains[x]]) for k in table if k != "SFT->R"}
            # the smallest total of the five orders in a cell is the largest budget that every order was measured to
            full = [c for c in chains.values() if len(c) == 5]
            row = {"cells": len(full), "budget_gpu_seconds": _mean([min(c[k][0][-1][0] for k in c) for c in full])}
            for k in ("O->R", "R->O", "R->R", "O->O", "SFT->R"):
                got = []
                for c in full:
                    budget = min(c[z][0][-1][0] for z in c)
                    got.append(get(ctx, [e for sec, e in c[k][0] if sec <= budget][-1], "J"))
                row[k] = _mean(got) if None not in got else None
            out["same_gpu_seconds"][f"{tag(s)} {u}"] = row
    return out


# ================================================================ other languages, before any training there
def target_rates(ctx, teacher):
    """Problems with a verified target, from the runs with the default number of samples only: more samples per problem
    (16 in design v15, 8 in the solutions of this design) verify more problems and exist for some languages only."""
    out = {}
    for t in build_queue(ctx):
        c = ctx.complete(t["id"]) if t["kind"] == "teacher_targets" and t["params"].get("teacher") == teacher \
            and not t["params"].get("samples") and str(t["params"].get("unit", "")).startswith("mgsm-") else None
        if c and c.get("items") and c.get("verified") is not None:
            out.setdefault(t["params"]["unit"], []).append(100 * c["verified"] / c["items"])
    return {u: {"runs": len(v), "verified_percent": sum(v) / len(v)} for u, v in sorted(out.items())}


def numbers(text):
    """The numbers of a question as digit strings: any script's digits, separators inside a number removed."""
    out, now = [], ""
    s = unicodedata.normalize("NFKC", text)
    for i, ch in enumerate(s):
        d = unicodedata.digit(ch, None)
        if d is not None:
            now += str(d)
        elif now and ch in ",. \u00a0\u202f'\u2019" and i + 1 < len(s) and unicodedata.digit(s[i + 1], None) is not None \
                and (ch in ",." or s[i + 1:i + 4].isdigit() and len(s[i + 1:i + 5].rstrip()) == 3):
            continue
        elif now:
            out.append(now)
            now = ""
    return sorted(out + [now] if now else out)


def language_checks(ctx):
    """On the parallel questions: numbers that differ from the English question, and errors of the language check."""
    from .tasks.langid import language_metrics
    out = {}
    pool = read_json(ctx.root / ctx.cfg["paths"]["mgsm_data"])
    for lang in sorted(pool["eval"]):
        if lang == "en":
            continue
        pairs = [(i["questions"][lang], i["english_question"]) for i in pool["items"].values() if lang in i["questions"]]
        pairs += [(x["question"], x["english_question"]) for x in pool["eval"][lang]]
        own = [language_metrics(a, lang, identifier=ctx.identifier)["language_match"] for a, _ in pairs]
        other = [language_metrics(b, lang, identifier=ctx.identifier)["language_match"] for _, b in pairs]
        out[lang] = {"questions": len(pairs), "numbers_differ": 100 * sum(numbers(a) != numbers(b) for a, b in pairs) / len(pairs),
                     # a number written as a word in one language only counts above; the next value looks for lost digits
                     "english_number_missing": 100 * sum(bool(set(numbers(b)) - set(numbers(a))) for a, b in pairs) / len(pairs),
                     "own_language_rejected": 100 * (1 - sum(own) / len(own)),
                     "english_accepted": 100 * sum(other) / len(other)}
    return out


# ================================================================ human judgement
def judge_dir(ctx):
    return ctx.runs / "analysis" / "v21-judge"


def borderline(row):
    """Why a response belongs to the difficult part of the sheet, or None."""
    text, r = unicodedata.normalize("NFKC", row["text"]), row.get("r")
    if r is None:
        return "no letters"
    if 0.4 <= r <= 0.6:
        return "r 0.4-0.6"
    dense = [c for c in text if not c.isspace()]
    if dense and sum(c.isalpha() for c in dense) / len(dense) < 0.3:
        return "mostly formulas"
    return "mixed languages" if 0.1 < r < 0.9 else None


def write_sheets(ctx):
    """Two identical blinded sheets and the key, written once and only when every final evaluation is finished, so a
    sheet somebody has started to fill is never replaced."""
    V, J, folder = ctx.cfg["v21"], ctx.cfg["v21"]["judge"], judge_dir(ctx)
    if (folder / "key.json").exists():
        return "written"
    cells = [(u, s, o, [points(s, V["teacher"], u, x)[o][1] for x in V["seeds"]])
             for u in V["units"] for s in V["students"] for o in ("OR", "RO")]
    if any(not (ctx.runs / PAIR / i / "eval.rows.jsonl.gz").exists() for *_, ids in cells for i in ids):
        return "waiting for the final evaluations"
    rng, chosen = random.Random("v21-judge"), []
    for u, s, o, ids in cells:
        rows = [(i, r) for i in ids for r in read_rows(ctx.runs / PAIR / i / "eval.rows.jsonl.gz")]
        rng.shuffle(rows)
        first, rest = rows[:int(J["random"])], rows[int(J["random"]):]
        hard = {}
        for i, r in rest:
            why = borderline(r)
            if why:
                hard.setdefault(why, []).append((i, r, why))
        want, picked = int(J["per_cell"]) - len(first), []
        while len(picked) < want and any(hard.values()):      # one of each kind in turn
            for k in sorted(hard):
                if hard[k] and len(picked) < want:
                    picked.append(hard[k].pop())
        chosen += [(u, s, o, i, r, "random") for i, r in first] + [(u, s, o, i, r, why) for i, r, why in picked]
    rng.shuffle(chosen)
    folder.mkdir(parents=True, exist_ok=True)
    questions = {(u, x["id"]): x["question"] for u in V["units"] for x in ctx.dataset.eval_problems(u)}
    for judge in (1, 2):
        with open(folder / f"sheet-{judge}.csv", "w", newline="", encoding="utf-8-sig") as h:   # the mark makes Excel show Bengali
            w = csv.writer(h)
            w.writerow(["n", "language", "question", "response", *QUESTIONS])
            for n, (u, s, o, i, r, why) in enumerate(chosen, 1):
                w.writerow([n, u[5:], questions.get((u, r["id"]), ""), r["text"], "", "", ""])
    write_json(folder / "key.json", {"key": [
        {"n": n, "unit": u, "student": tag(s), "order": o, "evaluation": i, "item": r["id"], "sample": r.get("sample"),
         "r": r.get("r"), "part": why} for n, (u, s, o, i, r, why) in enumerate(chosen, 1)]})
    return "written"


def judged(ctx):
    """Agreement of the two judges and the confusion of the automatic check. Empty cells stay empty: nothing is
    computed until both judges have answered a question."""
    folder = judge_dir(ctx)
    if not (folder / "key.json").exists():
        return {"status": "no sheet yet"}
    key = {k["n"]: k for k in read_json(folder / "key.json")["key"]}
    answers = []
    for j in (1, 2):
        with open(folder / f"sheet-{j}.csv", newline="", encoding="utf-8-sig") as h:
            answers.append({int(x["n"]): {q: (x.get(q) or "").strip() for q in QUESTIONS}
                            for x in csv.DictReader(h) if (x.get("n") or "").strip()})
        answers[-1] = {n: answers[-1].get(n, dict.fromkeys(QUESTIONS, "")) for n in key}   # a deleted line = no answer
    out = {"status": "not judged yet", "responses": len(key)}
    for q in QUESTIONS:
        xs = [(int(answers[0][n][q]), int(answers[1][n][q]), n) for n in key
              if answers[0][n][q] in ("0", "1") and answers[1][n][q] in ("0", "1")]
        if not xs:
            continue
        out["status"] = "partly judged"
        n = len(xs)
        same, a, b = sum(x == y for x, y, _ in xs) / n, sum(x for x, *_ in xs) / n, sum(y for _, y, _ in xs) / n
        chance = a * b + (1 - a) * (1 - b)
        out[q] = {"answers": n, "agreement": 100 * same, "kappa": (same - chance) / (1 - chance) if chance < 1 else None}
        if q == QUESTIONS[0]:
            for part in ("random", "difficult"):
                got = [(x, int((key[k]["r"] or 0) >= 0.5)) for x, y, k in xs
                       if x == y and (key[k]["part"] == "random") == (part == "random")]
                out[q][part] = {f"human{h}_auto{m}": sum(z == (h, m) for z in got) for h in (0, 1) for m in (0, 1)}
                out[q][part]["error"] = 100 * sum(h != m for h, m in got) / len(got) if got else None
    if all((out.get(q) or {}).get("answers") == len(key) for q in QUESTIONS):
        out["status"] = "judged"
    return out


# ================================================================ files
def export_tables(ctx, result):
    """scores (one line per response of the ten points per cell), paired differences and tests as CSV."""
    V, folder = ctx.cfg["v21"], ctx.runs / "analysis"
    T = V["teacher"]
    ids = [(s, u, x, p, points(s, T, u, x)[p][1]) for x in (*V["seeds"], *V["confirm_seeds"]) for u in V["units"]
           for s in V["students"] for p in ("S", "O", "R", "OR", "RO")]
    cols = ("A", "F", "C", "r", "L", "no_letters", "T", "truncated", "tokens")
    with gzip.open(folder / "v21-scores.csv.gz", "wt", newline="", compresslevel=5) as h:
        w = csv.writer(h)
        w.writerow(["student", "unit", "seed", "point", "set", "item", "sample", *cols, "responses_file"])
        for s, u, x, p, i in ids:
            path = ctx.runs / PAIR / i / "eval.rows.jsonl.gz"
            if path.exists():
                for r in read_rows(path):
                    f = flags(r)
                    w.writerow([tag(s), u, x, p, r.get("set"), r["id"], r.get("sample"), *(f[c] for c in cols), i])
    with open(folder / "v21-paired.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["student", "unit", "seed", *(f"{p}_{k}" for p in ("S", "O", "R", "OR", "RO") for k in ("J", "J_line", "A", "L", "r"))])
        for x in (*V["seeds"], *V["confirm_seeds"]):
            for u in V["units"]:
                for s in V["students"]:
                    e = points(s, T, u, x)
                    w.writerow([tag(s), u, x, *(get(ctx, e[p][1], k) for p in e for k in ("J", "J_line", "A", "L", "r"))])
    with open(folder / "v21-tests.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["analysis", "family", "estimand", "mean", "ci_low", "ci_high", "se", "pairs", "pairs_expected",
                    "clusters", "p", "p_holm", "verdict"])
        for k, t in result["tests"].items():
            w.writerow([f"v21:{k}", t["family"], t["estimand"], t["mean"], *(t["ci95"] or ("", "")), t["se"], t["pairs"],
                        t["pairs_expected"], t["clusters"], t["p"], t["p_holm"], t["verdict"]])


def train_runs(ctx):
    out = []
    for t in build_queue(ctx):
        p = t["params"]
        if t["block"].startswith("v21-") and t["kind"] == "train" and p["plan"] != "handoff":
            variant = t["id"].split("/")[1] if t["id"].startswith("v21/") else \
                "+after-" + p["relay"]["first"] if p.get("relay") else ""
            out.append(({"block": t["block"], "method": p["plan"], "objective": p.get("objective"), "variant": f" {variant}",
                         "student": p["student"], "teacher": p.get("teacher"), "unit": p["unit"], "seed": p["seed"],
                         "start": p["start"], "cycle_offset": p.get("cycle_offset", 0)}, t["id"], t))
    return out


def records(ctx, path=None):
    """Export and check every update, kept adapter, start and budget. Runs whose states could not be matched are counted
    as skipped. Two files, because the first-stage runs keep an adapter every 16 updates and the others every 25."""
    from .v6 import check_records, export_records
    base = Path(path) if path else ctx.runs / "analysis" / "v21-records.jsonl"
    every = int(ctx.cfg["v21"]["record"]["snapshot_every"])
    total = {"runs": 0, "finished": 0, "missing": 0, "skipped": 0, "problems": [], "file": str(base)}
    all_rows, runs = [], []
    for run in train_runs(ctx):
        if (ctx.complete(run[1]) or {}).get("skipped"):
            total["skipped"] += 1
        else:
            runs.append(run)
    for k in sorted({t["params"]["snapshot_every"] for *_, t in runs}):
        some = [r for r in runs if r[2]["params"]["snapshot_every"] == k]
        R = {**ctx.cfg["v6"]["record"], **ctx.cfg["v21"]["record"], "snapshot_every": k}
        p = base if k == every else base.with_name(f"{base.stem}-every{k}.jsonl")
        p, rows = export_records(ctx, p, runs=some, record=R, name="v21")
        check = check_records(ctx, p, runs=some, record=R, name="v21")
        fixed = {i for a, i, _ in some if a["method"] == "fixed"}     # no student response, so no reward to record
        total["problems"] += [x for x in check["problems"] if not (x.split(":")[0] in fixed and "no strict reward" in x)]
        for f in ("runs", "finished", "missing"):
            total[f] += check[f]
        all_rows += rows
    for a, id, t in runs:
        if ctx.complete(id) is None:
            continue
        plan, p = read_json(ctx.runs / PAIR / id / "plan.json"), t["params"]
        if (plan.get("start") or {}).get("task") != a["start"]:
            total["problems"].append(f"{id}: started from {(plan.get('start') or {}).get('task')}, registered {a['start']}")
        if (plan["steps"][0].get("cycle") or 0) != a["cycle_offset"]:
            total["problems"].append(f"{id}: pass {plan['steps'][0].get('cycle')}, registered {a['cycle_offset']}")
        if p.get("token_budget"):
            b = ctx.complete(id).get("token_budget") or {}
            if not b.get("reached"):
                total["problems"].append(f"{id}: {b.get('spent_tokens')} of {b.get('target_tokens')} loss tokens")
    total["ok"] = not total["problems"]
    return base, all_rows, total


def _line(label, t):
    ci = t.get("ci95")
    return (f"  {label}: {_f(t['mean'])}" + (f" [{_f(ci[0])}, {_f(ci[1])}]" if ci else "")
            + f" pairs {t['pairs']}/{t['pairs_expected']}")


def report(result):
    M = result["measured"]
    out = ["== design v21 (the experiments of the plan of 2026-12-27): configs/prereg-v21.json, docs/v21.md"]
    for fam, F in result["families"].items():
        out.append(f"family {fam} (Holm {F['holm']}; {'complete' if F['complete'] else 'incomplete'})")
        for k in F["tests"]:
            t = result["tests"][k]
            out.append(_line(f"{k} {t['estimand']}", t) + f" clusters {t['clusters']} p {_f(t['p'], 4)} Holm "
                       f"{_f(t['p_holm'], 4)} mde {_f(t['mde'])} -> {t['verdict']}")
    show = lambda v, keys=SHOW: f"[{v['evaluations']}] " + "  ".join(f"{k} {_f(v[k])}" for k in keys)  # noqa: E731
    out.append("measured only, no test: percent, 95% intervals in brackets")
    out.append("joint success of the two final models, J(OR) - J(RO)")
    for k, v in M["joint"].items():
        out.append(_line(f"{k} J", v["J"]) + f" (clusters for 1 pp at 80%: {v['J']['clusters_needed'] or '-'})")
        out.append(_line(f"{k} J_line", v["J_line"]))
        out += [_line(f"{k} J {s}", t) for s, t in v["by_student"].items()]
        out.append(_line(f"{k} J, one value per seed", v["seeds_as_units"]))
        out += [_line(f"{k} J with r >= {c}", t) for c, t in v["thresholds"].items()]
    out.append("five points (S start, O OPD, R RLVR, OR and RO the two orders)")
    for k, v in M["points"].items():
        out.append(f"  {k} {show(v)}")
        out.append(f"      right+language {_f(v['cell_A1L1'])} right only {_f(v['cell_A1L0'])} language only {_f(v['cell_A0L1'])}"
                   f" neither {_f(v['cell_A0L0'])} | marker+cut {_f(v['marker1_cut1'])} marker {_f(v['marker1_cut0'])}"
                   f" cut {_f(v['marker0_cut1'])} no marker, not cut {_f(v['marker0_cut0'])}")
    out.append(f"  identity and bound checks failed: {len(M['checks_failed'])}")
    out.append("first stage (S none, ce / fkl on teacher solutions, ofkl / O-R on student responses), then RLVR")
    out += [f"  {k} {show(v)}" for k, v in M["source"].items()]
    out += [_line(k, t) for k, t in M["source_contrasts"].items()]
    out.append("one update (change on fixed development problems, by group)")
    out += [f"  {k}: groups {v['groups']} match {_f(v['resampled_match'])} acc {_f(v['resampled_acc'])} weighted match "
            f"{_f(v['weighted_match'])} gradient {_f(v['gradient_norm'], 3)} ess {_f(v['ess'], 1)}" for k, v in M["step"].items()]
    m = M["match"]
    out.append(f"matched starts: {m['matched']} matched, {m['no_match']} without a match, {m['cells'] - m['decided']} open")
    out += [f"  {k} {show(v)} updates {_f(v['updates'], 1)} mixed-language groups {_f(v['mixed_language_groups'])}"
            for k, v in m["curve"].items()]
    out.append("instructions and limits")
    for k, v in M["prompt"].items():
        out.append(_line(f"{k} J(OR) - J(RO)", v["gap_J"]))
        out += [f"    {o} {show(v[o])} marker position {_f(v[o]['marker_position'])}" for o in v if o != "gap_J"]
    out.append("reward rules")
    out += [f"  {k} {show(v)}" + (f" groups {v['groups']} mixed {_f(v['mixed_reward_groups'])} rules differ "
                                   f"{_f(v['rules_differ'])}" if "groups" in v else "") for k, v in M["credit"].items()]
    out.append("  all groups of four: " + " ".join(f"{k} {v}" for k, v in M["rule_check"].items()))
    out.append("up to 2048 responses, [r - r(OPD)] - [r - r(SFT)]")
    out += [_line(f"after {k}", t) for k, t in M["long"]["kept_r"].items()]
    out += [f"  {k} {show(v)}" for k, v in M["long"]["levels"].items()]
    out += [f"  OPD after the long RLVR, {k} responses {show(v)} teacher tokens {_f(v['teacher_tokens'], 0)}"
            for k, v in M["long"]["recovery"].items()]
    out.append("groups sampled by RLVR from SFT, kept and thrown away")
    out += [f"  {u} " + " ".join(f"{k} {_f(x, 3) if isinstance(x, float) else x}" for k, x in v.items())
            for u, v in M["reward_language"].items()]
    for part, title in (("spent", "cost of two stages (mean per run)"), ("same_responses", "J at 1024 student responses"),
                        ("same_gpu_seconds", "J of the last model finished within the smallest total GPU time of the cell")):
        out.append(title)
        for cell, v in M["cost"][part].items():
            if part == "spent":
                out += [f"  {cell} {k} " + " ".join(f"{f} {_f(x, 0)}" for f, x in y.items()) for k, y in v.items()]
            else:
                out.append(f"  {cell} " + " ".join(f"{k} {_f(x)}" for k, x in v.items()))
    L = M["languages"]
    out.append("languages: teacher " + "  ".join(f"{u} acc {_f(100 * v['acc'])}" if v and v.get("acc") is not None else f"{u} -"
                                                    for u, v in L["teacher"].items()))
    out += [f"  verified teacher targets {u} {_f(v['verified_percent'])} ({v['runs']} runs)" for u, v in L["targets"].items()]
    out += [f"  questions {u} " + " ".join(f"{k} {_f(x) if isinstance(x, float) else x}" for k, x in v.items())
            for u, v in (result.get("language_checks") or {}).items()]
    if result.get("judge"):
        out.append(f"human judgement: sheets {result['judge']['sheets']}, {result['judge']['result']['status']}")
        out += [f"  {q} {v}" for q, v in result["judge"]["result"].items() if q in QUESTIONS]
    return "\n".join(out)


def write_v21(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v21.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = analyze(ctx)
    result["language_checks"] = language_checks(ctx)
    result["judge"] = {"sheets": write_sheets(ctx), "folder": str(judge_dir(ctx)), "result": judged(ctx)}
    export_tables(ctx, result)
    _, _, result["records"] = records(ctx)
    write_json(out, result)
    return out, result
