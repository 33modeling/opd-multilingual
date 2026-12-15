"""Registered analysis and intermediate records of design v11 (docs/DESIGN-v11-reinforcement-2026-12-15.md): three
blocks for the places where the finished v3-v10 results are thin. Differences are in percentage points of the final
full-E_u evaluation; lenient = last-number scoring ("acc"), strict = answer-line scoring ("strict_acc").

Families (Holm within each family, alpha 0.05; verdicts only when every registered pair of every test in the family is
present; missing pairs are counted, never filled; sensitivity: exact sign-flip test on (student, seed) cluster means)

  think primary     K1  lenient acc(rkl_sample+think) - acc(rl+think) > 0, one-sided,
                        3 students x 3 units x 4 grid seeds (36 pairs)
                    K2  the same, strict
  think secondary   K3  lenient acc(fkl+think) - acc(rl+think), two-sided, 36 pairs
                    K4  the same, strict
                    K5  lenient [(rkl_sample - rl) with thinking] - [(rkl_sample - rl) without thinking, the v3-v5 runs
                        of the same student, unit and seed], two-sided, 36 pairs
                    K6  the same, strict
  small primary     Z1  lenient, 0.6B student at seeds 501-531: per (unit, seed) the mean over the five teachers of
                        acc(rkl_sample) minus acc(rl) > 0, one-sided, 36 means
                    Z2  the same, strict
  family primary    Q1  lenient acc(rkl_sample) - acc(rl) > 0, one-sided, the smallest family student (Qwen2.5 0.5B),
                        9 units x 4 seeds (36 pairs)
                    Q2  the same, strict
  family secondary  Q3  lenient acc(rkl_sample) - acc(rl), two-sided, the other family student (1.5B), 36 pairs
                    Q4  the same, strict
                    Q5  lenient acc(fkl) - acc(rl) < 0, one-sided, both students (72 pairs)
                    Q6  the same, strict
Measured only (no verdicts): differences per student and per teacher; think: start accuracy with and without
thinking, share of responses whose thinking was cut off (think_closed = 0), truncation share and mean tokens of the
evaluation responses; rkl_sample - fkl per block; small: the same differences at the grid seeds from the finished
v3-v5 runs, side by side; which plain RL runs of the small block came from earlier designs.
"""
from __future__ import annotations

from pathlib import Path

from .grid import build_queue, tag, v4_arm_id, v11_run_id, v11_runs, v11_think_controls
from .stats import holm, mde
from .util import model_size, write_json
from .v6 import check_records, export_records
from .v8 import _mean, eval_values, test_result
from .v9 import _verdict

ALPHA = 0.05
METRICS = (("acc", "lenient"), ("strict_acc", "strict"))
FAMILIES = {"think primary": ("K1", "K2"), "think secondary": ("K3", "K4", "K5", "K6"),
            "small primary": ("Z1", "Z2"), "family primary": ("Q1", "Q2"),
            "family secondary": ("Q3", "Q4", "Q5", "Q6")}


# ================================================================ helpers
def _val(ctx, id, metric):
    v = eval_values(ctx, id)
    return None if v is None else v.get(metric)


def _diff(ctx, a, b, metric):
    """value(a) - value(b) of two final evaluations (train ids), None when either is not finished."""
    x, y = _val(ctx, f"{a}/eval", metric), _val(ctx, f"{b}/eval", metric)
    return None if x is None or y is None else x - y


def _run(arm, s, t, u, seed, variant=""):
    if arm == "rl":
        return v4_arm_id("rl", s, None, u, seed, variant=variant)
    return v4_arm_id("opd", s, t, u, seed, objective=arm, variant=variant)


def _pairs(ctx, keys, a, b, metric):
    """[((student tag, unit, seed), value(a) - value(b))] over the keys where both evaluations are finished;
    a, b: (student, unit, seed) -> train id."""
    out = []
    for s, u, seed in keys:
        d = _diff(ctx, a(s, u, seed), b(s, u, seed), metric)
        if d is not None:
            out.append(((tag(s), u, seed), d))
    return out


def _stat(ctx, id):
    """Recorded response statistics of a finished evaluation: truncation share, mean tokens and (thinking tasks)
    the share of responses whose thinking ended within the cap."""
    c = ctx.complete(id)
    if c is None:
        return None
    comb = c.get("combined") or {}
    return {"truncated": comb.get("truncated"), "mean_tokens": comb.get("mean_tokens"),
            "think_closed": comb.get("think_closed", c.get("think_closed"))}


def _stats_mean(ctx, ids):
    rows = [x for x in (_stat(ctx, id) for id in ids) if x is not None]
    closed = _mean([r["think_closed"] for r in rows])
    return {"n": len(rows), "truncated": _mean([r["truncated"] for r in rows]),
            "mean_tokens": _mean([r["mean_tokens"] for r in rows]),
            "think_cut_off": None if closed is None else 1 - closed}


def _both(f):
    return {metric: f(metric) for metric, _ in METRICS}


def _summary(d):
    return {"mean": _mean([x for _, x in d]), "n": len(d)}


# ================================================================ think
def think_tests(ctx):
    cfg = ctx.cfg
    K = cfg["v11"]["think"]
    T, v, arms = K["teacher"], K["variant"], set(K["arms"])
    keys = [(s, u, seed) for s in K["students"] for u in K["units"] for seed in K["seeds"]]
    run = lambda arm, variant=v: lambda s, u, seed: _run(arm, s, T, u, seed, variant)  # noqa: E731
    controls = v11_think_controls(cfg)
    t = {}
    for (k1, k3, k5), (metric, word) in zip((("K1", "K3", "K5"), ("K2", "K4", "K6")), METRICS):
        if {"rkl_sample", "rl"} <= arms:
            d = _pairs(ctx, keys, run("rkl_sample"), run("rl"), metric)
            t[k1] = {**test_result(d, len(keys), "greater"), "metric": metric,
                     "estimand": f"{word} acc(rkl_sample{v}) - acc(rl{v}), thinking on"}
            d = []
            for s, u, seed in keys:
                on = _diff(ctx, run("rkl_sample")(s, u, seed), run("rl")(s, u, seed), metric)
                off = _diff(ctx, *controls[(s, u, seed)], metric)
                if on is not None and off is not None:
                    d.append(((tag(s), u, seed), on - off))
            t[k5] = {**test_result(d, len(keys), "two-sided"), "metric": metric,
                     "estimand": f"{word} [rkl_sample - rl, thinking on] - [rkl_sample - rl, thinking off (v3-v5 "
                                 "runs of the same student, unit and seed)]"}
        if {"fkl", "rl"} <= arms:
            d = _pairs(ctx, keys, run("fkl"), run("rl"), metric)
            t[k3] = {**test_result(d, len(keys), "two-sided"), "metric": metric,
                     "estimand": f"{word} acc(fkl{v}) - acc(rl{v}), thinking on"}
    per = {}
    for s in K["students"]:
        ks = [k for k in keys if k[0] == s]
        S = tag(s)
        evals = lambda arm: [f"{run(arm)(*k)}/eval" for k in ks]  # noqa: E731
        per[S] = {
            "rkl_minus_rl": _both(lambda m: _summary(_pairs(ctx, ks, run("rkl_sample"), run("rl"), m))),
            "fkl_minus_rl": _both(lambda m: _summary(_pairs(ctx, ks, run("fkl"), run("rl"), m))),
            "rkl_minus_fkl": _both(lambda m: _summary(_pairs(ctx, ks, run("rkl_sample"), run("fkl"), m))),
            "rkl_minus_rl_thinking_off": _both(lambda m: _summary(
                [(k, x) for k in ks for x in [_diff(ctx, *controls[k], m)] if x is not None] if controls else [])),
            "start": _both(lambda m: {
                "thinking_on": _mean([_val(ctx, f"start+think/{S}/s{seed}/{u}", m) for _, u, seed in ks]),
                "thinking_off": _mean([_val(ctx, f"start/{S}/s{seed}/{u}", m) for _, u, seed in ks]),
                "n_on": sum(_val(ctx, f"start+think/{S}/s{seed}/{u}", m) is not None for _, u, seed in ks),
                "n_off": sum(_val(ctx, f"start/{S}/s{seed}/{u}", m) is not None for _, u, seed in ks)}),
            "responses": {"start+think": _stats_mean(ctx, [f"start+think/{S}/s{seed}/{u}" for _, u, seed in ks]),
                          **{f"{arm}{v}": _stats_mean(ctx, evals(arm)) for arm in K["arms"]},
                          "start (thinking off)": _stats_mean(ctx, [f"start/{S}/s{seed}/{u}" for _, u, seed in ks])}}
    rkl_fkl = _both(lambda m: _summary(_pairs(ctx, keys, run("rkl_sample"), run("fkl"), m)))
    return t, {"per_student": per, "rkl_minus_fkl": rkl_fkl,
               "caps": {"rollout_max_new": K["rollout_max_new"], "max_new": K["max_new"]}}


# ================================================================ small
def _teacher_mean(ctx, s, teachers, u, seed, metric, arm="rkl_sample", against="rl"):
    """Mean over the teachers of value(arm) minus value(against; rl has no teacher), None unless every run is
    finished. against "fkl": the v3 forward-KL run of the same teacher (opd/S/T/T-def/u/s<seed>)."""
    ds = []
    for t in teachers:
        a = f"{_run(arm, s, t, u, seed)}/eval"
        b = f"rl/{tag(s)}/{u}/s{seed}/eval" if against == "rl" else f"opd/{tag(s)}/{tag(t)}/T-def/{u}/s{seed}/eval"
        x, y = _val(ctx, a, metric), _val(ctx, b, metric)
        if x is None or y is None:
            return None
        ds.append(x - y)
    return sum(ds) / len(ds) if ds else None


def small_tests(ctx):
    cfg = ctx.cfg
    Z = cfg["v11"]["small"]
    s, teachers, units = Z["student"], Z["teachers"], cfg["grid"]["units"]
    S = tag(s)
    cells = [(u, seed) for u in units for seed in Z["seeds"]]
    t = {}
    if {"rkl_sample", "rl"} <= set(Z["arms"]):
        for name, (metric, word) in zip(("Z1", "Z2"), METRICS):
            d = [((S, u, seed), x) for u, seed in cells
                 for x in [_teacher_mean(ctx, s, teachers, u, seed, metric)] if x is not None]
            t[name] = {**test_result(d, len(cells), "greater"), "metric": metric,
                       "estimand": f"{word}, {S} student, new seeds: mean over {len(teachers)} teachers of "
                                   "acc(rkl_sample) - acc(rl), per (unit, seed)"}

    def table(seeds):
        out = {"seeds": list(seeds)}
        for metric, _ in METRICS:
            mean_d = [x for u in units for seed in seeds
                      for x in [_teacher_mean(ctx, s, teachers, u, seed, metric)] if x is not None]
            fkl_d = [x for u in units for seed in seeds
                     for x in [_teacher_mean(ctx, s, teachers, u, seed, metric, against="fkl")] if x is not None]
            per = {}
            for te in teachers:
                d = [x for u in units for seed in seeds
                     for x in [_teacher_mean(ctx, s, [te], u, seed, metric)] if x is not None]
                f = [x for u in units for seed in seeds
                     for x in [_teacher_mean(ctx, s, [te], u, seed, metric, against="fkl")] if x is not None]
                per[tag(te)] = {"rkl_minus_rl": _mean(d), "n": len(d), "rkl_minus_fkl": _mean(f), "n_fkl": len(f)}
            out[metric] = {"teacher_mean_rkl_minus_rl": _mean(mean_d), "n": len(mean_d),
                           "teacher_mean_rkl_minus_fkl": _mean(fkl_d), "n_fkl": len(fkl_d), "per_teacher": per}
        return out

    blocks = {x["id"]: x["block"] for x in build_queue(ctx)}
    earlier = [{"run": id, "block": blocks.get(id)} for id in
               (v11_run_id(a) for a in v11_runs(cfg) if a["block"] == "v11-small" and a.get("reuse"))
               if not str(blocks.get(id)).startswith("v11")]
    return t, {"new_seeds": table(Z["seeds"]), "grid_seeds": table(cfg["grid"]["seeds"]),
               "grid_seeds_note": "measured, from the finished v3-v5 runs (rl and forward KL: v3; rkl_sample: v4/v5); "
                                  "the new seeds have no forward-KL run (n_fkl 0)",
               "rl_from_earlier_designs": earlier}


# ================================================================ family
def family_tests(ctx):
    cfg = ctx.cfg
    Q = cfg["v11"]["family"]
    T, units, arms = Q["teacher"], cfg["grid"]["units"], set(Q["arms"])
    students = sorted(Q["students"], key=model_size)
    first, rest = students[:1], students[1:]
    keys = lambda ss: [(s, u, seed) for s in ss for u in units for seed in Q["seeds"]]  # noqa: E731
    run = lambda arm: lambda s, u, seed: _run(arm, s, T, u, seed)  # noqa: E731
    names = lambda ss: " and ".join(tag(s) for s in ss)  # noqa: E731
    t = {}
    for (q1, q3, q5), (metric, word) in zip((("Q1", "Q3", "Q5"), ("Q2", "Q4", "Q6")), METRICS):
        if {"rkl_sample", "rl"} <= arms:
            d = _pairs(ctx, keys(first), run("rkl_sample"), run("rl"), metric)
            t[q1] = {**test_result(d, len(keys(first)), "greater"), "metric": metric,
                     "estimand": f"{word} acc(rkl_sample) - acc(rl), {names(first)} student"}
            if rest:
                d = _pairs(ctx, keys(rest), run("rkl_sample"), run("rl"), metric)
                t[q3] = {**test_result(d, len(keys(rest)), "two-sided"), "metric": metric,
                         "estimand": f"{word} acc(rkl_sample) - acc(rl), {names(rest)} student"}
        if {"fkl", "rl"} <= arms:
            d = _pairs(ctx, keys(students), run("fkl"), run("rl"), metric)
            t[q5] = {**test_result(d, len(keys(students)), "less"), "metric": metric,
                     "estimand": f"{word} acc(fkl) - acc(rl), {names(students)} students"}
    per = {}
    for s in students:
        ks = keys([s])
        per[tag(s)] = {
            "rkl_minus_rl": _both(lambda m: _summary(_pairs(ctx, ks, run("rkl_sample"), run("rl"), m))),
            "fkl_minus_rl": _both(lambda m: _summary(_pairs(ctx, ks, run("fkl"), run("rl"), m))),
            "rkl_minus_fkl": _both(lambda m: _summary(_pairs(ctx, ks, run("rkl_sample"), run("fkl"), m))),
            "start": _both(lambda m: _mean([_val(ctx, f"start/{tag(s)}/s{seed}/{u}", m) for _, u, seed in ks])),
            "rl": _both(lambda m: _mean([_val(ctx, f"{run('rl')(*k)}/eval", m) for k in ks]))}
    rkl_fkl = _both(lambda m: _summary(_pairs(ctx, keys(students), run("rkl_sample"), run("fkl"), m)))
    return t, {"per_student": per, "rkl_minus_fkl": rkl_fkl, "teacher": tag(T)}


# ================================================================ analysis
def analyze(ctx):
    V = ctx.cfg["v11"]
    tests, measured = {}, {}
    for part, f in (("think", think_tests), ("small", small_tests), ("family", family_tests)):
        if not V.get(part):
            continue
        t, m = f(ctx)
        tests.update(t)
        measured[part] = m
    families = {}
    for fam, names in FAMILIES.items():
        names = [k for k in names if k in tests]
        if not names:
            continue
        complete = all(tests[k]["complete"] for k in names)
        adjusted = holm({k: tests[k]["p"] for k in names if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            tests[k]["family"], tests[k]["p_holm"] = fam, adjusted.get(k)
            tests[k]["verdict"] = _verdict(tests[k], fam, complete)
            # measured pair SD and the smallest difference this many pairs detect (power 0.8, Bonferroni share of
            # alpha in the family): the pair SD of the thinking runs is not known before they run
            sd = tests[k].get("sd")
            tests[k]["mde_pp"] = mde(sd, tests[k]["pairs"], alpha=ALPHA / len(names), alternative=(
                "two-sided" if tests[k]["alternative"] == "two-sided" else "greater")) if sd else None
        families[fam] = {"tests": names, "complete": complete, "alpha": ALPHA}
    return {"design": V.get("design"), "tests": tests, "families": families, "measured": measured,
            "note": "differences in pp of the final full-E_u evaluation (acc = last-number, strict_acc = answer-line "
                    "scoring); Holm within each family (alpha 0.05); measured parts have no verdicts"}


# ================================================================ records
def v11_train_runs(ctx):
    """[(arm dict, train id, train task)] for every training run v11 added to the queue (a plain RL run of the small
    block that an earlier design provides is in that design's records)."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    out = []
    for a in v11_runs(ctx.cfg):
        id = v11_run_id(a)
        if tasks[id]["block"].startswith("v11"):
            out.append((dict(a, objective=a.get("objective") or "rl"), id, tasks[id]))
    return out


def records(ctx, path=None):
    """Export runs-grid/analysis/v11-records.jsonl (v6 series: train_batch with training-batch rewards, heldout_eval
    curve points, heldout_eval_full) and verify it."""
    runs = v11_train_runs(ctx)
    R = ctx.cfg["v11"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v11")
    check = check_records(ctx, path, runs=runs, record=R, name="v11")
    return path, rows, check


# ================================================================ report and files
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    pct = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    lines = ["== design v11 (thinking mode with long responses, 0.6B student on new seeds, Qwen2.5 small students)"]
    for fam, info in result["families"].items():
        lines.append(f"-- {fam} (Holm over {len(info['tests'])}, alpha {ALPHA}); "
                     f"{'complete' if info['complete'] else 'not complete'}")
        for k in info["tests"]:
            r = result["tests"][k]
            sf = (r.get("signflip") or {}).get("p")
            lines.append(f"{k:3s} {r['verdict']:<46s} {r['metric']:<10s} {r['alternative']:<16s} "
                         f"estimate {f(r.get('mean'))} SD {g(r.get('sd'))} MDE {g(r.get('mde_pp'))} SE {g(r.get('se'))} "
                         f"p {g(r.get('p'), 4)} "
                         f"Holm {g(r.get('p_holm'), 4)} sign-flip {g(sf, 4)} pairs {r['pairs']}/{r['pairs_expected']}"
                         f"  ({r['estimand']})")
    m = result["measured"] or {}
    pair = lambda e: f"lenient {f(e['acc']['mean'])} strict {f(e['strict_acc']['mean'])} (n {e['acc']['n']})"  # noqa: E731
    if "think" in m:
        for s, e in m["think"]["per_student"].items():
            st = e["start"]
            lines.append(f"-- think {s}: rkl - rl {pair(e['rkl_minus_rl'])}; fkl - rl {pair(e['fkl_minus_rl'])}; "
                         f"rkl - fkl {pair(e['rkl_minus_fkl'])}; thinking off rkl - rl "
                         f"{pair(e['rkl_minus_rl_thinking_off'])}")
            lines.append(f"   start acc thinking on {g(st['acc']['thinking_on'])} / off {g(st['acc']['thinking_off'])} "
                         f"(strict {g(st['strict_acc']['thinking_on'])} / {g(st['strict_acc']['thinking_off'])}; "
                         f"n {st['acc']['n_on']} / {st['acc']['n_off']})")
            lines.append("   responses: " + "; ".join(
                f"{k} thinking cut off {pct(x['think_cut_off'])}, truncated {pct(x['truncated'])}, mean tokens "
                f"{g(x['mean_tokens'], 0)} (n {x['n']})" for k, x in e["responses"].items()))
        lines.append(f"-- think rkl - fkl, all students: {pair(m['think']['rkl_minus_fkl'])}")
    if "small" in m:
        for lab in ("new_seeds", "grid_seeds"):
            e = m["small"][lab]
            lines.append(f"-- small {lab.replace('_', ' ')} {e['seeds']}: teacher-mean rkl - rl lenient "
                         f"{f(e['acc']['teacher_mean_rkl_minus_rl'])} strict "
                         f"{f(e['strict_acc']['teacher_mean_rkl_minus_rl'])} (n {e['acc']['n']}); rkl - fkl lenient "
                         f"{f(e['acc']['teacher_mean_rkl_minus_fkl'])} strict "
                         f"{f(e['strict_acc']['teacher_mean_rkl_minus_fkl'])} (n {e['acc']['n_fkl']})")
            lines.append("   per teacher rkl - rl (lenient / strict): " + "  ".join(
                f"{te} {f(x['rkl_minus_rl'])} / {f(e['strict_acc']['per_teacher'][te]['rkl_minus_rl'])} (n {x['n']})"
                for te, x in e["acc"]["per_teacher"].items()))
        old = m["small"]["rl_from_earlier_designs"]
        blocks = sorted({x["block"] for x in old})
        lines.append(f"-- small: {len(old)} plain RL runs come from earlier designs"
                     + (f" ({', '.join(blocks)})" if blocks else ""))
    if "family" in m:
        for s, e in m["family"]["per_student"].items():
            lines.append(f"-- family {s}: rkl - rl {pair(e['rkl_minus_rl'])}; fkl - rl {pair(e['fkl_minus_rl'])}; "
                         f"rkl - fkl {pair(e['rkl_minus_fkl'])}; start acc {g(e['start']['acc'])}, rl acc "
                         f"{g(e['rl']['acc'])}")
        lines.append(f"-- family rkl - fkl, all students: {pair(m['family']['rkl_minus_fkl'])}")
    if result.get("records"):
        c = result["records"]
        lines.append(f"v11 records: {c['runs']} runs, {c['finished']} finished, {c['curves']} held-out curves, "
                     f"{c['missing']} not finished; {'ok' if c['ok'] else 'PROBLEMS ' + str(len(c['problems']))}")
    return "\n".join(lines)


def write_v11(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v11.json"
    result = analyze(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
