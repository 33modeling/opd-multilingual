"""Design v22: one student for eight languages (docs/v22.md).

Every student run mixes the eight languages: one problem per update, the languages in turn, the same problems, rollout
seeds and response budget in every arm. The arms differ in
  teacher       who scores the student's responses during OPD: the base model, or that model after RLVR (reward: right
                answer line and explanation in the question language) in one of four arrangements with the same number of
                teacher responses per language: joint (one teacher), group (one per related language group), mixed (one
                per unrelated pair, the control for the grouping) and lang (one per language)
  algorithm     GRPO or RLOO (REINFORCE with the mean of the other responses as baseline, no division by the SD)
  architecture  one shared adapter, or one adapter per language group chosen by the question language (hard routing;
                no learned gate). shared16 is one shared adapter with as many trained parameters as the four routed ones.

Tests (configs/prereg-v22.json): J = the last number is right and at least half of the explanation is in the question
language on the same response, mean over the eight languages. Pair = cluster = (student, seed).
"""
from __future__ import annotations

import csv
from pathlib import Path

from .grid import PAIR, build_queue, eval_hours, eval_items, gpus_for, model_size, size_factor, tag, task
from .stats import holm, mde
from .util import read_json, write_json
from .v6 import check_records, export_records
from .v14 import clustered
from .v19 import ALPHA, _f, _mean, record

ARRANGEMENTS = ("base", "joint", "group", "mixed", "lang")
FIELDS = ("joint", "strict_joint", "match", "r", "acc", "strict_acc", "truncated", "tokens")
FAMILIES = {
    "teachers": {"lang-joint": ("J", "opd-lang+rl", "opd-joint+rl"), "group-joint": ("J", "opd-group+rl", "opd-joint+rl"),
                 "group-mixed": ("J", "opd-group+rl", "opd-mixed+rl"), "joint-base": ("J", "opd-joint+rl", "opd-base+rl")},
    "method": {"J": ("J", "opd-lang+rl", "rl"), "protect": ("protect", "opd-lang+rl", "opd-lang")},
    "algorithm": {"from-sft": ("J", "rloo", "rl"), "after-opd": ("J", "opd-lang+rloo", "opd-lang+rl")},
    "architecture": {"routed-shared": ("J", "routed+rl", "opd-lang+rl"),
                     "routed-shared16": ("J", "routed+rl", "shared16+rl")},
    "code": {"kept": ("code", "opd-lang+rl", "start")}}


def languages(V):
    """The eight units in the order of the updates: neighbours belong to different groups."""
    groups = list(V["groups"].values())
    out = [g[k] for k in range(max(map(len, groups))) for g in groups if k < len(g)]
    if len(set(out)) != len(out) or any(not u.startswith("mgsm-") for u in out):
        raise ValueError("v22: a language belongs to exactly one group")
    if sorted(x for g in V["mismatched"].values() for x in g) != sorted(out):
        raise ValueError("v22: the mismatched groups must hold the same languages")
    if any(set(a) & set(b) == set(a) for a in V["mismatched"].values() for b in groups if len(a) > 1):
        raise ValueError("v22: a mismatched group equals or lies inside a related group")
    return out


def teacher_sets(V):
    """{arrangement: {teacher name: units}}; base has no trained teacher."""
    L = languages(V)
    return {"joint": {"all": L}, "group": V["groups"], "mixed": V["mismatched"], "lang": {u[5:]: [u] for u in L}}


def teacher_id(V, arrangement, name, seed):
    return f"v22/teacher-{arrangement}/{tag(V['teacher'])}/{name}/s{seed}"


def run_id(arm, student, seed):
    return f"v22/{arm}/{tag(student)}/s{seed}"


def routes(V, arrangement, seed, units):
    """{unit: training run whose adapter the teacher carries for it}; None for the base teacher."""
    if arrangement == "base":
        return None
    return {u: teacher_id(V, arrangement, n, seed) for n, us in teacher_sets(V)[arrangement].items() for u in us
            if u in units}


def points(V, student, seed):
    """{point: {unit: evaluation id}} over the languages and the English math and code units."""
    L, out = languages(V), {}
    every = [*L, *V["other_units"]]
    out["start"] = {u: f"v22/start/{tag(student)}/s{seed}/{u}" for u in every}
    names = ["rl", "rloo", *(f"opd-{a}{x}" for a in ARRANGEMENTS for x in ("", "+rl")), "opd-lang+rloo",
             "shared16", "shared16+rl"]
    for n in names:
        out[n] = {u: f"{run_id(n, student, seed)}/eval/{u}" for u in every}
    of = {u: g for g, us in V["groups"].items() for u in us}
    for x in ("", "+rl"):
        out["routed" + x] = {u: f"{run_id(f'routed-{of.get(u, V['other_route'])}{x}', student, seed)}/eval/{u}"
                             for u in every}
    return out


def experiment(ctx, existing):
    """New tasks in queue order. existing: every task already in the queue."""
    cfg = ctx.cfg
    V, e = cfg["v22"], cfg["estimates_hours"]
    T, L, every = V["teacher"], languages(V), int(V["record"]["snapshot_every"])
    n, per_t, per_s = int(cfg["train"]["rl"]["samples"]), int(V["teacher_updates_per_language"]), \
        int(V["student_updates_per_language"])
    if n != int(cfg["train"]["opd"]["samples"]):
        raise ValueError("v22: OPD and RLVR need the same number of responses per update")
    by, out = {t["id"]: t for t in existing}, []

    def add(id, block, kind, deps, hours, gpus=1, **params):
        if id in by:
            raise ValueError(f"v22: {id} is already in the queue")
        for d in deps:
            if d not in by:
                raise ValueError(f"v22: {id} needs {d}, which is not in the queue")
        by[id] = task(id, block, kind, deps=deps, hours=hours, gpus=gpus, **params)
        out.append(by[id])
        return id

    def limits(u, teacher=False):
        return int(V["eval"]["teacher_limit" if teacher else "language_limit" if u in L else "other_limit"])

    def evaluate(id, block, m, u, dep, **params):
        teacher = params.get("role") == "teacher"
        k = limits(u, teacher)
        add(id, block, "eval", [dep] if dep else [], eval_hours(cfg, m, u, cfg["eval"]["samples"], eval_items(ctx, u, k)),
            unit=u, samples=cfg["eval"]["samples"], limit=k, **({"language": True} if u in L else {}), **params)

    def rl_h(m, updates):
        return e["rl_128"] * size_factor(cfg, m) * updates / 128

    def mix(units, per):
        return {"unit": units[0], "units": list(units), "updates": per * len(units), "rollout_budget": per * len(units) * n}

    for u in L:   # the teacher before any training
        evaluate(f"v22/teacher-base/{tag(T)}/{u}", "v22-start", T, u, None, teacher=T, role="teacher", condition="T-def")
    for seed in V["seeds"]:
        for arrangement, teachers in teacher_sets(V).items():
            for name, units in teachers.items():
                units = [u for u in L if u in units]
                id = teacher_id(V, arrangement, name, seed)
                add(id, "v22-teacher", "train", [], rl_h(T, per_t * len(units)), gpus_for(cfg, T), plan="rl", student=T,
                    teacher=None, condition=None, seed=seed, start=None, from_base=True, reward="strict+lang",
                    language_id=True, snapshot_every=every, **mix(units, per_t),
                    **({"rollout_budget_per_unit": per_t * n} if len(units) > 1 else {}))
                for u in units:
                    evaluate(f"{id}/eval/{u}", "v22-teacher", T, u, id, teacher=T, role="teacher", condition="T-def",
                             teacher_adapter=id)

    for s in V["students"]:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v22: teacher {T} is not larger than {s}")
        for seed in V["seeds"]:
            h, P = f"handoff/{tag(s)}/s{seed}", points(V, s, seed)
            if h not in by:
                raise ValueError(f"v22: {h} is not in the queue")
            for u, id in P["start"].items():
                evaluate(id, "v22-start", s, u, h, student=s, adapter=h)

            def train(arm, block, start, units, *, teacher=None, first=None, evals=None, shape=None, advantage=None):
                id, m = run_id(arm, s, seed), mix(units, per_s)
                shape = shape or {}
                deps, hours, more = [start], rl_h(s, m["updates"]), {}
                if first:
                    more.update(cycle_offset=1, relay={"stage": 2, "first": first, "second": "rl"})
                if advantage:
                    more["advantage"] = advantage
                if teacher:
                    route = routes(V, teacher, seed, units)
                    hours = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) \
                        * m["updates"] / 128
                    more["objective"] = "rkl_sample"
                    if route:
                        more["teacher_routes"] = route
                        deps += sorted(set(route.values()))
                add(id, block, "train", deps, hours, gpus_for(cfg, s, T if teacher else None),
                    plan="opd" if teacher else "rl", student=s, teacher=T if teacher else None,
                    condition="T-def" if teacher else None, seed=seed, start=start, snapshot_every=every, record_cost=True,
                    **shape, **more, **m)
                for u in evals or P["start"]:
                    evaluate(f"{id}/eval/{u}", block, s, u, id, student=s, adapter=id, **shape)
                return id

            train("rl", "v22-algorithm", h, L)
            train("rloo", "v22-algorithm", h, L, advantage="rloo")
            for a in ARRANGEMENTS:
                first = train(f"opd-{a}", "v22-opd", h, L, teacher=a)
                train(f"opd-{a}+rl", "v22-opd", first, L, first="rkl_sample")
                if a == "lang":
                    train("opd-lang+rloo", "v22-algorithm", first, L, first="rkl_sample", advantage="rloo")
            for g, us in V["groups"].items():
                units = [u for u in L if u in us]
                evals = [*units, *(V["other_units"] if g == V["other_route"] else [])]
                first = train(f"routed-{g}", "v22-adapters", h, units, teacher="lang", evals=evals)
                train(f"routed-{g}+rl", "v22-adapters", first, units, first="rkl_sample", evals=evals)
            wide = {"lora": V["shared_lora"], "frozen": h}
            first = train("shared16", "v22-adapters", h, L, teacher="lang", shape=wide)
            train("shared16+rl", "v22-adapters", first, L, first="rkl_sample", shape=wide)
    return out


def mixed_steps(cfg, p, orders, updates, method):
    """One problem per update, the units in turn; each unit goes through its own second-stage order."""
    from .grid import rl_candidates
    units, offset, steps = p["units"], int(p.get("cycle_offset") or 0), []
    for k in range(updates):
        u, i = units[k % len(units)], k // len(units)
        order = orders[u]
        step = {"method": method, "item": order[i % len(order)], "unit": u, "cycle": offset + i // len(order),
                "condition": p.get("condition") or "T-def"}
        if method == "rl":
            step["candidates"] = rl_candidates(cfg, order, i)
        steps.append(step)
    return steps


# ================================================================ analysis
def cells(V):
    return [(s, seed) for s in V["students"] for seed in V["seeds"]]


def value(ctx, evals, units, field):
    """Mean over the units, None unless every evaluation is there."""
    xs = [(record(ctx, evals[u]) or {}).get(field) for u in units]
    return None if any(x is None for x in xs) else sum(xs) / len(xs)


def contrast(ctx, V, kind, a, b, units=None):
    out = []
    for s, seed in cells(V):
        P = points(V, s, seed)
        us = units or (V["code_units"] if kind == "code" else languages(V))
        field = {"code": "acc", "protect": "r"}.get(kind, "joint")
        need = [a, b] + (["rl", "start"] if kind == "protect" else [])
        v = [value(ctx, P[x], us, field) for x in need]
        if all(x is not None for x in v):
            out.append(((tag(s), "mix", seed), v[0] - v[1] - (v[2] - v[3] if kind == "protect" else 0.)))
    return out


def analyze(ctx):
    V = ctx.cfg["v22"]
    L, n = languages(V), len(cells(V))
    tests, families, measured = {}, {}, {}
    for fam, members in FAMILIES.items():
        kind = "noninf" if fam == "code" else "two-sided"
        for k, (what, a, b) in members.items():
            text = {"J": f"J({a}) - J({b})", "protect": f"[r({a}) - r({b})] - [r(rl) - r(start)]",
                    "code": f"test pass rate({a}) - ({b}) > -{V['code_margin_pp']:g} pp, mean of {', '.join(V['code_units'])}"}
            tests[f"{fam}/{k}"] = dict(clustered(contrast(ctx, V, what, a, b), n, kind,
                                                 float(V["code_margin_pp"]) if fam == "code" else None,
                                                 V.get("signflip") or {}), family=fam, estimand=text[what])
        ids = [f"{fam}/{k}" for k in members]
        complete = all(tests[i]["complete"] for i in ids)
        adjusted = holm({i: tests[i]["p"] for i in ids if tests[i]["p"] is not None}) if complete else {}
        for i in ids:
            t = tests[i]
            t["p_holm"] = adjusted.get(i)
            sig = t["p_holm"] is not None and t["p_holm"] < ALPHA
            t["verdict"] = (f"incomplete ({t['pairs']}/{n} pairs; no verdict until the {fam} family is complete)"
                            if not complete else "no test" if t["p_holm"] is None else
                            ("kept within the margin" if sig else "not shown to be kept") if fam == "code" else
                            ("higher" if t["mean"] > 0 else "lower") if sig else "no difference shown")
            t["mde"] = mde(t["sd"], t["clusters"], alpha=ALPHA / len(ids),
                           alternative="greater" if fam == "code" else "two-sided") \
                if t.get("sd") and t["clusters"] > 1 else None
        families[fam] = {"tests": ids, "complete": complete, "alpha": ALPHA, "holm": len(ids)}
    rows = []
    for s, seed in cells(V):
        for p, evals in points(V, s, seed).items():
            for u, id in evals.items():
                x = record(ctx, id)
                if x is not None:
                    rows.append({"student": tag(s), "seed": seed, "point": p, "unit": u,
                                 **{f: x.get(f) if u in L or f in ("acc", "strict_acc", "truncated", "tokens") else None
                                    for f in FIELDS}})
    of = {}
    for x in rows:
        of.setdefault((x["student"], x["point"], x["unit"]), []).append(x)
    for s in dict.fromkeys(tag(s) for s in V["students"]):
        measured[s] = {p: {u: {"evaluations": len(of.get((s, p, u), [])),
                               **{f: _mean([x[f] for x in of.get((s, p, u), [])]) for f in FIELDS}}
                           for u in [*L, *V["other_units"]]} for p in points(V, V["students"][0], V["seeds"][0])}
    teachers = {"base": {u: record(ctx, f"v22/teacher-base/{tag(V['teacher'])}/{u}") for u in L}}
    for a in ARRANGEMENTS[1:]:
        teachers[a] = {}
        for u in L:
            xs = [record(ctx, f"{routes(V, a, seed, [u])[u]}/eval/{u}") for seed in V["seeds"]]
            xs = [x for x in xs if x]
            teachers[a][u] = {"evaluations": len(xs), **{f: _mean([x.get(f) for x in xs]) for f in FIELDS}} if xs else None
    by_group = {g: {k: _mean([d for _, d in contrast(ctx, V, "J", a, b, us)]) for k, (_, a, b) in FAMILIES["teachers"].items()}
                for g, us in V["groups"].items()}
    return {"design": V["design"], "tests": tests, "families": families, "measured": measured, "teachers": teachers,
            "teacher_contrasts_by_group": by_group, "rows": rows,
            "note": "pp; J (joint) = last number right and r >= 0.5 on the same response, mean over the eight languages; "
                    "test pass rate for code; pair = cluster = (student, seed)"}


# ================================================================ records
def train_runs(ctx):
    out = []
    for t in build_queue(ctx):
        if t["block"].startswith("v22-") and t["kind"] == "train":
            p = t["params"]
            out.append(({"block": t["block"], "method": p["plan"], "objective": p.get("objective"),
                         "variant": "+" + t["id"].split("/")[1], "student": p["student"], "teacher": p["teacher"],
                         "unit": "+".join(p["units"]), "seed": p["seed"]}, t["id"], t))
    return out


def records(ctx, path=None):
    """Export runs-grid/analysis/v22-records.jsonl and check every finished run: updates, kept adapters, start, budget,
    the languages in turn, and for OPD the teacher adapter used for each language."""
    R = {"curve_items": 64, "curve_samples": 4, **(ctx.cfg.get("v6") or {}).get("record", {}), **ctx.cfg["v22"]["record"]}
    runs = train_runs(ctx)
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v22")
    check = check_records(ctx, path, runs=runs, record=R, name="v22")
    problems = check["problems"]
    from .util import read_jsonl
    for _, id, t in runs:
        c = ctx.complete(id)
        if c is None:
            continue
        p, plan = t["params"], read_json(ctx.runs / PAIR / id / "plan.json")
        begun = (plan.get("start") or plan.get("frozen") or {}).get("task")
        if begun != p["start"]:
            problems.append(f"{id}: started from {begun}, registered {p['start']}")
        if plan["rollout_budget"] != p["rollout_budget"] or c["responses"] > p["rollout_budget"]:
            problems.append(f"{id}: {c['responses']} responses, budget {plan['rollout_budget']}, registered {p['rollout_budget']}")
        ups = read_jsonl(ctx.runs / PAIR / id / "updates.jsonl")
        at = [r["step"] for r in ups]
        if at != sorted(set(at)) or any(r["unit"] != p["units"][r["step"] % len(p["units"])] for r in ups):
            problems.append(f"{id}: the languages of the updates are not in turn")
        each = p.get("rollout_budget_per_unit")
        if plan.get("rollout_budget_per_unit") != each:
            problems.append(f"{id}: responses per language {plan.get('rollout_budget_per_unit')}, registered {each}")
        elif each:
            got = {u: sum(r["responses"] for r in ups if r["unit"] == u) for u in p["units"]}
            if set(got.values()) != {each}:
                problems.append(f"{id}: responses per language {got}, registered {each} each")
        elif at != list(range(len(ups))):
            problems.append(f"{id}: updates were passed over")
        used = {r["unit"]: r.get("teacher_adapter") for r in ups}
        want = p.get("teacher_routes") or {}
        if p["plan"] == "opd" and any(a != want.get(u) for u, a in used.items()):
            problems.append(f"{id}: a language was scored by another teacher than registered")
    check["ok"] = not problems
    return path, rows, check


def report(result):
    out = ["== design v22 (one student, eight languages: teachers, policy gradient, adapters): configs/prereg-v22.json"]
    for fam, F in result["families"].items():
        out.append(f"family {fam} (Holm {F['holm']}; {'complete' if F['complete'] else 'incomplete'})")
        for k in F["tests"]:
            t = result["tests"][k]
            out.append(f"  {k} {t['estimand']}: mean {_f(t['mean'])} se {_f(t['se'])} pairs {t['pairs']}/"
                       f"{t['pairs_expected']} p {_f(t['p'], 4)} Holm {_f(t['p_holm'], 4)} mde {_f(t['mde'])} -> {t['verdict']}")
    out.append("teacher contrasts in J by language group (measured only)")
    for g, m in result["teacher_contrasts_by_group"].items():
        out.append(f"  {g}: " + "  ".join(f"{k} {_f(v)}" for k, v in m.items()))
    out.append("teachers themselves (J / r / acc)")
    for a, m in result["teachers"].items():
        out.append(f"  {a}: " + "  ".join(f"{u[5:]} {_f((x or {}).get('joint'))}/{_f((x or {}).get('r'))}/"
                                          f"{_f((x or {}).get('acc'))}" for u, x in m.items()))
    for s, P in result["measured"].items():
        out.append(f"student {s} (J / r by language; acc on English math and code; evaluations in brackets)")
        for p, m in P.items():
            n = sum(x["evaluations"] for x in m.values())
            out.append(f"  {p:14s} [{n}] " + "  ".join(
                f"{u[5:]} {_f(x['joint'])}/{_f(x['r'])}" if u.startswith("mgsm-") else f"{u} {_f(x['acc'])}" for u, x in m.items()))
    return "\n".join(out)


def write_v22(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v22.json"
    result = analyze(ctx)
    _, _, result["records"] = records(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = result.pop("rows")
    with open(out.with_name("v22-scores.csv"), "w", newline="") as handle:
        w = csv.DictWriter(handle, ["student", "seed", "point", "unit", *FIELDS])
        w.writeheader()
        w.writerows(rows)
    write_json(out, result)
    return out, result
