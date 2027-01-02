"""Registered tests of the size grid (docs/DESIGN-v3-size-grid-2026-11-29.md §6), all two-sided.

  cells  per OPD cell (student S, teacher T, T-def): D = Acc(OPD) - Acc(RL) of the same student, unit and seed
         (9 units x 4 seeds = 36 pairs), paired t; plus mean accuracies of OPD, RL and the handoff start.
  Q1     D ~ log S + log(T / S), random intercepts for unit and for student x unit x seed (the D of all teachers of
         one student, unit and seed share one RL run and one start) (REML); test: the log S coefficient, t with
         df = students - 2 (log S varies only between the 5 students).
  Q2     Acc(OPD, T-def) ~ log T + student (fixed effects), random intercepts for unit and student x unit x seed
         (shared start); students with at least two teachers (0.6B-8B; 14B has one); test: the log T
         coefficient (one slope pooled over the students; per-student slopes recorded).
  Q3     Acc(OPD, T-en) - Acc(OPD, T-def) with the T-en teacher, per student, unit (de, ja, bn) and seed;
         ~ log S with random intercepts for unit and student x seed (shared start); test: the log S coefficient, t
         with df = students - 2. The mean difference per
         student (paired t) is recorded.
  Holm over the three test p values (Q1, Q2, Q3). Accuracy in percentage points; primary metric lenient pass@1,
  secondary (recorded, no correction) strict pass@1 and lenient pass@16 (128 items x 16 samples).
"""
from __future__ import annotations

import math

from .grid import build_queue, opd_cells, tag
from .stats import holm, mixed_model, paired_t, t_sf
from .util import model_size, write_json


def _metric(complete, metric):
    if complete is None:
        return None
    if metric in complete:
        return complete[metric]
    return complete.get("combined", {}).get(metric)


def collect(ctx, metric="acc"):
    """{(method, S, T, condition, unit, seed): value in pp} from the finished evaluations."""
    passk = metric.startswith("lenient_pass@")
    tasks = build_queue(ctx)
    trains = {t["id"]: t["params"] for t in tasks if t["kind"] == "train"}
    out = {}
    for t in tasks:
        if t["kind"] != "eval" or t["id"].startswith("start/") or t["id"].endswith("/passk") != passk:
            continue
        if t["block"].startswith(("v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")):   # design v4-v14 arms: opdgrid.v4-v14, not the v3 Q1-Q3
            continue
        value = _metric(ctx.complete(t["id"]), metric)
        p = trains.get(t["params"]["adapter"])
        if value is None or p is None:
            continue
        out[(p["plan"], p["student"], p.get("teacher"), p.get("condition"), p["unit"], p["seed"])] = 100 * value
    return out


def start_acc(ctx):
    out = {}
    for t in build_queue(ctx):
        if t["id"].startswith("start/") and not t["block"].startswith(("v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")):   # new-seed / new-unit starts: opdgrid.v6-v14
            c = ctx.complete(t["id"])
            if c is not None:
                p = t["params"]
                out[(p["student"], p["unit"], int(t["id"].split("/")[2][1:]))] = 100 * c["acc"]
    return out


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def cell_table(ctx, values):
    g = ctx.cfg["grid"]
    start = start_acc(ctx)
    rows = []
    for s, t, cond, units in opd_cells(ctx.cfg):
        pairs, opd, rl, st = [], [], [], []
        for u in units:
            for seed in g["seeds"]:
                a = values.get(("opd", s, t, cond, u, seed))
                b = values.get(("rl", s, None, None, u, seed))
                if a is not None:
                    opd.append(a)
                if b is not None:
                    rl.append(b)
                if (s, u, seed) in start:
                    st.append(start[(s, u, seed)])
                if a is not None and b is not None:
                    pairs.append(a - b)
        rows.append({"student": tag(s), "teacher": tag(t), "condition": cond, "pairs": len(pairs),
                     "opd": _mean(opd), "rl": _mean(rl), "start": _mean(st),
                     "D": _mean(pairs), "test": paired_t(pairs, "two-sided") if len(pairs) >= 2 else None})
    return rows


def between_student_p(effect, students):
    """Two-sided p of a coefficient that varies only between students (log S): t with df = students - 2, since
    the 5 student sizes are the units of replication for it (the normal p of the mixed model is kept as well)."""
    df = students - 2
    if df < 1 or not effect.get("se"):
        return None
    t = effect["beta"] / effect["se"]
    return min(1., 2 * t_sf(abs(t), df))


def q1(ctx, values):
    y, ls, lr, units, seeds = [], [], [], [], []
    for s, t, cond, cell_units in opd_cells(ctx.cfg):
        if cond != "T-def":
            continue
        for u in cell_units:
            for seed in ctx.cfg["grid"]["seeds"]:
                a, b = values.get(("opd", s, t, cond, u, seed)), values.get(("rl", s, None, None, u, seed))
                if a is None or b is None:
                    continue
                y.append(a - b)
                ls.append(math.log(model_size(s)))
                lr.append(math.log(model_size(t) / model_size(s)))
                units.append(u)
                seeds.append(f"{tag(s)}|{u}|{seed}")   # D of every teacher of one student, unit and seed shares
                                                         # one RL run and one handoff start: one random intercept
    if len(set(ls)) < 2 or len(y) < 6:
        return {"status": "insufficient", "n": len(y)}
    fit = mixed_model(y, {"log_student": ls, "log_teacher_over_student": lr}, units, seeds)
    effect = fit["effects"]["log_student"]
    return {"status": "fitted", "fit": fit, "p": between_student_p(effect, len(set(ls))),
            "p_normal": effect["p_two_sided_normal"], "estimate": effect["beta"], "students": len(set(ls)),
            "groups": "unit + student x unit x seed"}


def q2(ctx, values):
    g = ctx.cfg["grid"]
    students = [s for s in g["students"] if sum(model_size(t) > model_size(s) for t in g["teachers"]) >= 2]
    y, lt, units, seeds, who = [], [], [], [], []
    for s, t, cond, cell_units in opd_cells(ctx.cfg):
        if cond != "T-def" or s not in students:
            continue
        for u in cell_units:
            for seed in g["seeds"]:
                a = values.get(("opd", s, t, cond, u, seed))
                if a is not None:
                    y.append(a)
                    lt.append(math.log(model_size(t)))
                    units.append(u)
                    seeds.append(f"{tag(s)}|{u}|{seed}")   # the teachers of one student, unit and seed share a start
                    who.append(s)
    present = sorted(set(who), key=model_size)
    if len(y) < 6 or len(set(lt)) < 2:
        return {"status": "insufficient", "n": len(y)}
    columns = {"log_teacher": lt}
    for s in present[1:]:
        columns[f"student_{tag(s)}"] = [float(w == s) for w in who]
    fit = mixed_model(y, columns, units, seeds)
    per_student = {}
    for s in present:
        idx = [k for k, w in enumerate(who) if w == s]
        if len({lt[k] for k in idx}) >= 2:
            per_student[tag(s)] = mixed_model([y[k] for k in idx], {"log_teacher": [lt[k] for k in idx]},
                                              [units[k] for k in idx], [seeds[k] for k in idx])["effects"]["log_teacher"]
    return {"status": "fitted", "fit": fit, "per_student": per_student, "groups": "unit + student x unit x seed",
            "p": fit["effects"]["log_teacher"]["p_two_sided_normal"], "estimate": fit["effects"]["log_teacher"]["beta"]}


def q3(ctx, values):
    g = ctx.cfg["grid"]
    if not g.get("t_en"):
        return {"status": "not configured"}
    t = g["t_en"]["teacher"]
    y, ls, units, seeds, per_student = [], [], [], [], {}
    for s in g["students"]:
        if model_size(t) <= model_size(s):
            continue
        diffs = []
        for u in g["t_en"]["units"]:
            for seed in g["seeds"]:
                a, b = values.get(("opd", s, t, "T-en", u, seed)), values.get(("opd", s, t, "T-def", u, seed))
                if a is None or b is None:
                    continue
                diffs.append(a - b)
                y.append(a - b)
                ls.append(math.log(model_size(s)))
                units.append(u)
                seeds.append(f"{tag(s)}|{seed}")   # the units of one student and seed share a handoff start
        per_student[tag(s)] = {"pairs": len(diffs), "mean": _mean(diffs),
                               "test": paired_t(diffs, "two-sided") if len(diffs) >= 2 else None}
    if len(set(ls)) < 2 or len(y) < 6:
        return {"status": "insufficient", "n": len(y), "per_student": per_student}
    fit = mixed_model(y, {"log_student": ls}, units, seeds)
    effect = fit["effects"]["log_student"]
    return {"status": "fitted", "fit": fit, "per_student": per_student, "groups": "unit + student x seed",
            "p": between_student_p(effect, len(set(ls))), "p_normal": effect["p_two_sided_normal"],
            "estimate": effect["beta"], "students": len(set(ls))}


def primary_tests(ctx, values):
    """Q1, Q2, Q3 and the Holm correction over their p values (only once all three are fitted)."""
    out = {"Q1": q1(ctx, values), "Q2": q2(ctx, values), "Q3": q3(ctx, values)}
    names = [k for k in ("Q1", "Q2", "Q3") if out[k].get("p") is not None]
    if len(names) == 3:
        adjusted = holm({k: out[k]["p"] for k in names})
        for k in names:
            out[k]["p_holm"] = adjusted[k]
    else:
        out["holm"] = "waits for all three tests"
    return out


def analyze(ctx):
    a = ctx.cfg.get("analysis", {})
    out = {"primary_metric": a.get("metric", "acc")}
    values = collect(ctx, out["primary_metric"])
    out["cells"] = cell_table(ctx, values)
    out.update(primary_tests(ctx, values))
    out["secondary"] = {}
    for metric in a.get("secondary", []):
        v = collect(ctx, metric)
        out["secondary"][metric] = {"cells": cell_table(ctx, v), "Q1": q1(ctx, v), "Q2": q2(ctx, v), "Q3": q3(ctx, v)}
    out["records"] = run_records(ctx)
    return out


def run_records(ctx):
    """Per method and student: rollout truncation, updates made, responses used (equal budget check)."""
    out = {}
    for t in build_queue(ctx):
        if t["kind"] != "train" or t["block"] == "handoff" or t["block"].startswith(("v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")):   # v9-v14: opdgrid.v9-v14 records
            continue
        c = ctx.complete(t["id"])
        if c is None:
            continue
        p = t["params"]
        key = f"{p['plan']}/{tag(p['student'])}"
        r = out.setdefault(key, {"runs": 0, "updates": [], "responses": [], "truncation": []})
        r["runs"] += 1
        r["updates"].append(c["updates"])
        r["responses"].append(c.get("responses"))
        r["truncation"].append(c["records"].get("rollout_truncation_rate"))
    return {k: {"runs": v["runs"], "mean_updates": _mean(v["updates"]), "mean_responses": _mean(v["responses"]),
                "mean_rollout_truncation": _mean(v["truncation"])} for k, v in out.items()}


def write_analysis(ctx, path=None):
    result = analyze(ctx)
    path = path or (ctx.runs / "analysis" / "grid.json")
    write_json(path, result)
    return path, result
