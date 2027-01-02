"""Registered analysis of design v5 (docs/DESIGN-v5-reverse-kl-all-cells-2026-12-01.md): the sampled-token reverse KL
(rkl_sample) in every T-def cell of the size grid (13 new cells + the 2 cells of design v4), against the v3 RL run
of the same student, unit and seed (equal budget of 512 responses) and the v3 forward-KL OPD run of the same cell.

Values: lenient pass@1 in pp per (student, teacher, unit, seed); strict pass@1 is the secondary metric (same tables).
D_r = rkl_sample - rl.

  E1  equivalence of rkl_sample and RL over all 15 cells: two one-sided tests (TOST), margin 1.0 pp, on the 180
      student x unit x seed means of D_r (the teachers of one student, unit and seed share one RL run and one start,
      so they are averaged first). p(E1) = the larger of the two one-sided p values.
  E2  D_r ~ log S + log(T / S), random intercepts for unit and student x unit x seed (as v3 Q1); two-sided test of
      the log S coefficient, t with df = students - 2.
  E3  Acc(rkl_sample) ~ log T + student fixed effects, same random intercepts (as v3 Q2); two-sided.
  Holm over E1, E2, E3 at 0.05. Verdicts only when every pair is present.
Reported without verdicts: per cell D_r (two-sided paired t and TOST p), rkl_sample - fkl, rkl_sample - start; the
sign-flip test on the 20 student x seed cluster means of D_r (exact over 2^20 sign patterns, sensitivity for E1).
"""
from __future__ import annotations

from pathlib import Path

from .analysis import between_student_p, q1, q2
from .grid import build_queue, opd_cells, tag
from .stats import holm, noninferiority, paired_t
from .util import write_json
from .v4 import arm_of

ALPHA = 0.05
ARMS = ("start", "fkl", "rl", "rkl_sample")


def cells(cfg):
    return [(s, t) for s, t, cond, _ in opd_cells(cfg) if cond == "T-def"]


def collect(ctx, metric="acc"):
    """{(arm, student, teacher or None, unit, seed): value in pp} for start, fkl, rl, rkl_sample (full model names)."""
    tasks = build_queue(ctx)
    trains = {t["id"]: t["params"] for t in tasks if t["kind"] == "train"}
    out = {}
    for t in tasks:
        if t["block"].startswith(("v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")):   # design v6-v14 tasks are read by opdgrid.v6-v14 only
            continue
        arm = arm_of(t, trains)
        if arm not in ARMS:
            continue
        done = ctx.complete(t["id"])
        if done is None:
            continue
        v = done.get(metric, done.get("combined", {}).get(metric))
        if v is None:
            continue
        p = t["params"]
        if arm == "start":
            seed, teacher = int(t["id"].split("/")[2][1:]), None
        else:
            tp = trains[p["adapter"]]
            seed, teacher = int(tp["seed"]), (tp.get("teacher") if tp["plan"] == "opd" else None)
        out[(arm, p["student"], teacher, p["unit"], seed)] = 100 * v
    return out


def tost(diffs, margin):
    lower = noninferiority(diffs, margin)                              # H1: mean > -margin
    upper = paired_t([d - margin for d in diffs], "less")              # H1: mean < +margin
    p = max(lower["p"], upper["p"]) if lower["p"] is not None and upper["p"] is not None else None
    n = len(diffs)
    mean = sum(diffs) / n if n else None
    return {"n": n, "mean": mean, "se": lower.get("se"), "margin": margin, "p_lower": lower["p"],
            "p_upper": upper["p"], "p": p}


def signflip(cluster_means):
    """Exact two-sided sign-flip test of mean zero over the cluster means (sensitivity, reported only)."""
    import numpy as np
    m = np.asarray(list(cluster_means), float)
    if len(m) < 2:
        return None
    obs = abs(m.mean())
    k = len(m)
    codes = np.arange(2 ** k, dtype=np.int64)[:, None]
    signs = 1 - 2 * ((codes >> np.arange(k)) & 1)                     # every sign pattern, 2^k x k
    stats = np.abs(signs @ m) / k
    return {"clusters": k, "mean": float(m.mean()), "p": float(np.mean(stats >= obs - 1e-12))}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def analyze(ctx, metric="acc"):
    cfg = ctx.cfg
    g, v5 = cfg["grid"], cfg["v5"]
    margin = float(v5.get("margin_pp", 1.0))
    values = collect(ctx, metric)
    cl = cells(cfg)
    units, seeds = g["units"], g["seeds"]
    expected = len(cl) * len(units) * len(seeds)
    rows, n_pairs = [], 0
    for s, t in cl:
        dr, df, ds = [], [], []
        for u in units:
            for seed in seeds:
                rk = values.get(("rkl_sample", s, t, u, seed))
                rl = values.get(("rl", s, None, u, seed))
                fk = values.get(("fkl", s, t, u, seed))
                st = values.get(("start", s, None, u, seed))
                if rk is not None and rl is not None:
                    dr.append(rk - rl)
                if rk is not None and fk is not None:
                    df.append(rk - fk)
                if rk is not None and st is not None:
                    ds.append(rk - st)
        n_pairs += len(dr)
        mean_of = lambda arm, teacher: _mean([values.get((arm, s, teacher, u, seed)) for u in units for seed in seeds])  # noqa: E731
        rows.append({"student": tag(s), "teacher": tag(t), "new": [s, t] in [list(c) for c in v5["cells"]],
                     "pairs": len(dr), "start": mean_of("start", None), "fkl": mean_of("fkl", t),
                     "rl": mean_of("rl", None), "rkl_sample": mean_of("rkl_sample", t),
                     "D_r": paired_t(dr, "two-sided") if len(dr) >= 2 else None,
                     "tost": tost(dr, margin) if len(dr) >= 2 else None,
                     "rkl_minus_fkl": paired_t(df, "two-sided") if len(df) >= 2 else None,
                     "rkl_minus_start": _mean(ds)})
    for r in rows:
        for k in ("D_r", "rkl_minus_fkl"):
            if r[k]:
                r[k] = {x: r[k].get(x) for x in ("n", "mean", "se", "p", "positive", "negative")}
    complete = n_pairs == expected
    # E1: student x unit x seed means of D_r over that student's teachers
    groups = {}
    for s, t in cl:
        for u in units:
            for seed in seeds:
                rk, rl = values.get(("rkl_sample", s, t, u, seed)), values.get(("rl", s, None, u, seed))
                if rk is not None and rl is not None:
                    groups.setdefault((s, u, seed), []).append(rk - rl)
    means = {k: sum(v) / len(v) for k, v in groups.items()}
    e1 = tost(list(means.values()), margin) if len(means) >= 2 else {"n": len(means), "p": None}
    clusters = {}
    for (s, u, seed), m in means.items():
        clusters.setdefault((s, seed), []).append(m)
    e1["signflip"] = signflip([sum(v) / len(v) for v in clusters.values()]) if len(clusters) <= 20 else None
    # E2, E3: the v3 Q1 / Q2 models with rkl_sample in place of forward-KL OPD
    v = {}
    for (arm, s, t, u, seed), x in values.items():
        if arm == "rkl_sample":
            v[("opd", s, t, "T-def", u, seed)] = x
        elif arm == "rl":
            v[("rl", s, None, None, u, seed)] = x
    e2, e3 = q1(ctx, v), q2(ctx, v)
    e2 = {**{k: e2.get(k) for k in ("status", "p", "p_normal", "estimate", "students")},
          "n": (e2.get("fit") or {}).get("n", e2.get("n")),
          "se": (e2.get("fit") or {}).get("effects", {}).get("log_student", {}).get("se")}
    e3 = {**{k: e3.get(k) for k in ("status", "p", "estimate")}, "n": (e3.get("fit") or {}).get("n", e3.get("n")),
          "se": (e3.get("fit") or {}).get("effects", {}).get("log_teacher", {}).get("se")}
    tests = {"E1": e1, "E2": e2, "E3": e3}
    adjusted = holm({k: r["p"] for k, r in tests.items() if r.get("p") is not None}) if complete else {}
    for k, r in tests.items():
        r["p_holm"] = adjusted.get(k)
        if not complete:
            r["verdict"] = f"partial ({n_pairs}/{expected} pairs; no verdict)"
        elif r["p_holm"] is None:
            r["verdict"] = "no test"
        elif k == "E1":
            r["verdict"] = "equivalent within margin" if r["p_holm"] < ALPHA else "equivalence not shown"
        else:
            r["verdict"] = "slope differs from 0" if r["p_holm"] < ALPHA else "no slope shown"
    return {"design": v5.get("design"), "metric": metric, "margin_pp": margin, "pairs": n_pairs,
            "pairs_expected": expected, "complete": complete, "tests": tests, "cells": rows,
            "note": "E1 TOST margin on student x unit x seed means; E2/E3 as v3 Q1/Q2; Holm over E1-E3"}


def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = [f"== design v5 ({result['metric']}; {result['pairs']}/{result['pairs_expected']} pairs; "
             f"equivalence margin {result['margin_pp']} pp)"]
    for k, r in result["tests"].items():
        extra = ""
        if k == "E1" and r.get("signflip"):
            extra = f"  sign-flip p {g(r['signflip']['p'], 4)} ({r['signflip']['clusters']} clusters)"
        est = r.get("mean", r.get("estimate"))
        lines.append(f"{k:3s} {r['verdict']:<36s} estimate {f(est)}pp  SE {g(r.get('se'))}  p {g(r.get('p'), 4)}  "
                     f"Holm {g(r.get('p_holm'), 4)}  n {r.get('n')}{extra}")
    lines.append("-- per cell (pp): start  fkl  rl  rkl_sample | D_r = rkl - rl (two-sided p, TOST p) | rkl - fkl")
    for r in result["cells"]:
        d, t, h = r["D_r"] or {}, r["tost"] or {}, r["rkl_minus_fkl"] or {}
        lines.append(f"{r['student']:>5s} x {r['teacher']:<8s}{'*' if r['new'] else ' '} {g(r['start'], 1):>5s} "
                     f"{g(r['fkl'], 1):>5s} {g(r['rl'], 1):>5s} {g(r['rkl_sample'], 1):>5s} | "
                     f"{f(d.get('mean')):>6s} (p {g(d.get('p'), 3)}, TOST {g(t.get('p'), 3)}) | "
                     f"{f(h.get('mean')):>6s}  n {r['pairs']}")
    lines.append("   * new in v5; the other cells are the v4 objective arms")
    return "\n".join(lines)


def write_v5(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v5.json"
    result = {"acc": analyze(ctx, "acc"), "strict_acc": analyze(ctx, "strict_acc")}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
