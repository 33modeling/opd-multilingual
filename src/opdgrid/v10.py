"""Registered analysis and intermediate records of design v10 (docs/DESIGN-v10-equal-gpu-time-2026-12-14.md):
sampled-token reverse-KL OPD against RLVR trained for the same training GPU-seconds, both on the full E_u.

Families (Holm within each family, alpha 0.05; verdicts only when every registered pair is present; missing pairs are
counted, never filled; sensitivity: exact sign-flip test on (student, seed) cluster means)

  gpu primary     G1  lenient acc(rkl_sample) - acc(rl+gpu) > -margin_pp (non-inferiority, 1 pp),
                      5 students x 9 units x 4 grid seeds (180 pairs)
                  G2  the same, strict (answer-line) scoring
  gpu secondary   G3  lenient acc(rkl_sample) - acc(rl+gpu), two-sided
                  G4  the same, strict
Measured only (no verdicts): differences per student, updates the matching gave (extended past 128, capped), measured
GPU-seconds of each rl+gpu run against its target, rl+gpu minus rl+u128, and the v9 curve estimate (H19) next to
the full-evaluation value of the same pairs.
"""
from __future__ import annotations

import json
from pathlib import Path

from .grid import PAIR, build_queue, tag, v10_run_id, v10_runs
from .stats import holm
from .util import read_jsonl, write_json
from .v6 import check_records, export_records
from .v8 import _mean, eval_values, test_result
from .v9 import _noninf, _verdict

ALPHA = 0.05
FAMILIES = {"gpu primary": ("G1", "G2"), "gpu secondary": ("G3", "G4")}


def _val(ctx, id, metric):
    v = eval_values(ctx, id)
    return None if v is None else v.get(metric)


def gpu_rows(ctx):
    """One row per registered pair whose two final evaluations are finished."""
    gpus = {t["id"]: t["gpus"] for t in build_queue(ctx) if t["kind"] == "train"}
    rows = []
    for a in v10_runs(ctx.cfg):
        id = v10_run_id(a)
        row = {"student": tag(a["student"]), "unit": a["unit"], "seed": a["seed"], "run": id}
        for metric in ("acc", "strict_acc"):
            row[metric] = {"rkl": _val(ctx, f"{a['opd']}/eval", metric), "rl_gpu": _val(ctx, f"{id}/eval", metric),
                           "rl_u128": _val(ctx, f"{a['rl_source']}/eval", metric)}
        if row["acc"]["rkl"] is None or row["acc"]["rl_gpu"] is None:
            continue
        plan = ctx.runs / PAIR / id / "plan.json"
        match = json.loads(plan.read_text()).get("match_gpu") if plan.exists() else None
        ups = ctx.runs / PAIR / id / "updates.jsonl"
        spent = sum(float(r.get("seconds", 0.)) for r in read_jsonl(ups)) * gpus.get(id, 1) if ups.exists() else None
        row["match"] = match
        row["rl_gpu_seconds"] = spent
        row["spent_over_target"] = (spent / match["target_gpu_seconds"]
                                    if spent is not None and match and match["target_gpu_seconds"] else None)
        rows.append(row)
    return rows


def gpu_tests(ctx):
    G = ctx.cfg["v10"]["gpu"]
    rows = gpu_rows(ctx)
    expected = len(v10_runs(ctx.cfg))
    t = {}
    for name, metric in (("G1", "acc"), ("G2", "strict_acc")):
        d = [((r["student"], r["unit"], r["seed"]), r[metric]["rkl"] - r[metric]["rl_gpu"]) for r in rows
             if r[metric]["rkl"] is not None and r[metric]["rl_gpu"] is not None]
        t[name] = {**_noninf(d, expected, float(G["margin_pp"])), "metric": metric,
                   "estimand": "rkl_sample - rl+gpu (RLVR at the reverse-KL run's training GPU-seconds), full E_u"}
    for name, metric in (("G3", "acc"), ("G4", "strict_acc")):
        d = [((r["student"], r["unit"], r["seed"]), r[metric]["rkl"] - r[metric]["rl_gpu"]) for r in rows
             if r[metric]["rkl"] is not None and r[metric]["rl_gpu"] is not None]
        t[name] = {**test_result(d, expected, "two-sided"), "metric": metric,
                   "estimand": "rkl_sample - rl+gpu, full E_u"}
    per = {}
    for s in G["students"]:
        rs = [r for r in rows if r["student"] == tag(s)]
        ks = sorted(r["match"]["updates"] for r in rs if r.get("match"))
        ratio = sorted(r["spent_over_target"] for r in rs if r.get("spent_over_target") is not None)
        per[tag(s)] = {
            "n": len(rs),
            "d_acc": _mean([r["acc"]["rkl"] - r["acc"]["rl_gpu"] for r in rs]),
            "d_strict": _mean([r["strict_acc"]["rkl"] - r["strict_acc"]["rl_gpu"] for r in rs
                               if r["strict_acc"]["rkl"] is not None and r["strict_acc"]["rl_gpu"] is not None]),
            "rl_gpu_minus_rl_u128_acc": _mean([r["acc"]["rl_gpu"] - r["acc"]["rl_u128"] for r in rs
                                               if r["acc"]["rl_u128"] is not None]),
            "median_updates": ks[len(ks) // 2] if ks else None, "min_updates": ks[0] if ks else None,
            "max_updates": ks[-1] if ks else None,
            "extended": sum(bool(r["match"] and r["match"]["extended"]) for r in rs),
            "capped": sum(bool(r["match"] and r["match"]["capped"]) for r in rs),
            "median_spent_over_target": ratio[len(ratio) // 2] if ratio else None}
    return t, {"per_student": per, "rows": rows, "v9_curve": v9_curve(ctx, rows)}


def v9_curve(ctx, rows):
    """v9 H19 (64-item curve, interpolated) next to the full-evaluation difference of the same pairs (measured)."""
    path = ctx.runs / "analysis" / "v9.json"
    if not path.exists():
        return None
    try:
        old = {(r["student"], r["unit"], r["seed"]): r for r in
               json.loads(path.read_text())["measured"]["matched"]["rows"]}
    except (KeyError, ValueError, TypeError):
        return None
    out = {}
    for metric in ("acc", "strict_acc"):
        both = [(old[k][metric]["d"], r[metric]["rkl"] - r[metric]["rl_gpu"]) for r in rows
                for k in [(r["student"], r["unit"], r["seed"])] if k in old and r[metric]["rl_gpu"] is not None
                and r[metric]["rkl"] is not None]
        out[metric] = {"n": len(both), "v9_curve_mean": _mean([a for a, _ in both]),
                       "v10_full_mean": _mean([b for _, b in both])}
    return out


def analyze(ctx):
    V = ctx.cfg["v10"]
    tests, measured = {}, {}
    if V.get("gpu"):
        t, m = gpu_tests(ctx)
        tests.update(t)
        measured["gpu"] = m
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
        families[fam] = {"tests": names, "complete": complete, "alpha": ALPHA}
    return {"design": V.get("design"), "tests": tests, "families": families, "measured": measured,
            "note": "Holm within each family (alpha 0.05); measured parts have no verdicts"}


# ================================================================ records
def v10_train_runs(ctx):
    tasks = {t["id"]: t for t in build_queue(ctx)}
    return [(dict(a, objective="rl"), v10_run_id(a), tasks[v10_run_id(a)]) for a in v10_runs(ctx.cfg)]


def records(ctx, path=None):
    """Export runs-grid/analysis/v10-records.jsonl (v6 series: train_batch with training-batch rewards, heldout_eval
    curve points, heldout_eval_full) and verify it."""
    runs = v10_train_runs(ctx)
    R = ctx.cfg["v10"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v10")
    check = check_records(ctx, path, runs=runs, record=R, name="v10")
    return path, rows, check


# ================================================================ report and files
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["== design v10 (reverse-KL OPD vs RLVR at equal training GPU-seconds, full evaluation set)"]
    for fam, info in result["families"].items():
        lines.append(f"-- {fam} (Holm over {len(info['tests'])}, alpha {ALPHA}); "
                     f"{'complete' if info['complete'] else 'not complete'}")
        for k in info["tests"]:
            r = result["tests"][k]
            sf = (r.get("signflip") or {}).get("p")
            lines.append(f"{k:3s} {r['verdict']:<46s} {r['metric']:<10s} {r['alternative']:<16s} "
                         f"estimate {f(r.get('mean'))} SE {g(r.get('se'))} p {g(r.get('p'), 4)} "
                         f"Holm {g(r.get('p_holm'), 4)} sign-flip {g(sf, 4)} pairs {r['pairs']}/{r['pairs_expected']}"
                         f"  ({r['estimand']})")
    m = (result["measured"] or {}).get("gpu")
    if m:
        for s, e in m["per_student"].items():
            lines.append(f"-- {s}: rkl - rl+gpu lenient {f(e['d_acc'])} strict {f(e['d_strict'])} (n {e['n']}); "
                         f"updates median {e['median_updates']} ({e['min_updates']}-{e['max_updates']}), extended "
                         f"{e['extended']}, capped {e['capped']}; GPU-s spent/target median "
                         f"{g(e['median_spent_over_target'])}; rl+gpu - rl+u128 {f(e['rl_gpu_minus_rl_u128_acc'])}")
        for metric, e in (m.get("v9_curve") or {}).items():
            lines.append(f"-- v9 curve estimate vs full evaluation ({metric}, same {e['n']} pairs): "
                         f"{f(e['v9_curve_mean'])} vs {f(e['v10_full_mean'])}")
    if result.get("records"):
        c = result["records"]
        lines.append(f"v10 records: {c['runs']} runs, {c['finished']} finished, {c['curves']} held-out curves, "
                     f"{c['missing']} not finished; {'ok' if c['ok'] else 'PROBLEMS ' + str(len(c['problems']))}")
    return "\n".join(lines)


def write_v10(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v10.json"
    result = analyze(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
