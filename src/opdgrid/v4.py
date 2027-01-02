"""Registered analysis of design v4 (docs/DESIGN-v4-reverse-kl-2026-11-30.md): reverse-KL OPD against the v3
forward-KL OPD and equal-budget RL in the same cells, the LoRA capacity block, the learning-rate check and the
learning curve at 128 responses.

Arms (one value per student x unit x seed, lenient pass@1 in pp; strict pass@1 secondary)
  start               handoff checkpoint (v3 start/...)
  fkl, rl             v3 runs (controls; same start, items, order and rollout seeds)
  rkl_sample          Thinking Machines on-policy distillation (sampled-token reverse KL as per-token advantage)
  rkl_full            full-vocabulary reverse KL
  <arm>+r32           LoRA rank 32 on every linear layer over the frozen handoff adapter
  <arm>+lr<value>     learning-rate check (1.7B student, 3 units, 2 seeds)
  <arm>@128           the same run after 128 of its 512 responses (capacity block)

Primary (Holm over the two, one-sided paired t over every cell x unit x seed pair, as the v3 cell tests):
  R1 rkl_sample - fkl > 0          R2 rkl_sample - rl > 0
Secondary (Holm over the three):
  R3 rkl_full - rkl_sample (two-sided)
  R4 rkl_sample+r32 - rl+r32 > 0
  R5 (rkl_sample+r32 - rkl_sample) - (rl+r32 - rl) > 0   (does capacity help OPD more than RL)
Sensitivity (reported, not used for the verdicts): exact sign-flip test on the student x seed cluster means (the
units of one student and seed share one start checkpoint).
"""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

from .grid import build_queue, tag
from .stats import holm, paired_t
from .util import read_jsonl, write_json

PRIMARY = (("R1", "rkl_sample", "fkl", "greater"), ("R2", "rkl_sample", "rl", "greater"))
SECONDARY = (("R3", "rkl_full", "rkl_sample", "two-sided"), ("R4", "rkl_sample+r32", "rl+r32", "greater"))
ALPHA = 0.05


def arm_of(t, trains):
    """Arm label of an eval task, or None for tasks outside v4's cells."""
    if t["kind"] != "eval" or t["id"].endswith("/passk"):
        return None
    if t["id"].startswith("start/"):
        return "start"
    p = trains.get(t["params"]["adapter"])
    if p is None:
        return None
    if p["plan"] == "opd" and p.get("condition") != "T-def":
        return None
    snap = t["params"].get("snapshot")
    base = "rl" if p["plan"] == "rl" else p.get("objective") or "fkl"
    parts = t["params"]["adapter"].split("/")
    variant = parts[0][2:] if p["plan"] == "rl" else parts[3][len("T-def+" + base):] if p.get("objective") else ""
    return base + variant + (f"@{snap}" if snap else "")


def collect(ctx, metric="acc"):
    """{(arm, student tag, unit, seed): value in pp}, plus {(arm, student, unit, seed): train GPU-seconds}."""
    cfg = ctx.cfg
    cells = {(tag(s), tag(t)) for s, t in cfg["v4"]["cells"]}
    students = {s for s, _ in cells}
    tasks = build_queue(ctx)
    trains = {t["id"]: t["params"] for t in tasks if t["kind"] == "train"}
    gpus = {t["id"]: t["gpus"] for t in tasks if t["kind"] == "train"}
    values, cost = {}, {}
    for t in tasks:
        if t["block"].startswith(("v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")):   # design v6-v14 tasks are read by opdgrid.v6-v14 only
            continue
        arm = arm_of(t, trains)
        if arm is None:
            continue
        p = t["params"]
        s = tag(p["student"])
        if s not in students:
            continue
        if arm != "start":
            tp = trains[p["adapter"]]
            if tp["plan"] == "opd" and (s, tag(tp["teacher"])) not in cells:
                continue
        done = ctx.complete(t["id"])
        if done is None:
            continue
        v = done.get(metric, done.get("combined", {}).get(metric))
        if v is None:
            continue
        seed = p.get("seed") or trains.get(p.get("adapter"), {}).get("seed")
        if seed is None:
            seed = int(next(x[1:] for x in t["id"].split("/") if x.startswith("s") and x[1:].isdigit()))
        key = (arm, s, p["unit"], int(seed))
        values[key] = 100 * v
        if arm != "start" and "@" not in arm:
            tr = ctx.complete(p["adapter"]) or {}
            seconds = tr.get("train_seconds")
            if seconds is None:
                path = ctx.runs / "grid" / p["adapter"] / "updates.jsonl"
                seconds = sum(r.get("seconds", 0.) for r in read_jsonl(path)) if path.exists() else None
            if seconds is not None:
                cost[key] = seconds * gpus.get(p["adapter"], 1)
    return values, cost


def pairs(values, a, b, keys):
    out = []
    for s, u, seed in keys:
        x, y = values.get((a, s, u, seed)), values.get((b, s, u, seed))
        if x is not None and y is not None:
            out.append(((s, u, seed), x - y))
    return out


def interaction(values, keys):
    out = []
    for s, u, seed in keys:
        v = [values.get((a, s, u, seed)) for a in ("rkl_sample+r32", "rkl_sample", "rl+r32", "rl")]
        if None not in v:
            out.append(((s, u, seed), (v[0] - v[1]) - (v[2] - v[3])))
    return out


def cluster_signflip(diffs, alternative):
    """Exact sign-flip test on the means of the (student, seed) clusters."""
    clusters = {}
    for (s, _, seed), d in diffs:
        clusters.setdefault((s, seed), []).append(d)
    means = [sum(v) / len(v) for v in clusters.values()]
    if len(means) < 2:
        return {"clusters": len(means), "p": None}
    observed = sum(means) / len(means)
    stats = [sum(m * f for m, f in zip(means, flips)) / len(means) for flips in product((1, -1), repeat=len(means))]
    if alternative == "greater":
        p = sum(x >= observed - 1e-12 for x in stats) / len(stats)
    elif alternative == "less":
        p = sum(x <= observed + 1e-12 for x in stats) / len(stats)
    else:
        p = sum(abs(x) >= abs(observed) - 1e-12 for x in stats) / len(stats)
    return {"clusters": len(means), "mean": observed, "p": p, "minimum_p": 1 / len(stats) * (2 if alternative == "two-sided" else 1)}


def test(name, diffs, alternative, expected):
    t = paired_t([d for _, d in diffs], alternative=alternative)
    return {"name": name, "n": len(diffs), "expected": expected, "complete": len(diffs) == expected,
            "alternative": alternative, "estimate": t["mean"], "se": t.get("se"), "t": t.get("t"), "p": t.get("p"),
            "p_two_sided": t.get("p_two_sided"), "positive": t.get("positive"), "negative": t.get("negative"),
            "cluster": cluster_signflip(diffs, alternative)}


def _verdict(r):
    if not r["n"]:
        return "no data"
    if not r["complete"]:
        return f"partial ({r['n']}/{r['expected']} pairs; no verdict)"
    if r["p_holm"] is None:
        return "no test"
    if r["alternative"] == "two-sided":
        return "differs" if r["p_holm"] < ALPHA else "no difference shown"
    return "supported" if r["p_holm"] < ALPHA else "not supported"


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def analyze(ctx, metric="acc"):
    cfg = ctx.cfg
    g, v4 = cfg["grid"], cfg["v4"]
    values, cost = collect(ctx, metric)
    keys = [(tag(s), u, seed) for s, _ in v4["cells"] for u in g["units"] for seed in g["seeds"]]
    n = len(keys)
    primary = {name: test(name, pairs(values, a, b, keys), alt, n) for name, a, b, alt in PRIMARY}
    secondary = {name: test(name, pairs(values, a, b, keys), alt, n) for name, a, b, alt in SECONDARY}
    if v4.get("capacity"):
        secondary["R5"] = test("R5", interaction(values, keys), "greater", n)
    else:
        secondary = {k: v for k, v in secondary.items() if k != "R4"}
    for block in (primary, secondary):
        adjusted = holm({k: r["p"] for k, r in block.items() if r["complete"]})
        for k, r in block.items():
            r["p_holm"] = adjusted.get(k)
            r["verdict"] = _verdict(r)
    arms = sorted({a for a, *_ in values})
    table = {}
    for s, _ in v4["cells"]:
        st = tag(s)
        table[st] = {a: {"mean": _mean([values.get((a, st, u, seed)) for u in g["units"] for seed in g["seeds"]]),
                         "n": sum((a, st, u, seed) in values for u in g["units"] for seed in g["seeds"]),
                         "gpu_hours_per_run": _mean([cost.get((a, st, u, seed)) for u in g["units"]
                                                     for seed in g["seeds"]]) and
                         _mean([cost.get((a, st, u, seed)) for u in g["units"] for seed in g["seeds"]]) / 3600}
                     for a in arms}
    by_unit = {u: {a: _mean([values.get((a, tag(s), u, seed)) for s, _ in v4["cells"] for seed in g["seeds"]])
                   for a in arms} for u in g["units"]}
    lr = None
    if v4.get("lr"):
        L = v4["lr"]
        lk = [(tag(s), u, seed) for s in L["students"] for u in L["units"] for seed in L["seeds"]]
        base_lr = cfg["train"]["lr"]
        lr = {}
        for arm in L["arms"]:
            per = {f"{base_lr:g}": _mean([values.get((arm, *k)) for k in lk])}
            for value in L["values"]:
                per[f"{value:g}"] = _mean([values.get((f"{arm}+lr{value:g}", *k)) for k in lk])
            best = max((x for x in per.items() if x[1] is not None), key=lambda x: x[1], default=(None, None))
            lr[arm] = {"by_lr": per, "best_lr": best[0], "best": best[1]}
        if all(lr.get(a, {}).get("best") is not None for a in ("rkl_sample", "rl")):
            lr["rkl_sample_minus_rl_at_best"] = lr["rkl_sample"]["best"] - lr["rl"]["best"]
        if all(lr.get(a, {}).get("best") is not None for a in ("fkl", "rl")):
            lr["fkl_minus_rl_at_best"] = lr["fkl"]["best"] - lr["rl"]["best"]
    curve = None
    if v4.get("capacity") and v4["capacity"].get("snapshot_responses"):
        curve = {}
        for arm in v4["capacity"]["arms"]:
            a = ("rl" if arm == "rl" else arm) + v4["capacity"]["variant"]
            curve[a] = {"start": _mean([values.get(("start", *k)) for k in keys])}
            for k in v4["capacity"]["snapshot_responses"]:
                curve[a][str(k)] = _mean([values.get((f"{a}@{k}", *key)) for key in keys])
            curve[a][str(cfg["train"]["rollout_budget"])] = _mean([values.get((a, *k)) for k in keys])
    return {"design": v4.get("design"), "metric": metric, "pairs_expected": n, "primary": primary,
            "secondary": secondary, "table": table, "by_unit": by_unit, "lr": lr, "curve": curve,
            "note": "verdicts only when every pair is present; R1/R2 Holm over two, R3-R5 Holm over three"}


def report(result):
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = [f"== design v4 ({result['metric']}; {result['pairs_expected']} pairs per test)"]
    for label, block in (("primary", result["primary"]), ("secondary", result["secondary"])):
        lines.append(f"-- {label}")
        for k, r in block.items():
            c = r["cluster"]
            lines.append(f"{k:3s} {r['verdict']:<36s} estimate {f(r['estimate'])}pp  p {g(r['p'], 4)}  "
                         f"Holm {g(r['p_holm'], 4)}  n {r['n']}  +{r['positive']}/-{r['negative']}  "
                         f"cluster sign-flip p {g(c.get('p'), 4)} ({c.get('clusters')} clusters)")
    lines.append("-- mean accuracy by student and arm (pp; GPU-hours per training run)")
    for s, arms in result["table"].items():
        for a, v in arms.items():
            lines.append(f"{s:6s} {a:24s} {g(v['mean'])}  n {v['n']}  gpu-h {g(v['gpu_hours_per_run'])}")
    lines.append("-- by unit (pp)")
    for u, arms in result["by_unit"].items():
        lines.append(f"{u:14s} " + "  ".join(f"{a}={g(x, 1)}" for a, x in arms.items() if x is not None))
    if result.get("curve"):
        lines.append("-- learning curve (mean pp at responses used)")
        for a, pts in result["curve"].items():
            lines.append(f"{a:20s} " + "  ".join(f"{k}:{g(v, 1)}" for k, v in pts.items()))
    if result.get("lr"):
        lines.append("-- learning-rate check (1.7B, mean pp by lr)")
        for a, v in result["lr"].items():
            if isinstance(v, dict):
                lines.append(f"{a:12s} " + "  ".join(f"lr {k}: {g(x, 1)}" for k, x in v["by_lr"].items())
                             + f"  best {v['best_lr']}")
            else:
                lines.append(f"{a}: {f(v)}")
    return "\n".join(lines)


def write_v4(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v4.json"
    result = {"acc": analyze(ctx, "acc"), "strict_acc": analyze(ctx, "strict_acc")}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
