"""Design v24: RLVR that rewards a right answer written in the question language, for Qwen3 and OLMo 3 on Bengali.

Two starts (the SFT handoff S; reverse-KL OPD O from it) x two rewards (answer only; answer and language). Per cell
(student, seed), with the plans of design v19 (opdgrid.v19.wanted):
  start         start/S/s<seed>/u                     S
  rkl           opd/S/T/T-def+rkl_sample/u/s<seed>    O
  rl            rl/S/u/s<seed>                        S, answer-only reward
  rkl>rl        rl+after-rkl_sample/S/u/s<seed>       O, answer-only reward
  rl+lang       rl+lang/S/u/s<seed>                   S, reward strict+lang
  rkl>rl+lang   rl+lang+after-rkl_sample/S/u/s<seed>  O, reward strict+lang
Only the last two are trained here. The others are finished runs of v9, v14, v16 and v19; the queue refuses a design
whose finished runs are absent or have other settings. The reward is the only setting in which the two runs of a pair
differ. Dynamic sampling looks for a problem with mixed rewards, so the reward also decides which problems are used.

Reward strict+lang (design v16, train.language_reward): 1 when the answer line is right and at least half of the letters
of the explanation are in the script of the question language, else 0. A group without such a response gives no signal.

Tests (configs/prereg-v24.json; pair = cluster = (student, seed), v14.clustered, Holm per family):
  olmo, qwen  J-sft   J(rl+lang) - J(rl) != 0
              J-opd   J(rkl>rl+lang) - J(rkl>rl) != 0
              L-sft   r(rl+lang) - r(rl) > 0
              K-opd   r(rkl>rl+lang) - r(rkl) > -margin_keep_pp   (language kept during RLVR after OPD)
  accuracy    acc(strict+lang) - acc(answer only) > -margin_acc_pp for both starts and both groups
J = the last number is right and r >= 0.5 on the same response (v19.record "joint").
"""
from __future__ import annotations

import json
from pathlib import Path

from .grid import (PAIR, build_queue, curve_points, eval_hours, eval_items, gpus_for, max_new, model_size, size_factor,
                   tag, task, v4_arm_id)
from .records import read_rows
from .stats import holm, mde
from .util import read_json, read_jsonl, write_json
from .v6 import check_records, export_records
from .v14 import clustered
from .v19 import ALPHA, FIELDS, _f, _mean, record, wanted

POINTS = ("start", "rkl", "rl", "rl+lang", "rkl>rl", "rkl>rl+lang")
NEW = {"rl+lang": "rl", "rkl>rl+lang": "rkl>rl"}      # new run -> its answer-only control
LONG = ("rl", "rl+lang", "rkl>rl", "rkl>rl+lang")
GROUPS = ("olmo", "qwen")
JOINT = ("match", "joint", "strict_joint", "delivered")
SPEC = {"J-sft": ("joint", "rl+lang", "rl", "two-sided"), "J-opd": ("joint", "rkl>rl+lang", "rkl>rl", "two-sided"),
        "L-sft": ("r", "rl+lang", "rl", "greater"), "K-opd": ("r", "rkl>rl+lang", "rkl", "noninf")}


def cells(cfg):
    """[{group, student, teacher, unit, seed, key, handoff, ids, evals, long}]; long = evaluations at the longer limit."""
    V, out, seen = cfg["v24"], [], set()
    if tuple(V["groups"]) != GROUPS or V["reward"] != "strict+lang":
        raise ValueError(f"v24: the registered groups are {GROUPS} and the reward is strict+lang")
    u, cap = V["unit"], int(V["long_max_new"])
    for group, g in V["groups"].items():
        T = g["teacher"]
        for s in g["students"]:
            if model_size(T) <= model_size(s):
                raise ValueError(f"v24: teacher {T} is not larger than {s}")
            for seed in g["seeds"]:
                key = (tag(s), u, seed)
                if key in seen:
                    raise ValueError(f"v24: repeated cell {key}")
                seen.add(key)
                h = f"handoff/{tag(s)}/s{seed}"
                ids = {"start": h, "rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample"),
                       "rl": v4_arm_id("rl", s, None, u, seed),
                       "rl+lang": v4_arm_id("rl", s, None, u, seed, variant="+lang"),
                       "rkl>rl": v4_arm_id("rl", s, None, u, seed, variant="+after-rkl_sample"),
                       "rkl>rl+lang": v4_arm_id("rl", s, None, u, seed, variant="+lang+after-rkl_sample")}
                evals = {p: f"{x}/eval" for p, x in ids.items()}
                evals["start"] = f"start/{tag(s)}/s{seed}/{u}"
                out.append({"group": group, "student": s, "teacher": T, "unit": u, "seed": seed, "key": key,
                            "handoff": h, "ids": ids, "evals": evals,
                            "long": {p: f"{ids[p]}/v17-eval/{u}/{cap}" if (group, p) == ("qwen", "rkl>rl")   # finished
                                     else f"{ids[p]}/v24-eval/{cap}" for p in LONG}})
    return out


def plans(cfg, c):
    """({id: parameters} of the finished runs, the same of the two new runs)."""
    base = wanted({**cfg, "v19": {"record": cfg["v24"]["record"]}}, {**c, "ids": {**c["ids"], "rl>rkl": "-"}})
    base.pop("-")
    return base, {c["ids"][p]: {**base[c["ids"][control]], "reward": cfg["v24"]["reward"]} for p, control in NEW.items()}


def experiment(ctx, existing):
    """New tasks in queue order: the cells after OPD first (OLMo, then Qwen3), then the cells after SFT, then curves and
    long evaluations. existing: every task already in the queue."""
    cfg = ctx.cfg
    V, e, E, R = cfg["v24"], cfg["estimates_hours"], cfg["eval"], cfg["v24"]["record"]
    by, out = {t["id"]: t for t in existing}, []

    def add(id, block, kind, deps, hours, params, gpus=1):
        if id in by:
            if by[id]["kind"] != kind or by[id]["params"] != params:
                raise ValueError(f"v24: {id} exists with other parameters")
            return
        if any(d not in by for d in deps):
            raise ValueError(f"v24: {id} needs {[d for d in deps if d not in by]}, not in the queue")
        by[id] = task(id, block, kind, deps=deps, hours=hours, gpus=gpus, **params)
        out.append(by[id])

    all_cells = cells(cfg)
    for c in all_cells:
        base, _ = plans(cfg, c)
        for id, p in base.items():
            if id not in by or by[id]["params"] != p:
                raise ValueError(f"v24: the finished run {id} is not in the queue with the settings of this design")
        for p in ("start", "rkl", "rl", "rkl>rl"):
            if c["evals"][p] not in by:
                raise ValueError(f"v24: the finished evaluation {c['evals'][p]} is not in the queue")
    updates, every = cfg["train"]["rl"]["updates"], int(R["snapshot_every"])
    for point in ("rkl>rl+lang", "rl+lang"):
        for c in all_cells:
            s, u, id = c["student"], c["unit"], c["ids"][point]
            add(id, f"v24-{c['group']}", "train", [plans(cfg, c)[1][id]["start"]],
                e["rl_128"] * size_factor(cfg, s) * updates / 128, plans(cfg, c)[1][id], gpus_for(cfg, s))
            add(c["evals"][point], f"v24-{c['group']}", "eval", [id],
                eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                {"student": s, "unit": u, "samples": E["samples"], "language": True, "adapter": id})
    for c in all_cells:   # held-out curves of all four RLVR runs: the snapshots of the finished runs are measured too
        s, u = c["student"], c["unit"]
        for p in LONG:
            id = c["ids"][p]
            add(f"{id}/curve", "v24-curve", "eval", [id],
                (2 + updates // every) * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                    eval_items(ctx, u, int(R["curve_items"]))),
                {"student": s, "adapter": id, "unit": u, "curve": True, "samples": int(R["curve_samples"]),
                 "limit": int(R["curve_items"]), "language": True})
    cap = int(V["long_max_new"])
    for c in all_cells:
        s, u = c["student"], c["unit"]
        for p in LONG:
            add(c["long"][p], "v24-long", "eval", [c["ids"][p]],
                eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))) * cap / max_new(cfg, "eval", u),
                {"student": s, "unit": u, "samples": E["samples"], "language": True, "adapter": c["ids"][p],
                 "max_new": cap})
    return out


# ================================================================ analysis
def contrast(ctx, cs, field, a, b, where="evals"):
    """[(key, value at point a - value at point b)] of the cells whose two evaluations are finished."""
    out = []
    for c in cs:
        x, y = ((record(ctx, c[where][p]) or {}).get(field) for p in (a, b))
        if x is not None and y is not None:
            out.append((c["key"], x - y))
    return out


def drift(ctx, cs, point):
    """Training batches: share of all sampled responses that fail the language check, by quarter of the run."""
    from .v16 import run_language
    runs = [x for x in (run_language(ctx, c["ids"][point]) for c in cs) if x]
    return {"runs": len(runs), "fail_share_by_quarter": [_mean([x["fail_share_by_quarter"][q] for x in runs])
                                                         for q in range(4)],
            "not_language_among_correct": _mean([x["not_language_among_correct"] for x in runs])}


def earlier_reward(ctx):
    """Joint success of the finished v16 runs with the two rewards (0.6B to 8B, seeds 87-127): v16 reported r and accuracy
    only. Exploratory, no test."""
    if not (ctx.cfg.get("v16") or {}).get("language_reward"):
        return None
    from .v16 import language_rows
    out = {}
    for row in language_rows(ctx.cfg):
        a, b = record(ctx, row["rl"]), record(ctx, row["new"])
        if a and b and a.get("joint") is not None and b.get("joint") is not None:
            out.setdefault(row["key"][0], []).append((a, b))
    return {s: {"pairs": len(xs), **{f"{name}_{f}": _mean([x[i].get(f) for x in xs])
                                     for i, name in enumerate(("answer", "language")) for f in ("joint", "acc", "r")}}
            for s, xs in out.items()}


def analyze(ctx):
    V, all_cells = ctx.cfg["v24"], cells(ctx.cfg)
    keep, loss, S = float(V["margin_keep_pp"]), float(V["margin_acc_pp"]), V.get("signflip") or {}
    of = {g: [c for c in all_cells if c["group"] == g] for g in GROUPS}
    tests = {}
    for g in GROUPS:
        for k, (field, a, b, kind) in SPEC.items():
            name = {"joint": "J"}.get(field, field)
            text = f"{name}({a}) - {name}({b})" + {"two-sided": " != 0", "greater": " > 0"}.get(kind, f" > -{keep:g} pp")
            tests[f"{g}/{k}"] = dict(clustered(contrast(ctx, of[g], field, a, b), len(of[g]), kind,
                                               keep if kind == "noninf" else None, S), family=g, estimand=text)
        for start, (a, b) in {"sft": ("rl+lang", "rl"), "opd": ("rkl>rl+lang", "rkl>rl")}.items():
            tests[f"accuracy/{g}-{start}"] = dict(clustered(contrast(ctx, of[g], "acc", a, b), len(of[g]), "noninf",
                                                            loss, S), family="accuracy",
                                                  estimand=f"acc({a}) - acc({b}) > -{loss:g} pp, {g}")
    families = {}
    for fam in (*GROUPS, "accuracy"):
        members = [k for k, t in tests.items() if t["family"] == fam]
        complete = all(tests[k]["complete"] for k in members)
        adjusted = holm({k: tests[k]["p"] for k in members if tests[k]["p"] is not None}) if complete else {}
        for k in members:
            t = tests[k]
            t["p_holm"] = adjusted.get(k)
            sig = t["p_holm"] is not None and t["p_holm"] < ALPHA
            t["verdict"] = (f"incomplete ({t['pairs']}/{t['pairs_expected']} pairs; no verdict until the {fam} family is "
                            "complete)" if not complete else "no test" if t["p_holm"] is None else
                            ("kept within the margin" if sig else "not shown to be kept")
                            if t["alternative"] == "non-inferiority" else
                            (("higher" if t["mean"] > 0 else "lower") if sig else "no difference shown")
                            if t["alternative"] == "two-sided" else "supported" if sig else "not supported")
            t["mde"] = mde(t["sd"], t["clusters"], alpha=ALPHA / len(members),
                           alternative="two-sided" if t["alternative"] == "two-sided" else "greater") \
                if t.get("sd") and t["clusters"] > 1 else None
        families[fam] = {"tests": members, "complete": complete, "alpha": ALPHA, "holm": len(members)}
    measured = {}
    for s in dict.fromkeys(c["student"] for c in all_cells):
        cs = [c for c in all_cells if c["student"] == s]
        level = lambda where, points: {p: {  # noqa: E731
            "evaluations": sum(record(ctx, c[where][p]) is not None for c in cs),
            **{f: _mean([(record(ctx, c[where][p]) or {}).get(f) for c in cs]) for f in (*FIELDS, *JOINT)}}
            for p in points}
        measured[tag(s)] = {"levels": level("evals", POINTS), "long": level("long", LONG),
                            "training_batch": {p: drift(ctx, cs, p) for p in LONG}}
    return {"design": V["design"], "tests": tests, "families": families, "measured": measured,
            "earlier_reward": earlier_reward(ctx),
            "note": "pp of the full-E_u evaluations; r = share of the explanation in the question language; joint (J) = "
                    "last number right and r >= 0.5 on the same response (strict_joint: answer line); delivered = "
                    "strict_joint and not cut; long = the same models with the longer token limit; pair = cluster = "
                    "(student, seed)"}


# ================================================================ records
def train_runs(ctx):
    """[(arm, id, task)] of the four RLVR runs of every cell: both rewards are exported on the same grid of updates."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    return [({"block": tasks[c["ids"][p]]["block"], "method": "rl", "objective": None, "variant": f":{p}",
              "student": c["student"], "teacher": None, "unit": c["unit"], "seed": c["seed"], "point": p,
              "start": tasks[c["ids"][p]]["params"]["start"], "control": c["ids"].get(NEW.get(p))}, c["ids"][p],
             tasks[c["ids"][p]]) for c in cells(ctx.cfg) for p in LONG]


def language_series(ctx, runs):
    """Rows of two more series: train_language (every update, all sampled responses) and heldout_language (the curve:
    r, share of responses that pass the check, J). A missing point has a status and no value."""
    from .v16 import update_language
    out = []
    for a, id, _ in runs:
        base = {"run": id, "arm": a["point"], "student": tag(a["student"]), "unit": a["unit"], "seed": a["seed"]}
        c = ctx.complete(id)
        if c is None:
            out += [{**base, "series": x, "status": "missing", "reason": "training not finished"}
                    for x in ("train_language", "heldout_language")]
            continue
        for k, up in enumerate(read_jsonl(ctx.runs / PAIR / id / "updates.jsonl"), 1):
            v = update_language(up)
            ok = v["fail_share"] is not None
            out.append({**base, "series": "train_language", "update": k, "responses": up.get("responses"),
                        **({"status": "measured", "language_share": 1 - v["fail_share"],
                            "reward": _mean([x for t in up.get("tries") or [up] for x in t["rewards"]])} if ok
                           else {"status": "missing", "reason": "no language value stored"})})
        cv = ctx.complete(f"{id}/curve")
        for k in [0] + [k for k, *_ in curve_points(c)]:
            point = ((cv or {}).get("points") or {}).get(str(k))
            row = {**base, "series": "heldout_language", "update": k}
            if point is None:
                out.append({**row, "status": "missing", "reason": "curve task not finished"})
                continue
            L = point.get("language") or {}
            path = ctx.runs / PAIR / f"{id}/curve" / f"curve-u{k}.rows.jsonl.gz"
            rows = read_rows(path) if path.exists() else []
            joint = _mean([float(bool(x["lenient"]) and x.get("r") is not None and x["r"] >= 0.5) for x in rows])
            out.append({**row, "status": "measured", "r": L.get("r"), "language_match": L.get("language_match"),
                        "joint": joint})
    return out


def records(ctx, path=None):
    """Export runs-grid/analysis/v24-records.jsonl and check every finished run: updates, kept adapters, start, budget and
    pass, the reward of every sampled response, and that the plan differs from its control in the reward only."""
    R, cfg = {**ctx.cfg["v6"]["record"], **ctx.cfg["v24"]["record"]}, ctx.cfg
    runs = train_runs(ctx)
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v24")
    extra = language_series(ctx, runs)
    with open(path, "a") as handle:
        for r in extra:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=R, name="v24")
    problems = check["problems"]
    steps = lambda plan: [(x["item"], x.get("candidates"), x.get("cycle")) for x in plan["steps"]]  # noqa: E731
    for a, id, _ in runs:
        if ctx.complete(id) is None:
            continue
        plan = read_json(ctx.runs / PAIR / id / "plan.json")
        if (plan.get("start") or {}).get("task") != a["start"]:
            problems.append(f"{id}: started from {(plan.get('start') or {}).get('task')}, registered {a['start']}")
        if plan.get("rollout_budget") != cfg["train"]["rollout_budget"]:
            problems.append(f"{id}: budget {plan.get('rollout_budget')}")
        new = a["point"] in NEW
        if plan.get("reward", "strict") != ("strict+lang" if new else "strict"):
            problems.append(f"{id}: reward {plan.get('reward', 'strict')}")
        if not new:
            continue
        if ctx.complete(a["control"]) is not None:
            other = read_json(ctx.runs / PAIR / a["control"] / "plan.json")
            differ = [k for k in {*plan, *other} - {"reward", "steps", "task", "id", "name", "run"}
                      if plan.get(k) != other.get(k)]
            if differ or steps(plan) != steps(other):
                problems.append(f"{id}: differs from {a['control']} in {differ or ['steps']}")
        for k, up in enumerate(read_jsonl(ctx.runs / PAIR / id / "updates.jsonl"), 1):
            parts = [up, *(up.get("tries") or [])]
            if any(x.get("strict_rewards") is None or x.get("language_ok") is None or x["rewards"] !=
                   [int(bool(s) and bool(l)) for s, l in zip(x["strict_rewards"], x["language_ok"])] for x in parts):
                problems.append(f"{id}: update {k} was not trained on answer and language")
                break
    check["ok"] = not problems
    return path, rows + extra, check


def report(result):
    out = ["== design v24 (RLVR that rewards a right answer in the question language; Qwen3 and OLMo 3 on Bengali): "
           "configs/prereg-v24.json"]
    for fam, F in result["families"].items():
        out.append(f"family {fam} (Holm {F['holm']}; {'complete' if F['complete'] else 'incomplete'})")
        for k in F["tests"]:
            t = result["tests"][k]
            out.append(f"  {k} {t['estimand']}: mean {_f(t['mean'])} se {_f(t['se'])} pairs {t['pairs']}/"
                       f"{t['pairs_expected']} p {_f(t['p'], 4)} Holm {_f(t['p_holm'], 4)} mde {_f(t['mde'])} -> "
                       f"{t['verdict']}")
    shown = ("r", "joint", "acc", "strict_acc", "strict_joint", "delivered", "truncated", "tokens")
    for s, m in result["measured"].items():
        for where, title in (("levels", "grid limit"), ("long", "longer limit")):
            out.append(f"{s}, {title} (percent; evaluations finished in brackets)")
            for p, v in m[where].items():
                out.append(f"  {p:12s} [{v['evaluations']}] " + "  ".join(f"{f} {_f(v[f])}" for f in shown))
        out.append(f"{s}, training batches: responses that fail the language check, by quarter of the run")
        for p, v in m["training_batch"].items():
            out.append(f"  {p:12s} [{v['runs']}] " + " ".join(_f(x) for x in v["fail_share_by_quarter"])
                       + f"  among right answers {_f(v['not_language_among_correct'])}")
    if result.get("earlier_reward"):
        out.append("finished v16 runs with the same two rewards, exploratory: J / acc / r, answer only -> answer and language")
        for s, x in result["earlier_reward"].items():
            out.append(f"  {s} [{x['pairs']}] " + "  ".join(
                f"{f} {_f(x['answer_' + f])} -> {_f(x['language_' + f])}" for f in ("joint", "acc", "r")))
    return "\n".join(out)


def write_v24(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v24.json"
    result = analyze(ctx)
    _, _, result["records"] = records(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
