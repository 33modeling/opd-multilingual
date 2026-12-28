"""Design v25: supplementary comparisons for the language reward of design v24 (docs/v25.md).

  languages  RLVR from the SFT start with the reward strict+lang on Chinese and Spanish (Qwen3 1.7B and 4B).
             Control: the finished answer-only runs of v19.
  schedule   the same reward and the scheduled language reward of arXiv 2606.15080 (v17.components "adaptive-lang") on
             Bengali, both with the 2,048-token rollout limit that the scheduled reward was built with here.
             Controls: finished answer-only (v14 rl+len2048) and fixed-bonus (v21 credit-bounded-lang) runs.
  long       2,048 responses with strict+lang on Bengali: Qwen3 from the SFT start (control: v21 long-rl) and OLMo 3 after
             reverse-KL OPD (reference: the OPD model it starts from).

Every new run takes the parameters of a finished run and changes only the settings named in `change`. The queue refuses the
design when a finished run or evaluation is absent. Spanish uses the sentence identifier of the evaluation for the
language check, because its script does not tell it from English.

Tests (configs/prereg-v25.json; pair = cluster = (student, seed), v14.clustered, Holm per family):
  language_r   r(strict+lang) - r(answer only) > 0 in each language
  language_J   J(strict+lang) - J(answer only) != 0 in each language
  schedule     J, three two-sided contrasts: strict+lang - answer only, scheduled - answer only, strict+lang - scheduled
  long         J after 2,048 responses, strict+lang - answer only, != 0 (Qwen3); r after 2,048 responses with strict+lang
               - r(OPD) > -margin_keep_pp (OLMo 3)
"""
from __future__ import annotations

import json
from pathlib import Path

from .grid import (PAIR, build_queue, eval_hours, eval_items, gpus_for, max_new, script_language_unit, size_factor, tag,
                   task, v4_arm_id)
from .records import read_rows
from .stats import holm, mde
from .util import read_json, read_jsonl, write_json
from .v14 import clustered
from .v19 import ALPHA, FIELDS, _f, _mean, record
from .v21 import name as v21_name, prompt_eval_id
from .v6 import check_records, export_records

GATE = "strict+lang"
SCHEDULED = "adaptive-lang"
BLOCKS = ("languages", "schedule", "long", "retain")
SHOWN = ("r", "joint", "acc", "strict_acc", "strict_joint", "delivered", "truncated", "tokens")
LEVELS = (*dict.fromkeys((*FIELDS, "match", "joint", "strict_joint", "delivered")),)


def cells(cfg):
    """[{block, student, unit, seed, key, runs {point: training id}, new {point: (finished run it copies, change)},
    evals, long}]. evals: point -> evaluation at the grid limit; long: at 2,048 tokens where the block compares it."""
    V, out = cfg["v25"], []
    qwen = [(s, seed) for s in V["students"] for seed in V["seeds"]]
    if len(set(qwen)) != len(qwen) or V["main_unit"] in V["languages"] or not script_language_unit(V["main_unit"]):
        raise ValueError("v25: repeated cells, or a main unit that is also one of the languages or has no script rule")

    def cell(block, s, u, seed, runs, new, long=None, start=None):
        evals = {p: f"{id}/eval" for p, id in runs.items()}
        evals["start"] = start or f"start/{tag(s)}/s{seed}/{u}"
        out.append({"block": block, "student": s, "unit": u, "seed": seed, "key": (tag(s), u, seed), "runs": runs,
                    "new": new, "evals": evals, "long": long or {}})

    for u in V["languages"]:
        for s, seed in qwen:
            runs = {"rl": v4_arm_id("rl", s, None, u, seed), "rl+lang": v4_arm_id("rl", s, None, u, seed, variant="+lang")}
            cell("languages", s, u, seed, runs, {"rl+lang": ("rl", {
                "reward": GATE, **({} if script_language_unit(u) else {"language_id": True})})})
    u, cap = V["main_unit"], int(V["schedule"]["rollout_max_new"])
    for s, seed in qwen:
        arm = lambda v: v4_arm_id("rl", s, None, u, seed, variant=v)  # noqa: E731,B023
        runs = {"rl": arm(f"+len{cap}"), "bonus": v21_name("credit-bounded-lang", s, u, seed),
                "rl+lang": arm(f"+lang+len{cap}"), "scheduled": arm(f"+{SCHEDULED}+len{cap}")}
        long = {"rl": prompt_eval_id(runs["rl"], "default", cap), "bonus": f"{runs['bonus']}/eval{cap}",
                **{p: f"{runs[p]}/v25-eval/{cap}" for p in ("rl+lang", "scheduled")}}
        cell("schedule", s, u, seed, runs, {"rl+lang": ("rl", {"reward": GATE}), "scheduled": ("rl", {"reward": SCHEDULED})},
             long)
    L = V["long"]
    more = {"updates": int(L["updates"]), "rollout_budget": int(L["budget"]),
            "snapshot_responses": [int(k) for k in L["points"]]}
    for s, seed in qwen:
        runs = {"rl": v21_name("long-rl", s, u, seed),
                "rl+lang": v4_arm_id("rl", s, None, u, seed, variant=f"+lang+b{L['budget']}")}
        cell("long", s, u, seed, runs, {"rl+lang": ("rl", {"reward": GATE})})
    R = L["retain"]
    for seed in R["seeds"]:
        s = R["student"]
        runs = {"rkl": v4_arm_id("opd", s, R["teacher"], u, seed, objective="rkl_sample"),
                "rkl>rl": v4_arm_id("rl", s, None, u, seed, variant="+after-rkl_sample"),
                "rkl>rl+lang": v4_arm_id("rl", s, None, u, seed, variant=f"+lang+b{L['budget']}+after-rkl_sample")}
        cell("retain", s, u, seed, runs, {"rkl>rl+lang": ("rkl>rl", {"reward": GATE, **more})})
    return out


def compared(c):
    """The RLVR runs of a cell, whose curves and records are exported: every point except the OPD model."""
    return [p for p in c["runs"] if p != "rkl"]


def experiment(ctx, existing):
    """New tasks in queue order: trainings with their evaluations by block, then curves. existing: the queue so far."""
    cfg = ctx.cfg
    V, e, E, R = cfg["v25"], cfg["estimates_hours"], cfg["eval"], cfg["v25"]["record"]
    by, out = {t["id"]: t for t in existing}, []

    def add(id, block, kind, deps, hours, params, gpus=1):
        if id in by:
            if by[id]["kind"] != kind or by[id]["params"] != params:
                raise ValueError(f"v25: {id} exists with other parameters")
            return
        if any(d not in by for d in deps):
            raise ValueError(f"v25: {id} needs {[d for d in deps if d not in by]}, not in the queue")
        by[id] = task(id, block, kind, deps=deps, hours=hours, gpus=gpus, **params)
        out.append(by[id])

    def ev_h(s, u, limit=None):
        return eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))) \
            * (limit / max_new(cfg, "eval", u) if limit else 1)

    def budget(p):
        return int(p.get("updates") or cfg["train"]["rl"]["updates"])

    all_cells = cells(cfg)
    for c in all_cells:
        s, u, block = c["student"], c["unit"], f"v25-{c['block']}"
        finished = [i for p, i in (*c["runs"].items(), *c["evals"].items(), *c["long"].items()) if p not in c["new"]]
        absent = [i for i in finished if i not in by]
        if absent:
            raise ValueError(f"v25: finished runs or evaluations not in the queue: {absent}")
        for p, (source, change) in c["new"].items():
            id, params = c["runs"][p], {**by[c["runs"][source]]["params"], **change}
            if params.get("snapshot_every") != int(R["snapshot_every"]) or "reward" in by[c["runs"][source]]["params"]:
                raise ValueError(f"v25: {c['runs'][source]} is not an answer-only run with adapters every "
                                 f"{R['snapshot_every']} updates")
            length = params.get("rollout_max_new", cfg["lengths"]["rollout"]) / cfg["lengths"]["rollout"]
            add(id, block, "train", [params["start"]], e["rl_128"] * size_factor(cfg, s) * budget(params) / 128 * length,
                params, gpus_for(cfg, s))
            base = {"student": s, "adapter": id, "unit": u, "samples": E["samples"], "language": True}
            add(c["evals"][p], block, "eval", [id], ev_h(s, u), base)
            if p in c["long"]:
                k = int(V["schedule"]["rollout_max_new"])
                add(c["long"][p], block, "eval", [id], ev_h(s, u, k), {**base, "max_new": k})
    for c in all_cells:
        s, u = c["student"], c["unit"]
        for p in compared(c):
            id = c["runs"][p]
            n = 2 + budget(by[id]["params"]) // int(R["snapshot_every"])
            if f"{id}/curve" not in by:
                add(f"{id}/curve", "v25-curve", "eval", [id],
                    n * eval_hours(cfg, s, u, int(R["curve_samples"]), eval_items(ctx, u, int(R["curve_items"]))),
                    {"student": s, "adapter": id, "unit": u, "curve": True, "samples": int(R["curve_samples"]),
                     "limit": int(R["curve_items"]), "language": True})
    return out


# ================================================================ analysis
def spec(V):
    """{test: (family, block, unit, field, point, reference, kind)}"""
    out, main = {}, V["main_unit"]
    for u in V["languages"]:
        out[f"L-{u[5:]}"] = ("language_r", "languages", u, "r", "rl+lang", "rl", "greater")
    for u in V["languages"]:
        out[f"J-{u[5:]}"] = ("language_J", "languages", u, "joint", "rl+lang", "rl", "two-sided")
    out["gate-plain"] = ("schedule", "schedule", main, "joint", "rl+lang", "rl", "two-sided")
    out["scheduled-plain"] = ("schedule", "schedule", main, "joint", "scheduled", "rl", "two-sided")
    out["gate-scheduled"] = ("schedule", "schedule", main, "joint", "rl+lang", "scheduled", "two-sided")
    out["J-long"] = ("long", "long", main, "joint", "rl+lang", "rl", "two-sided")
    out["K-long"] = ("long", "retain", main, "r", "rkl>rl+lang", "rkl", "noninf")
    return out


def contrast(ctx, cs, field, a, b, where="evals"):
    out = []
    for c in cs:
        x, y = ((record(ctx, c[where][p]) or {}).get(field) for p in (a, b))
        if x is not None and y is not None:
            out.append((c["key"], x - y))
    return out


def joint_at(ctx, id, thresholds):
    """{threshold: percent of responses with the right last number and r at or above it} from the stored responses."""
    path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
    if ctx.complete(id) is None or not path.exists():
        return None
    rows = read_rows(path)
    return {str(k): 100 * sum(bool(x["lenient"]) and x.get("r") is not None and x["r"] >= k for x in rows) / len(rows)
            for k in thresholds} if rows else None


def threshold_table(ctx, groups, thresholds):
    """{group: {contrast: {threshold: [mean difference in J, pairs]}}}; groups: {name: (cells, [(point, reference)])}."""
    out = {}
    for g, (cs, pairs) in groups.items():
        for a, b in pairs:
            both = [(x, y) for c in cs for x, y in [[joint_at(ctx, c["evals"][p], thresholds) for p in (a, b)]] if x and y]
            out.setdefault(g, {})[f"{a} - {b}"] = {str(k): [_mean([x[str(k)] - y[str(k)] for x, y in both]), len(both)]
                                                   for k in thresholds}
    return out


def analyze(ctx):
    from .v24 import cells as v24_cells
    V, all_cells = ctx.cfg["v25"], cells(ctx.cfg)
    keep, S = float(V["margin_keep_pp"]), V.get("signflip") or {}
    of = lambda block, unit=None: [c for c in all_cells if c["block"] == block and unit in (None, c["unit"])]  # noqa: E731
    tests, families = {}, {}
    for k, (fam, block, unit, field, a, b, kind) in spec(V).items():
        cs = of(block, unit)
        text = f"{ {'joint': 'J'}.get(field, field)}({a}) - {({'joint': 'J'}).get(field, field)}({b})" + \
            {"two-sided": " != 0", "greater": " > 0"}.get(kind, f" > -{keep:g} pp") + f", {block} {unit[5:]}"
        tests[k] = dict(clustered(contrast(ctx, cs, field, a, b), len(cs), kind, keep if kind == "noninf" else None, S),
                        family=fam, estimand=text)
    for fam in dict.fromkeys(t["family"] for t in tests.values()):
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
    for block in BLOCKS:
        for s, u in dict.fromkeys((c["student"], c["unit"]) for c in of(block)):
            cs = [c for c in of(block, u) if c["student"] == s]
            level = lambda where, points: {p: {  # noqa: E731
                "evaluations": sum(record(ctx, c[where][p]) is not None for c in cs),            # noqa: B023
                **{f: _mean([(record(ctx, c[where][p]) or {}).get(f) for c in cs]) for f in LEVELS}} for p in points}
            measured[f"{block} {tag(s)} {u[5:]}"] = {"levels": level("evals", cs[0]["evals"]),
                                                     "long": level("long", cs[0]["long"])}
    groups = {f"languages {u[5:]}": (of("languages", u), [("rl+lang", "rl")]) for u in V["languages"]}
    groups["schedule bn"] = (of("schedule"), [("rl+lang", "rl"), ("scheduled", "rl"), ("rl+lang", "scheduled")])
    groups["long bn"] = (of("long"), [("rl+lang", "rl")])
    if ctx.cfg.get("v24"):
        for g in ("olmo", "qwen"):
            groups[f"v24 {g} bn"] = ([c for c in v24_cells(ctx.cfg) if c["group"] == g],
                                     [("rl+lang", "rl"), ("rkl>rl+lang", "rkl>rl")])
    return {"design": V["design"], "tests": tests, "families": families, "measured": measured,
            "thresholds": threshold_table(ctx, groups, V["thresholds"]),
            "note": "pp; r = share of the explanation in the question language; joint (J) = last number right and r >= 0.5 "
                    "on the same response; long = the same models evaluated with 2,048 tokens"}


# ================================================================ records
def train_runs(ctx):
    tasks, out, seen = {t["id"]: t for t in build_queue(ctx)}, [], set()
    for c in cells(ctx.cfg):
        for p in compared(c):
            id = c["runs"][p]
            if id not in seen:
                seen.add(id)
                source = c["new"].get(p)
                out.append(({"block": f"v25-{c['block']}", "method": "rl", "objective": None, "variant": f":{p}",
                             "student": c["student"], "teacher": None, "unit": c["unit"], "seed": c["seed"], "point": p,
                             "start": tasks[id]["params"]["start"], "source": source and c["runs"][source[0]]},
                            id, tasks[id]))
    return out


def reward_ok(row, key):
    """True when one sampled group stores the outcome scores and the reward or advantage that the rule `key` gives."""
    s, ok = row.get("strict_rewards"), row.get("language_ok")
    if s is None or ok is None:
        return False
    if key == GATE:
        return row["rewards"] == [int(bool(a) and bool(b)) for a, b in zip(s, ok)]
    w = row.get("language_weight")     # the scheduled reward: strict x (1 + w x language), 0.2 <= w <= 2
    return row["rewards"] == s and w is not None and .2 - 1e-9 <= w <= 2 + 1e-9 and all(
        abs(x - a * (1 + w * b)) < 1e-6 for x, a, b in zip(row["scaled_scores"], s, ok))


def trained_reward(ctx, rows):
    """`rewards` of the rules of v17 holds the answer score. Name it strict_reward in the two arms trained with them, and
    export the scheduled reward with its weight. The fixed bonus enters the advantage and has no scalar reward."""
    updates = {}
    for r in rows:
        if r["series"] == "train_language" and r["status"] == "measured" and r["arm"] in ("scheduled", "bonus"):
            if r["run"] not in updates:
                updates[r["run"]] = read_jsonl(ctx.runs / PAIR / r["run"] / "updates.jsonl")
            up = updates[r["run"]][r["update"] - 1]
            tries = up.get("tries") or [up]
            r["strict_reward"] = r.pop("reward")
            if all("scaled_scores" in t for t in tries):
                r.update(reward=_mean([x for t in tries for x in t["scaled_scores"]]),
                         language_weight=_mean([t["language_weight"] for t in tries]))
    return rows


def records(ctx, path=None):
    """Export runs-grid/analysis/v25-records.jsonl (all compared runs, every update and every 25 updates) and check the new
    runs: start, budget, reward of every sampled group, and that the plan differs from its source in the named settings."""
    from .v24 import language_series
    R = {**ctx.cfg["v6"]["record"], **ctx.cfg["v25"]["record"]}
    runs = train_runs(ctx)
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v25")
    extra = trained_reward(ctx, language_series(ctx, runs))
    with open(path, "a") as handle:
        for r in extra:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=R, name="v25")
    problems = check["problems"]
    for a, id, t in runs:
        if ctx.complete(id) is None or not a["source"]:
            continue
        plan, p = read_json(ctx.runs / PAIR / id / "plan.json"), t["params"]
        if (plan.get("start") or {}).get("task") != a["start"]:
            problems.append(f"{id}: started from {(plan.get('start') or {}).get('task')}, registered {a['start']}")
        if plan.get("rollout_budget") != p.get("rollout_budget", ctx.cfg["train"]["rollout_budget"]):
            problems.append(f"{id}: budget {plan.get('rollout_budget')}")
        if plan.get("reward") != p["reward"]:
            problems.append(f"{id}: reward {plan.get('reward')}")
        if ctx.complete(a["source"]) is not None:
            other = read_json(ctx.runs / PAIR / a["source"] / "plan.json")
            free = {"reward", "task", "id", "name", "run"} | ({"steps", "rollout_budget", "snapshot_responses"}
                                                             if a["point"] == "rkl>rl+lang" else set())
            differ = sorted(k for k in {*plan, *other} - free if plan.get(k) != other.get(k))
            if differ:
                problems.append(f"{id}: differs from {a['source']} in {differ}")
        for k, up in enumerate(read_jsonl(ctx.runs / PAIR / id / "updates.jsonl"), 1):
            if not all(reward_ok(x, p["reward"]) for x in (up, *(up.get("tries") or []))):
                problems.append(f"{id}: update {k} was not trained on the reward {p['reward']}")
                break
    check["ok"] = not problems
    return path, rows + extra, check


def report(result):
    out = ["== design v25 (supplement to v24: more languages, a scheduled language reward, 2,048 responses): "
           "configs/prereg-v25.json, docs/v25.md"]
    for fam, F in result["families"].items():
        out.append(f"family {fam} (Holm {F['holm']}; {'complete' if F['complete'] else 'incomplete'})")
        for k in F["tests"]:
            t = result["tests"][k]
            out.append(f"  {k} {t['estimand']}: mean {_f(t['mean'])} se {_f(t['se'])} pairs {t['pairs']}/"
                       f"{t['pairs_expected']} p {_f(t['p'], 4)} Holm {_f(t['p_holm'], 4)} mde {_f(t['mde'])} -> "
                       f"{t['verdict']}")
    for k, m in result["measured"].items():
        for where, title in (("levels", "grid limit"), ("long", "2,048 tokens")):
            if m[where]:
                out.append(f"{k}, {title} (percent; evaluations finished in brackets)")
                out += [f"  {p:12s} [{v['evaluations']}] " + "  ".join(f"{f} {_f(v.get(f))}" for f in SHOWN)
                        for p, v in m[where].items()]
    out.append("difference in J when the language check needs another share of the explanation (pairs in brackets)")
    for g, x in result["thresholds"].items():
        for name, v in x.items():
            out.append(f"  {g}: {name}: " + "  ".join(f"r>={k} {_f(m)} [{n}]" for k, (m, n) in v.items()))
    return "\n".join(out)


def write_v25(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v25.json"
    result = analyze(ctx)
    _, _, result["records"] = records(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
