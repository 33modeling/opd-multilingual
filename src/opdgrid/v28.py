"""Persistence after short OPD, single-language transfer and paired response diagnostics."""
from __future__ import annotations

import math
from pathlib import Path

from . import v28_indic
from .grid import (
    PAIR,
    build_plan,
    build_queue,
    eval_hours,
    eval_items,
    gpus_for,
    max_new,
    size_factor,
    tag,
    task,
    v4_arm_id,
)
from .records import read_rows, summarize_eval
from .util import (
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    shuffled,
    write_json,
    write_jsonl,
)
from .v6 import check_records, export_records
from .v27 import metrics


def starting_point(done, step):
    if step is None:
        return done
    snap = done["update_snapshots"][str(step)]
    return {**snap, "final_policy_hash": snap["policy_hash"]}


def fixed_steps(ctx, p):
    """All continuations see the same items outside the largest v27 OPD subset."""
    v, old = ctx.cfg["v28"], ctx.cfg["v27"]
    seed, u, n = p["seed"], p["unit"], p["updates"]
    split = ctx.splits(seed, u)
    ids = sorted(split["U"])
    if len(set(ids)) != len(ids) or set(ids).intersection(split["F"] + split["S0"]):
        raise ValueError("v28: overlapping splits")
    if p["plan"] == "rl":
        order = shuffled(ids, seed, "v27-recovery")[max(old["budgets"]):]
        order = shuffled(order, seed, "v28-resume")
    else:
        # An identical training set across source languages. Exclude verbatim
        # English copies from every arm, including the English control.
        languages = v["anchor_languages"][p["target"]]
        if u not in languages or any(sorted(ctx.splits(seed, x)["U"]) != ids for x in languages):
            raise ValueError("v28: unpaired anchor items")
        order = []
        for item in shuffled(ids, seed, "v28-anchor"):
            rows = [ctx.dataset.problem(item, x) for x in languages]
            if len({r["gold"] for r in rows}) != 1:
                raise ValueError("v28: inconsistent translations")
            if all(r["question"].strip() and (r["lang"] == "en" or
                   r["question"].strip() != r["english_question"].strip()) for r in rows):
                order.append(item)
    if n > len(order) or n * 4 != p["rollout_budget"] or p["rollout_samples"] != 4:
        raise ValueError("v28: insufficient distinct training items or wrong sample count")
    return [{"method": p["plan"], "item": item, "unit": u, "cycle": 2, "condition": "T-def"}
            for item in order[:n]]


def design(ctx):
    cfg = ctx.cfg
    v, old, E = cfg["v28"], cfg["v27"], cfg["eval"]
    R, T, e = v["record"], old["teacher"], cfg["estimates_hours"]
    gap, n, k = R["snapshot_every"], v["replay_updates"], v["anchor_items"]
    if not (0 < gap <= R["max_gap_updates"] <= 25 and 0 < n <= cfg["splits"]["mgsm"]["U"] - max(old["budgets"])
            and 0 < k <= cfg["splits"]["mgsm"]["U"] and R["curve_samples"] > 0 and R["curve_items"] > 0):
        raise ValueError("v28: incompatible schedules")
    if v["external"] and "mgsm-bn" not in old["languages"]:
        raise ValueError("v28: external evaluation requires the Bengali checkpoints")
    if E["samples"] != 4:
        raise ValueError("v28 requires four held-out samples per question")
    tasks, panels = [], []

    def evaluate(name, adapter, lang, block, external=False):
        size = 64 if external else eval_items(ctx, lang, E.get("limit_per_set"))
        h = eval_hours(cfg, s, lang, E["samples"], size)
        tasks.append(task(name, block, "eval", [adapter], h, student=s, adapter=adapter, language=True,
                          unit=lang, samples=E["samples"], **({"split": v28_indic.SPLIT} if external else {})))
        return name

    def train(run, start, unit, method, count, block, *, step=None):
        teacher = T if method == "opd" else None
        extra = {"teacher": T, "objective": "rkl_sample", "condition": "T-def"} if teacher else {}
        if step is not None:
            extra["v28_start_step"] = step
        rate = e[f"{method}_128"] * size_factor(cfg, s)
        if teacher:
            rate += e["teacher_pass_128"] * size_factor(cfg, T)
        tasks.append(task(run, block, "train", [start], rate * count / 128, gpus_for(cfg, s, teacher),
                          student=s, unit=unit, target=u, seed=seed, start=start, plan=method, v28=True,
                          updates=count, rollout_samples=4, rollout_budget=count * 4, snapshot_every=gap,
                          record_cost=True, **extra))
        curve_h = eval_hours(cfg, s, u, R["curve_samples"], eval_items(ctx, u, R["curve_items"]))
        tasks.append(task(run + "/curve", "v28-curve", "eval", [run], curve_h * (1 + math.ceil(count / gap)),
                          student=s, unit=u, adapter=run, samples=R["curve_samples"], language=True,
                          curve=True, limit=R["curve_items"]))
        return evaluate(run + "/eval", run, u, block)

    def panel(group, lang, **points):
        panels.append({"comparison": group, "unit": lang, "student": tag(s), "seed": seed, "points": points})

    for seed in old["seeds"]:
        for s in old["students"]:
            handoff = f"handoff/{tag(s)}/s{seed}"
            before = f"start/{tag(s)}/s{seed}/"
            for u in old["languages"]:
                suffix = f"{tag(s)}/{u}/s{seed}"
                rl = v4_arm_id("rl", s, None, u, seed)
                maximum = max(old["budgets"])
                opd = f"v27/full-{maximum}/{suffix}"
                control = train(f"v28/resume-0/{suffix}", rl, u, "rl", n, "v28-resume")
                for b in old["budgets"]:
                    start = opd + ("/eval" if b == maximum else f"/eval-u{b}")
                    final = train(f"v28/resume-{b}/{suffix}", opd, u, "rl", n, "v28-resume", step=b)
                    panel(f"resume-{b}", u, sft=before+u, rl=rl+"/eval", opd=start, resumed=final, control=control)
                if u == "mgsm-bn" and v["external"]:
                    panel("external", u, **{
                        name: evaluate(f"v28/external/{suffix}/{name}", adapter, u, "v28-external", True)
                        for name, adapter in [("sft", handoff), ("rl", rl), ("opd", opd), ("resumed", final.removesuffix("/eval")),
                                              ("control", control.removesuffix("/eval"))]})
            for u, sources in v["anchor_languages"].items():
                suffix = f"{tag(s)}/{u}/s{seed}"
                rl = v4_arm_id("rl", s, None, u, seed)
                if len(set(sources)) != len(sources) or not {"mgsm-en", u} <= set(sources):
                    raise ValueError("v28: anchor controls missing")
                endpoints = {}
                for src in sources:
                    run = f"v28/anchor/{suffix}/{src}"
                    endpoints[src] = train(run, rl, src, "opd", k, "v28-anchor")
                    if src == "mgsm-en" and u == v["transfer_source"]:
                        for target in v["transfer_targets"]:
                            path = f"v28/cross/{suffix}/{target}"
                            panel("transfer", target, sft=before+target,
                                  rl=evaluate(path+"/rl", rl, target, "v28-transfer"),
                                  opd=evaluate(path+"/en", run, target, "v28-transfer"))
                panel("anchor", u, sft=before+u, rl=rl+"/eval", **endpoints)
    return tasks, panels


def experiment(ctx, existing):
    tasks, panels = design(ctx)
    by = {t["id"]: t for t in existing}
    for t in tasks:
        name, p = t["id"], t["params"]
        if name in by or any(dep not in by for dep in t["deps"]):
            raise ValueError(f"v28: duplicate or missing dependency for {name}")
        if t["kind"] == "train":
            src = by[p["start"]]["params"]
            if (src["student"] != p["student"] or src["unit"] != p["target"] or src["seed"] != p["seed"]
                    or ("v28_start_step" in p and (src.get("v27_arm") != "full" or
                        src.get("snapshot_every") != 1 or src["updates"] < p["v28_start_step"]))
                    or ("v28_start_step" not in p and (src.get("plan") != "rl" or src.get("reward", "strict") != "strict"))):
                raise ValueError(f"v28: incompatible start for {name}")
        by[name] = t
    for panel in panels:
        for endpoint in panel["points"].values():
            if endpoint not in by or by[endpoint]["params"]["unit"] != panel["unit"]:
                raise ValueError(f"v28: missing control {endpoint}")
    return tasks


def _audit_evaluation(ctx, t, step=None):
    """Verify generated evaluation rows against the source model, samples, input IDs and task metadata."""
    p, name, E = t["params"], t["id"], ctx.cfg["eval"]
    adapter, unit = p["adapter"], p["unit"]
    done = ctx.complete(name)
    source = ctx.complete(adapter)
    if not source or not done:
        raise ValueError("evaluation without its model or completion")
    inputs = p.get("split") == v28_indic.SPLIT
    items = (v28_indic.problems(ctx.root) if inputs else
             ctx.dataset.eval_problems(unit, limit=p.get("limit") or E.get("limit_per_set")))
    if step is None:
        info, stem = done, "eval"
        checkpoint = starting_point(source, p.get("v27_update"))
    else:
        info, stem = done["points"][str(step)], f"curve-u{step}"
        if step == 0:
            plan = read_json(ctx.runs / PAIR / adapter / "plan.json")
            checkpoint = starting_point(ctx.complete(plan["start"]["task"]), plan.get("v28_start_step"))
        else:
            checkpoint = starting_point(source, step if step != source["updates"] else None)
    folder = ctx.runs / PAIR / name
    meta = read_json(folder / f"{stem}.json")
    path = folder / f"{stem}.rows.jsonl.gz"
    policy = checkpoint["final_policy_hash"]
    expected = {"task": name, "unit": unit, "policy_hash": policy, "update": step,
                "adapter_task": adapter, "eval_seed": E["eval_seed"], "samples": p["samples"],
                "max_new_tokens": max_new(ctx.cfg, "eval", unit)}
    if (not policy or any(meta.get(k) != value for k, value in expected.items())
            or sha256_file(path) != info["rows_sha256"]):
        raise ValueError(f"{stem}: wrong policy, settings or row digest")
    rows = read_rows(path)
    expected_ids = sorted((unit, q["id"], q["set"], i) for q in items for i in range(p["samples"]))
    if (sorted((r["unit"], r["id"], r["set"], r["sample"]) for r in rows) != expected_ids or
            any(r["language_match"] != int(r["r"] is not None and r["r"] >= .5) for r in rows)):
        raise ValueError(f"{stem}: inconsistent items or language scores")
    measured = summarize_eval(rows)["combined"]
    if any(info[k] != measured[k] or meta["combined"][k] != measured[k] for k in ("acc", "strict_acc")):
        raise ValueError(f"{stem}: inconsistent rewards")
    return {"policy_hash": policy, "rows_sha256": info["rows_sha256"], **_metrics(rows)}


def _metrics(rows):
    return {**metrics(rows), "numeric_joint": 100 * sum(
        bool(r["lenient"] and r["language_match"]) for r in rows) / len(rows)}


def records(ctx, path=None):
    queue = {t["id"]: t for t in build_queue(ctx)}
    runs = [({**p, "method": p["plan"], "variant": ":" + p["target"],
              "teacher": p.get("teacher"), "block": t["block"]}, name, t)
            for name, t in queue.items() if t["kind"] == "train" and (p := t["params"]).get("v28")]
    spec = ctx.cfg["v28"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=spec, name="v28")
    check = check_records(ctx, path, runs=runs, record=spec, name="v28")
    problems = check["problems"]
    for p, run, t in runs:
        done = ctx.complete(run)
        if not done:
            continue
        folder = ctx.runs / PAIR / run
        try:
            start = starting_point(ctx.complete(p["start"]), p.get("v28_start_step"))
            plan = read_json(folder / "plan.json")
            if (done["start_policy_hash"] != start["final_policy_hash"] or done["updates"] != p["updates"]
                    or done["responses"] != p["rollout_budget"] or sha256_json(plan) != done["plan_hash"]
                    or plan != build_plan(ctx, t) or sha256_file(start["adapter"]) != start["adapter_sha256"]
                    or sha256_file(done["adapter"]) != done["adapter_sha256"]):
                raise ValueError("wrong training budget, input checkpoint or plan")
            for up, expected in zip(read_jsonl(folder / "updates.jsonl"), plan["steps"], strict=True):
                if up["item"] != expected["item"] or up["unit"] != p["unit"] or up["responses"] != 4:
                    raise ValueError("wrong training item, language or sample count")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            problems.append(f"{run}: {exc}")
    for row in rows:
        p = queue[row["run"]]["params"]
        row["training_unit"], row["target"] = p["unit"], p["target"]
        row["scale"] = "fraction" if row["series"] == "train_batch" else "percent"
        if row["series"] in ("heldout_eval", "heldout_eval_full"):
            row["unit"] = p["target"]
            for key in ("acc", "strict_acc", "format", "truncated"):
                if row.get(key) is not None:
                    row[key] *= 100
        if row["series"] == "heldout_eval" and row["status"] == "measured":
            try:
                row.update(_audit_evaluation(ctx, queue[row["run"]+"/curve"], row["update"]))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                problems.append(f"{row['run']} curve: {exc}")
    _, panels = design(ctx)
    endpoints = sorted({name for panel in panels for name in panel["points"].values()})
    verified = {}
    for name in endpoints:
        t = queue[name]
        row = {"series": "endpoint", "run": t["params"]["adapter"], "evaluation": name, "unit": t["params"]["unit"], "status": "missing"}
        row["scale"] = "percent"
        if ctx.complete(name):
            try:
                verified[name] = _audit_evaluation(ctx, t)
                row.update(verified[name], status="measured")
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                problems.append(f"{name}: {exc}")
                row["status"] = "invalid"
        rows.append(row)
    for row in rows:
        if row["series"] == "heldout_eval_full" and row["status"] == "measured":
            endpoint = row["run"] + "/eval"
            if endpoint in verified:
                row.update(verified[endpoint])
            else:
                row["status"] = "invalid"
    check["missing_evaluations"] = sum(r["status"] == "missing" for r in rows if r["series"] == "endpoint")
    check["ok"] = not problems
    write_jsonl(path, rows)
    if read_jsonl(path) != rows:
        raise ValueError("v28: exported records differ from the checked data")
    return path, rows, check


def comparisons(panel):
    # Use target-language OPD and no further training as explicit anchor controls.
    group = panel["comparison"]
    if group == "anchor":
        sources = [s for s in panel["points"] if s.startswith("mgsm-")]
        return [(s, "rl") for s in sources] + [(s, panel["unit"]) for s in sources if s != panel["unit"]]
    pairs = [("rl", "sft"), ("opd", "rl")]
    if group != "transfer":
        pairs.extend([("resumed", "opd"), ("resumed", "control"), ("resumed", "rl")])
    return pairs


def summarize(panels, values, seeds, valid=True):
    from .v27 import paired
    groups = {}
    for panel in panels:
        key = " ".join(panel[k] for k in ("comparison", "unit", "student"))
        groups.setdefault(key, []).append(panel)
    out = {}
    for key, group in groups.items():
        if sorted(p["seed"] for p in group) != sorted(seeds):
            raise ValueError("v28: expected each seed exactly once")
        contrasts = {}
        for a, b in comparisons(group[0]):
            estimates = {}
            for metric in ("r", "acc", "strict_acc", "numeric_joint", "joint", "truncated", "no_letters"):
                diffs = []
                for p in group:
                    x, y = [values.get(p["points"][arm], {}).get(metric) for arm in (a, b)]
                    if x is not None and y is not None:
                        diffs.append(x - y)
                complete = valid and len(diffs) == len(seeds)
                estimates[metric] = {**(paired(diffs) if complete else {"mean": None, "pairs": len(diffs),
                                                                        "ci95": None}),
                                     "estimate": sum(diffs)/len(diffs) if complete else None}
            contrasts[f"{a} minus {b}"] = estimates
        out[key] = contrasts
    return out


def _rows(ctx, name):
    return read_rows(ctx.runs / PAIR / name / "eval.rows.jsonl.gz")


def analyze(ctx):
    """Recompute all paired contrasts with the rescore module's replacement rows."""
    _, panels = design(ctx)
    names = {n for p in panels for n in p["points"].values()}
    data = {name: _metrics(_rows(ctx, name)) for name in names if ctx.complete(name)}
    return {"measured": summarize(panels, data, ctx.cfg["v27"]["seeds"])}


def write_v28(ctx, path=None):
    from .v28_analysis import analyze as diagnostics
    path = Path(path) if path else ctx.runs / "analysis" / "v28.json"
    _, rows, check = records(ctx)
    _, panels = design(ctx)
    data = {r["evaluation"]: r for r in rows if r["series"] == "endpoint" and r["status"] == "measured"}
    # Run the text diagnostics on one prespecified budget rather than selecting the best test outcome.
    budget = max(ctx.cfg["v27"]["budgets"])
    detail = []
    for panel in panels:
        if panel["comparison"] not in (f"resume-{budget}", "external"):
            continue
        entry = {**panel, "status": "missing"}
        if all(n in data for n in panel["points"].values()):
            try:
                items = (v28_indic.problems(ctx.root) if panel["comparison"] == "external" else
                         ctx.dataset.eval_problems(panel["unit"], limit=ctx.cfg["eval"].get("limit_per_set")))
                stages = {name: _rows(ctx, task_id) for name, task_id in panel["points"].items()}
                entry.update(status="measured", diagnostics=diagnostics(stages, items, ctx.identifier))
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                check["problems"].append(f"{panel}: {exc}")
                entry["status"] = "invalid"
                check["ok"] = False
        detail.append(entry)
    result = {"records": check, "diagnostics": detail, "panels": panels,
              "measured": summarize(panels, data, ctx.cfg["v27"]["seeds"], check["ok"])}
    write_json(path, result)
    return path, result


def report(result):
    a = result["diagnostics"]
    lines = ["== design v28 (exploratory, paired changes in percentage points)",
             f"verified item analyses: {sum(x['status']=='measured' for x in a)}/{len(a)}",
             "group, evaluation language, student, comparison: language share / numeric accuracy / numeric joint / complete joint"]
    def show(x):
        return "-" if x["estimate"] is None else f"{x['estimate']:+.2f}"
    for key, pairs in result["measured"].items():
        for contrast, scores in pairs.items():
            if not any(x["estimate"] is not None for x in scores.values()):
                continue
            lines.append(f"{key} {contrast}: " + " / ".join(show(scores[k])
                         for k in ("r", "acc", "numeric_joint", "joint")))
    if len(lines) == 3:
        lines.append("No complete paired comparison.")
    return "\n".join(lines)
