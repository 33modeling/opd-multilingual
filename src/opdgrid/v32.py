"""opd-v30 on French, Japanese and Thai: number of OPD problems, English as the only OPD language, persistence.

The problem order uses the tags of opd-v30, so a seed trains on the same problems in every language when no translation
is a copy of the English text."""
from __future__ import annotations

from pathlib import Path

from .grid import (
    PAIR,
    build_plan,
    build_queue,
    eval_hours,
    eval_items,
    gpus_for,
    size_factor,
    tag,
    task,
    v4_arm_id,
)
from .records import read_rows
from .util import read_json, read_jsonl, sha256_file, sha256_json, shuffled, write_json, write_jsonl
from .v6 import check_records, export_records
from .v27 import paired
from .v28 import _audit_evaluation, _metrics

ENGLISH = "mgsm-en"
FIELDS = ("r", "acc", "strict_acc", "numeric_joint", "joint", "truncated", "no_letters")


def opd_items(ctx, target, seed):
    """The same problems in the same order for both OPD languages. Verbatim English copies are excluded from both."""
    n = max(ctx.cfg["v32"]["budgets"])
    split = ctx.splits(seed, target)
    ids = sorted(split["U"])
    if (len(set(ids)) != len(ids) or set(ids).intersection(split["F"] + split["S0"])
            or sorted(ctx.splits(seed, ENGLISH)["U"]) != ids):
        raise ValueError("v32: overlapping splits or unpaired problems")
    order = []
    for item in shuffled(ids, seed, "v30-opd"):
        own, english = ctx.dataset.problem(item, target), ctx.dataset.problem(item, ENGLISH)
        if own["gold"] != english["gold"]:
            raise ValueError("v32: inconsistent translations")
        if own["question"].strip() and own["question"].strip() != own["english_question"].strip():
            order.append(item)
    if len(order) < n:
        raise ValueError("v32: too few distinct problems")
    return ids, order[:n]


def fixed_steps(ctx, p):
    ids, opd = opd_items(ctx, p["target"], p["seed"])
    if p["plan"] == "opd":
        order = opd
        if p["unit"] not in (p["target"], ENGLISH):
            raise ValueError("v32: unknown OPD language")
    else:   # answer-only RLVR again, on problems no OPD run of this seed has seen
        order = shuffled([x for x in ids if x not in opd], p["seed"], "v30-resume")
    n = p["updates"]
    if n > len(order) or p["rollout_samples"] != 4 or p["rollout_budget"] != 4 * n:
        raise ValueError("v32: too few problems or wrong sample count")
    return [{"method": p["plan"], "item": x, "unit": p["unit"], "cycle": 2, "condition": "T-def"} for x in order[:n]]


def design(ctx):
    cfg = ctx.cfg
    v, E, e, T = cfg["v32"], cfg["eval"], cfg["estimates_hours"], cfg["v32"]["teacher"]
    R, budgets, n = v["record"], v["budgets"], v["replay_updates"]
    if (sorted(set(budgets)) != budgets or budgets[0] < 1 or E["samples"] != 4 or ENGLISH in v["languages"]
            or not 0 < R["snapshot_every"] <= R["max_gap_updates"] <= 25
            or n + max(budgets) > cfg["splits"]["mgsm"]["U"]):
        raise ValueError("v32: incompatible schedule")
    tasks, panels = [], []
    top = max(budgets)
    for seed in v["seeds"]:
        for s in v["students"]:
            for u in v["languages"]:
                suffix, handoff = f"{tag(s)}/{u}/s{seed}", f"handoff/{tag(s)}/s{seed}"
                rl = v4_arm_id("rl", s, None, u, seed)
                full = eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
                dev = eval_hours(cfg, s, u, R["curve_samples"], eval_items(ctx, u, R["curve_items"]))
                base = {"student": s, "unit": u, "language": True}

                def evaluate(name, adapter, block, **extra):
                    tasks.append(task(name, block, "eval", [adapter], full, adapter=adapter, samples=E["samples"],
                                      **base, **extra))
                    return name

                def train(run, start, method, unit, count, block, every):
                    teacher = T if method == "opd" else None
                    rate = e[f"{method}_128"] * size_factor(cfg, s)
                    if teacher:
                        rate += e["teacher_pass_128"] * size_factor(cfg, T)
                    extra = {"teacher": T, "objective": "rkl_sample", "condition": "T-def"} if teacher else {}
                    tasks.append(task(run, block, "train", [start], rate * count / 128, gpus_for(cfg, s, teacher),
                                      student=s, unit=unit, target=u, seed=seed, start=start, plan=method, v32=True,
                                      updates=count, rollout_samples=4, rollout_budget=4 * count, snapshot_every=every,
                                      record_cost=True, **extra))
                    tasks.append(task(f"{run}/curve", "v32-curve", "eval", [run], dev * (1 + -(-count // every)),
                                      adapter=run, samples=R["curve_samples"], limit=R["curve_items"], curve=True, **base))

                points = {"sft": f"start/{tag(s)}/s{seed}/{u}", "rl": f"{rl}/eval",
                          "prompt": evaluate(f"v32/prompt/{suffix}", rl, "v32-prompt", prompt_line="control_language")}
                for name, unit in (("own", u), ("en", ENGLISH)):
                    run = f"v32/{name}/{suffix}"
                    train(run, rl, "opd", unit, top, "v32-opd", 1)
                    for k in budgets:
                        points[f"{name}-{k}"] = evaluate(f"{run}/eval" + (f"-u{k}" if k < top else ""), run, "v32-opd",
                                                         **({"v27_update": k} if k < top else {}))
                for name, start in (("resume-0", rl), (f"resume-{top}", f"v32/own/{suffix}")):
                    run = f"v32/{name}/{suffix}"
                    train(run, start, "rl", u, n, "v32-resume", R["snapshot_every"])
                    points[name] = evaluate(f"{run}/eval", run, "v32-resume")
                panels.append({"unit": u, "student": tag(s), "seed": seed, "handoff": handoff, "points": points})
    return tasks, panels


def experiment(ctx, existing):
    tasks, panels = design(ctx)
    by = {t["id"]: t for t in existing}
    for t in tasks:
        name, p = t["id"], t["params"]
        if name in by or any(d not in by for d in t["deps"]):
            raise ValueError(f"v32: duplicate or missing control for {name}")
        if t["kind"] == "train":
            src = by[p["start"]]["params"]
            if (src["student"] != p["student"] or src["seed"] != p["seed"] or src["unit"] != p["target"]
                    or src.get("reward", "strict") != "strict"
                    or src["plan"] != ("opd" if p["start"].startswith("v32/") else "rl")):
                raise ValueError(f"v32: incompatible start for {name}")
        by[name] = t
    for panel in panels:
        for name in panel["points"].values():
            if name not in by or by[name]["params"]["unit"] != panel["unit"]:
                raise ValueError(f"v32: missing control {name}")
        if by[panel["points"]["sft"]]["params"]["adapter"] != panel["handoff"]:
            raise ValueError("v32: wrong SFT control")
    return tasks


def records(ctx, path=None):
    queue = {t["id"]: t for t in build_queue(ctx)}
    runs = [({**p, "method": p["plan"], "variant": ":" + name.split("/")[1], "teacher": p.get("teacher"),
              "block": t["block"]}, name, t)
            for name, t in queue.items() if t["kind"] == "train" and (p := t["params"]).get("v32")]
    spec = ctx.cfg["v32"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=spec, name="v32")
    # OPD keeps every update and resumed RLVR every snapshot_every updates: each kind is checked against its own rule
    parts = [check_records(ctx, path, runs=[r for r in runs if r[0]["snapshot_every"] == k],
                           record={**spec, "snapshot_every": k}, name="v32")
             for k in sorted({r[0]["snapshot_every"] for r in runs})]
    check = {**parts[0], **{k: sum(c[k] for c in parts) for k in ("runs", "finished", "curves", "missing")}}
    problems = check["problems"] = [x for c in parts for x in c["problems"]]
    for p, run, t in runs:
        done = ctx.complete(run)
        if not done:
            continue
        folder = ctx.runs / PAIR / run
        try:
            start, plan = ctx.complete(p["start"]), read_json(folder / "plan.json")
            if (done["start_policy_hash"] != start["final_policy_hash"] or done["updates"] != p["updates"]
                    or done["responses"] != p["rollout_budget"] or sha256_json(plan) != done["plan_hash"]
                    or plan != build_plan(ctx, t) or sha256_file(done["adapter"]) != done["adapter_sha256"]):
                raise ValueError("wrong budget, start or plan")
            for up, step in zip(read_jsonl(folder / "updates.jsonl"), plan["steps"], strict=True):
                if up["item"] != step["item"] or up["unit"] != p["unit"] or up["responses"] != 4:
                    raise ValueError("wrong training problem, language or sample count")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            problems.append(f"{run}: {exc}")
    for row in rows:   # training rewards are fractions; fixed evaluations are percentages in the target language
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
                row.update(_audit_evaluation(ctx, queue[row["run"] + "/curve"], row["update"]))
            except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                problems.append(f"{row['run']} curve: {exc}")
    for panel in design(ctx)[1]:
        for arm, name in panel["points"].items():
            t = queue[name]
            row = {"series": "endpoint", "scale": "percent", "arm": arm, "run": t["params"]["adapter"], "evaluation": name,
                   "status": "missing", **{k: panel[k] for k in ("unit", "student", "seed")}}
            if ctx.complete(name):
                try:
                    row.update(_audit_evaluation(ctx, t), status="measured")
                    if arm == "prompt":
                        from .v21 import line_text
                        meta = read_json(ctx.runs / PAIR / name / "eval.json")
                        if meta.get("prompt_line") != line_text("control_language", panel["unit"]):
                            raise ValueError("wrong instruction")
                except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
                    problems.append(f"{name}: {exc}")
                    row["status"] = "invalid"
            rows.append(row)
    check["missing_evaluations"] = sum(r["status"] == "missing" for r in rows if r["series"] == "endpoint")
    check["ok"] = not problems
    write_jsonl(path, rows)
    return path, rows, check


def contrasts(cfg):
    top = max(cfg["v32"]["budgets"])
    out = [("rl", "sft"), ("prompt", "rl")]
    out += [(f"{arm}-{k}", "rl") for arm in ("own", "en") for k in cfg["v32"]["budgets"]]
    out += [(f"en-{k}", f"own-{k}") for k in cfg["v32"]["budgets"]]
    return out + [(f"resume-{top}", f"own-{top}"), (f"resume-{top}", "resume-0")]


def summarize(cfg, panels, values):
    """Means over the finished seeds with their number, and paired differences. A missing run is never a zero."""
    groups = {}
    for p in panels:
        groups.setdefault(f"{p['unit']} {p['student']}", []).append(p)
    out = {}
    for key, group in groups.items():
        def at(p, arm, field):
            return values.get(p["points"][arm], {}).get(field)
        levels, diffs = {}, {}
        for arm in group[0]["points"]:
            got = {f: [x for p in group if (x := at(p, arm, f)) is not None] for f in FIELDS}
            levels[arm] = {"seeds": sum(p["points"][arm] in values for p in group),
                           **{f: sum(x) / len(x) if x else None for f, x in got.items()}}
        for a, b in contrasts(cfg):
            diffs[f"{a} minus {b}"] = {f: paired([at(p, a, f) - at(p, b, f) for p in group
                                                 if at(p, a, f) is not None and at(p, b, f) is not None])
                                       for f in FIELDS}
        out[key] = {"expected": len(group), "levels": levels, "differences": diffs}
    return out


def analyze(ctx):
    panels = design(ctx)[1]
    names = {n for p in panels for n in p["points"].values()}
    data = {n: _metrics(read_rows(ctx.runs / PAIR / n / "eval.rows.jsonl.gz")) for n in names if ctx.complete(n)}
    return {"measured": summarize(ctx.cfg, panels, data)}


def write_v32(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v32.json"
    _, rows, check = records(ctx)
    data = {r["evaluation"]: r for r in rows if r["series"] == "endpoint" and r["status"] == "measured"}
    result = {"records": check, "measured": summarize(ctx.cfg, design(ctx)[1], data)}
    write_json(path, result)
    return path, result


def report(result):
    def show(x):
        return "-" if x is None else f"{x:.2f}"

    out = ["== design v32 (French, Japanese and Thai after RLVR: OPD problems, English-only OPD, resumed RLVR; exploratory)",
           "own-N / en-N = OPD on N problems in the question language / in English; resume-N = 100 more RLVR updates after N",
           "means in percent, finished seeds in brackets: question-language share r, last-number accuracy, both, cut off"]
    for key, x in result["measured"].items():
        rows = [f"  {arm} [{v['seeds']}/{x['expected']}] r {show(v['r'])}  acc {show(v['acc'])}  strict_acc "
                f"{show(v['strict_acc'])}  joint {show(v['numeric_joint'])}  truncated {show(v['truncated'])}"
                for arm, v in x["levels"].items() if v["seeds"]]
        for name, v in x["differences"].items():
            if v["r"]["pairs"]:
                ci = v["r"]["ci95"] or (None, None)
                rows.append(f"  {name}: r {show(v['r']['mean'])} [{show(ci[0])}, {show(ci[1])}]  acc {show(v['acc']['mean'])}"
                            f"  joint {show(v['numeric_joint']['mean'])}  seeds {v['r']['pairs']}/{x['expected']}")
        out += [f" {key}", *(rows or ["  no finished evaluation yet"])]
    return "\n".join(out)
