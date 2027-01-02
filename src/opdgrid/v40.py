"""opd-v40. Reading comprehension, nine more languages, other ways to recover the language, and other prompts."""
from __future__ import annotations

from pathlib import Path
from statistics import mean

from . import v33
from .grid import PAIR, build_plan, build_queue, eval_hours, gpus_for, size_factor, tag, task
from .records import read_rows, write_rows
from .util import (MORE_MATH, READING, read_json, read_jsonl, sha256_file, sha256_json, shuffled, write_json,
                   write_jsonl)
from .v22 import languages
from .v27 import paired
from .v28 import _audit_evaluation, _metrics
from .v31 import problems as shared_problems
from .v6 import check_records, export_records

FIELDS = ("r", "acc", "strict_acc", "numeric_joint", "joint", "truncated")
ERRORS = v33.ERRORS


def langs(cfg):
    """The eight languages of the shared RLVR, in its update order."""
    return [u.split("-", 1)[1] for u in languages(cfg["v22"])]


# ================================================================ training plans
def reading_problems(ctx, seed, n):
    """OPD questions: training questions that the RLVR run of this seed never saw."""
    from .v40_data import train_ids
    used = set(ctx.splits(seed, READING + "en")["U"])
    return shuffled([x for x in train_ids() if x not in used], seed, "v40-opd")[:n]


def problem_order(ctx, p):
    n = p["updates"]
    order = reading_problems(ctx, p["seed"], n) if p["unit"].startswith(READING) else shared_problems(ctx, p["seed"])[:n]
    if len(order) != n:
        raise ValueError("v40: too few problems")
    return [(x, p["units"][k % len(p["units"])]) for k, x in enumerate(order)]


def fixed_steps(ctx, p):
    if p["plan"] != "opd" or p["rollout_samples"] != 4 or p["rollout_budget"] != 4 * p["updates"]:
        raise ValueError("v40: wrong budget")
    return [{"method": "opd", "item": x, "unit": u, "cycle": 2, "condition": "T-def"} for x, u in problem_order(ctx, p)]


def solution_plan(ctx, t, plan):
    """Updates on stored teacher solutions of the OPD problems, in the OPD order. A problem without a verified solution
    is passed over and the order starts again, so every run has the same number of updates."""
    p = t["params"]
    start = ctx.complete(p["start"])
    done = ctx.complete(p["solutions"])
    if start is None or done is None:
        raise RuntimeError(f"{t['id']}: the start or the teacher solutions are not complete")
    path = ctx.runs / PAIR / p["solutions"] / "solutions.json"
    if sha256_file(path) != done["solutions_sha256"]:
        raise ValueError(f"{path}: sha256 differs from the recorded value")
    solutions = read_json(path)
    order = problem_order(ctx, p)
    have = [(x, u) for x, u in order if solutions.get(x)]
    if not have:
        raise RuntimeError(f"{p['solutions']}: no verified solution")
    targets, where = [], {}
    for x, u in have:
        where[x] = list(range(len(targets), len(targets) + len(solutions[x])))
        targets += [{"item": x, "unit": u, "response_ids": ids} for ids in solutions[x]]
    steps = []
    for k in range(p["updates"]):
        x, u = have[k % len(have)]
        steps.append({"method": "fixed", "item": x, "unit": u, "cycle": k // len(have),
                      "targets": [where[x][j % len(where[x])] for j in range(4)]})
    plan.update(kind="fixed", objective=p["objective"], targets=targets, steps=steps, solutions=p["solutions"],
                start={"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]},
                items_with_solution=len(have), items=len(order), snapshot_every=p["snapshot_every"])
    return plan


def run_solutions(ctx, t, out):
    """Four teacher samples for each OPD problem in its OPD language; the verified ones are kept."""
    from .grid import reference_text, task_max_new
    from .measure import sample_teacher
    from .records import response_rows
    from .tasks import verified_target
    p, cfg = t["params"], ctx.cfg
    T = cfg["teacher_targets"]
    problems = [ctx.dataset.problem(x, u) for x, u in problem_order(ctx, p)]
    runtime = ctx.runtime(teacher=p["teacher"])
    if T["source"] == "reference":   # tests only
        texts = [reference_text(x) for x in problems]
        ids = [runtime.tokenizer.encode(x, add_special_tokens=False) + [runtime.eos[0]] for x in texts]
        rows = response_rows(texts, problems, response_ids=ids, truncated=[False] * len(ids), executor=ctx.executor,
                             identifier=ctx.identifier, extras=[{"sample": 0, "response_ids": i} for i in ids])
        write_rows(out / "teacher.rows.jsonl.gz", rows)
    else:
        rows = sample_teacher(runtime, problems, condition="T-def", samples=p["samples"],
                              max_new=task_max_new(cfg, "targets", p), label=T["label"] + "-v40", out_dir=out,
                              name="teacher", executor=ctx.executor, identifier=ctx.identifier,
                              batch_seqs=cfg["runtime"]["teacher_sample_batch"])
    by, solutions = {}, {}
    for r in sorted(rows, key=lambda r: r["sample"]):
        by.setdefault(r["id"], []).append({"response_ids": r["response_ids"], "text": r["text"],
                                           "truncated": bool(r["truncated"])})
    for x in problems:
        kept = []
        for sample in by.get(x["id"], []):
            v = verified_target(runtime.tokenizer, [sample], x, runtime.eos, executor=ctx.executor)
            if v and list(v["response_ids"]) not in kept:
                kept.append(list(v["response_ids"]))
        solutions[x["id"]] = kept[:p["keep"]]
    write_json(out / "solutions.json", solutions)
    match = [r["language_match"] for r in rows]
    return {"items": len(problems), "with_solution": sum(map(bool, solutions.values())), "source": T["source"],
            "solutions": sum(map(len, solutions.values())), "language_match": sum(match) / len(match),
            "solutions_sha256": sha256_file(out / "solutions.json")}


# ================================================================ evaluation variants
def mixed_lora(cfg):
    base = cfg["runtime"]["lora"]
    return {**base, "rank": 2 * base["rank"], "alpha": 2 * base["alpha"]}


def mix(first, second, weight):
    """The adapter whose weight change is (1 - weight) * change of `first` + weight * change of `second`. The change is
    B A, so averaging A and B would be another model; the sum needs twice the rank at the same alpha / rank."""
    import torch
    if first.keys() != second.keys() or not 0 <= weight <= 1:
        raise ValueError("v40: adapters of different modules, or a weight outside 0..1")
    out = {}
    for k in first:
        if k.endswith("lora_A"):
            out[k] = torch.cat([first[k], second[k]], 0)
        elif k.endswith("lora_B"):
            out[k] = torch.cat([(1 - weight) * first[k], weight * second[k]], 1)
        else:
            raise ValueError(f"v40: unknown adapter parameter {k}")
    return out


def load_mix(ctx, runtime, p):
    """Loads the interpolated adapter. Returns (policy hash, what it was made of)."""
    from . import lora
    a, b = ctx.complete(p["mix"]["from"]), ctx.complete(p["adapter"])
    if a is None or b is None:
        raise RuntimeError("v40: an adapter of the interpolation is not complete")
    state = mix(ctx.frozen_adapter(p["mix"]["from"])["state"], ctx.frozen_adapter(p["adapter"])["state"],
                p["mix"]["weight"])
    lora.load_adapter_state(runtime.student, state)
    return runtime.policy_hash(), {**p["mix"], "policies": [a["final_policy_hash"], b["final_policy_hash"]]}


def with_prompt(cfg, problems, kind):
    """kind "native": the instruction in the question language. kind "question": the question alone."""
    out = []
    for x in problems:
        text = cfg["v40"]["prompt"]["instructions"][x["lang"]] if kind == "native" else None
        out.append({**x, "user_message": x["question"] + (f"\n{text}" if text else "")})
    return out


# ================================================================ queue
def design(ctx):
    cfg = ctx.cfg
    v, V, e = cfg["v40"], cfg["v22"], cfg["estimates_hours"]
    eight, more, n = langs(cfg), v["more_languages"], v["problems"]
    limit, samples, every = v["test_questions"], cfg["eval"]["samples"], v["record"]["snapshot_every"]
    R, Q = v["recover"], v["prompt"]
    if samples != 4 or n % len(eight) or set(more) & set(eight) or set(Q["instructions"]) != set(eight) - {"en"}:
        raise ValueError("v40: incompatible languages or budget")
    tasks, panels = [], []

    def evaluate(prefix, adapter, block, s, units, k, **extra):
        out = {}
        for u in units:
            out[u] = f"{prefix}/{u}"
            tasks.append(task(out[u], block, "eval", [adapter] + ([extra["mix"]["from"]] if "mix" in extra else []),
                              eval_hours(cfg, s, u, samples, k), student=s, unit=u, adapter=adapter, samples=samples,
                              limit=k, language=True, **extra))
        return out

    def opd(run, block, s, T, seed, start, units, **extra):
        rate = e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)
        tasks.append(task(run, block, "train", [start] + ([extra["teacher_adapter"]] if "teacher_adapter" in extra else []),
                          rate * n / 128, gpus_for(cfg, s, T), student=s, teacher=T, objective="rkl_sample",
                          condition="T-def", unit=units[0], units=units, seed=seed, start=start, plan="opd", v40=True,
                          updates=n, rollout_samples=4, rollout_budget=4 * n, snapshot_every=8, record_cost=True, **extra))

    read, own = [READING + x for x in eight + more], [READING + x for x in eight]
    math = [MORE_MATH + x for x in more]
    for name, m in cfg["v34"]["models"].items():
        s, T = m["student"], m["teacher"]
        for seed in m["seeds"]:
            end = f"{tag(s)}/s{seed}"
            source = {"sft": f"handoff/{end}", "rl": f"{m['start']}/rl/{end}", "en": f"v34/en/{end}",
                      "anchors": f"v34/anchors/{end}"}
            for study, units, block in (("reading", read, "v40-read"), ("math", math, "v40-math")):
                panels.append({"study": study, "model": name, "seed": seed, "points": {
                    a: evaluate(f"v40/{study}/{a}/{end}", x, block, s, units, limit) for a, x in source.items()}})
            run = f"v40/rl/{end}"
            updates = V["student_updates_per_language"] * len(eight)
            tasks.append(task(run, "v40-train", "train", [source["sft"]], e["rl_128"] * size_factor(cfg, s) * updates / 128,
                              gpus_for(cfg, s), student=s, seed=seed, start=source["sft"], plan="rl", unit=own[0],
                              units=own, updates=updates, rollout_budget=4 * updates, snapshot_every=every))
            curve = v["curve_unit"]
            k, j = v["record"]["curve_items"], v["record"]["curve_samples"]
            tasks.append(task(run + "/curve", "v40-curve", "eval", [run],
                              eval_hours(cfg, s, curve, j, k) * (1 - -updates // every), student=s, unit=curve, samples=j,
                              limit=k, language=True, adapter=run, curve=True))
            before = panels[-2]["points"]["sft"]
            points = {"sft": {u: before[u] for u in own}, "rl": evaluate(f"{run}/eval", run, "v40-train", s, own, limit)}
            for arm, units in (("en", own[:1]), ("all", own)):
                if units[0] != READING + "en":
                    raise ValueError("v40: English comes first")
                opd(f"v40/{arm}/{end}", "v40-train", s, T, seed, run, units)
                points[arm] = evaluate(f"v40/{arm}/{end}/eval", f"v40/{arm}/{end}", "v40-train", s, own, limit)
            panels.append({"study": "trained", "model": name, "seed": seed, "points": points})

    s, T, units, k = cfg["v31"]["student"], cfg["v31"]["teacher"], languages(V), int(V["eval"]["language_limit"])
    if n != max(cfg["v31"]["budgets"]):
        raise ValueError("v40: the recovery runs need the v31 budget")
    for seed in cfg["v31"]["seeds"]:
        end = f"{tag(s)}/s{seed}"
        sft, start = f"handoff/{end}", f"v22/rl/{end}"
        old = {"sft": {u: f"v22/start/{end}/{u}" for u in units}, "rl": {u: f"{start}/eval/{u}" for u in units},
               **{f"opd-{a}": {u: f"v31/{a}/{end}/eval/{u}" for u in units} for a in ("en", "all")}}
        points = dict(old)
        for arm, mine in (("en", units[:1]), ("all", units)):
            sol = f"v40/solutions-{arm}/{end}"
            tasks.append(task(sol, "v40-recover", "teacher_targets", [],
                              e["teacher_per_1000_responses"] * n * 4 / 1000 * size_factor(cfg, T), teacher=T, unit=mine[0],
                              units=mine, seed=seed, updates=n, samples=4, keep=4, v40=True))
            for objective in R["solution_losses"]:
                run = f"v40/{objective}-{arm}/{end}"
                teacher = T if objective == "fkl" else None
                rate = e["rl_128"] * size_factor(cfg, s) + (e["teacher_pass_128"] * size_factor(cfg, T) if teacher else 0)
                tasks.append(task(run, "v40-recover", "train", [start, sol], rate * n / 128, gpus_for(cfg, s, teacher),
                                  student=s, teacher=teacher, objective=objective, unit=mine[0], units=mine, seed=seed,
                                  start=start, plan="fixed", solutions=sol, updates=n, snapshot_every=8, v40=True))
                points[f"{objective}-{arm}"] = evaluate(f"{run}/eval", run, "v40-recover", s, units, k)
            run = f"v40/before-{arm}/{end}"   # the teacher is the student itself before RLVR
            opd(run, "v40-recover", s, s, seed, start, mine, teacher_adapter=sft)
            points[f"before-{arm}"] = evaluate(f"{run}/eval", run, "v40-recover", s, units, k)
        for w in R["interpolation"]:
            points[f"mix-{w:g}"] = evaluate(f"v40/mix-{w:g}/{end}", start, "v40-recover", s, units, k,
                                            mix={"from": sft, "weight": w})
        panels.append({"study": "recover", "model": tag(s), "seed": seed, "points": points})
        adapters = {"sft": sft, "rl": start, "opd-en": f"v31/en/{end}", "opd-all": f"v31/all/{end}"}
        for kind in ("native", "question"):
            here = [u for u in units if kind != "native" or u != "mgsm-en"]
            panels.append({"study": f"prompt-{kind}", "model": tag(s), "seed": seed, "points": {
                a: evaluate(f"v40/prompt-{kind}/{a}/{end}", x, "v40-prompt", s, here, k, v40_prompt=kind)
                for a, x in adapters.items()}})
        panels.append({"study": "prompt-default", "model": tag(s), "seed": seed, "points": old})
    return tasks, panels


def experiment(ctx, existing):
    tasks, panels = design(ctx)
    by = {t["id"]: t for t in existing}
    for t in tasks:
        if t["id"] in by or any(d not in by for d in t["deps"]):
            raise ValueError(f"v40: duplicate or missing control for {t['id']}")
        p = t["params"]
        for key in ("start", "adapter"):
            if key in p and by[p[key]]["params"]["student"] != p["student"]:
                raise ValueError(f"v40: incompatible {key} for {t['id']}")
        by[t["id"]] = t
    for panel in panels:
        for point in panel["points"].values():
            for u, name in point.items():
                p = by[name]["params"] if name in by else {}
                k = ctx.cfg["v40"]["test_questions"] if panel["study"] in ("reading", "math", "trained") else \
                    int(ctx.cfg["v22"]["eval"]["language_limit"])
                if (p.get("unit"), p.get("limit"), p.get("samples")) != (u, k, 4):
                    raise ValueError(f"v40: missing or different control {name}")
    return tasks


# ================================================================ records and analysis
def _audit(ctx, t):
    p = t["params"]
    folder = ctx.runs / PAIR / t["id"]
    meta = read_json(folder / "eval.json")
    if meta.get("v40_prompt") != p.get("v40_prompt"):
        raise ValueError("wrong prompt")
    if "mix" not in p:
        return _audit_evaluation(ctx, t)
    done = ctx.complete(t["id"])
    policies = [ctx.complete(x)["final_policy_hash"] for x in (p["mix"]["from"], p["adapter"])]
    path, E = folder / "eval.rows.jsonl.gz", ctx.cfg["eval"]
    if (meta.get("mix") != {**p["mix"], "policies": policies} or meta["task"] != t["id"] or meta["unit"] != p["unit"]
            or (meta["samples"], meta["eval_seed"]) != (p["samples"], E["eval_seed"])
            or sha256_file(path) != done["rows_sha256"]):
        raise ValueError("wrong interpolation, settings or row digest")
    rows = read_rows(path)
    items = ctx.dataset.eval_problems(p["unit"], limit=p["limit"])
    if sorted((r["unit"], r["id"], r["set"], r["sample"]) for r in rows) != sorted(
            (p["unit"], q["id"], q["set"], i) for q in items for i in range(p["samples"])):
        raise ValueError("inconsistent items or samples")
    return {"policy_hash": meta["policy_hash"], "rows_sha256": done["rows_sha256"], **_metrics(rows)}


def _check_fixed(ctx, run, t):
    """A run with a fixed number of updates (OPD, or stored teacher solutions)."""
    p, done = t["params"], ctx.complete(run)
    folder = ctx.runs / PAIR / run
    plan, updates = read_json(folder / "plan.json"), read_jsonl(folder / "updates.jsonl")
    if (done["start_policy_hash"] != ctx.complete(p["start"])["final_policy_hash"]
            or not done["updates"] == len(updates) == p["updates"]
            or done["responses"] != (p["rollout_budget"] if p["plan"] == "opd" else 0)
            or sha256_json(plan) != done["plan_hash"] or plan != build_plan(ctx, t)
            or sha256_file(done["adapter"]) != done["adapter_sha256"]
            or any((a["item"], a["unit"]) != (b["item"], b["unit"]) for a, b in zip(updates, plan["steps"]))):
        raise ValueError("wrong start, plan, budget or problem order")
    return updates


def records(ctx, path=None):
    queue = {t["id"]: t for t in build_queue(ctx)}
    mine = [(n, t) for n, t in queue.items() if t["block"].startswith("v40-") and t["kind"] == "train"]

    def wrap(n, t):
        p = t["params"]
        return ({**p, "method": p["plan"], "variant": ":" + n.split("/")[1], "teacher": p.get("teacher"),
                 "objective": p.get("objective", ""), "unit": "+".join(p["units"]), "block": t["block"]}, n, t)
    spec, out = ctx.cfg["v40"]["record"], []
    found, total = [], {"runs": 0, "finished": 0, "curves": 0, "missing": 0}
    target = Path(path) if path else ctx.runs / "analysis" / "v40-records.jsonl"
    for plan, rule in (("rl", spec), ("opd", {**spec, "snapshot_every": 8, "max_gap_updates": 8})):
        runs = [wrap(n, t) for n, t in mine if t["params"]["plan"] == plan]
        part, rows = export_records(ctx, target.with_name(f"v40-{plan}.tmp.jsonl"), runs=runs, record=rule, name="v40")
        check = check_records(ctx, part, runs=runs, record=rule, name="v40")
        Path(part).unlink()
        found += check["problems"]
        for k in total:
            total[k] += check[k]
        keep = ("train_batch", "heldout_eval") if plan == "rl" else ("train_batch",)
        out += [{**r, "scale": "fraction" if r["series"] == "train_batch" else "percent"} for r in rows
                if r["series"] in keep]
    for r in out:
        if r["series"] == "heldout_eval":
            r["unit"] = ctx.cfg["v40"]["curve_unit"]
            if r["status"] == "measured":
                try:
                    r["format"] *= 100
                    r.update(_audit_evaluation(ctx, queue[r["run"] + "/curve"], r["update"]))
                except ERRORS as exc:
                    found.append(f"{r['run']} curve: {exc}")
                    r["status"] = "invalid"
    for n, t in mine:
        p = t["params"]
        fixed = p["plan"] == "fixed"
        total["runs"] += fixed
        base = {"series": "train_solutions", "run": n, "seed": p["seed"], "objective": p.get("objective"),
                "train_strict_reward": None, "note": "stored teacher solutions: no student response, no reward"}
        if not ctx.complete(n):
            total["missing"] += fixed
            out += [{**base, "status": "missing"}] if fixed else []
            continue
        total["finished"] += fixed
        try:
            if p["plan"] == "rl":
                v33._check_run(ctx, n, t)
            else:
                updates = _check_fixed(ctx, n, t)
                if fixed:
                    out += [{**base, "status": "measured", "update": k, "loss": x["loss"], "unit": x["unit"],
                             "target_tokens": sum(x["target_tokens"])} for k, x in enumerate(updates, 1)]
        except ERRORS as exc:
            found.append(f"{n}: {exc}")
    seen = {}
    for panel in design(ctx)[1]:
        for arm, point in panel["points"].items():
            for u, name in point.items():
                row = {"series": "endpoint", "scale": "percent", "study": panel["study"], "model": panel["model"],
                       "seed": panel["seed"], "arm": arm, "unit": u, "evaluation": name,
                       "run": queue[name]["params"]["adapter"], "status": "missing"}
                if ctx.complete(name):
                    try:
                        if name not in seen:
                            seen[name] = _audit(ctx, queue[name])
                        row.update(seen[name], status="measured")
                    except ERRORS as exc:
                        found.append(f"{name}: {exc}")
                        row["status"] = "invalid"
                out.append(row)
    write_jsonl(target, out)
    return target, out, {"ok": not found, "problems": found, **total, "file": str(target),
                         "missing_evaluations": sum(r["status"] == "missing" for r in out if r["series"] == "endpoint")}


CONTRASTS = {
    "reading": [("rl", "sft"), ("en", "rl"), ("anchors", "rl")],
    "math": [("rl", "sft"), ("en", "rl"), ("anchors", "rl")],
    "trained": [("rl", "sft"), ("en", "rl"), ("all", "rl")],
    "recover": [("rl", "sft"), *((f"{a}-{b}", "rl") for a in ("opd", "before", "ce", "fkl") for b in ("en", "all")),
                *((f"opd-{b}", f"{a}-{b}") for a in ("before", "ce", "fkl") for b in ("en", "all"))],
    "prompt": [("rl", "sft"), ("opd-en", "rl"), ("opd-all", "rl")]}


def summarize(cfg, rows):
    """{study: {model: {language group: levels and paired differences}}}. A seed counts for a mean or a difference only
    when every language of the group is measured at every point that the number needs."""
    data = {(r["study"], r["model"], r["seed"], r["arm"], r["unit"]): r for r in rows
            if r["series"] == "endpoint" and r["status"] == "measured"}
    eight, more, out = [x for x in langs(cfg) if x != "en"], cfg["v40"]["more_languages"], {}
    cells = {}
    for r in rows:
        if r["series"] == "endpoint":
            c = cells.setdefault((r["study"], r["model"]), {"seeds": set(), "arms": [], "units": []})
            c["seeds"].add(r["seed"])
            for key, x in (("arms", r["arm"]), ("units", r["unit"])):
                if x not in c[key]:
                    c[key].append(x)
    for (study, model), c in cells.items():
        pairs = CONTRASTS["prompt" if study.startswith("prompt") else study]
        if study == "recover":
            pairs = pairs + [(a, b) for a in ("opd-en", "opd-all") for b in c["arms"] if b.startswith("mix-")]
        groups = {"seven trained languages": eight, "new languages": more, "English": ["en"],
                  **{x: [x] for x in eight + more}}
        for label, wanted in groups.items():
            units = [u for u in c["units"] if u.split("-", 1)[1] in wanted]
            if len(units) != len(wanted):
                continue

            def value(seed, arm, field, units=units, study=study, model=model):
                xs = [data.get((study, model, seed, arm, u), {}).get(field) for u in units]
                return None if any(x is None for x in xs) else mean(xs)
            levels = {}
            for arm in c["arms"]:
                got = {f: [x for seed in sorted(c["seeds"]) if (x := value(seed, arm, f)) is not None] for f in FIELDS}
                levels[arm] = {"seeds": len(got["acc"]), **{f: mean(x) if x else None for f, x in got.items()}}
            diffs = {}
            for a, b in pairs:
                diffs[f"{a} minus {b}"] = {}
                for f in FIELDS:
                    xs = [(value(seed, a, f), value(seed, b, f)) for seed in sorted(c["seeds"])]
                    diffs[f"{a} minus {b}"][f] = paired([x - y for x, y in xs if x is not None and y is not None])
            out.setdefault(study, {}).setdefault(model, {})[label] = {
                "expected": len(c["seeds"]), "levels": levels, "differences": diffs}
    return out


def write_v40(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v40.json"
    _, rows, check = records(ctx)
    result = {"records": check, "measured": summarize(ctx.cfg, rows) if check["ok"] else {}}
    write_json(path, result)
    return path, result


TITLES = {"reading": "reading questions, models trained on math", "math": "math in nine more languages",
          "trained": "reading questions, RLVR and OPD on reading", "recover": "ways to recover after RLVR, math",
          "prompt-default": "English instruction", "prompt-native": "instruction in the question language",
          "prompt-question": "question alone"}


def report(result):
    out = ["== design v40 (reading, more languages, other recovery methods beside v31, other prompts; exploratory)",
           "question-language share r / last-number accuracy / #### accuracy / last number right and language kept /"
           " #### right, language kept, finished; percent, [seeds]"]
    if not result["records"]["ok"]:
        return "\n".join(out + ["  invalid records, estimates withheld"])

    def show(x):
        return "-" if x is None else f"{x:.2f}"
    for study, models in result["measured"].items():
        body = []
        for model, groups in models.items():
            for label in ("seven trained languages", "new languages", *(("bn",) if study in ("trained", "recover") else ())):
                g = groups.get(label)
                if not g or not any(x["seeds"] for x in g["levels"].values()):
                    continue
                body.append(f" -- {model}, {label}")
                body += [f"  {arm}[{x['seeds']}/{g['expected']}] " + "/".join(show(x[f]) for f in FIELDS[:5])
                         for arm, x in g["levels"].items() if x["seeds"]]
                for name, d in g["differences"].items():
                    if d["acc"]["pairs"]:
                        ci = d["r"]["ci95"]
                        body.append(f"  {name}: r {show(d['r']['mean'])}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")
                                    + f"  acc {show(d['acc']['mean'])}  #### {show(d['strict_acc']['mean'])}"
                                    f"  both {show(d['numeric_joint']['mean'])}  #### both {show(d['joint']['mean'])}"
                                    f"  seeds {d['acc']['pairs']}")
        if body:
            out += [f"{TITLES[study]}:", *body]
    return "\n".join(out if len(out) > 2 else out + ["  no finished evaluation yet"])
