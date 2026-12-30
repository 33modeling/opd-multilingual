"""opd-v33. Replicate the shared eight-language v22 RLVR arm and re-score joint success on the same responses."""
from pathlib import Path
from statistics import mean

from .grid import PAIR, build_plan, build_queue, eval_hours, eval_items, gpus_for, size_factor, tag, task
from .records import read_rows
from .util import read_json, read_jsonl, sha256_file, sha256_json, write_json, write_jsonl
from .v6 import check_records, export_records
from .v22 import languages
from .v27 import paired
from .v28 import _audit_evaluation

CUTS = (25, 50, 75, 90)
FIELDS = ("acc", "r", *(f"j{k}" for k in CUTS))
ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError)


def panels(cfg):
    """Reference and replications have identical endpoints but distinct namespaces."""
    v = cfg["v22"]
    for prefix, students in (("v22", v["students"]), ("v33", cfg["v33"]["students"])):
        for seed in v["seeds"]:
            for student in students:
                end = f"{tag(student)}/s{seed}"
                run = f"{prefix}/rl/{end}"
                yield student, seed, run, f"handoff/{end}", {"sft": f"{prefix}/start/{end}", "rl": run + "/eval"}


def experiment(ctx, existing):
    cfg = ctx.cfg
    v, extra = cfg["v22"], cfg["v33"]
    units, curve, rec = languages(v), extra["curve_unit"], extra["record"]
    every = rec["snapshot_every"]
    if len(v["students"]) != 1 or curve not in units or not extra["students"] or not 0 < every <= rec["max_gap_updates"] <= 25:
        raise ValueError("v33: invalid reference, curve language or checkpoint interval")
    queue = {t["id"]: t for t in existing}
    tasks = []
    limit, samples = v["eval"]["language_limit"], cfg["eval"]["samples"]
    sizes = {u: eval_items(ctx, u, limit) for u in units}
    ref = tag(v["students"][0])
    for s, seed, run, start, arms in panels(cfg):
        h = queue.get(start, {}).get("params", {})
        if (h.get("plan"), h.get("student"), h.get("seed")) != ("handoff", s, seed):
            raise ValueError(f"v33: missing or incompatible start {start}")
        source = f"v22/rl/{ref}/s{seed}"
        p = queue.get(source, {}).get("params", {})
        if (p.get("plan"), p.get("units"), p.get("student"), p.get("seed"), p.get("start")) != (
                "rl", units, v["students"][0], seed, f"handoff/{ref}/s{seed}"):
            raise ValueError(f"v33: incompatible reference {source}")
        if run == source:
            for arm, prefix in arms.items():
                for u in units:
                    name = f"{prefix}/{u}"
                    expected = dict(student=s, adapter=start if arm == "sft" else run, unit=u, samples=samples,
                                    limit=limit, language=True)
                    if queue.get(name, {}).get("params") != expected:
                        raise ValueError(f"v33: missing or incompatible control {name}")
            continue
        if s == v["students"][0] or tag(s) == ref:
            raise ValueError("v33: reference cannot be retrained")
        for arm, prefix in arms.items():
            dep = start if arm == "sft" else run
            if arm == "rl":
                hours = cfg["estimates_hours"]["rl_128"] * size_factor(cfg, s) * p["updates"] / 128
                tasks.append(task(run, "v33-rl", "train", [start], hours, gpus_for(cfg, s),
                                  **{**p, "student": s, "start": start, "snapshot_every": every}))
            for u in units:
                tasks.append(task(f"{prefix}/{u}", "v33-start" if arm == "sft" else "v33-rl", "eval", [dep],
                                  eval_hours(cfg, s, u, samples, sizes[u]), student=s, unit=u, samples=samples,
                                  limit=limit, language=True, adapter=dep))
        n, count = rec["curve_items"], rec["curve_samples"]
        cost = eval_hours(cfg, s, curve, count, eval_items(ctx, curve, n))
        tasks.append(task(run + "/curve", "v33-curve", "eval", [run], cost * (1 + -(-p["updates"] // every)),
                          student=s, unit=curve, samples=count, limit=n, language=True, adapter=run, curve=True))
    for t in tasks:
        if t["id"] in queue or any(d not in queue for d in t["deps"]):
            raise ValueError(f"v33: missing dependency or duplicate {t['id']}")
        queue[t["id"]] = t
    return tasks


def sensitivity(rows):
    """Keep the same denominator, including rows with no scorable letters, at every cutoff."""
    if not rows or any(x["r"] is not None and not 0 <= x["r"] <= 1 for x in rows):
        raise ValueError("v33: empty data or invalid language ratio")
    correct = [x["r"] for x in rows if x["lenient"]]
    counts = {k: sum(r is not None and r >= k / 100 for r in correct) for k in CUTS}
    return {"responses": len(rows), "correct": len(correct), "correct_below_or_missing": len(correct) - counts[50],
            **{f"j{k}": 100 * n / len(rows) for k, n in counts.items()}}


def _endpoint(ctx, t):
    result = _audit_evaluation(ctx, t)
    path = ctx.runs / PAIR / t["id"] / "eval.rows.jsonl.gz"
    extra = sensitivity(read_rows(path))
    if extra["j50"] != result["numeric_joint"] or sha256_file(path) != result["rows_sha256"]:
        raise ValueError("v33: primary joint score or response file changed")
    return {**result, **extra}


def _check_run(ctx, run, t):
    p, done = t["params"], ctx.complete(run)
    folder = ctx.runs / PAIR / run
    plan = read_json(folder / "plan.json")
    updates = read_jsonl(folder / "updates.jsonl")
    if (done["start_policy_hash"] != ctx.complete(p["start"])["final_policy_hash"]
            or not 0 < done["updates"] == len(updates) <= p["updates"]
            or not 0 < done["responses"] == sum(x["responses"] for x in updates) == p["rollout_budget"]
            or sha256_json(plan) != done["plan_hash"] or plan != build_plan(ctx, t)
            or sha256_file(done["adapter"]) != done["adapter_sha256"]):
        raise ValueError("wrong start, plan, budget or final adapter")
    for k, up in enumerate(updates):
        step = plan["steps"][k]
        tried = [entry["item"] for entry in up["tries"]]
        if (up["step"] != k or up["unit"] != step["unit"] or not tried or up["scheduled_item"] != step["item"]
                or tried != step["candidates"][:len(tried)] or up["item"] != tried[-1]
                or up["responses"] != len(tried) * plan["rollout"]["samples"]):
            raise ValueError("wrong language, problem order or sampling budget")


def records(ctx, path=None):
    queue = {t["id"]: t for t in build_queue(ctx)}
    runs = [({**p, "method": "rl", "variant": "", "unit": "+".join(p["units"]), "block": t["block"]}, name, t)
            for name, t in queue.items() if t["kind"] == "train" and t["block"] == "v33-rl" and (p := t["params"])]
    spec = ctx.cfg["v33"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=spec, name="v33")
    check = check_records(ctx, path, runs=runs, record=spec, name="v33")
    problems = check["problems"]
    for _, name, t in runs:
        if ctx.complete(name):
            try:
                _check_run(ctx, name, t)
            except ERRORS as exc:
                problems.append(f"{name}: {exc}")
    rows = [r for r in rows if r["series"] != "heldout_eval_full"]
    for row in rows:
        if row["series"] == "train_batch":
            row["scale"] = "fraction"
            if row["status"] == "measured":
                units = queue[row["run"]]["params"]["units"]
                row["unit"] = units[(row["update"] - 1) % len(units)]
            continue
        row["unit"], row["scale"] = ctx.cfg["v33"]["curve_unit"], "percent"
        if row["status"] == "measured":
            try:
                row["format"] *= 100
                row.update(_audit_evaluation(ctx, queue[row["run"] + "/curve"], row["update"]))
            except ERRORS as exc:
                problems.append(f"{row['run']} curve: {exc}")
                row["status"] = "invalid"
    for s, seed, _, _, arms in panels(ctx.cfg):
        for arm, prefix in arms.items():
            for u in languages(ctx.cfg["v22"]):
                name = f"{prefix}/{u}"
                t = queue[name]
                row = {"series": "endpoint", "scale": "percent", "student": s, "seed": seed, "unit": u,
                       "arm": arm, "evaluation": name, "run": t["params"]["adapter"], "status": "missing"}
                if ctx.complete(name):
                    try:
                        row.update(_endpoint(ctx, t), status="measured")
                    except ERRORS as exc:
                        row["status"] = "invalid"
                        problems.append(f"{name}: {exc}")
                rows.append(row)
    check["missing_evaluations"] = sum(r["status"] == "missing" for r in rows if r["series"] == "endpoint")
    check["ok"] = not problems
    write_jsonl(path, rows)
    return path, rows, check


def summarize(cfg, rows):
    """Compute both levels on exactly the same completed seeds. Never pool models or responses across seeds."""
    v = cfg["v22"]
    by = {(r["student"], r["unit"], r["seed"], r["arm"]): r for r in rows
          if r["series"] == "endpoint" and r["status"] == "measured"}
    out = {}
    for s in v["students"] + cfg["v33"]["students"]:
        out[s] = {}
        for u in languages(v):
            pairs = [(by.get((s, u, k, "sft")), by.get((s, u, k, "rl"))) for k in v["seeds"]]
            pairs = [(a, b) for a, b in pairs if a and b]
            cell = {"pairs": len(pairs), "expected": len(v["seeds"])}
            for i, arm in enumerate(("sft", "rl")):
                part = [pair[i] for pair in pairs]
                cell[arm] = {f: mean(x[f] for x in part) if part and all(x[f] is not None for x in part)
                             else None for f in FIELDS}
                for f in ("responses", "correct", "correct_below_or_missing"):
                    cell[arm][f] = sum(x[f] for x in part) if part else None
            cell["change"] = {f: paired([b[f] - a[f] for a, b in pairs if a[f] is not None and b[f] is not None])
                              for f in FIELDS}
            out[s][u] = cell
    return out


def write_v33(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v33.json"
    _, rows, check = records(ctx)
    result = {"records": check, "measured": summarize(ctx.cfg, rows) if check["ok"] else {}}
    write_json(path, result)
    return path, result


def report(result):
    def show(x):
        return "-" if x is None else f"{x:.2f}"

    out = ["== design v33 (shared eight-language RLVR, by model, paired seeds, exploratory)",
           "Changes use unrounded paired values. Compare to Table 2 only with all seeds.",
           "SFT -> RLVR in percent: answer accuracy / question-language share / joint at 50%. "
           "Joint changes at 25/50/75/90% in pp. Miss = correct but below 50% or no letters."]
    if not result["records"]["ok"]:
        return "\n".join(out + ["  invalid records, estimates withheld"])
    for s, langs in result["measured"].items():
        for u, c in langs.items():
            if not c["pairs"]:
                continue
            levels = [" / ".join(show(c[a][f]) for f in ("acc", "r", "j50")) for a in ("sft", "rl")]
            delta = "/".join(show(c["change"][f"j{k}"]["mean"]) for k in CUTS)
            misses = " -> ".join(f"{c[a]['correct_below_or_missing']}/{c[a]['correct']}" for a in ("sft", "rl"))
            out.append(f"  {s} {u} [{c['pairs']}/{c['expected']}] {levels[0]} -> {levels[1]}  "
                       f"joint changes {delta}  miss {misses}")
    return "\n".join(out if len(out) > 3 else out + ["  no paired evaluation yet"])
