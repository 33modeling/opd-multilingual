"""opd-v39. Three more families on the shared eight-language RLVR of v22/v33, and Python tests for every shared student."""
import copy
import json
from pathlib import Path
from statistics import mean

from . import v33
from .grid import PAIR, build_queue, eval_hours, eval_items, max_new, tag, task
from .records import read_rows, summarize_eval
from .util import read_json, sha256_file, write_json, write_jsonl
from .v22 import languages
from .v27 import paired
from .v28 import _audit_evaluation, starting_point
from .v6 import check_records, export_records

ARMS = ("sft", "rl")


def _as_v33(ctx):
    """The same context with the new students in the place of the v33 students."""
    out = copy.copy(ctx)
    out.cfg = {**ctx.cfg, "v33": {**ctx.cfg["v33"], "students": ctx.cfg["v39"]["students"]}}
    return out


def _rename(t):
    return json.loads(json.dumps(t).replace('"v33', '"v39'))


def code_panels(cfg):
    """(student, seed, {arm: {unit: (evaluation, adapter)}}). The reference reads its finished v22 evaluations."""
    v, new = cfg["v22"], cfg["v39"]["students"]
    for design, students in (("v22", v["students"]), ("v33", cfg["v33"]["students"]), ("v39", new)):
        for s in students:
            for seed in v["seeds"]:
                end = f"{tag(s)}/s{seed}"
                adapter = {"sft": f"handoff/{end}", "rl": f"{design}/rl/{end}"}
                prefix = ({"sft": f"v22/start/{end}", "rl": f"v22/rl/{end}/eval"} if design == "v22" else
                          {a: f"v39/code/{a}/{end}" for a in ARMS})
                yield s, seed, {a: {u: (f"{prefix[a]}/{u}", adapter[a]) for u in v["code_units"]} for a in ARMS}


def experiment(ctx, existing):
    cfg = ctx.cfg
    v, old, new = cfg["v22"], cfg["v33"]["students"], cfg["v39"]["students"]
    tags = [tag(s) for s in v["students"] + old + new]
    if not new or len(set(tags)) != len(tags):
        raise ValueError("v39: no new student, or a student that v22 or v33 already trains")
    tasks = [_rename(t) for t in v33.experiment(_as_v33(ctx), existing)]
    queue = {t["id"]: t for t in existing + tasks}
    if len(queue) != len(existing) + len(tasks):
        raise ValueError("v39: duplicate task")
    limit, samples = v["eval"]["other_limit"], cfg["eval"]["samples"]
    for s, _, arms in code_panels(cfg):
        for arm in ARMS:
            for u, (name, adapter) in arms[arm].items():
                params = dict(student=s, adapter=adapter, unit=u, samples=samples, limit=limit)
                if s in v["students"]:
                    if queue.get(name, {}).get("params") != params:
                        raise ValueError(f"v39: missing or incompatible control {name}")
                    continue
                source = queue.get(adapter)
                if name in queue or not source or source["params"].get("student") != s:
                    raise ValueError(f"v39: missing dependency or duplicate {name}")
                queue[name] = task(name, "v39-code", "eval", [adapter],
                                   eval_hours(cfg, s, u, samples, eval_items(ctx, u, limit)), **params)
                tasks.append(queue[name])
    return tasks


def _code_endpoint(ctx, t):
    """Test pass rate recomputed from the saved programs' rewards, after checking model, items and samples."""
    p, name = t["params"], t["id"]
    done, source = ctx.complete(name), ctx.complete(p["adapter"])
    if not done or not source:
        raise ValueError("evaluation without its model or completion")
    folder = ctx.runs / PAIR / name
    meta, path = read_json(folder / "eval.json"), folder / "eval.rows.jsonl.gz"
    policy = starting_point(source, None)["final_policy_hash"]
    expected = {"task": name, "unit": p["unit"], "policy_hash": policy, "adapter_task": p["adapter"],
                "eval_seed": ctx.cfg["eval"]["eval_seed"], "samples": p["samples"],
                "max_new_tokens": max_new(ctx.cfg, "eval", p["unit"])}
    if not policy or any(meta.get(k) != x for k, x in expected.items()) or sha256_file(path) != done["rows_sha256"]:
        raise ValueError("wrong policy, settings or row digest")
    rows = read_rows(path)
    items = ctx.dataset.eval_problems(p["unit"], limit=p["limit"])
    if (sorted((r["unit"], r["id"], r["sample"]) for r in rows)
            != sorted((p["unit"], q["id"], i) for q in items for i in range(p["samples"]))):
        raise ValueError("inconsistent items or samples")
    acc = summarize_eval(rows)["combined"]["acc"]
    if done["acc"] != acc or meta["combined"]["acc"] != acc:
        raise ValueError("inconsistent rewards")
    return {"policy_hash": policy, "rows_sha256": done["rows_sha256"], "acc": acc, "responses": len(rows),
            "truncated": mean(bool(r["truncated"]) for r in rows) * 100}


def records(ctx, path=None):
    queue = {t["id"]: t for t in build_queue(ctx)}
    runs = [({**p, "method": "rl", "variant": "", "unit": "+".join(p["units"]), "block": t["block"]}, name, t)
            for name, t in queue.items() if t["block"] == "v39-rl" and t["kind"] == "train" and (p := t["params"])]
    spec, L = ctx.cfg["v33"]["record"], languages(ctx.cfg["v22"])
    path, rows = export_records(ctx, path, runs=runs, record=spec, name="v39")
    check = check_records(ctx, path, runs=runs, record=spec, name="v39")
    problems = check["problems"]
    for _, name, t in runs:
        if ctx.complete(name):
            try:
                v33._check_run(ctx, name, t)
            except v33.ERRORS as exc:
                problems.append(f"{name}: {exc}")
    rows = [r for r in rows if r["series"] != "heldout_eval_full"]
    for row in rows:
        if row["series"] == "train_batch":
            row["scale"] = "fraction"
            if row["status"] == "measured":
                row["unit"] = L[(row["update"] - 1) % len(L)]
            continue
        row["unit"], row["scale"] = ctx.cfg["v33"]["curve_unit"], "percent"
        if row["status"] == "measured":
            try:
                row["format"] *= 100
                row.update(_audit_evaluation(ctx, queue[row["run"] + "/curve"], row["update"]))
            except v33.ERRORS as exc:
                problems.append(f"{row['run']} curve: {exc}")
                row["status"] = "invalid"

    def endpoint(series, read, s, seed, arm, u, name):
        row = {"series": series, "scale": "percent", "student": s, "seed": seed, "unit": u, "arm": arm,
               "evaluation": name, "run": queue[name]["params"]["adapter"], "status": "missing"}
        if ctx.complete(name):
            try:
                row.update(read(ctx, queue[name]), status="measured")
            except v33.ERRORS as exc:
                row["status"] = "invalid"
                problems.append(f"{name}: {exc}")
        rows.append(row)

    for s in ctx.cfg["v39"]["students"]:
        for seed in ctx.cfg["v22"]["seeds"]:
            end = f"{tag(s)}/s{seed}"
            for arm, prefix in (("sft", f"v39/start/{end}"), ("rl", f"v39/rl/{end}/eval")):
                for u in L:
                    endpoint("endpoint", v33._endpoint, s, seed, arm, u, f"{prefix}/{u}")
    for s, seed, arms in code_panels(ctx.cfg):
        for arm in ARMS:
            for u, (name, _) in arms[arm].items():
                endpoint("code_endpoint", _code_endpoint, s, seed, arm, u, name)
    check["missing_evaluations"] = sum(r["status"] == "missing" for r in rows if r["series"].endswith("endpoint"))
    check["ok"] = not problems
    write_jsonl(path, rows)
    return path, rows, check


def summarize_code(cfg, rows):
    """Paired change per student. The mean row weights the two tasks equally and needs both tasks at both stages."""
    v = cfg["v22"]
    units, margin = v["code_units"], float(v["code_margin_pp"])
    by = {(r["student"], r["unit"], r["seed"], r["arm"]): r["acc"] for r in rows
          if r["series"] == "code_endpoint" and r["status"] == "measured"}
    out = {}
    for s in v["students"] + cfg["v33"]["students"] + cfg["v39"]["students"]:
        out[s] = {}
        for label, us in [*((u, [u]) for u in units), ("mean", units)]:
            pairs = [tuple(mean(by[s, u, k, a] for u in us) for a in ARMS) for k in v["seeds"]
                     if all((s, u, k, a) in by for u in us for a in ARMS)]
            change = paired([b - a for a, b in pairs]) if pairs else {"mean": None, "pairs": 0, "ci95": None}
            full = len(pairs) == len(v["seeds"]) and change["ci95"] is not None
            out[s][label] = {"pairs": len(pairs), "expected": len(v["seeds"]),
                             **{a: mean(x[i] for x in pairs) if pairs else None for i, a in enumerate(ARMS)},
                             "change": change, "within_margin": change["ci95"][0] > -margin if full else None}
    return out


def write_v39(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v39.json"
    _, rows, check = records(ctx)
    cfg = {"v22": {**ctx.cfg["v22"], "students": []}, "v33": {"students": ctx.cfg["v39"]["students"]}}
    result = {"records": check, "margin_pp": float(ctx.cfg["v22"]["code_margin_pp"]),
              "measured": v33.summarize(cfg, rows) if check["ok"] else {},
              "code": summarize_code(ctx.cfg, rows) if check["ok"] else {}}
    write_json(path, result)
    return path, result


def report(result):
    out = ["== design v39 (shared eight-language RLVR: Gemma, Granite, Qwen2.5; Python tests for all shared students)"]
    if not result["records"]["ok"]:
        return "\n".join(out + ["  invalid records, estimates withheld"])
    if any(c["pairs"] for langs in result["measured"].values() for c in langs.values()):
        out += v33.report({"records": result["records"], "measured": result["measured"]}).split("\n")[1:]
    lines = []
    for s, cells in result["code"].items():
        for u, c in cells.items():
            if c["pairs"]:
                ci = c["change"]["ci95"]
                lines.append(f"  {s} {u} [{c['pairs']}/{c['expected']}] {c['sft']:.2f} -> {c['rl']:.2f}  change "
                             f"{c['change']['mean']:+.2f}" + (f" [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "")
                             + ("" if c["within_margin"] is None else "  drop under margin" if c["within_margin"]
                                else "  drop not ruled out"))
    if lines:
        out += [f"Python test pass rate in percent, SFT -> RLVR, paired 95% interval, margin {result['margin_pp']:g} pp:"] + lines
    return "\n".join(out if len(out) > 1 else out + ["  no paired evaluation yet"])
