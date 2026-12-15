"""Registered analysis and intermediate records of design v12 (docs/DESIGN-v12-relay-2026-12-15.md): two training
stages in relay. Stage 1 is a finished grid run (RLVR: rl/S/u/s<seed>; sampled-token reverse-KL OPD:
opd/S/T/T-def+rkl_sample/u/s<seed>), stage 2 starts from its final adapter with the grid plan of the other or the
same method. A sequence is written "first>second" (rkl_sample>rl = OPD then RLVR). Question: does the later stage
overwrite what the earlier stage set (reasoning language, answer line), and which sequence should be recommended.

End points read (all on the full E_u, grid evaluation settings; values in pp, tokens as a count)
  stage 1 end      <stage-1 run>/eval                      (designs v3-v5, not run again)
  stage 2 end      <stage-2 run>/eval
  RLVR tail        <stage-2 run>/eval@<responses>          rkl_sample>rl after a quarter of the stage budget
Properties: acc (last-number scoring), strict_acc (answer-line scoring), format (share of responses with the answer
line / a closed code block), c (convention rate), truncated, tokens, r (target-language ratio, MGSM units).

Families (Holm within each family, alpha 0.05; a pair = (student, unit, seed), both end points from the same handoff
start; verdicts only when every registered pair of every test of the family is present; missing pairs are counted,
never filled; sensitivity: exact sign-flip test on (student, seed) cluster means; measured pair SD and smallest
detectable difference next to each verdict)

  relay primary     R1   r(rkl_sample>rl) - r(rkl_sample>rkl_sample) < 0, the non-English MGSM units
                    R2a  format(rl>rkl_sample) - format(rl>rl) < 0, math units
                    R2b  format(rkl_sample>rl) - format(rkl_sample>rkl_sample) > 0, math units
  relay accuracy    R3a/R3b  acc / strict_acc (rkl_sample>rl) - (rl>rl), two-sided, all units
                    R3c/R3d  (rkl_sample>rl) - (rkl_sample>rkl_sample)
                    R3e/R3f  (rkl_sample>rl) - (rl>rkl_sample)  (order)
  relay code        R4a  c, R4b format: final stage RLVR minus final stage OPD on the code units, two-sided; per
                    pair the mean of the two sequences that end with RLVR minus the mean of the two that end with OPD
  relay tail        R5a  format(RLVR tail) - format(rkl_sample>rkl_sample) > 0, math units
                    R5b  r(RLVR tail) - r(rkl_sample>rl) > 0, mgsm-bn (the tail loses less r than a full RLVR stage)

Registered recipe criterion (not a test family; one-sided non-inferiority tests at alpha 0.05, no verdict until the
pairs of a condition are complete). A sequence is preferred when all three hold:
  (i)   accuracy: not below either single-method sequence of the same two-stage budget (rl>rl, rkl_sample>rkl_sample)
        by more than margins_pp.acc under both scorers, all units (four tests, all must pass);
  (ii)  language: r on the non-English MGSM units not below rkl_sample>rkl_sample by more than margins_pp.r;
  (iii) answer line: format on the math units not below rl>rl by more than margins_pp.format.

Measured only (no verdicts): every property at the end of stage 1 and of stage 2 for every sequence, by domain and by
student; r and format on the held-out curve items at update 0 (= the stage-1 final adapter), every 25 updates of
stage 2 and its end.
"""
from __future__ import annotations

import json
from pathlib import Path

from .domains import domain_units, eval_record
from .grid import PAIR, build_queue, tag, v12_run_id, v12_runs, v12_sequence, v12_tail_eval
from .stats import holm, mde
from .util import read_jsonl, write_json
from .v6 import check_records, export_records
from .v8 import _mean, test_result
from .v9 import _noninf, _verdict

ALPHA = 0.05
FIELDS = ("acc", "strict_acc", "format", "c", "truncated", "tokens", "r")
FAMILIES = {"relay primary": ("R1", "R2a", "R2b"),
            "relay accuracy": ("R3a", "R3b", "R3c", "R3d", "R3e", "R3f"),
            "relay code": ("R4a", "R4b"),
            "relay tail": ("R5a", "R5b")}
OPD, RL = "rkl_sample", "rl"
OPD_RL, RL_OPD, OPD_OPD, RL_RL = (v12_sequence(a, b) for a, b in ((OPD, RL), (RL, OPD), (OPD, OPD), (RL, RL)))


def short(name):
    return name.replace("rkl_sample", "rkl")


# ================================================================ end points
def layout(cfg):
    """{"runs": {(sequence, student, unit, seed): run dict}, "sequences": [...], "tails": {sequence: end point name},
    "keys": [(student, unit, seed)], "units": {"language", "math", "code", "non_english", "low_resource", "all"}}."""
    R = cfg["v12"]["relay"]
    runs = {(a["sequence"], a["student"], a["unit"], a["seed"]): a for a in v12_runs(cfg)}
    seqs = [v12_sequence(*x) for x in R["sequences"]]
    tail = R.get("tail") or {}
    tails = {v12_sequence(*x): f"{v12_sequence(*x)}@{int(tail['responses'])}" for x in tail.get("sequences", [])}
    dom = domain_units(cfg)
    grid = list(cfg["grid"]["units"])
    units = {**{d: dom.get(d, []) for d in ("language", "math", "code")}, "all": grid,
             "non_english": [u for u in R["language_units"] if u in grid],
             "low_resource": [u for u in R["low_resource_units"] if u in grid]}
    keys = [(s, u, seed) for s in R["students"] for u in grid for seed in R["seeds"]]
    return {"runs": runs, "sequences": seqs, "tails": tails, "keys": keys, "units": units,
            "stage1": list(dict.fromkeys(x[0] for x in R["sequences"]))}


def endpoints(L):
    """End point names in report order: the stage-1 ends, then every sequence (a tail right after its sequence)."""
    out = [f"{a} (stage 1)" for a in L["stage1"]]
    for s in L["sequences"]:
        if s in L["tails"]:
            out.append(L["tails"][s])
        out.append(s)
    return out


def eval_id(L, point, s, u, seed):
    """Evaluation task id of an end point for one (student, unit, seed); None when the design has no such run."""
    if point.endswith(" (stage 1)"):
        arm = point[:-len(" (stage 1)")]
        a = next((L["runs"].get((q, s, u, seed)) for q in L["sequences"] if q.split(">")[0] == arm), None)
        return f"{a['start']}/eval" if a else None
    seq = point.split("@")[0]
    a = L["runs"].get((seq, s, u, seed))
    if a is None:
        return None
    return v12_tail_eval(a) if "@" in point else f"{v12_run_id(a)}/eval"


def value(ctx, L, point, key, field):
    """One property of one end point (pp; tokens as a count), None when its evaluation is not finished."""
    id = eval_id(L, point, *key)
    if id is None:
        return None
    cache = ctx.__dict__.setdefault("_v12_records", {})
    if id not in cache:
        cache[id] = eval_record(ctx, id)
    rec = cache[id]
    return None if rec is None else rec.get(field)


def contrast(ctx, L, a, b, units, field):
    """[((student tag, unit, seed), mean of the end points a - mean of the end points b)] over the pairs where every
    end point is finished, and the number of registered pairs."""
    keys = [k for k in L["keys"] if k[1] in units]
    out = []
    for key in keys:
        xs, ys = [value(ctx, L, p, key, field) for p in a], [value(ctx, L, p, key, field) for p in b]
        if any(v is None for v in xs + ys):
            continue
        out.append(((tag(key[0]), key[1], key[2]), sum(xs) / len(xs) - sum(ys) / len(ys)))
    return out, len(keys)


# ================================================================ registered tests
def specs(L):
    """Registered tests the configured sequences allow: name -> (field, end points a, end points b, units key,
    alternative, estimand)."""
    have, U = set(L["sequences"]), L["units"]
    tail = L["tails"].get(OPD_RL)
    t = {}
    if {OPD_RL, OPD_OPD} <= have:
        t["R1"] = ("r", [OPD_RL], [OPD_OPD], "non_english", "less",
                   "r after OPD then RLVR minus r after OPD then OPD, non-English MGSM units")
        t["R2b"] = ("format", [OPD_RL], [OPD_OPD], "math", "greater",
                    "answer-line share after OPD then RLVR minus after OPD then OPD, math units")
    if {RL_OPD, RL_RL} <= have:
        t["R2a"] = ("format", [RL_OPD], [RL_RL], "math", "less",
                    "answer-line share after RLVR then OPD minus after RLVR then RLVR, math units")
    for (lenient, strict), other, word in ((("R3a", "R3b"), RL_RL, "RLVR then RLVR"),
                                           (("R3c", "R3d"), OPD_OPD, "OPD then OPD"),
                                           (("R3e", "R3f"), RL_OPD, "RLVR then OPD (order)")):
        if {OPD_RL, other} <= have:
            for name, field in ((lenient, "acc"), (strict, "strict_acc")):
                t[name] = (field, [OPD_RL], [other], "all", "two-sided",
                           f"{field} after OPD then RLVR minus after {word}, all units")
    if {OPD_RL, RL_RL, RL_OPD, OPD_OPD} <= have and U["code"]:
        for name, field in (("R4a", "c"), ("R4b", "format")):
            t[name] = (field, [OPD_RL, RL_RL], [RL_OPD, OPD_OPD], "code", "two-sided",
                       f"{field}: sequences ending with RLVR minus sequences ending with OPD, code units")
    if tail and OPD_OPD in have:
        t["R5a"] = ("format", [tail], [OPD_OPD], "math", "greater",
                    "answer-line share after OPD then the RLVR tail minus after OPD then OPD, math units")
        t["R5b"] = ("r", [tail], [OPD_RL], "low_resource", "greater",
                    "r after OPD then the RLVR tail minus r after OPD then a full RLVR stage, low-resource MGSM units")
    return t


def registered_tests(ctx, L):
    out = {}
    for name, (field, a, b, units, alternative, estimand) in specs(L).items():
        d, expected = contrast(ctx, L, a, b, L["units"][units], field)
        out[name] = {**test_result(d, expected, alternative), "metric": field, "units": list(L["units"][units]),
                     "estimand": estimand, "a": [short(x) for x in a], "b": [short(x) for x in b]}
    return out


# ================================================================ recipe criterion
def recipe(ctx, L, margins):
    """The registered recipe criterion per end point of stage 2 (sequences and tails). Each condition: its
    non-inferiority tests (mean, p, pairs), holds = every test complete and p < alpha, None while a pair is missing.
    by_domain: the three quantities per domain (mean difference to each reference, pairs), measured."""
    have, U = set(L["sequences"]), L["units"]
    out = {}
    points = [p for p in endpoints(L) if not p.endswith(" (stage 1)")]
    for point in points:
        conds = {}
        tests = []
        for ref in (RL_RL, OPD_OPD):
            if ref in have:
                for field in ("acc", "strict_acc"):
                    tests.append((field, ref, "all", float(margins["acc"])))
        conds["accuracy"] = tests
        conds["language"] = [("r", OPD_OPD, "non_english", float(margins["r"]))] if OPD_OPD in have else []
        conds["answer line"] = [("format", RL_RL, "math", float(margins["format"]))] if RL_RL in have else []
        entry = {}
        for cond, tests in conds.items():
            rows = []
            for field, ref, units, margin in tests:
                d, expected = contrast(ctx, L, [point], [ref], U[units], field)
                r = _noninf(d, expected, margin)
                rows.append({"metric": field, "against": short(ref), "units": units, "margin_pp": margin,
                             "mean": r["mean"], "se": r["se"], "p": r["p"], "pairs": r["pairs"],
                             "pairs_expected": r["pairs_expected"], "complete": r["complete"],
                             "signflip_p": (r["signflip"] or {}).get("p")})
            complete = bool(rows) and all(r["complete"] for r in rows)
            holds = all(r["p"] is not None and r["p"] < ALPHA for r in rows) if complete else None
            entry[cond] = {"tests": rows, "complete": complete, "holds": holds}
        states = [entry[c]["holds"] for c in entry]
        entry["preferred"] = None if any(s is None for s in states) else all(states)
        by_domain = {}
        for dom in ("language", "math", "code"):
            if not U[dom]:
                continue
            e = {}
            for field, ref in (("acc", RL_RL), ("strict_acc", RL_RL), ("acc", OPD_OPD), ("strict_acc", OPD_OPD),
                               ("r", OPD_OPD), ("format", RL_RL)):
                if ref not in have or (field == "r" and dom != "language"):
                    continue
                d, expected = contrast(ctx, L, [point], [ref], U[dom], field)
                e[f"{field} - {short(ref)}"] = {"mean": _mean([x for _, x in d]), "pairs": len(d),
                                                "pairs_expected": expected}
            by_domain[dom] = e
        entry["by_domain"] = by_domain
        out[short(point)] = entry
    return out


# ================================================================ measured
def properties(ctx, L, students=None):
    """{end point: {domain: {field: {"mean", "n", "expected"}}}}: mean over the (student, unit, seed) runs of the
    domain whose evaluation is finished."""
    out = {}
    for point in endpoints(L):
        per = {}
        for dom in ("language", "math", "code"):
            units = L["units"][dom]
            keys = [k for k in L["keys"] if k[1] in units and (students is None or k[0] in students)
                    and eval_id(L, point, *k) is not None]
            if not keys:
                continue
            per[dom] = {}
            for field in FIELDS:
                xs = [value(ctx, L, point, k, field) for k in keys]
                done = [value(ctx, L, point, k, "acc") is not None for k in keys]
                per[dom][field] = {"mean": _mean(xs), "n": sum(x is not None for x in xs), "expected": len(keys),
                                   "finished": sum(done)}
        out[short(point)] = per
    return out


def by_unit(ctx, L):
    """{end point: {unit: {"r" (MGSM units) or "format" (math units), "acc", "strict_acc": {"mean", "n",
    "expected"}}}}: the two properties the relay tests read, per unit (the paper reports r for Bengali)."""
    out = {}
    for point in endpoints(L):
        per = {}
        for u in L["units"]["language"] + L["units"]["math"]:
            keys = [k for k in L["keys"] if k[1] == u and eval_id(L, point, *k) is not None]
            fields = (("r" if u in L["units"]["language"] else "format"), "acc", "strict_acc")
            per[u] = {}
            for field in fields:
                xs = [value(ctx, L, point, k, field) for k in keys]
                per[u][field] = {"mean": _mean(xs), "n": sum(x is not None for x in xs), "expected": len(keys)}
        out[short(point)] = per
    return out


def curves(ctx, L):
    """Held-out curve of stage 2 (first curve_items of E_u): per sequence and update, the mean r over the
    non-English MGSM runs, the mean r over the low-resource runs and the mean answer-line share over the math
    runs, in pp, with the number of runs that have the point. Update 0 is the stage-1 final adapter; "end" is each
    run's last update (RLVR runs stop when the response budget is used, so their last update differs)."""
    U = L["units"]
    groups = (("r_non_english", "non_english", "r"), ("r_low_resource", "low_resource", "r"),
              ("format_math", "math", "format"), ("acc_all", "all", "acc"), ("strict_all", "all", "strict_acc"))
    out = {}
    for seq in L["sequences"]:
        table = {}
        runs = 0
        for (q, s, u, seed), a in L["runs"].items():
            if q != seq:
                continue
            cv = ctx.complete(f"{v12_run_id(a)}/curve")
            if cv is None:
                continue
            runs += 1
            pts = {int(k): v for k, v in cv["points"].items()}
            last = max(pts)
            for k, pt in list(pts.items()) + [("end", pts[last])]:
                for name, units, field in groups:
                    if u not in U[units]:
                        continue
                    x = (pt.get("language") or {}).get("r") if field == "r" else pt.get(field)
                    if x is not None:
                        table.setdefault(str(k), {}).setdefault(name, []).append(100 * x)
        order = sorted((k for k in table if k != "end"), key=int) + (["end"] if "end" in table else [])
        out[short(seq)] = {"curves": runs, "points": {
            k: {name: {"mean": _mean(v), "n": len(v)} for name, v in table[k].items()} for k in order}}
    return out


# ================================================================ analysis
def analyze(ctx):
    V = ctx.cfg["v12"]
    R = V["relay"]
    L = layout(ctx.cfg)
    tests = registered_tests(ctx, L)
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
            sd = tests[k].get("sd")
            tests[k]["mde_pp"] = mde(sd, tests[k]["pairs"], alpha=ALPHA / len(names), alternative=(
                "two-sided" if tests[k]["alternative"] == "two-sided" else "greater")) if sd else None
        families[fam] = {"tests": names, "complete": complete, "alpha": ALPHA}
    measured = {"properties": properties(ctx, L),
                "properties_per_student": {tag(s): properties(ctx, L, students=[s]) for s in R["students"]},
                "by_unit": by_unit(ctx, L), "curves": curves(ctx, L)}
    return {"design": V.get("design"), "sequences": [short(s) for s in L["sequences"]],
            "stage1": "the finished grid runs (rl: design v3; rkl_sample: designs v4 and v5), not trained again",
            "tests": tests, "families": families,
            "recipe": {"margins_pp": dict(R["margins_pp"]), "alpha": ALPHA, "sequences": recipe(ctx, L, R["margins_pp"]),
                       "rule": "preferred = accuracy, language and answer line all hold (non-inferiority at the "
                               "registered margins); None until every pair of a condition is present"},
            "measured": measured, "dropped": R.get("dropped"),
            "note": "values in pp of the full-E_u evaluations (acc = last-number, strict_acc = answer-line scoring; "
                    "format = share of responses with the answer line; r = target-language ratio); Holm within "
                    "each family (alpha 0.05); the recipe criterion and the measured parts are not test families"}


# ================================================================ records
def v12_train_runs(ctx):
    """[(arm dict, train id, train task)] for every stage-2 run of v12 (stage 1 is in its own design's records)."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    return [(dict(a, objective=a.get("objective") or "rl"), v12_run_id(a), tasks[v12_run_id(a)])
            for a in v12_runs(ctx.cfg)]


def records(ctx, path=None):
    """Export runs-grid/analysis/v12-records.jsonl and verify it. v6 series (train_batch with the training-batch
    rewards, heldout_eval curve points every 25 updates, heldout_eval_full) plus, per row, the sequence and the
    stage-1 run; r in every measured held-out point of an MGSM run (and the training-batch r); one
    heldout_eval_tail row per tail sequence run (the adapter kept after the tail's responses, full E_u)."""
    runs = v12_train_runs(ctx)
    R = ctx.cfg["v12"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v12")
    arms = {id: a for a, id, _ in runs}
    ups_cache = {}
    for row in rows:
        a = arms[row["run"]]
        row.update(sequence=short(a["sequence"]), stage=2, stage1_run=a["start"])
        if row["status"] != "measured" or not a["language"]:
            continue
        if row["series"] == "train_batch":
            if row["run"] not in ups_cache:
                ups_cache[row["run"]] = read_jsonl(ctx.runs / PAIR / row["run"] / "updates.jsonl")
            rs = [x for x in (ups_cache[row["run"]][row["update"] - 1].get("r") or []) if x is not None]
            row["train_r"] = 100 * sum(rs) / len(rs) if rs else None
        elif row["series"] == "heldout_eval":
            pt = ((ctx.complete(f"{row['run']}/curve") or {}).get("points") or {}).get(str(row["update"])) or {}
            r = (pt.get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
        elif row["series"] == "heldout_eval_full":
            r = ((ctx.complete(f"{row['run']}/eval") or {}).get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
    for a, id, t in runs:
        if not a.get("tail"):
            continue
        base = {"run": id, "block": a["block"], "arm": rows_arm(a), "student": tag(a["student"]),
                "teacher": tag(a["teacher"]) if a["teacher"] else None, "unit": a["unit"], "seed": a["seed"],
                "sequence": short(a["sequence"]), "stage": 2, "stage1_run": a["start"], "series": "heldout_eval_tail",
                "responses": a["tail"], "protocol": f"E_u, {ctx.cfg['eval']['samples']} samples"}
        c, ev = ctx.complete(id), ctx.complete(v12_tail_eval(a))
        if c is None or ev is None:
            rows.append({**base, "status": "missing",
                         "reason": "training not finished" if c is None else "tail evaluation not finished"})
            continue
        snap = c["snapshots"][str(a["tail"])]
        row = {**base, "status": "measured", "update": snap["step"], "checkpoint": snap["adapter"],
               "responses_used": snap["responses"], "acc": ev["acc"], "strict_acc": ev["strict_acc"],
               "format": (ev.get("combined") or {}).get("format")}
        if a["language"]:
            r = (ev.get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
        rows.append(row)
    with open(path, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=R, name="v12")
    for r in rows:
        a = arms[r["run"]]
        if r["status"] == "missing" and any(r.get(k) is not None for k in ("r", "train_r", "format")):
            check["problems"].append(f"{r['run']}: a missing {r['series']} point carries a value")
        if r["status"] == "measured" and a["language"] and r["series"] != "train_batch" and r.get("r") is None:
            check["problems"].append(f"{r['run']}: measured {r['series']} point {r.get('update')} has no r")
        if r["status"] == "measured" and r["series"] == "heldout_eval" and r.get("format") is None:
            check["problems"].append(f"{r['run']}: measured held-out point {r.get('update')} has no format share")
    for a, id, t in runs:
        c = ctx.complete(id)
        if t["params"].get("start") != a["start"] or t["deps"] != [a["start"]]:
            check["problems"].append(f"{id}: does not start from its stage-1 run {a['start']}")
        if c is None:
            continue
        plan = json.loads((ctx.runs / PAIR / id / "plan.json").read_text())
        s1 = ctx.complete(a["start"])
        if s1 is None or plan.get("start", {}).get("sha256") != s1.get("adapter_sha256") \
                or c.get("start_policy_hash") != s1.get("final_policy_hash"):
            check["problems"].append(f"{id}: its start is not the final adapter of {a['start']}")
        if a.get("tail") and str(a["tail"]) not in (c.get("snapshots") or {}):
            check["problems"].append(f"{id}: no adapter kept at {a['tail']} responses (the RLVR tail)")
    check["tails"] = sum(r["series"] == "heldout_eval_tail" and r["status"] == "measured" for r in rows)
    check["ok"] = not check["problems"]
    return path, rows, check


def rows_arm(a):
    return (a["objective"] if a["method"] == "opd" else "rl") + a["variant"]


# ================================================================ report and files
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["== design v12 (relay of two training stages: OPD then RLVR, RLVR then OPD, and the single-method "
             "sequences of the same budget; stage 1 = the finished grid runs)"]
    for fam, info in result["families"].items():
        lines.append(f"-- {fam} (Holm over {len(info['tests'])}, alpha {ALPHA}); "
                     f"{'complete' if info['complete'] else 'not complete'}")
        for k in info["tests"]:
            r = result["tests"][k]
            sf = (r.get("signflip") or {}).get("p")
            lines.append(f"{k:3s} {r['verdict']:<46s} {r['metric']:<10s} {r['alternative']:<16s} "
                         f"estimate {f(r.get('mean'))} SD {g(r.get('sd'))} MDE {g(r.get('mde_pp'))} SE {g(r.get('se'))} "
                         f"p {g(r.get('p'), 4)} "
                         f"Holm {g(r.get('p_holm'), 4)} sign-flip {g(sf, 4)} pairs {r['pairs']}/{r['pairs_expected']}"
                         f"  ({r['estimand']})")
    rc = result["recipe"]
    m = rc["margins_pp"]
    lines.append(f"-- registered recipe criterion (non-inferiority, alpha {rc['alpha']}; margins: accuracy "
                 f"{m['acc']:g} pp against both single-method sequences under both scorers, r {m['r']:g} pp against "
                 f"rkl>rkl on the non-English MGSM units, answer line {m['format']:g} pp against rl>rl on the math "
                 "units); no verdict until the pairs of a condition are complete; the lines by domain are "
                 "measured (language = every MGSM unit of the grid)")
    word = lambda c: ("no verdict (" + ", ".join(f"{t['pairs']}/{t['pairs_expected']}" for t in c["tests"]) + " pairs)"  # noqa: E731
                      if c["holds"] is None else "holds" if c["holds"] else "does not hold")
    for seq, e in rc["sequences"].items():
        pref = "no verdict" if e["preferred"] is None else "PREFERRED" if e["preferred"] else "not preferred"
        lines.append(f"   {seq:<16s} {pref}")
        for cond in ("accuracy", "language", "answer line"):
            c = e[cond]
            detail = "; ".join(f"{t['metric']} - {t['against']} {f(t['mean'])} (p {g(t['p'], 4)}, margin "
                               f"{t['margin_pp']:g})" for t in c["tests"])
            lines.append(f"      {cond:<12s} {word(c):<28s} {detail}")
        for dom, d in e["by_domain"].items():
            lines.append(f"      {dom:<12s} " + "  ".join(f"{k} {f(v['mean'])} ({v['pairs']}/{v['pairs_expected']})"
                                                         for k, v in d.items()))
    props = result["measured"]["properties"]
    lines.append("-- properties at the end of stage 1 and of stage 2, by domain (mean over finished runs, pp; tokens "
                 "as a count; n finished / registered)")
    lines.append(f"   {'end point':<22s} {'domain':<9s} " + " ".join(f"{x:>10s}" for x in FIELDS) + "   n")
    for point, per in props.items():
        for dom, e in per.items():
            cells = " ".join(f"{g(e[x]['mean'], 0 if x == 'tokens' else 1):>10s}" for x in FIELDS)
            lines.append(f"   {point:<22s} {dom:<9s} {cells}   {e['acc']['finished']}/{e['acc']['expected']}")
    for S, table in result["measured"]["properties_per_student"].items():
        for point, per in table.items():
            parts = []
            for dom, e in per.items():
                parts.append(f"{dom} acc {g(e['acc']['mean'], 1)} strict {g(e['strict_acc']['mean'], 1)} format "
                             f"{g(e['format']['mean'], 1)}" + (f" r {g(e['r']['mean'], 1)}" if dom == "language" else "")
                             + f" (n {e['acc']['finished']}/{e['acc']['expected']})")
            lines.append(f"   {S:<6s} {point:<22s} " + "; ".join(parts))
    lines.append("-- r by MGSM unit and answer-line share by math unit at each end point (pp, n finished)")
    for point, per in result["measured"]["by_unit"].items():
        lines.append(f"   {point:<22s} " + "  ".join(
            f"{u} {g(e[k]['mean'], 1)} ({e[k]['n']})" for u, e in per.items() for k in ("r", "format") if k in e))
    lines.append("-- held-out curve of stage 2 (first items of E_u; update 0 = the stage-1 final adapter, end = each "
                 "run's last update): r on the non-English MGSM units / r on the low-resource units / answer-line "
                 "share on the math units, pp (runs)")
    for seq, e in result["measured"]["curves"].items():
        cell = lambda p, k: "-" if k not in p else f"{g(p[k]['mean'], 1)} ({p[k]['n']})"  # noqa: E731
        lines.append(f"   {seq:<10s} curves {e['curves']}: " + "  ".join(
            f"u{k} {cell(p, 'r_non_english')} / {cell(p, 'r_low_resource')} / {cell(p, 'format_math')}"
            for k, p in e["points"].items()))
    if result.get("dropped"):
        lines.append("-- left out of v12 (recorded, not run): " + "; ".join(
            f"{k}: {v}" for k, v in result["dropped"].items()))
    if result.get("records"):
        c = result["records"]
        lines.append(f"v12 records: {c['runs']} runs, {c['finished']} finished, {c['curves']} held-out curves, "
                     f"{c.get('tails', 0)} tail evaluations, {c['missing']} not finished; "
                     f"{'ok' if c['ok'] else 'PROBLEMS ' + str(len(c['problems']))}")
    return "\n".join(lines)


def write_v12(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v12.json"
    result = analyze(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
