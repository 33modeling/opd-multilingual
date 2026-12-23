"""Registered analysis and intermediate records of design v15 (docs/V15-DOMAIN-TEACHER-DESIGN-2026-12-19.md): does
a domain teacher, i.e. the OPD teacher itself trained by RLVR on the unit, remove the differences the manuscript
reports, and at which cost.

Question (registered before any v15 run). The manuscript reports (H23) that the answer-line share and the reasoning
language of an OPD student follow its teacher, and answers the reviewer question "why not distil from domain-specific
teachers" with: the format part would move with the teacher, but a domain teacher is made by RLVR, whose cost the
equal-GPU-time comparison leaves out. v15 measures both parts directly.

Conditions: teacher Qwen3-8B (a grid teacher), students Qwen3-0.6B and 1.7B, units mgsm-bn (language), algebra (math),
mbpp (code), new seeds 661-731 with their own targets and handoffs (no earlier design used them).
End points (full E_u, grid evaluation settings; ids in grid.v15_runs)
  start  start/S/s<seed>/<u>
  rkl    opd/S/8b/T-def+rkl_sample/u/s<seed>/eval        reverse-KL OPD from the base teacher
  rkld   opd/S/8b/T-def+rkl_sample+dom/u/s<seed>/eval    the same plan from the domain teacher (base teacher plus
                                                         the frozen adapter of rl+teacher/8b/u/s<seed>)
  rlgd   rl+gpudom/S/u/s<seed>/eval                      RLVR stopped at rkld's training GPU-seconds
  rlgt   rl+gputot/S/u/s<seed>/eval                      RLVR stopped at rkld's plus the teacher RLVR's GPU-seconds
  teacher teacher/8b/T-def/<u> (base), teacher/8b+dom/s<seed>/T-def/<u> (domain teacher of that seed)

Inference unit: the (student, seed) cluster (one handoff); pairs (student, unit, seed) are averaged within their
cluster; co-primary cluster t and sign-flip test, p = the larger (the v14 rule, grid.v14 helpers). Holm within each
family, alpha 0.05; a family has verdicts only when every registered pair is present.

  transfer  T1  format(rkld) - format(rkl) > 0 on the math units (answer-line share), if the manipulation check holds:
                the domain teacher's answer-line share is at least check_pp above the base teacher's (mean over seeds)
            T2  r(rkld) - r(rkl) has the sign of the teacher's r change on the language units, tested as
                sign(teacher change) x [r(rkld) - r(rkl)] > 0, if the mean teacher r change is at least check_pp in
                absolute value
            T3  pooled transfer: correlation of the student change [rkld - rkl] with the teacher change [domain -
                base teacher] of the same unit and seed, property = format on math and code units and r on language
                units, both centered within (student, unit); > 0; permutation p (teacher changes shuffled across seeds
                within a unit, 20000 draws) and the cluster test of the centered products, p = the larger
  cost      C1  acc(rkld) - acc(rlgd) > 0 (last-number accuracy, every unit): at equal student GPU time the domain
                teacher's OPD is above RLVR
            C2  acc(rlgt) - acc(rkld) > 0: once the teacher's RLVR is counted, RLVR is above the domain teacher's OPD
  (A test whose manipulation check fails leaves its family with the verdict "no verdict (manipulation check failed)";
  the other tests of the family keep their Holm adjustment over the live tests.)

Measured only (no verdict): the same contrasts with strict accuracy; acc(rkld) - acc(rkl) and acc(rkl) - acc(rlgd)
(not same-cost comparisons); every property of every end point by unit and student; the teacher values; the
GPU-seconds of every RLVR stop against its target and how many total-cost runs hit max_updates before the target.

Additions B-E (same day, before any run; design section 11), each its own Holm family:
  decoding  B1 forward-KL minus RLVR gap at recommended decoding minus at temperature 1 > 0; B2 TOST of the same for
            reverse KL (1 pp); B3 answer-line share RLVR minus reverse KL > 0 at recommended decoding (math units)
  scorer    S1 TOST |reference-checker gap - last-number gap| < 1 pp; S2 reference gap - answer-line gap > 0
  tuning    K1 / K2 TOST |best-vs-best gap - default gap| < 1.5 pp (last-number / strict)
  reward    D1 r(random reward) - r(strict reward) > 0 on bn; D2 answer line strict - random > 0 on algebra
  families  E1 / E2 r and answer-line directions of the grid in Qwen2.5 and OLMo pairs
  budget    L1 / L2 the same directions at 2048 responses
"""
from __future__ import annotations

import json
from pathlib import Path
import random

from .domains import eval_record
from .grid import PAIR, build_queue, tag, v4_arm_id, v15_runs, v15_teacher_eval_id, v15_tune_id, v15_units, V15_CLASSES
from .stats import holm, mde, pearson
from .util import model_size, read_json, write_json
from .v6 import check_records, export_records
from .v9 import _verdict
from .v14 import clustered

ALPHA = 0.05
FAMILIES = {"transfer": ("T1", "T2", "T3"), "cost": ("C1", "C2")}
POINTS = ("start", "rkl", "rkld", "rlgd", "rlgt")


def layout(cfg):
    V = cfg["v15"]
    runs = {(a["arm"], a["student"], a["unit"], a["seed"]): a for a in v15_runs(cfg) if a["arm"] != "teacher-rl"}
    units = v15_units(cfg)
    keys = sorted({(a["student"], a["unit"], a["seed"]) for a in runs.values()},
                  key=lambda k: (model_size(k[0]), units.index(k[1]), k[2]))
    U = {c: list(V["units"].get(c, [])) for c in V15_CLASSES}
    U["all"] = units
    return {"runs": runs, "keys": keys, "units": U, "seeds": list(V["seeds"]), "teacher": V["teacher"]}


def eval_id(L, point, s, u, seed):
    if point == "start":
        return f"start/{tag(s)}/s{seed}/{u}"
    a = L["runs"].get((point, s, u, seed))
    return None if a is None else f"{a['id']}/eval"


def _record(ctx, id):
    cache = ctx.__dict__.setdefault("_v15_records", {})
    if cache.get(id) is None:   # an unfinished evaluation is looked up again on the next call
        cache[id] = eval_record(ctx, id)
    return cache[id]


def value(ctx, L, point, key, field):
    id = eval_id(L, point, *key)
    rec = None if id is None else _record(ctx, id)
    return None if rec is None else rec.get(field)


def teacher_value(ctx, L, unit, seed, field):
    """The base teacher (seed None) or the domain teacher of `seed` on `unit` (pp)."""
    rec = _record(ctx, v15_teacher_eval_id(L["teacher"], unit, seed))
    return None if rec is None else rec.get(field)


def teacher_change(ctx, L, unit, seed, field):
    a, b = teacher_value(ctx, L, unit, seed, field), teacher_value(ctx, L, unit, None, field)
    return None if a is None or b is None else a - b


def contrast(ctx, L, a, b, keys, field):
    out = []
    for key in keys:
        x, y = value(ctx, L, a, key, field), value(ctx, L, b, key, field)
        if x is not None and y is not None:
            out.append(((tag(key[0]), key[1], key[2]), x - y))
    return out


def keys_in(L, units):
    return [k for k in L["keys"] if k[1] in units]


def manipulation(ctx, L, units, field, check_pp, signed):
    """Mean teacher change over (unit, seed) of `units`; passed when it is >= check_pp (signed=False: |mean| >=)."""
    vals = [teacher_change(ctx, L, u, seed, field) for u in units for seed in L["seeds"]]
    done = [v for v in vals if v is not None]
    if len(done) < len(vals) or not done:
        return {"complete": False, "values": len(done), "expected": len(vals), "mean": None, "passed": None}
    m = sum(done) / len(done)
    return {"complete": True, "values": len(done), "expected": len(vals), "mean": m, "check_pp": check_pp,
            "passed": (abs(m) >= check_pp) if signed else (m >= check_pp)}


def property_of(L, unit):
    return "r" if unit in L["units"]["language"] else "format"


def transfer_corr(ctx, L, S):
    """T3: (student change, teacher change) pairs centered within (student, unit); statistic = their correlation;
    co-primary tests: the permutation of the teacher changes across seeds within each unit (the same permutation for
    both students of a seed) and the cluster test (t and sign-flip over the (student, seed) means of the centered
    products); p = the larger."""
    pairs, expected = [], 0
    for s, u, seed in L["keys"]:
        expected += 1
        f = property_of(L, u)
        a, b = value(ctx, L, "rkld", (s, u, seed), f), value(ctx, L, "rkl", (s, u, seed), f)
        t = teacher_change(ctx, L, u, seed, f)
        if a is not None and b is not None and t is not None:
            pairs.append({"student": tag(s), "unit": u, "seed": seed, "ds": a - b, "dt": t})
    out = {"pairs": len(pairs), "pairs_expected": expected, "missing": expected - len(pairs),
           "complete": len(pairs) == expected and expected > 0, "alternative": "greater", "margin": None,
           "clusters": len({(p["student"], p["seed"]) for p in pairs}), "mean": None, "sd": None, "se": None,
           "p": None, "p_t": None, "p_signflip": None, "signflip_method": None, "statistic": "pearson r"}
    if len(pairs) < 4:
        return out
    groups = {}
    for p in pairs:
        groups.setdefault((p["student"], p["unit"]), []).append(p)
    for g in groups.values():
        ms, mt = sum(p["ds"] for p in g) / len(g), sum(p["dt"] for p in g) / len(g)
        for p in g:
            p["cs"], p["ct"] = p["ds"] - ms, p["dt"] - mt
    r_obs = pearson([p["cs"] for p in pairs], [p["ct"] for p in pairs])
    if r_obs is None:
        return out
    rng = random.Random(int(S.get("seed", 0)))
    draws, hits = int(S.get("permutations", 20000)), 0
    seeds_by_unit = {}
    for p in pairs:
        seeds_by_unit.setdefault(p["unit"], set()).add(p["seed"])
    for _ in range(draws):
        perm = {}
        for u, seeds in seeds_by_unit.items():
            src = sorted(seeds)
            dst = src[:]
            rng.shuffle(dst)
            perm.update({(u, a): b for a, b in zip(src, dst)})
        ct = {(p["unit"], p["seed"]): p["ct"] for p in pairs}
        r = pearson([p["cs"] for p in pairs], [ct.get((p["unit"], perm[(p["unit"], p["seed"])]), 0.) for p in pairs])
        hits += r is not None and r >= r_obs - 1e-12
    p_perm = (1 + hits) / (1 + draws)
    # second test: the centered products cs x ct (the covariance terms) averaged within (student, seed) clusters,
    # cluster t and sign-flip (grid.v14 rule) for a mean > 0
    prod = clustered([((p["student"], p["unit"], p["seed"]), p["cs"] * p["ct"]) for p in pairs], expected,
                     "greater", S=S)
    p_c = prod.get("p")
    out.update(mean=r_obs, p_signflip=p_perm, signflip_method="permutation", p_t=p_c,
               p_cluster_t=prod.get("p_t"), p_cluster_signflip=prod.get("p_signflip"),
               p=None if p_c is None else max(p_c, p_perm))
    return out


def registered_tests(ctx, L):
    V = ctx.cfg["v15"]
    S, check = V.get("signflip") or {}, float(V["manipulation_check_pp"])
    lang, math_u, every = L["units"]["language"], L["units"]["math"], L["units"]["all"]
    tests = {}
    m1 = manipulation(ctx, L, math_u, "format", check, signed=False)
    k = keys_in(L, math_u)
    tests["T1"] = dict(clustered(contrast(ctx, L, "rkld", "rkl", k, "format"), len(k), "greater", S=S),
                       estimand="format(rkld) - format(rkl), math units", manipulation=m1)
    if m1["complete"] and not m1["passed"]:
        tests["T1"]["not_run"] = f"no verdict (manipulation check failed: teacher format change {m1['mean']:+.2f} pp)"
    m2 = manipulation(ctx, L, lang, "r", check, signed=True)
    k = keys_in(L, lang)
    sign = 1. if (m2["mean"] or 0.) >= 0 else -1.
    diffs = [(key, sign * d) for key, d in contrast(ctx, L, "rkld", "rkl", k, "r")]
    tests["T2"] = dict(clustered(diffs, len(k), "greater", S=S), manipulation=m2, teacher_sign=sign,
                       estimand="sign(teacher r change) x [r(rkld) - r(rkl)], language units")
    if m2["complete"] and not m2["passed"]:
        tests["T2"]["not_run"] = f"no verdict (manipulation check failed: teacher r change {m2['mean']:+.2f} pp)"
    tests["T3"] = dict(transfer_corr(ctx, L, S), estimand="corr(student change, teacher change), centered")
    k = keys_in(L, every)
    tests["C1"] = dict(clustered(contrast(ctx, L, "rkld", "rlgd", k, "acc"), len(k), "greater", S=S),
                       estimand="acc(rkld) - acc(rlgd), last-number, every unit")
    tests["C2"] = dict(clustered(contrast(ctx, L, "rlgt", "rkld", k, "acc"), len(k), "greater", S=S),
                       estimand="acc(rlgt) - acc(rkld), last-number, every unit")
    return tests


def measured(ctx, L):
    S = ctx.cfg["v15"].get("signflip") or {}
    k = L["keys"]
    out = {}
    for name, a, b, f in (("C1-strict", "rkld", "rlgd", "strict_acc"), ("C2-strict", "rlgt", "rkld", "strict_acc"),
                          ("dom-base", "rkld", "rkl", "acc"), ("base-rlgd", "rkl", "rlgd", "acc"),
                          ("rlgt-rlgd", "rlgt", "rlgd", "acc")):
        out[name] = dict(clustered(contrast(ctx, L, a, b, k, f), len(k), "two-sided", S=S), measured_only=True)
    levels = {}
    for p in POINTS:
        for u in L["units"]["all"]:
            for f in ("acc", "strict_acc", "format", "r"):
                vals = [value(ctx, L, p, key, f) for key in k if key[1] == u]
                vals = [v for v in vals if v is not None]
                levels.setdefault(p, {}).setdefault(u, {})[f] = None if not vals else sum(vals) / len(vals)
    teacher = {u: {"base": {f: teacher_value(ctx, L, u, None, f) for f in ("acc", "strict_acc", "format", "r")},
                   "domain": {str(seed): {f: teacher_value(ctx, L, u, seed, f) for f in ("acc", "strict_acc", "format", "r")}
                              for seed in L["seeds"]}} for u in L["units"]["all"]}
    stops = []
    for (arm, s, u, seed), a in L["runs"].items():
        if arm not in ("rlgd", "rlgt"):
            continue
        c = (ctx.complete(a["id"]) or {}).get("gpu_budget") or {}
        stops.append({"run": a["id"], "target": c.get("target_gpu_seconds"), "spent": c.get("spent_gpu_seconds"),
                      "reached": c.get("reached")})
    return {"contrasts": out, "levels": levels, "teacher": teacher, "gpu_stops": stops,
            "capped": sum(1 for x in stops if x["reached"] is False)}


def analyze(ctx):
    V = ctx.cfg["v15"]
    L = layout(ctx.cfg)
    tests = registered_tests(ctx, L)
    more, more_families, more_measured = more_tests(ctx)
    tests.update(more)
    families = {}
    for fam, names in list(FAMILIES.items()) + list(more_families.items()):
        live = [k for k in names if not tests[k].get("not_run")]
        complete = all(tests[k]["complete"] for k in names) and all(
            (tests[k].get("manipulation") or {}).get("complete", True) for k in names)
        adjusted = holm({k: tests[k]["p"] for k in live if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            r = tests[k]
            r["family"], r["p_holm"] = fam, adjusted.get(k)
            r["verdict"] = _verdict(r, fam, complete)
            a = ALPHA / max(1, len(live))
            r["mde_pp"] = mde(r["sd"], r["clusters"], alpha=a, alternative=(
                "two-sided" if r["alternative"] == "equivalence" else "greater")) \
                if k != "T3" and r.get("sd") and (r.get("clusters") or 0) > 1 else None
        families[fam] = {"tests": list(names), "live": live, "complete": complete, "alpha": ALPHA}
    return {"design": V.get("design"), "units": L["units"], "seeds": L["seeds"], "teacher": V["teacher"],
            "students": V["students"], "tests": tests, "families": families,
            "measured": {**measured(ctx, L), **more_measured},
            "note": "values in pp of the full-E_u evaluations (acc = last-number, strict_acc = answer-line scoring; "
                    "format = share of responses with the answer line; r = target-language ratio); inference unit = "
                    "(student, seed) cluster, p = max(cluster t, sign-flip) (T3: max(cluster test of the centered products, permutation)); "
                    "Holm within each family over the tests whose manipulation check held (alpha 0.05)"}


# ================================================================ records
def v15_train_runs(ctx):
    """[(arm dict, train id, train task)] of every v15 training run: the domain-teacher runs (grid.v15_runs) and the
    runs of additions C-E (arm = their block; the handoffs of the new seeds are preparation, not listed)."""
    queue = build_queue(ctx)
    tasks = {t["id"]: t for t in queue}
    out, seen = [], set()
    for a in v15_runs(ctx.cfg):
        variant = {"rkl": "", "rkld": "+dom", "rlgd": "+gpudom", "rlgt": "+gputot", "teacher-rl": "+teacher"}[a["arm"]]
        out.append((dict(a, objective=a.get("objective") or "rl", variant=variant,
                         language=a["unit"].startswith("mgsm-")), a["id"], tasks[a["id"]]))
        seen.add(a["id"])
    for t in queue:
        p = t["params"]
        if not t["block"].startswith("v15") or t["kind"] != "train" or p.get("plan") == "handoff" or t["id"] in seen:
            continue
        first = t["id"].split("/")[0]
        variant = first[2:] if p["plan"] == "rl" else "+" + t["id"].split("/")[3].split("+", 2)[-1] \
            if t["id"].split("/")[3].count("+") > 1 else ""
        out.append(({"block": t["block"], "arm": t["block"], "method": p["plan"], "objective": p.get("objective") or "rl",
                     "variant": variant, "student": p["student"], "teacher": p.get("teacher"), "unit": p["unit"],
                     "seed": p["seed"], "language": p["unit"].startswith("mgsm-"),
                     **({"gpu_source": p["gpu_budget"]["source"]} if (p.get("gpu_budget") or {}).get("source")
                        and "sources" not in p["gpu_budget"] else {})}, t["id"], t))
    return out


def records(ctx, path=None):
    """Export runs-grid/analysis/v15-records.jsonl and verify it: the v6 series of every training run (train_batch,
    heldout_eval_full; no held-out curve is registered, so heldout_eval points say "not registered"), r on the
    final evaluation of the MGSM runs, the teacher evaluations as the series teacher_eval. Checks also that every
    GPU-time stop read its target from its own source runs and stopped there (or used every step), and that every
    domain-teacher OPD run used the final adapter of its teacher run."""
    cfg = ctx.cfg
    runs = v15_train_runs(ctx)
    R = cfg["v15"]["record"]
    curves = {t["id"] for t in build_queue(ctx) if t["block"].startswith("v15") and t["params"].get("curve")}
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v15")
    arms = {id: a for a, id, _ in runs}
    for row in rows:
        a = arms[row["run"]]
        row.update(v15_arm=a["arm"])
        if row["series"] == "heldout_eval" and "update" in row and f"{row['run']}/curve" not in curves:
            row.update(status="not registered", reason="no held-out curve is registered for this v15 run (adapters kept)")
            for key in ("acc", "strict_acc", "format", "r"):
                row.pop(key, None)
            continue
        if row["status"] == "measured" and a["language"] and row["series"] == "heldout_eval_full":
            r = ((ctx.complete(f"{row['run']}/eval") or {}).get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
    T = cfg["v15"]["teacher"]
    for u in v15_units(cfg):
        for seed in [None] + list(cfg["v15"]["seeds"]):
            id = v15_teacher_eval_id(T, u, seed)
            base = {"run": id, "block": "v15-teacher", "arm": "teacher" if seed is None else "domain-teacher",
                    "student": None, "teacher": tag(T), "unit": u, "seed": seed, "series": "teacher_eval",
                    "condition": "T-def"}
            c = ctx.complete(id)
            if c is None:
                rows.append({**base, "status": "missing", "reason": "teacher evaluation not finished"})
                continue
            r = (c.get("language") or {}).get("r")
            rows.append({**base, "status": "measured", "acc": c["acc"], "strict_acc": c["strict_acc"],
                         "format": (c.get("combined") or {}).get("format"),
                         **({"r": None if r is None else 100 * r} if u.startswith("mgsm-") else {})})
    with open(path, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=R, name="v15")
    for a, id, t in runs:
        c = ctx.complete(id)
        if c is None:
            continue
        plan = read_json(ctx.runs / PAIR / id / "plan.json")
        if a.get("gpu_sources"):
            b, done = plan.get("gpu_budget") or {}, c.get("gpu_budget") or {}
            want = [x["source"] for x in a["gpu_sources"]]
            if [x.get("source") for x in b.get("sources", [])] != want:
                check["problems"].append(f"{id}: GPU-time target not read from {want}")
            elif not done or done.get("target_gpu_seconds") != b.get("target_gpu_seconds"):
                check["problems"].append(f"{id}: COMPLETE.json has no GPU-time stop record matching its plan")
            elif not done.get("reached") and c.get("updates") != len(plan.get("steps", [])):
                check["problems"].append(f"{id}: stopped before its GPU-time target with steps left")
        if a.get("gpu_source"):   # addition E: RLVR stopped at its reverse-KL run's GPU-seconds (v14 rule)
            b, done = plan.get("gpu_budget") or {}, c.get("gpu_budget") or {}
            if b.get("source") != a["gpu_source"]:
                check["problems"].append(f"{id}: GPU-time target not read from {a['gpu_source']}")
            elif not done.get("reached") and c.get("updates") != len(plan.get("steps", [])):
                check["problems"].append(f"{id}: stopped before its GPU-time target with steps left")
        if a.get("teacher_adapter"):
            tc = ctx.complete(a["teacher_adapter"])
            if tc is None or (plan.get("teacher_adapter") or {}).get("sha256") != tc.get("adapter_sha256"):
                check["problems"].append(f"{id}: its teacher adapter is not the final adapter of {a['teacher_adapter']}")
    check["teacher_evals"] = sum(r["series"] == "teacher_eval" and r["status"] == "measured" for r in rows)
    check["ok"] = not check["problems"]
    return path, rows, check


# ================================================================ report and files
def _f(x, d=2):
    return "--" if x is None else f"{x:+.{d}f}"


def report(result):
    lines = [f"design v15 (domain teacher): {result['design']}",
             f"teacher {result['teacher']}, students {', '.join(result['students'])}, units "
             f"{', '.join(result['units']['all'])}, seeds {result['seeds'][0]}-{result['seeds'][-1]}", ""]
    for fam, F in result["families"].items():
        lines.append(f"family {fam} (Holm over {', '.join(F['live']) or 'none'}; complete: {F['complete']})")
        for k in F["tests"]:
            r = result["tests"][k]
            m = r.get("manipulation")
            extra = "" if not m else f"  [teacher change {_f(m.get('mean'))} pp, check {m.get('passed')}]"
            lines.append(f"  {k} {r['estimand']}: mean {_f(r.get('mean'))} se {_f(r.get('se'))} "
                         f"pairs {r['pairs']}/{r['pairs_expected']} clusters {r['clusters']} p {_f(r.get('p'), 4)} "
                         f"Holm {_f(r.get('p_holm'), 4)} -> {r['verdict']}{extra}")
            for u, b in (r.get("by_unit") or {}).items():
                lines.append(f"      {u}: {_f(b['mean'])} ({b['pairs']} pairs)")
    M = result["measured"]
    lines += ["", "measured only (no verdict):"]
    for name, r in M["contrasts"].items():
        lines.append(f"  {name}: mean {_f(r.get('mean'))} se {_f(r.get('se'))} pairs {r['pairs']}/{r['pairs_expected']}")
    lines.append(f"  RLVR runs that ended at max_updates before their GPU-time target: {M['capped']}")
    lines.append("  levels (pp) by end point and unit: acc / strict / format / r")
    for p, by in M["levels"].items():
        for u, v in by.items():
            lines.append(f"    {p:5s} {u:9s} " + " / ".join("--" if v[f] is None else f"{v[f]:.2f}"
                                                            for f in ("acc", "strict_acc", "format", "r")))
    return "\n".join(lines)


def write_v15(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v15.json"
    result = analyze(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    out.parent.mkdir(parents=True, exist_ok=True)
    if ctx.cfg["v15"].get("scorer"):   # addition B: the human-check sheet of scorer / reference disagreements
        result["measured"]["scorer_audit"] = audit_sheet(ctx, out.parent / "v15-scorer-audit.jsonl")
    write_json(out, result)
    return out, result


# ================================================================ additions B-E (REVIEWER-QA section 6, items 2-5)
MORE_FAMILIES = {"decoding": ("B1", "B2", "B3"), "scorer": ("S1", "S2"), "tuning": ("K1", "K2"),
                 "reward": ("D1", "D2"), "families": ("E1", "E2"), "budget": ("L1", "L2")}
MATH_UNITS = ("gsm8k", "algebra", "number_theory", "prealgebra", "geometry", "counting_and_probability",
              "intermediate_algebra", "precalculus")


def _rec(ctx, id):
    return None if id is None else _record(ctx, id)


def _pairs(ctx, keys, a, b, field, sign=1.):
    """[((student tag, unit, seed), sign x (value(a) - value(b)))]; a and b map a key to an evaluation id."""
    out = []
    for key in keys:
        x, y = _rec(ctx, a(*key)), _rec(ctx, b(*key))
        if x is None or y is None or x.get(field) is None or y.get(field) is None:
            continue
        out.append(((tag(key[0]), key[1], key[2]), sign * (x[field] - y[field])))
    return out


def _grid_ids(T):
    return {"start": lambda s, u, seed: f"start/{tag(s)}/s{seed}/{u}",
            "fkl": lambda s, u, seed: f"opd/{tag(s)}/{tag(T)}/T-def/{u}/s{seed}/eval",
            "rkl": lambda s, u, seed: f"{v4_arm_id('opd', s, T, u, seed, objective='rkl_sample')}/eval",
            "rl": lambda s, u, seed: f"{v4_arm_id('rl', s, None, u, seed)}/eval"}


def decoding_tests(ctx, S):
    B = ctx.cfg["v15"]["decoding"]
    ids = _grid_ids(B["teacher"])
    rec = {k: (lambda f: (lambda s, u, seed: f"{f(s, u, seed)}/rec"))(f) for k, f in ids.items()}
    keys = [(s, u, seed) for s in B["students"] for u in ctx.cfg["grid"]["units"] for seed in B["seeds"]]

    def gap(fmap, a, b, field):
        return {k: d for k, d in _pairs(ctx, keys, fmap[a], fmap[b], field)}

    def diff_of_diffs(a, b, field):
        r, t = gap(rec, a, b, field), gap(ids, a, b, field)
        return [(k, r[k] - t[k]) for k in r if k in t]

    out = {"B1": dict(clustered(diff_of_diffs("fkl", "rl", "acc"), len(keys), "greater", S=S),
                      estimand="[acc(fkl) - acc(rl)] at recommended decoding minus the same at temperature 1"),
           "B2": dict(clustered(diff_of_diffs("rkl", "rl", "acc"), len(keys), "tost", margin=float(B["margin_pp"]), S=S),
                      estimand="|[acc(rkl) - acc(rl)] recommended - [same] temperature 1| < margin")}
    mk = [k for k in keys if k[1] in MATH_UNITS]
    out["B3"] = dict(clustered(_pairs(ctx, mk, rec["rl"], rec["rkl"], "format"), len(mk), "greater", S=S),
                     estimand="format(rl) - format(rkl) at recommended decoding, math units")
    return out


def _gold_map(ctx, unit):
    cache = ctx.__dict__.setdefault("_v15_gold", {})
    if unit not in cache:
        cache[unit] = {x["id"]: x["gold"] for x in ctx.dataset.eval_problems(unit)}
    return cache[unit]


def _sym(text):
    """A sympy value of a simple answer string (numbers, \\frac, \\sqrt, \\pi, ^, a/b), or None."""
    import re as _re
    import sympy
    t = str(text).strip().strip("$").replace("\\left", "").replace("\\right", "").replace("\\!", "")
    if _re.search(r"[(\[][^()\[\]]*,[^()\[\]]*[)\]]", t):   # (1,234), [2,500): a pair or an interval, not 1234
        return None
    t = _re.sub(r"(?<=\d)(?:,|\{,\})(?=\d{3}(?!\d))", "", t)   # thousands separators only
    if "," in t:   # ordered pairs, intervals, lists of roots: not one value
        return None
    t = _re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", t)
    t = _re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", t)
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("^", "**").replace("{", "(") \
        .replace("}", ")")
    t = _re.sub(r"^[a-zA-Z]\s*=\s*", "", t)
    if not _re.fullmatch(r"[0-9a-z+\-*/(). ]+", t) or _re.search(r"[a-oq-rt-z]", t.replace("sqrt", "").replace("pi", "")):
        return None
    try:
        return sympy.nsimplify(sympy.sympify(t))
    except Exception:   # noqa: BLE001 - an answer sympy cannot read is not equal by this rule
        return None


def reference_answer(text):
    """The final answer of a response for the reference checker: the answer line, else the last \\boxed{}, else the
    last number or math span of the last non-empty line, else of the whole text."""
    from .tasks.mc_scoring import last_boxed, last_expression, marker_line
    line = marker_line(text)
    if line:
        return line
    box = last_boxed(text)
    if box is not None:
        return box
    lines = [x for x in text.splitlines() if x.strip()]
    return (last_expression(lines[-1]) if lines else None) or last_expression(text)


def _mgsm_reference_correct(text, gold):
    """MGSM units: the number rules of the MGSM scorer (native digits, separators, both readings of "1.000" and "2,5"):
    the first number of the answer line, else the last number of the last \\boxed{}, else of the last non-empty line,
    else of the whole text."""
    from .tasks import mgsm_scoring as M
    from .tasks.mc_scoring import last_boxed, marker_line
    try:
        g = M.parse_gold(gold)
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    line = marker_line(text)
    if line:
        for match in M.NUMBER_RE.finditer(M.normalize(line)):
            values = M.readings(match.group())
            if values:
                return M._judge(values, g)[0]
        return False
    box = last_boxed(text)
    lines = [x for x in text.splitlines() if x.strip()]
    for source in ([box] if box is not None else []) + lines[-1:] + [text]:
        _, values = M.last_number(M.normalize(source))
        if values:
            return M._judge(values, g)[0]
    return False


def reference_correct(text, gold, unit):
    """Reference checker (design v15 addition B): the final answer equals the gold under the Hendrycks string rule
    (math units), by value within 1e-4 (gsm8k, MGSM; native digits read), or under sympy."""
    from .tasks import mgsm_scoring
    from .tasks.mc_scoring import clean_answer, math_equal
    if unit.startswith("mgsm-"):
        return _mgsm_reference_correct(text, gold)
    ans = reference_answer(text)
    if ans is None:
        return False
    if unit == "gsm8k":   # first number of the answer (thousands commas, "$", "%" ignored), within 1e-4
        try:
            return math_equal(ans, gold, unit)
        except (TypeError, ValueError, ZeroDivisionError):
            return False
    if math_equal(ans, gold, unit):
        return True
    a, b = _sym(clean_answer(ans)), _sym(gold)
    if a is None or b is None:
        return False
    try:
        import sympy
        return bool(sympy.simplify(a - b) == 0)
    except Exception:   # noqa: BLE001
        return False


def reference_record(ctx, id, unit):
    """{"acc_ref", "lenient_vs_ref", "strict_vs_ref", "n", "disagree": [rows]} from the stored rows of evaluation
    `id` (None when the rows file is missing)."""
    from .records import read_rows
    cache = ctx.__dict__.setdefault("_v15_ref", {})
    if id in cache:
        return cache[id]
    path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
    if not path.exists():
        return None
    gold = _gold_map(ctx, unit)
    n = ok = dl = ds = 0
    disagree = []
    for r in read_rows(path):
        if r["id"] not in gold:
            continue
        ref = reference_correct(r["text"], gold[r["id"]], unit)
        n += 1
        ok += ref
        if bool(r.get("lenient")) != ref:
            dl += 1
            disagree.append({"eval": id, "item": r["id"], "scorer": "last-number", "scorer_says": bool(r.get("lenient")),
                             "reference_says": ref, "gold": str(gold[r["id"]]), "text": r["text"][-600:]})
        if bool(r.get("strict")) != ref:
            ds += 1
    cache[id] = None if not n else {"acc_ref": 100 * ok / n, "lenient_vs_ref": 100 * dl / n,
                                    "strict_vs_ref": 100 * ds / n, "n": n, "disagree": disagree}
    return cache[id]


def scorer_tests(ctx, S):
    C = ctx.cfg["v15"]["scorer"]
    ids = _grid_ids(C["teacher"])
    keys = [(s, u, seed) for s in C["students"] for u in C["units"] for seed in C["seeds"]]
    d_ref_len, d_ref_str, rates = [], [], {"lenient_vs_ref": [], "strict_vs_ref": []}
    for s, u, seed in keys:
        a, b = ids["rkl"](s, u, seed), ids["rl"](s, u, seed)
        ra, rb = reference_record(ctx, a, u), reference_record(ctx, b, u)
        xa, xb = _rec(ctx, a), _rec(ctx, b)
        if None in (ra, rb, xa, xb):
            continue
        k = (tag(s), u, seed)
        dref = ra["acc_ref"] - rb["acc_ref"]
        d_ref_len.append((k, dref - (xa["acc"] - xb["acc"])))
        d_ref_str.append((k, dref - (xa["strict_acc"] - xb["strict_acc"])))
        for name in rates:
            rates[name] += [ra[name], rb[name]]
    out = {"S1": dict(clustered(d_ref_len, len(keys), "tost", margin=float(C["margin_pp"]), S=S),
                      estimand="|[acc_ref(rkl) - acc_ref(rl)] - [acc(rkl) - acc(rl)]| < margin (last-number vs reference)"),
           "S2": dict(clustered(d_ref_str, len(keys), "greater", S=S),
                      estimand="[acc_ref(rkl) - acc_ref(rl)] - [strict(rkl) - strict(rl)] > 0 (answer-line scorer "
                               "understates OPD against the reference)")}
    measured = {k: (sum(v) / len(v) if v else None) for k, v in rates.items()}
    return out, measured


def audit_sheet(ctx, path):
    """Up to scorer.audit_items responses where last-number scoring and the reference checker disagree (seeded
    sample), for a human check; measured only."""
    C = ctx.cfg["v15"]["scorer"]
    ids = _grid_ids(C["teacher"])
    rows = []
    for s in C["students"]:
        for u in C["units"]:
            for seed in C["seeds"]:
                for p in C["points"]:
                    rec = reference_record(ctx, ids[p](s, u, seed), u)
                    if rec:
                        rows += rec["disagree"]
    random.Random(20261219).shuffle(rows)
    rows = rows[:int(C["audit_items"])]
    with open(path, "w") as handle:
        for r in rows:
            handle.write(json.dumps({**r, "human_label": None}, ensure_ascii=False) + "\n")
    return {"file": str(path), "rows": len(rows)}


def tuning_tests(ctx, S):
    V = ctx.cfg["v15"]
    C, T = V["tuning"], V["qwen_seeds"]["teacher"]
    keys = [(s, u, seed) for s in C["students"] for u in C["units"] for seed in C["confirm_seeds"]]
    best = {"opd": lambda s, u, seed: f"{v4_arm_id('opd', s, T, u, seed, objective='rkl_sample', variant='+best')}/eval",
            "rl": lambda s, u, seed: f"{v4_arm_id('rl', s, None, u, seed, variant='+best')}/eval"}
    dflt = {"opd": lambda s, u, seed: f"{v4_arm_id('opd', s, T, u, seed, objective='rkl_sample')}/eval",
            "rl": lambda s, u, seed: f"{v4_arm_id('rl', s, None, u, seed)}/eval"}
    out = {}
    for name, field in (("K1", "acc"), ("K2", "strict_acc")):
        b = {k: d for k, d in _pairs(ctx, keys, best["opd"], best["rl"], field)}
        d = {k: x for k, x in _pairs(ctx, keys, dflt["opd"], dflt["rl"], field)}
        diffs = [(k, b[k] - d[k]) for k in b if k in d]
        out[name] = dict(clustered(diffs, len(keys), "tost", margin=float(C["margin_pp"]), S=S),
                         estimand=f"|[{field}(opd best) - {field}(rl best)] - [same, grid defaults]| < margin")
    choices = {}
    for s in C["students"]:
        for u in C["units"]:
            for m in ("rl", "opd"):
                c = ctx.complete(f"v15/select/{m}/{tag(s)}/{u}") or {}
                choices[f"{m}/{tag(s)}/{u}"] = c.get("choice")
    seconds = {"rl": 0., "opd": 0.}
    for s in C["students"]:
        for u in C["units"]:
            for seed in C["select_seeds"]:
                for g in C["samples"]:
                    for lr in C["lr"]:
                        for m in ("rl", "opd"):
                            id = v15_tune_id(m, s, T, u, seed, g, lr)
                            path = ctx.runs / PAIR / id / "updates.jsonl"
                            if path.exists():
                                from .util import read_jsonl
                                seconds[m] += sum(float(r.get("seconds", 0.)) for r in read_jsonl(path))
    return out, {"choices": choices, "search_train_seconds": seconds}


def reward_tests(ctx, S):
    D = ctx.cfg["v15"]["reward"]
    rl = lambda s, u, seed: f"{v4_arm_id('rl', s, None, u, seed)}/eval"  # noqa: E731
    rnd = lambda s, u, seed: f"{v4_arm_id('rl', s, None, u, seed, variant='+random')}/eval"  # noqa: E731
    lang = [(s, u, seed) for s in D["students"] for u in D["units"] if u.startswith("mgsm-") for seed in D["seeds"]]
    other = [(s, u, seed) for s in D["students"] for u in D["units"] if not u.startswith("mgsm-") for seed in D["seeds"]]
    return {"D1": dict(clustered(_pairs(ctx, lang, rnd, rl, "r"), len(lang), "greater", S=S),
                       estimand="r(rl+random) - r(rl) > 0 on the language units (the strict reward moves the reasoning "
                                "away from the question language more than a random reward)"),
            "D2": dict(clustered(_pairs(ctx, other, rl, rnd, "format"), len(other), "greater", S=S),
                       estimand="format(rl) - format(rl+random) > 0 on the math units")}


def family_tests(ctx, S):
    F = ctx.cfg["v15"]["family"]
    keys = [(p["student"], u, seed) for p in F["pairs"] for u in F["units"] for seed in F["seeds"]]
    teacher = {p["student"]: p["teacher"] for p in F["pairs"]}
    rkl = lambda s, u, seed: f"{v4_arm_id('opd', s, teacher[s], u, seed, objective='rkl_sample')}/eval"  # noqa: E731
    rlg = lambda s, u, seed: f"{v4_arm_id('rl', s, None, u, seed, variant='+gpu')}/eval"  # noqa: E731
    lang = [k for k in keys if k[1].startswith("mgsm-")]
    other = [k for k in keys if not k[1].startswith("mgsm-")]
    return {"E1": dict(clustered(_pairs(ctx, lang, rkl, rlg, "r"), len(lang), "greater", S=S),
                       estimand="r(rkl) - r(rl+gpu) > 0 on mgsm-bn, Qwen2.5 and OLMo pairs"),
            "E2": dict(clustered(_pairs(ctx, other, rlg, rkl, "format"), len(other), "greater", S=S),
                       estimand="format(rl+gpu) - format(rkl) > 0 on algebra, Qwen2.5 and OLMo pairs")}


def budget_tests(ctx, S):
    V = ctx.cfg["v15"]
    L, T = V["budget"], V["qwen_seeds"]["teacher"]
    rkl = lambda s, u, seed: f"{v4_arm_id('opd', s, T, u, seed, objective='rkl_sample', variant=L['variant'])}/eval"  # noqa: E731
    rl = lambda s, u, seed: f"{v4_arm_id('rl', s, None, u, seed, variant=L['variant'])}/eval"  # noqa: E731
    keys = [(s, u, seed) for s in L["students"] for u in L["units"] for seed in L["seeds"]]
    lang = [k for k in keys if k[1].startswith("mgsm-")]
    other = [k for k in keys if not k[1].startswith("mgsm-")]
    curves = {}
    for s, u, seed in keys:
        for name, f in (("rkl", rkl), ("rl", rl)):
            c = ctx.complete(f(s, u, seed).replace("/eval", "/curve")) or {}
            curves[f"{name}/{tag(s)}/{u}/s{seed}"] = {k: {"r": (v.get("language") or {}).get("r"), "format": v.get("format"),
                                                          "acc": v.get("acc")} for k, v in (c.get("points") or {}).items()}
    return {"L1": dict(clustered(_pairs(ctx, lang, rkl, rl, "r"), len(lang), "greater", S=S),
                       estimand=f"r(rkl) - r(rl) > 0 on the language units at {L['responses']} responses"),
            "L2": dict(clustered(_pairs(ctx, other, rl, rkl, "format"), len(other), "greater", S=S),
                       estimand=f"format(rl) - format(rkl) > 0 on the math units at {L['responses']} responses")}, curves


def contamination(ctx):
    C = ctx.cfg["v15"].get("contamination")
    if not C:
        return None
    return {f"{tag(s)}/{u}": (ctx.complete(f"contam/{tag(s)}/{u}") or {}).get("splits")
            for s in C["students"] for u in C["units"]}


def more_tests(ctx):
    """The registered tests of additions B-E present in the config, and their measured parts."""
    V = ctx.cfg["v15"]
    S = V.get("signflip") or {}
    tests, measured = {}, {}
    if V.get("decoding"):
        tests.update(decoding_tests(ctx, S))
    if V.get("scorer"):
        t, m = scorer_tests(ctx, S)
        tests.update(t)
        measured["scorer_disagreement_pp"] = m
    if V.get("tuning"):
        t, m = tuning_tests(ctx, S)
        tests.update(t)
        measured["tuning"] = m
    if V.get("reward"):
        tests.update(reward_tests(ctx, S))
    if V.get("family"):
        tests.update(family_tests(ctx, S))
    if V.get("budget"):
        t, m = budget_tests(ctx, S)
        tests.update(t)
        measured["budget_curves"] = m
    measured["contamination"] = contamination(ctx)
    families = {f: names for f, names in MORE_FAMILIES.items() if all(k in tests for k in names)}
    return tests, families, measured
