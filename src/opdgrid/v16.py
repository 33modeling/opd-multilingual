"""Registered analysis and intermediate records of design v16 (configs/prereg-v16.json): three gaps that designs
v14 and v15 leave in the statement "OPD makes the student resemble its teacher and RLVR teaches what its reward
checks; multilingual problems call for reverse-KL OPD, math with a required answer line calls for RLVR, and in code no
property besides accuracy separates the two".

A  language-reward (block v16-lang). RLVR moved Bengali reasoning into English and the reward does not check the
   language; no earlier run changed the reward to check it. rl+lang/S/mgsm-bn/s<seed> = the grid RLVR plan with the
   reward "strict+lang" (train.language_reward: strict-correct and the response's own r >= 0.5). Controls: the
   finished grid runs rl/S/mgsm-bn/s<seed> and opd/S/30b-a3b/T-def+rkl_sample/mgsm-bn/s<seed>.
     R1  r(rl+lang) - r(rl) > 0
     R2  r(rl+lang) - r(rl) - keep_share x [r(rkl) - r(rl)] > 0   (keep_share 0.5)
     R3  acc(rl+lang) - acc(rl) > -margin, last-number accuracy   (non-inferiority, margin 1 pp)
B  eval-limit (block v16-evallong, evaluations only). On mgsm-bn reverse-KL OPD kept Bengali but many of its
   responses were cut off at the evaluation limit. The grid end points (start, fkl, rkl, rl) are evaluated again with
   2048 new tokens; the values at the grid limit are the stored grid evaluations of the same adapters.
     V1  [acc(rkl) - acc(rl)] at the long limit > -margin, last-number   (non-inferiority, margin 1 pp)
     V2  [format(rl) - format(rkl)] at the long limit - [same] at the grid limit < 0
C  code-properties (no task). From the stored evaluation responses of reverse-KL OPD and RLVR on four code units,
   seven properties of the first fenced code block (code_properties). For each property the two-sided test of
   [value(rkl) - value(rl)] averaged over the four units; the verdict "separates the methods across tasks" needs the
   Holm-adjusted test to be significant and the difference to have the same sign in all four units.

D  order (blocks v16-order-*). In designs v12 and v13 RLVR moved r far less when it started from the reverse-KL OPD
   checkpoint than from the SFT handoff; that was seen with one loss, one teacher, one stage length and without a
   control for "the start checkpoint was simply trained more". d(X) = r(after the RLVR stage) - r(its start
   checkpoint X), per (student, unit, seed). d(after SFT): the grid RLVR run against the handoff's start evaluation;
   d(after rkl): the v12 / v13 relay run rl+after-rkl_sample against the reverse-KL OPD evaluation (30B-A3B teacher).
     O1  d(after fkl) - d(after SFT) > 0                      forward-KL OPD start (30B-A3B)
     O2  d(after rkl, 8B teacher) - d(after SFT) > 0
     O3  d(after extra SFT) - d(after rkl, 30B-A3B) < 0       more SFT does not protect the language as OPD does
     O4  at 2048 responses on mgsm-bn: d(after rkl) - d(after SFT) > 0
     O5  d(after unit-only SFT) - d(after rkl, 30B-A3B) < 0   SFT on the question-language unit alone (the handoff
         teacher's verified targets of that unit) does not protect the language as OPD does
E  order-confirm (blocks v16-confirm-*). The registered confirmation of the order contrast on seeds without an
   earlier RLVR or relay result of these plans (the handoffs of the v14 seed setup): per (student, unit, seed) the
   handoff, RLVR, reverse-KL OPD (30B-A3B), RLVR after that OPD run and OPD after that RLVR run, grid plans.
     E1  [r(rkl>rl) - r(rkl)] - [r(rl) - r(start)] > 0 on mgsm-bn and mgsm-de (equal weight per unit): RLVR lowers
         r less when it starts after OPD than when it starts from the SFT handoff
     E2  r(rl>rkl) - r(rl) > 0 on mgsm-bn: OPD after RLVR raises r

Inference (the v14 rule, v14.clustered): pair = (student, unit, seed); inference unit = the (student, seed) cluster
(one handoff); co-primary cluster t and sign-flip test, registered p = the larger. Holm within each family, alpha
0.05. A family whose pairs are not all present prints "incomplete" and has no verdict. The code tests read the
clusters that have all four units.

Measured only (no verdict): strict accuracy, answer-line share, truncated share, tokens and the English share of the
reasoning (design v13 rule) of the three arms of A; per update the share of sampled responses that fail the language
condition and the share of strict-correct responses that are not in the question language; r, truncated share, tokens
and strict accuracy of the four end points of B at both limits and r(rkl) - r(rl) at the long limit; per-unit values
of every code property (the 14B grid pairs included), the share of responses whose code block does not parse and the
share without a code block; for D every d, the end points and start checkpoints (accuracy, strict accuracy,
answer-line share, truncated share, tokens, r), the held-out curves of the 2048-response runs with the first kept
update whose r is more than 5 points below the curve's start, and the mean next-token entropy of a start checkpoint
where a design v13 probe of it is stored; for E the two terms of E1 and the term of E2 per unit and student and every
end point.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import textwrap
import warnings

from .domains import eval_record
from .grid import (PAIR, build_queue, max_new, tag, v16_code_pairs, v16_confirm_plan, v16_long_evals,
                   v16_order_controls, v16_order_runs, v16_runs, v16_sft2_runs, v16_usft_runs)
from .stats import holm, mde
from .util import read_json, read_jsonl, sha256_file, write_json
from .v6 import check_records, export_records
from .v14 import clustered

ALPHA = 0.05
PROPERTIES = (("C1", "comment_or_docstring", "pp"), ("C2", "docstring", "pp"), ("C3", "type_hints", "pp"),
              ("C4", "code_lines", "lines"), ("C5", "multiple_functions", "pp"), ("C6", "import", "pp"),
              ("C7", "outside_share", "pp"))
FAMILIES = {"language-reward": ("R1", "R2", "R3"), "eval-limit": ("V1", "V2"),
            "code-properties": tuple(k for k, *_ in PROPERTIES), "order": ("O1", "O2", "O3", "O4", "O5"),
            "order-confirm": ("E1", "E2")}
PARTS = {"language-reward": "language_reward", "eval-limit": "eval_limit", "code-properties": "code",
         "order": "order", "order-confirm": "confirm"}
FIELDS = ("acc", "strict_acc", "format", "truncated", "tokens", "r")
CODE_VERSION = 1


def _record(ctx, id):
    cache = ctx.__dict__.setdefault("_v16_records", {})
    if cache.get(id) is None:   # an unfinished evaluation is looked up again on the next call
        cache[id] = eval_record(ctx, id)
    return cache[id]


def _get(ctx, id, field):
    rec = _record(ctx, id)
    return None if rec is None else rec.get(field)


def _mean(xs):
    xs = [x for x in (xs or []) if x is not None]
    return sum(xs) / len(xs) if xs else None


def _levels(ctx, rows, names):
    """{name: {field: mean over the pairs whose evaluation `name` is finished}} (pp; tokens as a count)."""
    return {name: {f: _mean([_get(ctx, row[name], f) for row in rows]) for f in FIELDS} |
            {"evaluations": sum(_record(ctx, row[name]) is not None for row in rows)} for name in names}


# ================================================================ A: language-checking reward
def language_rows(cfg):
    """[{key, run, control, new, rl, rkl, start}] (evaluation ids) of block v16-lang."""
    return [{"key": (tag(a["student"]), a["unit"], a["seed"]), "run": a["id"], "control": a["control"],
             "new": f"{a['id']}/eval", "rl": f"{a['control']}/eval", "rkl": f"{a['rkl']}/eval",
             "start": f"start/{tag(a['student'])}/s{a['seed']}/{a['unit']}"} for a in v16_runs(cfg)]


def language_tests(ctx, S):
    W = ctx.cfg["v16"]["language_reward"]
    rows = language_rows(ctx.cfg)
    keep, margin = float(W["keep_share"]), float(W["margin_pp"])
    d1, d2, d3 = [], [], []
    for row in rows:
        r = {k: _get(ctx, row[k], "r") for k in ("new", "rl", "rkl")}
        a, b = _get(ctx, row["new"], "acc"), _get(ctx, row["rl"], "acc")
        if r["new"] is not None and r["rl"] is not None:
            d1.append((row["key"], r["new"] - r["rl"]))
            if r["rkl"] is not None:
                d2.append((row["key"], r["new"] - r["rl"] - keep * (r["rkl"] - r["rl"])))
        if a is not None and b is not None:
            d3.append((row["key"], a - b))
    n = len(rows)
    return {"R1": dict(clustered(d1, n, "greater", S=S), estimand="r(rl+lang) - r(rl) > 0"),
            "R2": dict(clustered(d2, n, "greater", S=S), keep_share=keep,
                       estimand=f"r(rl+lang) - r(rl) - {keep:g} x [r(rkl) - r(rl)] > 0 (the language-checking reward "
                                "recovers that share of the OPD minus RLVR gap in r)"),
            "R3": dict(clustered(d3, n, "noninf", margin=margin, S=S),
                       estimand=f"acc(rl+lang) - acc(rl) > -{margin:g} pp, last-number accuracy")}


def _try_values(t):
    """(strict scores, language failures) of the responses of one try or update row; failures None when the row
    carries no language value (c = 1 - language match of every MGSM response; language_ok in a v16 row)."""
    strict = t.get("strict_rewards") if t.get("strict_rewards") is not None else t.get("rewards")
    if t.get("language_ok") is not None:
        fail = [1 - int(x) for x in t["language_ok"]]
    else:
        fail = t.get("c")
    return strict, fail


def update_language(up):
    """One update row -> {"responses", "fail_share", "correct_not_language_share", "correct"}: over every response
    the update sampled (all tries of the dynamic sampling), the share that fails the language condition and the share
    that is strict-correct but not in the question language. None values when the row stores no language value."""
    strict, fail = [], []
    for t in up.get("tries") or [up]:
        s, f = _try_values(t)
        if s is None or f is None or len(s) != len(f):
            return {"responses": None, "fail_share": None, "correct_not_language_share": None, "correct": None}
        strict += s
        fail += f
    n = len(strict)
    if not n:
        return {"responses": 0, "fail_share": None, "correct_not_language_share": None, "correct": 0}
    return {"responses": n, "fail_share": sum(bool(x) for x in fail) / n,
            "correct_not_language_share": sum(bool(s) and bool(f) for s, f in zip(strict, fail)) / n,
            "correct": sum(bool(s) for s in strict)}


def run_language(ctx, id):
    """Training-batch language record of a finished RLVR run: shares over all its sampled responses (pp), the
    per-update fail share by quarter of the run, and among the strict-correct responses the share not in the question
    language. None when the run is not finished or its update rows store no language value."""
    cache = ctx.__dict__.setdefault("_v16_run_language", {})
    if id in cache:
        return cache[id]
    path = ctx.runs / PAIR / id / "updates.jsonl"
    if ctx.complete(id) is None or not path.exists():
        return None
    ups = [update_language(u) for u in read_jsonl(path)]
    if not ups or any(u["responses"] is None for u in ups):
        cache[id] = None
        return None
    n = sum(u["responses"] for u in ups)
    fails = sum(u["fail_share"] * u["responses"] for u in ups if u["responses"])
    cnl = sum(u["correct_not_language_share"] * u["responses"] for u in ups if u["responses"])
    correct = sum(u["correct"] for u in ups)
    per = [u["fail_share"] for u in ups]
    quarters = [_mean(per[q * len(per) // 4:(q + 1) * len(per) // 4]) for q in range(4)]
    cache[id] = {"updates": len(ups), "responses": n, "fail_share": 100 * fails / n if n else None,
                 "correct_not_language_share": 100 * cnl / n if n else None,
                 "not_language_among_correct": 100 * cnl / correct if correct else None,
                 "fail_share_by_quarter": [None if x is None else 100 * x for x in quarters]}
    return cache[id]


def language_measured(ctx):
    W = ctx.cfg["v16"]["language_reward"]
    rows = language_rows(ctx.cfg)
    out = {"levels": _levels(ctx, rows, ("start", "rl", "rkl", "new"))}
    training = {}
    for arm, key in (("rl+lang", "run"), ("rl", "control")):
        recs = [run_language(ctx, row[key]) for row in rows]
        done = [r for r in recs if r]
        training[arm] = {"runs": len(done), "runs_expected": len(rows),
                         **{f: _mean([r[f] for r in done]) for f in ("fail_share", "correct_not_language_share",
                                                                      "not_language_among_correct")},
                         "fail_share_by_quarter": [_mean([r["fail_share_by_quarter"][q] for r in done])
                                                   for q in range(4)]}
    out["training_batch"] = training
    try:
        ctx.identifier.predict("The answer is twelve.")
        reason = None
    except Exception as error:   # noqa: BLE001 (lid.176 or fastText missing on this machine)
        reason = f"{type(error).__name__}: {error}"
    english = {}
    for arm in ("start", "rl", "rkl", "new"):
        if reason:
            english[arm] = {"mean": None, "evaluations": 0,
                            "reason": f"the language labelling could not run ({reason})"}
            continue
        from .v14 import english_share
        vals = [english_share(ctx, row[arm], ctx.identifier, int(W.get("min_latin_letters", 3))) for row in rows]
        english[arm] = {"mean": _mean(vals), "evaluations": sum(v is not None for v in vals)}
    out["english_share"] = english
    return out


# ================================================================ B: long evaluation limit
def limit_rows(cfg):
    """[{key, <point>: stored grid evaluation, <point>@long: the long-limit evaluation}] per (student, unit, seed)."""
    rows = {}
    for x in v16_long_evals(cfg):
        row = rows.setdefault((tag(x["student"]), x["unit"], x["seed"]),
                              {"key": (tag(x["student"]), x["unit"], x["seed"])})
        row[x["point"]], row[f"{x['point']}@long"] = x["base"], x["id"]
    return list(rows.values())


def limit_tests(ctx, S):
    B = ctx.cfg["v16"]["eval_limit"]
    cap, margin = int(B["max_new"]), float(B["margin_pp"])
    rows = [r for r in limit_rows(ctx.cfg) if "rkl" in r and "rl" in r]
    d1, d2 = [], []
    for row in rows:
        a, b = _get(ctx, row["rkl@long"], "acc"), _get(ctx, row["rl@long"], "acc")
        if a is not None and b is not None:
            d1.append((row["key"], a - b))
        f = {k: _get(ctx, row[k], "format") for k in ("rl@long", "rkl@long", "rl", "rkl")}
        if all(v is not None for v in f.values()):
            d2.append((row["key"], (f["rl@long"] - f["rkl@long"]) - (f["rl"] - f["rkl"])))
    n = len(rows)
    return {"V1": dict(clustered(d1, n, "noninf", margin=margin, S=S),
                       estimand=f"[acc(rkl) - acc(rl)] at {cap} tokens > -{margin:g} pp, last-number accuracy"),
            "V2": dict(clustered(d2, n, "less", S=S),
                       estimand=f"[format(rl) - format(rkl)] at {cap} tokens minus the same at the grid limit < 0 "
                                "(the answer-line gap shrinks when responses can finish)")}


def limit_measured(ctx, S):
    B = ctx.cfg["v16"]["eval_limit"]
    rows = limit_rows(ctx.cfg)
    points = list(B["points"])
    d = []
    for row in rows:
        if "rkl@long" not in row or "rl@long" not in row:
            continue
        a, b = _get(ctx, row["rkl@long"], "r"), _get(ctx, row["rl@long"], "r")
        if a is not None and b is not None:
            d.append((row["key"], a - b))
    long = _levels(ctx, rows, [f"{p}@long" for p in points])
    return {"grid_limit": {u: max_new(ctx.cfg, "eval", u) for u in B["units"]}, "long_limit": int(B["max_new"]),
            "levels": {"grid limit": _levels(ctx, rows, points), "long limit": {p: long[f"{p}@long"] for p in points}},
            "r(rkl) - r(rl) at the long limit": dict(clustered(d, len(rows), "two-sided", S=S), measured_only=True)}


# ================================================================ C: code properties of stored responses
def _parse(code):
    """The syntax tree of a code block, or None when it does not parse (also after removing common indentation)."""
    for text in (code, textwrap.dedent(code)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return ast.parse(text)
        except Exception:   # noqa: BLE001 - SyntaxError, ValueError (null bytes), RecursionError, MemoryError
            continue
    return None


def code_properties(text):
    """Properties of one response, read from its first fenced code block (the block the existing comment measure c
    reads, tasks.mc_scoring.code_c). Values are 0 / 1 (code_lines: a count; outside_share: a fraction) or None =
    missing. {"block": 0 / 1, "parsed": None / 0 / 1, <property>: value}:
      comment_or_docstring  the existing measure c (0 without a block)
      docstring             a module, class or function docstring                       (syntax tree)
      type_hints            an annotation on a parameter or a return type of a def     (syntax tree)
      code_lines            lines of the block that are neither blank nor a comment line (missing without a block)
      multiple_functions    more than one def / async def, nested ones and methods included (syntax tree)
      import                an import statement                                         (syntax tree)
      outside_share         share of the response's characters outside the block, fence lines counted as the block
                            (1 without a block; missing for an empty response)
    The syntax-tree properties are missing when there is no block or the block does not parse."""
    from .tasks.mc_scoring import code_c, fenced_blocks
    out = {name: None for _, name, _ in PROPERTIES}
    out["comment_or_docstring"] = float(code_c(text))
    blocks = fenced_blocks(text)
    if not blocks:
        out.update(block=0, parsed=None, outside_share=1. if text else None)
        return out
    b = blocks[0]
    code = b["code"]
    out.update(block=1, outside_share=1. - (b["end"] - b["start"]) / len(text),
               code_lines=float(sum(1 for line in code.splitlines()
                                    if line.strip() and not line.strip().startswith("#"))))
    tree = _parse(code)
    out["parsed"] = int(tree is not None)
    if tree is None:
        return out
    nodes = list(ast.walk(tree))
    defs = [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    holders = [n for n in nodes if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]

    def hinted(f):
        a = f.args
        every = list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs) + [x for x in (a.vararg, a.kwarg) if x]
        return f.returns is not None or any(x.annotation is not None for x in every)

    out.update(docstring=float(any(ast.get_docstring(n, clean=False) is not None for n in holders)),
               type_hints=float(any(hinted(f) for f in defs)),
               multiple_functions=float(len(defs) > 1),
               **{"import": float(any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in nodes))})
    return out


def code_eval(ctx, id):
    """{"values": {property: mean over the responses that have it (pp; code_lines as a count)}, "counted",
    "responses", "unparsable" (pp of all responses: a code block that does not parse), "no_block" (pp)} of one stored
    evaluation; None when it is not finished or has no rows file. Cached by the sha256 of the rows file."""
    from .records import read_rows
    path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
    if ctx.complete(id) is None or not path.exists():
        return None
    sha = sha256_file(path)
    cache = ctx.runs / "analysis" / "v16-code" / (hashlib.sha256(id.encode()).hexdigest()[:24] + ".json")
    got = read_json(cache) if cache.exists() else None
    if not got or got.get("rows_sha256") != sha or got.get("version") != CODE_VERSION:
        per = [code_properties(r["text"]) for r in read_rows(path)]
        values, counted = {}, {}
        for _, name, unit in PROPERTIES:
            xs = [p[name] for p in per if p[name] is not None]
            counted[name] = len(xs)
            values[name] = None if not xs else (sum(xs) / len(xs)) * (1. if unit == "lines" else 100.)
        n = len(per)
        got = {"rows_sha256": sha, "version": CODE_VERSION, "eval": id, "responses": n, "values": values,
               "counted": counted,
               "unparsable": 100 * sum(p["parsed"] == 0 for p in per) / n if n else None,
               "no_block": 100 * sum(p["block"] == 0 for p in per) / n if n else None}
        write_json(cache, got)
    return got


def code_tests(ctx, S):
    """(tests, measured). The test of a property reads the (student, seed) clusters listed on every unit of both
    groups (all four units); its pairs are the (student, unit, seed) of those clusters."""
    pairs = v16_code_pairs(ctx.cfg)
    units = list(dict.fromkeys(x["unit"] for x in pairs))
    listed = {}
    for x in pairs:
        listed.setdefault((x["key"][0], x["key"][2]), set()).add(x["unit"])
    full = {c for c, us in listed.items() if us == set(units)}
    tested = [x for x in pairs if (x["key"][0], x["key"][2]) in full]
    recs = {x["key"]: (code_eval(ctx, x["rkl"]), code_eval(ctx, x["rl"])) for x in pairs}
    tests, per_unit = {}, {}
    for name_id, name, unit in PROPERTIES:
        diffs = {}
        for x in pairs:
            a, b = recs[x["key"]]
            if a and b and a["values"][name] is not None and b["values"][name] is not None:
                diffs[x["key"]] = (a["values"][name], b["values"][name])
        have = {}
        for key in diffs:
            have.setdefault((key[0], key[2]), set()).add(key[1])
        d = [(x["key"], diffs[x["key"]][0] - diffs[x["key"]][1]) for x in tested
             if have.get((x["key"][0], x["key"][2])) == set(units)]
        r = dict(clustered(d, len(tested), "two-sided", S=S), property=name, unit=unit,
                 estimand=f"{name}: value(rkl) - value(rl), mean over {', '.join(units)} ({unit})")
        signs = {u: (b["mean"] > 0) - (b["mean"] < 0) for u, b in r["by_unit"].items()}
        r["same_sign"] = bool(signs) and set(signs) == set(units) and len(set(signs.values())) == 1 \
            and 0 not in signs.values()
        tests[name_id] = r
        per_unit[name] = {}
        for u in units:
            ks = [k for k in diffs if k[1] == u]
            per_unit[name][u] = {"rkl": _mean([diffs[k][0] for k in ks]), "rl": _mean([diffs[k][1] for k in ks]),
                                 "difference": _mean([diffs[k][0] - diffs[k][1] for k in ks]), "pairs": len(ks),
                                 "pairs_listed": sum(x["unit"] == u for x in pairs)}
    quality = {}
    for u in units:
        for arm, i in (("rkl", 0), ("rl", 1)):
            done = [recs[x["key"]][i] for x in pairs if x["unit"] == u and recs[x["key"]][i]]
            quality.setdefault(u, {})[arm] = {"evaluations": len(done),
                                              "unparsable": _mean([r["unparsable"] for r in done]),
                                              "no_block": _mean([r["no_block"] for r in done])}
    measured = {"units": units, "clusters_tested": len(full), "pairs_listed": len(pairs),
                "pairs_tested": len(tested), "per_unit": per_unit, "blocks": quality,
                "groups": {g: sorted({x["unit"] for x in pairs if x["group"] == g}) for g in ("grid", "v14")}}
    return tests, measured


# ================================================================ D: RLVR after another stage
ORDER_NAMES = {"sft": "after SFT (handoff)", "rkl": "after rkl (30B-A3B)", "loss": "after fkl (30B-A3B)",
               "teacher": "after rkl (other teacher)", "more_sft": "after extra SFT",
               "unit_sft": "after unit-only SFT",
               "len-sft": "long, after SFT (handoff)", "len-rkl": "long, after rkl (30B-A3B)"}


def order_rows(cfg):
    """{arm: {key: {"run", "eval", "start", "start_eval"}}}, key = (student tag, unit, seed). Arms: the controls sft
    and rkl (finished runs of designs v3-v5, v12, v13) and the v16 runs loss, teacher, more_sft, len-sft, len-rkl."""
    out = {name: {} for name in ORDER_NAMES}
    for c in v16_order_controls(cfg):
        out["sft"][c["key"]], out["rkl"][c["key"]] = c["sft"], c["rkl"]
    for a in v16_order_runs(cfg):
        arm = {"sft": "more_sft", "usft": "unit_sft"}.get(a["arm"], a["arm"])
        out[arm][(tag(a["student"]), a["unit"], a["seed"])] = {"run": a["id"], "eval": f"{a['id']}/eval",
                                                             "start": a["start"], "start_eval": a["start_eval"]}
    return out


def _d(ctx, x):
    """d = r(after the RLVR stage) - r(its start checkpoint), pp; None while either evaluation is missing."""
    a, b = _get(ctx, x["eval"], "r"), _get(ctx, x["start_eval"], "r")
    return None if a is None or b is None else a - b


def _order_contrast(ctx, R, S, a, b, kind, text, value=_d):
    """value(arm a) - value(arm b) over the (student, unit, seed) keys both arms list, clustered by seed."""
    keys = [k for k in R[a] if k in R[b]]
    d = []
    for k in keys:
        x, y = value(ctx, R[a][k]), value(ctx, R[b][k])
        if x is not None and y is not None:
            d.append((k, x - y))
    return dict(clustered(d, len(keys), kind, S=S), estimand=text)


def order_tests(ctx, S):
    R = order_rows(ctx.cfg)

    def contrast(a, b, kind, text):
        return _order_contrast(ctx, R, S, a, b, kind, text)
    n = (ctx.cfg["v16"]["order"].get("length") or {}).get("responses")
    return {"O1": contrast("loss", "sft", "greater", "d(after fkl) - d(after SFT) > 0"),
            "O2": contrast("teacher", "sft", "greater", "d(after rkl, other teacher) - d(after SFT) > 0"),
            "O3": contrast("more_sft", "rkl", "less", "d(after extra SFT) - d(after rkl) < 0"),
            "O4": contrast("len-rkl", "len-sft", "greater",
                           f"at {n} responses: d(after rkl) - d(after SFT) > 0"),
            "O5": contrast("unit_sft", "rkl", "less", "d(after unit-only SFT) - d(after rkl) < 0")}


def _entropy(ctx, x):
    """Mean next-token entropy (nats) of a start checkpoint from its design v13 probe (sampled pass), if stored."""
    for id in (f"{x['start_eval']}/probe", f"{x['start']}/probe"):
        c = ctx.complete(id)
        e = (((c or {}).get("passes") or {}).get("sampled") or {}).get("entropy")
        if e is not None:
            return e
    return None


def usft_stages(ctx):
    """What the finished unit-only SFT stages trained on, from their plans: per unit the number of stages, the
    distinct verified targets (min, median, max) and the passes over them (min, median, max)."""
    by = {}
    for x in v16_usft_runs(ctx.cfg):
        path = ctx.runs / PAIR / x["id"] / "plan.json"
        if ctx.complete(x["id"]) is None or not path.exists():
            continue
        stage = read_json(path).get("sft_stage") or {}
        by.setdefault(x["unit"], []).append((stage.get("distinct_targets"), stage.get("passes")))
    out = {}
    for u, rows in by.items():
        n, p = sorted(r[0] for r in rows), sorted(r[1] for r in rows)
        mid = lambda xs: xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2  # noqa: E731
        out[u] = {"stages": len(rows), "distinct_targets": {"min": n[0], "median": mid(n), "max": n[-1]},
                  "passes": {"min": p[0], "median": mid(p), "max": p[-1]}}
    return out


def order_measured(ctx):
    D = ctx.cfg["v16"]["order"]
    R = order_rows(ctx.cfg)
    arms = {}
    for arm, by in R.items():
        if not by:
            continue
        rows = list(by.values())
        ds = [_d(ctx, x) for x in rows]
        ent = [_entropy(ctx, x) for x in rows]
        level = _levels(ctx, rows, ("eval", "start_eval"))
        arms[arm] = {"name": ORDER_NAMES[arm], "pairs_listed": len(rows), "pairs": sum(d is not None for d in ds),
                     "d": _mean(ds), "end": level["eval"], "start": level["start_eval"],
                     "by_unit": {u: _mean([_d(ctx, x) for k, x in by.items() if k[1] == u])
                                 for u in dict.fromkeys(k[1] for k in by)}}
        if any(e is not None for e in ent):   # omitted where no probe of the start checkpoint is stored
            arms[arm]["start_entropy"] = {"mean": _mean(ent), "probes": sum(e is not None for e in ent)}
    out = {"arms": arms}
    if R["unit_sft"]:   # D-e, measured only: against the handoff and the mixed second stage, and the checkpoint itself
        S = ctx.cfg["v16"].get("signflip") or {}

        def gap(name, b, value=_d):
            return dict(_order_contrast(ctx, R, S, "unit_sft", b, "two-sided", name, value), measured_only=True)

        def start_r(ctx, x):
            return _get(ctx, x["start_eval"], "r")
        out["unit_sft"] = {
            "d_vs_sft": gap("d(after unit-only SFT) - d(after SFT handoff)", "sft"),
            "d_vs_more_sft": gap("d(after unit-only SFT) - d(after extra SFT)", "more_sft"),
            "r_vs_handoff": gap("r(unit-only SFT checkpoint) - r(handoff)", "sft", start_r),
            "r_vs_rkl": gap("r(unit-only SFT checkpoint) - r(rkl checkpoint)", "rkl", start_r),
            "stages": usft_stages(ctx)}
    L = D.get("length")
    if L:
        drop, curves = float(L.get("drop_pp", 5.)), {}
        for arm in ("len-sft", "len-rkl"):
            for key, x in R[arm].items():
                c = ctx.complete(f"{x['run']}/curve")
                if c is None:
                    continue
                pts = {int(k): {"r": None if (v.get("language") or {}).get("r") is None else 100 * v["language"]["r"],
                                "format": None if v.get("format") is None else 100 * v["format"],
                                "acc": None if v.get("acc") is None else 100 * v["acc"]}
                       for k, v in (c.get("points") or {}).items()}
                r0 = (pts.get(0) or {}).get("r")
                first = next((k for k in sorted(pts) if k > 0 and r0 is not None and pts[k]["r"] is not None
                              and pts[k]["r"] - r0 < -drop), None)
                curves[x["run"]] = {"arm": arm, "points": {str(k): pts[k] for k in sorted(pts)},
                                    "first_update_r_below_start": first, "drop_pp": drop}
        mean = {}
        for arm in ("len-sft", "len-rkl"):
            mine = [c for c in curves.values() if c["arm"] == arm]
            ks = sorted({int(k) for c in mine for k in c["points"]})
            mean[arm] = {str(k): {f: _mean([(c["points"].get(str(k)) or {}).get(f) for c in mine])
                                  for f in ("r", "format", "acc")} for k in ks}
            mean[arm + " runs"] = len(mine)
        out["curves"] = {"runs": curves, "mean": mean, "items": int(L["curve_items"]),
                         "samples": int(L["curve_samples"])}
    return out


# ================================================================ E: confirmation on new seeds
CONFIRM_POINTS = ("start", "rl", "rkl", "rkl>rl", "rl>rkl")


def confirm_plan(ctx):
    """grid.v16_confirm_plan of the queue (cells, excluded cells with their reason, reused tasks), once per context.
    The opt-in v17 runs are appended after this plan is made (grid.build_queue) and sit on the same cells, so they
    are left out here as they are there."""
    if "_v16_confirm" not in ctx.__dict__:
        ctx.__dict__["_v16_confirm"] = v16_confirm_plan(
            ctx.cfg, [t for t in build_queue(ctx) if not t["block"].startswith(("v16-confirm", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40"))])
    return ctx.__dict__["_v16_confirm"]


def confirm_rows(ctx):
    """[{key, start, rl, rkl, rkl>rl, rl>rkl}] (evaluation ids) of the cells of part E."""
    return [{"key": c["key"], "start": c["start_eval"], **{k: f"{c[k]}/eval" for k in CONFIRM_POINTS[1:]}}
            for c in confirm_plan(ctx)["cells"]]


def confirm_tests(ctx, S):
    C = ctx.cfg["v16"]["confirm"]
    rows = confirm_rows(ctx)
    primary = [row for row in rows if row["key"][1] == C["primary"]]
    d1, d2 = [], []
    for row in rows:
        r = {k: _get(ctx, row[k], "r") for k in CONFIRM_POINTS}
        if all(r[k] is not None for k in ("start", "rl", "rkl", "rkl>rl")):
            d1.append((row["key"], (r["rkl>rl"] - r["rkl"]) - (r["rl"] - r["start"])))
        if row["key"][1] == C["primary"] and r["rl>rkl"] is not None and r["rl"] is not None:
            d2.append((row["key"], r["rl>rkl"] - r["rl"]))
    units = ", ".join(C["units"])
    return {"E1": dict(clustered(d1, len(rows), "greater", S=S),
                       estimand=f"[r(rkl>rl) - r(rkl)] - [r(rl) - r(start)] > 0 on {units} (equal weight per unit)"),
            "E2": dict(clustered(d2, len(primary), "greater", S=S),
                       estimand=f"r(rl>rkl) - r(rl) > 0 on {C['primary']}")}


def confirm_measured(ctx):
    P = confirm_plan(ctx)
    rows = confirm_rows(ctx)
    groups = {}
    for row in rows:
        groups.setdefault((row["key"][1], row["key"][0]), []).append(row)
    terms = {}
    for (u, s), rs in groups.items():
        r = lambda row, k: _get(ctx, row[k], "r")  # noqa: E731
        after_opd = [r(x, "rkl>rl") - r(x, "rkl") for x in rs if r(x, "rkl>rl") is not None and r(x, "rkl") is not None]
        after_sft = [r(x, "rl") - r(x, "start") for x in rs if r(x, "rl") is not None and r(x, "start") is not None]
        opd_after = [r(x, "rl>rkl") - r(x, "rl") for x in rs if r(x, "rl>rkl") is not None and r(x, "rl") is not None]
        terms[f"{u} {s}"] = {"unit": u, "student": s, "pairs_listed": len(rs),
                             "r(rkl>rl) - r(rkl)": _mean(after_opd), "pairs_after_opd": len(after_opd),
                             "r(rl) - r(start)": _mean(after_sft), "pairs_after_sft": len(after_sft),
                             "r(rl>rkl) - r(rl)": _mean(opd_after), "pairs_opd_after_rl": len(opd_after)}
    return {"cells": len(rows), "terms": terms,
            "levels": {u: _levels(ctx, [x for x in rows if x["key"][1] == u], CONFIRM_POINTS)
                       for u in dict.fromkeys(x["key"][1] for x in rows)},
            "excluded": [{"student": tag(x["student"]), "unit": x["unit"], "seed": x["seed"], "reason": x["reason"]}
                         for x in P["excluded"]],
            "reused": sorted(P["reused"]),
            "known_prior": sorted({x for c in P["cells"] for x in c["prior_known"]})}


# ================================================================ analysis
def _verdict(r, fam, complete):
    if not complete:
        return f"incomplete ({r['pairs']}/{r['pairs_expected']} pairs; no verdict until the {fam} family is complete)"
    if r.get("p_holm") is None:
        return "no test"
    hit = r["p_holm"] < ALPHA
    if fam == "code-properties":
        if hit and r["same_sign"]:
            return f"separates the methods across tasks (rkl {'higher' if r['mean'] > 0 else 'lower'})"
        if hit:
            return "does not separate the methods across tasks (differs on average, the sign differs between units)"
        return "does not separate the methods across tasks"
    if r["alternative"] == "non-inferiority":
        return "non-inferior" if hit else "non-inferiority not shown"
    return "supported" if hit else "not supported"


def analyze(ctx):
    V = ctx.cfg["v16"]
    S = V.get("signflip") or {}
    tests, measured = {}, {}
    if V.get("language_reward"):
        tests.update(language_tests(ctx, S))
        measured["language_reward"] = language_measured(ctx)
    if V.get("eval_limit"):
        tests.update(limit_tests(ctx, S))
        measured["eval_limit"] = limit_measured(ctx, S)
    if V.get("code"):
        t, m = code_tests(ctx, S)
        tests.update(t)
        measured["code"] = m
    if V.get("order"):
        tests.update(order_tests(ctx, S))
        measured["order"] = order_measured(ctx)
    if V.get("confirm"):
        tests.update(confirm_tests(ctx, S))
        measured["confirm"] = confirm_measured(ctx)
    families = {}
    for fam, names in FAMILIES.items():
        if not V.get(PARTS[fam]):   # a part that is not in this config
            continue
        complete = all(tests[k]["complete"] for k in names)
        adjusted = holm({k: tests[k]["p"] for k in names if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            r = tests[k]
            r["family"], r["p_holm"] = fam, adjusted.get(k)
            r["verdict"] = _verdict(r, fam, complete)
            r["mde"] = mde(r["sd"], r["clusters"], alpha=ALPHA / len(names),
                           alternative="two-sided" if r["alternative"] == "two-sided" else "greater") \
                if r.get("sd") and (r.get("clusters") or 0) > 1 else None
        families[fam] = {"tests": list(names), "complete": complete, "alpha": ALPHA, "holm": len(names)}
    return {"design": V.get("design"), "teacher": V["teacher"], "tests": tests, "families": families,
            "measured": measured,
            "note": "values in pp of the full-E_u evaluations (acc = last-number, strict_acc = answer-line scoring; "
                    "format = share of responses with the answer line; r = target-language ratio; code_lines in "
                    "lines); pair = (student, unit, seed); inference unit = (student, seed) cluster, p = max(cluster "
                    "t, sign-flip); Holm within each family (alpha 0.05); a family with a missing pair is incomplete "
                    "and has no verdict; mde = smallest difference detected with power 0.8 at the family's "
                    "Bonferroni level"}


# ================================================================ records
def v16_train_runs(ctx):
    """[(arm dict, train id, train task)] of every v16 RLVR run (language reward and order arms)."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    out = [(dict(a, objective="rl", arm="rl+lang"), a["id"], tasks[a["id"]]) for a in v16_runs(ctx.cfg)]
    out += [(dict(a, arm=f"order:{a['arm']}", reward="strict", control=None), a["id"], tasks[a["id"]])
            for a in v16_order_runs(ctx.cfg)]
    for c in confirm_plan(ctx)["cells"]:   # part E: the runs v16 adds (a reused run is in its own design's records)
        for name in CONFIRM_POINTS[1:]:
            id = c[name]
            if id in c["reused"]:
                continue
            p = tasks[id]["params"]
            opd = p["plan"] == "opd"
            out.append(({"block": tasks[id]["block"], "method": p["plan"], "objective": p.get("objective"),
                         "variant": "+after-" + p["relay"]["first"] if p.get("relay") else "",
                         "student": c["student"], "teacher": p.get("teacher") if opd else None, "unit": c["unit"],
                         "seed": c["seed"], "arm": f"confirm:{name}", "reward": "strict", "control": None,
                         "start": p["start"], "cycle_offset": int(p.get("cycle_offset") or 0), "responses": None,
                         "confirm": True}, id, tasks[id]))
    return out


def records(ctx, path=None):
    """Export runs-grid/analysis/v16-records.jsonl and verify it. The v6 series of every RLVR run: train_batch (per
    update the reward the update trained on as train_reward with its name, the strict and last-number scores of the
    same responses, r of the gradient group and, on runs whose rows store a language value, over every response the
    update sampled the share that fails the language condition and the share strict-correct but not in the question
    language), heldout_eval (the curve points of the 2048-response runs; for the other runs no held-out curve is
    registered: "not registered", adapters kept every 25 updates) and heldout_eval_full with r. The second SFT stage
    has the series train_batch (loss per update) and sft_start_eval (its start evaluations); the long-limit
    evaluations are the series eval_limit. Checks: every update of a finished language-reward run was trained on
    strict x language condition and its plan differs from the control's only in the reward and the kept adapters;
    every long-limit evaluation used its token limit, the grid sampling seed and the adapter and items of the stored
    grid evaluation; every order run started from its registered checkpoint with the registered pass and budget;
    every second SFT stage started from its handoff, continued the handoff's sequence and made the registered number
    of updates."""
    cfg = ctx.cfg
    V = cfg["v16"]
    runs = v16_train_runs(ctx)
    path, rows = export_records(ctx, path, runs=runs, record=V["record"], name="v16")
    arms = {id: a for a, id, _ in runs}
    with_curve = {id for a, id, _ in runs if a.get("curve")}
    ups_cache = {}
    for row in rows:
        a = arms[row["run"]]
        row.update(v16_arm=a["arm"], reward=a["reward"], control=a["control"])
        if a.get("start_eval"):
            row.update(start_task=a["start"], start_eval=a["start_eval"])
        if row["series"] == "heldout_eval" and "update" in row:
            if row["run"] not in with_curve:
                row.update(status="not registered",
                           reason="no held-out curve is registered for this v16 run (adapters kept)")
                for key in ("acc", "strict_acc", "format", "r"):
                    row.pop(key, None)
            elif row["status"] == "measured":
                point = (ctx.complete(f"{row['run']}/curve") or {}).get("points", {}).get(str(row["update"])) or {}
                r = (point.get("language") or {}).get("r")
                row["r"] = None if r is None else 100 * r
            continue
        if row["status"] != "measured":
            continue
        if row["series"] == "train_batch":
            if row["run"] not in ups_cache:
                ups_cache[row["run"]] = read_jsonl(ctx.runs / PAIR / row["run"] / "updates.jsonl")
            up = ups_cache[row["run"]][row["update"] - 1]
            lang = update_language(up)
            rs = [x for x in (up.get("r") or []) if x is not None]
            row.update(train_reward=_mean(up.get("rewards")), train_language_ok=_mean(up.get("language_ok")),
                       train_r=100 * sum(rs) / len(rs) if rs else None,
                       train_language_fail_share=lang["fail_share"],
                       train_correct_not_language_share=lang["correct_not_language_share"],
                       responses_sampled=lang["responses"])
        elif row["series"] == "heldout_eval_full":
            r = ((ctx.complete(f"{row['run']}/eval") or {}).get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
    sft2 = v16_sft2_runs(cfg) + v16_usft_runs(cfg)
    for x in sft2:
        only = x.get("unit")
        base = {"run": x["id"], "block": "v16-order-usft-setup" if only else "v16-order-sft-setup",
                "arm": "order:sft2u" if only else "order:sft2", "student": tag(x["student"]),
                "teacher": None, "unit": only, "seed": x["seed"], "start_task": x["start"]}
        c = ctx.complete(x["id"])
        if c is None:
            rows.append({**base, "series": "train_batch", "status": "missing", "reason": "training not finished"})
        else:
            for k, up in enumerate(read_jsonl(ctx.runs / PAIR / x["id"] / "updates.jsonl"), 1):
                rows.append({**base, "series": "train_batch", "status": "measured", "update": k,
                             "train_loss": up.get("loss"), "tokens": up.get("tokens"),
                             "sequences": up.get("sequences"), "seconds": up.get("seconds")})
        for u, id in x["evals"].items():
            e = ctx.complete(id)
            stage = (read_json(ctx.runs / PAIR / x["id"] / "plan.json").get("sft_stage") or {}) if c else {}
            row = {**base, "unit": u, "series": "sft_start_eval", "eval": id,
                   "protocol": f"E_u, {cfg['eval']['samples']} samples",
                   "distinct_targets": stage.get("distinct_targets"), "passes": stage.get("passes")}
            if e is None:
                rows.append({**row, "status": "missing", "reason": "evaluation not finished"})
            else:
                r = (e.get("language") or {}).get("r")
                rows.append({**row, "status": "measured", "acc": e["acc"], "strict_acc": e["strict_acc"],
                             "format": (e.get("combined") or {}).get("format"), "r": None if r is None else 100 * r})
    longs = v16_long_evals(cfg)
    for x in longs:
        base = {"run": x["id"], "block": "v16-evallong", "arm": x["point"], "student": tag(x["student"]),
                "teacher": None, "unit": x["unit"], "seed": x["seed"], "series": "eval_limit",
                "checkpoint_task": x["adapter"], "grid_eval": x["base"], "max_new_tokens": x["max_new"],
                "grid_max_new_tokens": max_new(cfg, "eval", x["unit"]),
                "protocol": f"E_u, {cfg['eval']['samples']} samples, eval seed {cfg['eval']['eval_seed']}, "
                            f"{x['max_new']} new tokens"}
        c = ctx.complete(x["id"])
        if c is None:
            rows.append({**base, "status": "missing", "reason": "evaluation not finished"})
            continue
        comb = c.get("combined") or {}
        r = (c.get("language") or {}).get("r")
        rows.append({**base, "status": "measured", "acc": c["acc"], "strict_acc": c["strict_acc"],
                     "format": comb.get("format"), "truncated": comb.get("truncated"),
                     "mean_tokens": comb.get("mean_tokens"), "items": c.get("items"),
                     **({"r": None if r is None else 100 * r} if x["unit"].startswith("mgsm-") else {})})
    with open(path, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=V["record"], name="v16")
    problems = check["problems"]
    same = ("kind", "seed", "lr", "clip", "student", "start", "steps", "rollout", "rollout_budget", "adapter_seed")
    for a, id, t in runs:
        if ctx.complete(id) is None:
            continue
        plan = read_json(ctx.runs / PAIR / id / "plan.json")
        if plan.get("reward", "strict") != a["reward"]:
            problems.append(f"{id}: plan reward {plan.get('reward')!r}, registered {a['reward']!r}")
        if (plan.get("start") or {}).get("task") != a["start"]:
            problems.append(f"{id}: started from {(plan.get('start') or {}).get('task')}, registered {a['start']}")
        if a["arm"].startswith(("order:", "confirm:")):
            n = a["responses"] or cfg["train"]["rollout_budget"]
            cycle = plan["steps"][0].get("cycle") if plan.get("steps") else None
            steps = n // int(cfg["train"]["rl"]["samples"]) if a["responses"] else \
                int(cfg["train"][a["method"]]["updates"])
            if plan.get("rollout_budget") != n or len(plan["steps"]) != steps:
                problems.append(f"{id}: budget {plan.get('rollout_budget')} responses in {len(plan['steps'])} "
                                f"updates, registered {n}")
            if cycle != a["cycle_offset"] or bool(plan.get("relay")) != bool(a["cycle_offset"]):
                problems.append(f"{id}: first pass {cycle}, registered {a['cycle_offset']}")
            if a["cycle_offset"] and plan["relay"].get("stage1") != a["start"]:
                problems.append(f"{id}: stage 1 {plan['relay'].get('stage1')}, registered {a['start']}")
            continue
        control = ctx.runs / PAIR / a["control"] / "plan.json"
        if control.exists():
            other = read_json(control)
            diff = [k for k in same if plan.get(k) != other.get(k)]
            if diff or other.get("reward", "strict") != "strict":
                problems.append(f"{id}: its plan differs from the control {a['control']} in {diff or ['reward']}")
        for k, up in enumerate(read_jsonl(ctx.runs / PAIR / id / "updates.jsonl"), 1):
            for part in [up] + list(up.get("tries") or []):
                s, ok, got = part.get("strict_rewards"), part.get("language_ok"), part.get("rewards")
                if s is None or ok is None or got != [int(bool(x) and bool(y)) for x, y in zip(s, ok)]:
                    problems.append(f"{id}: update {k} was not trained on strict x language condition")
                    break
            if up.get("reward") != a["reward"]:
                problems.append(f"{id}: update {k} names the reward {up.get('reward')!r}")
    done_sft = 0
    every = int(V["record"]["snapshot_every"])
    for x in sft2:
        c = ctx.complete(x["id"])
        if c is None:
            continue
        done_sft += 1
        plan = read_json(ctx.runs / PAIR / x["id"] / "plan.json")
        stage = plan.get("sft_stage") or {}
        hand = cfg["train"]["handoff"]
        if (plan.get("start") or {}).get("task") != x["start"] or stage.get("start") != x["start"]:
            problems.append(f"{x['id']}: started from {(plan.get('start') or {}).get('task')}, registered {x['start']}")
        if c.get("updates") != x["updates"] or len(plan.get("steps") or []) != x["updates"]:
            problems.append(f"{x['id']}: {c.get('updates')} updates, registered {x['updates']}")
        only = x.get("unit")
        if only:   # D-e: every training row comes from the unit, from the first of its verified targets
            units = {t["unit"] for t in plan.get("targets") or []} | \
                {u for up in read_jsonl(ctx.runs / PAIR / x["id"] / "updates.jsonl") for _, u in up.get("items") or []}
            if units != {only} or stage.get("sequence_offset") != 0 or stage.get("units") != [only]:
                problems.append(f"{x['id']}: trained on {sorted(units)}, registered {only} only")
            if stage.get("batch") != hand["batch"]:
                problems.append(f"{x['id']}: batch {stage.get('batch')}, the handoff's is {hand['batch']}")
        elif stage.get("sequence_offset") != hand["updates"] * hand["batch"] or stage.get("batch") != hand["batch"]:
            problems.append(f"{x['id']}: does not continue the handoff's target sequence")
        first = ctx.runs / PAIR / x["start"] / "plan.json"
        if first.exists():
            h = read_json(first)
            if plan["lr"] != h["lr"] or {t["unit"] for t in plan["targets"]} - set(h.get("composition") or {}):
                problems.append(f"{x['id']}: lr or units differ from the handoff's plan")
        kept = sorted(int(k) for k in (c.get("update_snapshots") or {}))
        if kept != list(range(every, x["updates"] + 1, every)):
            problems.append(f"{x['id']}: kept adapters at {kept}, registered every {every} updates")
        n = len([r for r in rows if r["run"] == x["id"] and r["series"] == "train_batch" and r["status"] == "measured"])
        if n != x["updates"]:
            problems.append(f"{x['id']}: {n} exported updates, {x['updates']} trained")
    done = 0
    for x in longs:
        c = ctx.complete(x["id"])
        if c is None:
            continue
        done += 1
        d = ctx.runs / PAIR / x["id"]
        meta = read_json(d / "eval.json") if (d / "eval.json").exists() else {}
        if c.get("max_new_tokens") != x["max_new"] or meta.get("max_new_tokens") != x["max_new"]:
            problems.append(f"{x['id']}: token limit {c.get('max_new_tokens')}, registered {x['max_new']}")
        if meta.get("eval_seed") != cfg["eval"]["eval_seed"]:
            problems.append(f"{x['id']}: sampling seed {meta.get('eval_seed')}, registered {cfg['eval']['eval_seed']}")
        b = ctx.complete(x["base"])
        bmeta = ctx.runs / PAIR / x["base"] / "eval.json"
        if b is not None and (b.get("items") != c.get("items") or b.get("samples") != c.get("samples")):
            problems.append(f"{x['id']}: items or samples differ from the stored grid evaluation {x['base']}")
        if bmeta.exists() and meta and read_json(bmeta).get("policy_hash") != meta.get("policy_hash"):
            problems.append(f"{x['id']}: not the adapter of the stored grid evaluation {x['base']}")
    check.update(long_evals=done, long_evals_expected=len(longs), sft_stages=done_sft,
                 sft_stages_expected=len(sft2), ok=not problems)
    return path, rows, check


# ================================================================ report and files
def _f(x, d=2):
    return "--" if x is None else f"{x:+.{d}f}"


def _v(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


def report(result):
    lines = [f"== design v16 (language-checking reward, long evaluation limit, code properties, RLVR after another "
             f"stage, confirmation on new seeds): {result['design']}",
             "pair = (student, unit, seed); cluster = (student, seed); p = larger of cluster t and sign-flip; "
             "Holm within each family", ""]
    for fam, F in result["families"].items():
        lines.append(f"family {fam} (Holm {F['holm']}; {'complete' if F['complete'] else 'incomplete'})")
        for k in F["tests"]:
            r = result["tests"][k]
            lines.append(f"  {k} {r['estimand']}: mean {_f(r.get('mean'))} se {_f(r.get('se'))} "
                         f"pairs {r['pairs']}/{r['pairs_expected']} clusters {r['clusters']} p {_f(r.get('p'), 4)} "
                         f"Holm {_f(r.get('p_holm'), 4)} mde {_v(r.get('mde'))} -> {r['verdict']}")
            if fam == "code-properties":
                for u, b in (r.get("by_unit") or {}).items():
                    lines.append(f"      {u}: {_f(b['mean'])} ({b['pairs']} pairs)")
        lines.append("")
    M = result["measured"]
    lines.append("measured only (no verdict):")
    if "language_reward" in M:
        L = M["language_reward"]
        lines.append("  language reward, end points (pp): acc / strict / format / truncated / tokens / r / English share")
        for arm, v in L["levels"].items():
            e = L["english_share"].get(arm) or {}
            lines.append(f"    {'rl+lang' if arm == 'new' else arm:8s} " + " / ".join(_v(v[f]) for f in FIELDS)
                         + f" / {_v(e.get('mean'))}  ({v['evaluations']} evaluations)")
        why = next((e["reason"] for e in L["english_share"].values() if e.get("reason")), None)
        if why:
            lines.append(f"    English share not run: {why}")
        lines.append("  language reward, training batches (pp of the sampled responses): fail the language condition / "
                     "strict-correct but not in the question language / of the strict-correct, not in the language; "
                     "fail share by quarter of the run")
        for arm, v in L["training_batch"].items():
            lines.append(f"    {arm:8s} {_v(v['fail_share'])} / {_v(v['correct_not_language_share'])} / "
                         f"{_v(v['not_language_among_correct'])}; "
                         + " ".join(_v(x) for x in v["fail_share_by_quarter"])
                         + f"  ({v['runs']}/{v['runs_expected']} runs)")
    if "eval_limit" in M:
        E = M["eval_limit"]
        grid = ", ".join(f"{u} {n}" for u, n in E["grid_limit"].items())
        lines.append(f"  evaluation limit, end points (pp): acc / strict / format / truncated / tokens / r "
                     f"(grid limit: {grid}; long limit: {E['long_limit']})")
        for name, by in E["levels"].items():
            for p, v in by.items():
                lines.append(f"    {name:10s} {p:5s} " + " / ".join(_v(v[f]) for f in FIELDS)
                             + f"  ({v['evaluations']} evaluations)")
        r = E["r(rkl) - r(rl) at the long limit"]
        lines.append(f"    r(rkl) - r(rl) at the long limit: mean {_f(r.get('mean'))} se {_f(r.get('se'))} "
                     f"pairs {r['pairs']}/{r['pairs_expected']}")
    if "code" in M:
        C = M["code"]
        lines.append(f"  code properties by unit, rkl / rl / difference (pairs), over every listed pair "
                     f"({C['pairs_listed']} listed, {C['pairs_tested']} in the tests, {C['clusters_tested']} clusters)")
        for name, by in C["per_unit"].items():
            for u, v in by.items():
                lines.append(f"    {name:21s} {u:13s} {_v(v['rkl'])} / {_v(v['rl'])} / {_f(v['difference'])} "
                             f"({v['pairs']}/{v['pairs_listed']})")
        lines.append("  code block that does not parse / no code block (pp of the responses), rkl then rl")
        for u, by in C["blocks"].items():
            lines.append(f"    {u:13s} " + "   ".join(f"{_v(by[a]['unparsable'])} / {_v(by[a]['no_block'])} "
                                                      f"({by[a]['evaluations']} evaluations)" for a in ("rkl", "rl")))
    if "order" in M:
        O = M["order"]
        lines.append("  RLVR after another stage, d = r(after RLVR) - r(start), then the end point and the start "
                     "checkpoint (pp): acc / strict / format / truncated / tokens / r; entropy of the start (nats) "
                     "where a probe is stored")
        for arm, v in O["arms"].items():
            e = v.get("start_entropy")
            lines.append(f"    {v['name']:26s} d {_f(v['d'])} ({v['pairs']}/{v['pairs_listed']} pairs; "
                         + ", ".join(f"{u} {_f(x)}" for u, x in v["by_unit"].items()) + ")"
                         + (f"; start entropy {_v(e['mean'], 3)} ({e['probes']} probes)" if e else ""))
            lines.append("      end   " + " / ".join(_v(v["end"][f]) for f in FIELDS)
                         + f"  ({v['end']['evaluations']} evaluations)")
            lines.append("      start " + " / ".join(_v(v["start"][f]) for f in FIELDS)
                         + f"  ({v['start']['evaluations']} evaluations)")
        U = O.get("unit_sft")
        if U:
            lines.append("  unit-only SFT (measured only): mean se (pairs)")
            for name, r in U.items():
                if name != "stages":
                    lines.append(f"    {r['estimand']}: {_f(r.get('mean'))} {_f(r.get('se'))} "
                                 f"({r['pairs']}/{r['pairs_expected']})")
            for u, v in U["stages"].items():
                lines.append(f"    {u}: {v['stages']} stages, distinct verified targets min {v['distinct_targets']['min']} "
                             f"median {v['distinct_targets']['median']:g} max {v['distinct_targets']['max']}, passes "
                             f"min {v['passes']['min']:.2f} median {v['passes']['median']:.2f} max {v['passes']['max']:.2f}")
        C = O.get("curves")
        if C:
            lines.append(f"  held-out curves of the long runs (first {C['items']} E_u items x {C['samples']} samples), "
                         "mean r / answer-line share by update")
            for arm in ("len-sft", "len-rkl"):
                pts = C["mean"][arm]
                lines.append(f"    {ORDER_NAMES[arm]:26s} ({C['mean'][arm + ' runs']} runs) "
                             + "  ".join(f"u{k} {_v(p['r'], 1)}/{_v(p['format'], 1)}" for k, p in pts.items()))
            for run, c in C["runs"].items():
                k = c["first_update_r_below_start"]
                lines.append(f"    {run}: " + (f"r is more than {c['drop_pp']:g} pp below the start from update {k}"
                                               if k is not None else
                                               f"r never more than {c['drop_pp']:g} pp below the start"))
    if "confirm" in M:
        K = M["confirm"]
        lines.append(f"  confirmation on new seeds ({K['cells']} cells; {len(K['reused'])} tasks of other designs reused, "
                     f"{len(K['excluded'])} optional cells left out): change of r in RLVR after OPD / in RLVR after "
                     "the handoff / in OPD after RLVR (pp, pairs)")
        for name, v in K["terms"].items():
            lines.append(f"    {name:18s} {_f(v['r(rkl>rl) - r(rkl)'])} ({v['pairs_after_opd']}) / "
                         f"{_f(v['r(rl) - r(start)'])} ({v['pairs_after_sft']}) / "
                         f"{_f(v['r(rl>rkl) - r(rl)'])} ({v['pairs_opd_after_rl']})")
        lines.append("  confirmation end points (pp): acc / strict / format / truncated / tokens / r")
        for u, by in K["levels"].items():
            for point, v in by.items():
                lines.append(f"    {u:8s} {point:7s} " + " / ".join(_v(v[f]) for f in FIELDS)
                             + f"  ({v['evaluations']} evaluations)")
        if K["excluded"]:
            lines.append(f"    left out ({len(K['excluded'])} cells, an RLVR or relay run already exists or no handoff): "
                         + ", ".join(f"{x['student']} {x['unit']} s{x['seed']}" for x in K["excluded"]))
    return "\n".join(lines)


def write_v16(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v16.json"
    result = analyze(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
