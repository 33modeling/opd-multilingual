"""Paired analysis of the finished size grid by task (unit) and by domain (exploratory; not a registered test, no
Holm, no verdicts). Domains: language = the MGSM units of the grid, math = gsm8k and the MATH subjects, code = mbpp
and the KodCode units.

Pairs: for every T-def cell (student S, teacher T larger than S), unit u and grid seed
  fkl    opd/S/T/T-def/u/s<seed>              forward-KL OPD (design v3)
  rkl    opd/S/T/T-def+rkl_sample/u/s<seed>   sampled-token reverse-KL OPD (designs v4 and v5)
  rl     rl/S/u/s<seed>                       RLVR (design v3)
  start  start/S/s<seed>/u                    the handoff checkpoint all three start from
Every id is looked up in build_queue; an id the queue does not have is listed and never read.

What is read (CPU only; a run that is not finished is counted as missing and never filled)
  final evaluations   COMPLETE.json of <run>/eval (start: the start task): acc = last-number (lenient) scoring,
                      strict_acc = answer-line scoring, in pp, the same record opdgrid.v8.eval_values reads
  evaluation rows     eval.rows.jsonl.gz: format, c, truncated, tokens, r (the COMPLETE record of the evaluation
                      when the rows file is gone)
  training records    updates.jsonl of the OPD runs: kl_by_segment and tokens_by_segment summed over the updates
                      (the run's COMPLETE.json records.opd shares when updates.jsonl is gone)

A unit pair is one (cell, seed) of that unit. A domain value is the mean over the domain's units within the same cell
and seed, so one value per cell and seed; it exists only when every unit of the domain has its value. rl and start do
not depend on the teacher: rl - start uses one pair per student, unit and seed (domain: per student and seed), while
the other contrasts repeat the same rl / start run for every teacher of a student. The exact sign-flip test on the
(student, seed) cluster means is the p value that respects this.

Writes runs-grid/analysis/domains.json and prints "== by task and domain".
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from math import sqrt
import os
from pathlib import Path

from .grid import PAIR, build_queue, tag, v4_arm_id
from .records import read_rows
from .stats import paired_t
from .util import domain_of, read_json, read_jsonl
from .v5 import cells
from .v6 import signflip

SEGMENTS = ("first", "answer", "boxed", "fence", "doc", "body", "eos")   # train.SEGMENTS (train imports torch)
ARMS = ("start", "fkl", "rkl", "rl")
SHARED = ("start", "rl")           # arms that do not depend on the teacher
METRICS = ("acc", "strict_acc")
CONTRASTS = (("fkl", "rl"), ("rkl", "rl"), ("rkl", "fkl"), ("fkl", "start"), ("rkl", "start"), ("rl", "start"))
BEHAVIOUR = ("format", "c", "truncated", "tokens", "r")
BEHAVIOUR_CONTRASTS = (("fkl", "rl"), ("rkl", "rl"))
DOMAIN_NAMES = {"mgsm": "language", "math": "math", "code": "code"}
CONVENTION = {
    "language": "format = the response has a '####' line; c = the reasoning is not in the question's language "
                "(1 - language_match); r = target-language ratio (per-set mean over MGSM and MSVAMP, as "
                "grid.rows_language)",
    "math": "format = the response has a '####' line; c = the response holds a \\boxed{...} answer",
    "code": "format = the response has a closed ```python block; c = the first fenced block holds a docstring or a "
            "comment line"}
NOTE = ("exploratory, after the registered analyses; not a registered test: no Holm, no verdicts. Differences in pp "
        "of the final full E_u evaluation (acc = last-number scoring, strict_acc = answer-line scoring); a pair needs "
        "both runs finished, missing pairs are counted and never filled. Domain value = mean over the domain's units "
        "within the same cell and seed (every unit needed). rl and start are shared by the teachers of a student: "
        "rl - start has one pair per student, unit and seed; in the other contrasts the t test treats the cells of "
        "one student as separate pairs, the sign-flip p (exact, (student, seed) cluster means) does not.")


def domain_name(unit):
    return DOMAIN_NAMES[domain_of(unit)]


def domain_units(cfg):
    """{"language": [...], "math": [...], "code": [...]} in the order of grid.units (domains without units left out)."""
    out = {}
    for u in cfg["grid"]["units"]:
        out.setdefault(domain_name(u), []).append(u)
    return {d: out[d] for d in ("language", "math", "code") if d in out}


def triples(ctx):
    """One entry per (cell, unit, seed): the four evaluation ids and the two OPD training ids (None when the queue
    has no such task), plus the list of ids the queue does not have."""
    cfg = ctx.cfg
    g = cfg["grid"]
    have = {t["id"] for t in build_queue(ctx)}
    out, absent = [], []
    for s, t in cells(cfg):
        for u in g["units"]:
            for seed in g["seeds"]:
                train = {"fkl": f"opd/{tag(s)}/{tag(t)}/T-def/{u}/s{seed}",
                         "rkl": v4_arm_id("opd", s, t, u, seed, objective="rkl_sample"),
                         "rl": v4_arm_id("rl", s, None, u, seed)}
                evals = {"start": f"start/{tag(s)}/s{seed}/{u}", **{a: f"{id}/eval" for a, id in train.items()}}
                for a in ARMS:
                    if evals[a] not in have or train.get(a, evals[a]) not in have:
                        absent.append(evals[a])
                        evals[a] = None
                        if a in train:
                            train[a] = None
                out.append({"student": tag(s), "teacher": tag(t), "unit": u, "seed": seed, "eval": evals,
                            "train": {a: train[a] for a in ("fkl", "rkl")}})
    return out, sorted(set(absent))


# ================================================================ reading
def _flag(x):
    if isinstance(x, list):
        return float(any(x))
    return None if x is None else float(bool(x)) if isinstance(x, bool) else float(x)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rows_behaviour(rows):
    """format, c, truncated in percent of the responses, tokens = mean response tokens, r = target-language ratio in
    percent (mean over the rows that carry r within each set, then the mean of the set means, as grid.rows_language;
    None when no row carries it)."""
    pp = lambda x: None if x is None else 100 * x  # noqa: E731
    sets = {}
    for r in rows:
        if r.get("r") is not None:
            sets.setdefault(str(r.get("set")), []).append(float(r["r"]))
    return {"format": pp(_mean([_flag(r.get("format")) for r in rows])), "c": pp(_mean([_flag(r.get("c")) for r in rows])),
            "truncated": pp(_mean([_flag(r.get("truncated")) for r in rows])),
            "tokens": _mean([r.get("tokens") for r in rows]),
            "r": pp(sum(sum(v) / len(v) for v in sets.values()) / len(sets)) if sets else None,
            "responses": len(rows)}


def eval_record(ctx, id):
    """acc and strict_acc in pp from the COMPLETE record of a finished evaluation (the expression of
    v8.eval_values), and the behaviour columns from its rows file. None when the evaluation is not finished."""
    c = ctx.complete(id)
    if c is None:
        return None
    pp = lambda x: None if x is None else 100 * x  # noqa: E731
    combined = c.get("combined") or {}
    out = {"acc": pp(c.get("acc", combined.get("acc"))), "strict_acc": pp(c.get("strict_acc", combined.get("strict_acc")))}
    path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
    if path.exists():
        out.update(rows_behaviour(read_rows(path)), behaviour_source="rows")
    else:   # the same means as records.summarize wrote them; r only when the evaluation stored it (design v8)
        out.update(format=pp(combined.get("format")), c=pp(combined.get("c")), truncated=pp(combined.get("truncated")),
                   tokens=combined.get("mean_tokens"), r=pp((c.get("language") or {}).get("r")),
                   responses=combined.get("responses"),
                   behaviour_source="complete" if combined else "none")
    return out


def segment_record(ctx, id):
    """Loss and token sums by response segment of a finished OPD run. loss = the per-token divergence record of the
    objective (fkl: full-vocabulary forward KL at the position; rkl_sample: the one-sample reverse-KL estimate
    log p(x_t) - log q(x_t), which is negative at some tokens), summed over every update. Shares are None when the
    total is not positive. None when the run is not finished."""
    c = ctx.complete(id)
    if c is None:
        return None
    path = ctx.runs / PAIR / id / "updates.jsonl"
    rows = [r for r in read_jsonl(path) if r.get("kl_by_segment")] if path.exists() else []
    if rows:
        kl = {k: sum(float(r["kl_by_segment"].get(k, 0.)) for r in rows) for k in SEGMENTS}
        counted = [r for r in rows if r.get("tokens_by_segment")]
        tok = ({k: sum(int(r["tokens_by_segment"].get(k, 0)) for r in counted) for k in SEGMENTS}
               if len(counted) == len(rows) else None)
        kl_total, tok_total = sum(kl.values()), sum(tok.values()) if tok else 0
        return {"source": "updates", "updates": len(rows), "loss_total": kl_total, "tokens": tok_total or None,
                "loss_share": {k: kl[k] / kl_total for k in SEGMENTS} if kl_total > 0 else None,
                "token_share": {k: tok[k] / tok_total for k in SEGMENTS} if tok_total else None}
    opd = ((c.get("records") or {}).get("opd")) or {}
    if opd.get("kl_share") and all(opd["kl_share"].get(k) is not None for k in SEGMENTS):
        ts = opd.get("token_share")
        return {"source": "complete", "updates": opd.get("updates"), "loss_total": None, "tokens": None,
                "loss_share": {k: opd["kl_share"][k] for k in SEGMENTS},
                "token_share": ({k: ts[k] for k in SEGMENTS}
                                if ts and all(ts.get(k) is not None for k in SEGMENTS) else None)}
    return {"source": "none", "updates": None, "loss_total": None, "tokens": None, "loss_share": None,
            "token_share": None}


def collect(ctx, workers=None):
    T, absent = triples(ctx)
    workers = workers or min(16, os.cpu_count() or 4)
    eval_ids = sorted({id for tr in T for id in tr["eval"].values() if id})
    train_ids = sorted({id for tr in T for id in tr["train"].values() if id})
    with ThreadPoolExecutor(workers) as pool:
        E = dict(zip(eval_ids, pool.map(lambda id: eval_record(ctx, id), eval_ids)))
        S = dict(zip(train_ids, pool.map(lambda id: segment_record(ctx, id), train_ids)))
    return T, absent, E, S


# ================================================================ pairing
def _se(xs):
    n = len(xs)
    if n < 2:
        return None
    m = sum(xs) / n
    return sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) / sqrt(n)


def _value(E, tr, arm, field):
    id = tr["eval"][arm]
    rec = E.get(id) if id else None
    return None if rec is None else rec.get(field)


def unit_points(T, E, unit, field, arms):
    """[(key, {arm: value or None}, in_queue)] for one unit: one point per (cell, seed), or per (student, seed) when
    no arm depends on the teacher."""
    shared = all(a in SHARED for a in arms)
    out, seen = [], set()
    for tr in T:
        if tr["unit"] != unit:
            continue
        key = (tr["student"], None if shared else tr["teacher"], tr["seed"])
        if key in seen:
            continue
        seen.add(key)
        out.append((key, {a: _value(E, tr, a, field) for a in arms}, all(tr["eval"][a] for a in arms)))
    return out


def domain_points(T, E, units, field, arms):
    """The same for a domain: the value of an arm at a key is the mean over the domain's units and is None unless
    every unit has it."""
    per = {}
    for u in units:
        for key, vals, ok in unit_points(T, E, u, field, arms):
            e = per.setdefault(key, {"vals": {a: [] for a in arms}, "ok": True})
            e["ok"] = e["ok"] and ok
            for a in arms:
                e["vals"][a].append(vals[a])
    return [(key, {a: (sum(v) / len(v) if len(v) == len(units) and all(x is not None for x in v) else None)
                   for a, v in e["vals"].items()}, e["ok"]) for key, e in per.items()]


def paired(points, a, b, *, tests=True, student=None):
    """mean, SE, n of a - b over the points where both exist; expected = points whose two tasks are in the queue."""
    points = [p for p in points if student is None or p[0][0] == student]
    expected = sum(ok for _, _, ok in points)
    diffs = [(key, vals[a] - vals[b]) for key, vals, _ in points if vals[a] is not None and vals[b] is not None]
    xs = [d for _, d in diffs]
    out = {"n": len(xs), "expected": expected, "missing": expected - len(xs), "mean": _mean(xs), "se": _se(xs)}
    if tests:
        t = paired_t(xs, "two-sided") if len(xs) >= 2 else {}
        sf = signflip(diffs, "two-sided")
        out.update(sd=t.get("sd"), p=t.get("p"), signflip_p=sf.get("p"), clusters=sf.get("clusters"))
    return out


def level(points, arm):
    xs = [vals[arm] for _, vals, _ in points if vals[arm] is not None]
    return {"mean": _mean(xs), "n": len(xs)}


def _points(T, E, scope, name, units, field, arms):
    return unit_points(T, E, name, field, arms) if scope == "unit" else domain_points(T, E, units, field, arms)


def segment_table(T, S, scope, name, units):
    """Per arm (fkl, rkl): mean over runs (domain: over (cell, seed) of the unit mean) of the loss share and the token
    share by segment, and concentration = mean loss share / mean token share."""
    out = {}
    for arm in ("fkl", "rkl"):
        per, expected = {}, 0
        for tr in T:
            if tr["unit"] not in units:
                continue
            expected += bool(tr["train"][arm])
            rec = S.get(tr["train"][arm]) if tr["train"][arm] else None
            per.setdefault((tr["student"], tr["teacher"], tr["seed"]), {})[tr["unit"]] = rec
        runs = sum(r is not None for v in per.values() for r in v.values())
        res = {"runs": runs, "runs_expected": expected, "missing": expected - runs,
               "runs_without_loss_share": sum(r is not None and r["loss_share"] is None
                                              for v in per.values() for r in v.values()),
               "runs_without_token_counts": sum(r is not None and r["token_share"] is None
                                                for v in per.values() for r in v.values())}
        for field in ("loss_share", "token_share"):
            rows = []
            for v in per.values():
                got = [v.get(u) for u in units]
                if all(r is not None and r[field] is not None for r in got):
                    rows.append({k: sum(r[field][k] for r in got) / len(got) for k in SEGMENTS})
            res[field] = {k: sum(r[k] for r in rows) / len(rows) for k in SEGMENTS} if rows else None
            res[f"{field}_n"] = len(rows)
        res["concentration"] = ({k: (res["loss_share"][k] / res["token_share"][k] if res["token_share"][k] else None)
                                 for k in SEGMENTS} if res["loss_share"] and res["token_share"] else None)
        out[arm] = res
    return out


def analyze(ctx, workers=None):
    cfg = ctx.cfg
    T, absent, E, S = collect(ctx, workers)
    D = domain_units(cfg)
    students = [tag(s) for s in cfg["grid"]["students"] if any(tr["student"] == tag(s) for tr in T)]
    scopes = [("unit", u, [u]) for u in cfg["grid"]["units"]] + [("domain", d, us) for d, us in D.items()]

    runs = {}
    for a in ARMS:
        ids = {tr["eval"][a] for tr in T if tr["eval"][a]}
        runs[a] = {"in_queue": len(ids), "finished": sum(E.get(i) is not None for i in ids)}
    pairs = {"cells": len({(tr["student"], tr["teacher"]) for tr in T}), "units": len(cfg["grid"]["units"]),
             "seeds": list(cfg["grid"]["seeds"]), "triples": len(T),
             "complete": sum(all(tr["eval"][a] and E.get(tr["eval"][a]) is not None for a in ARMS) for tr in T),
             "runs": runs, "ids_not_in_queue": len(absent), "ids_not_in_queue_first": absent[:20]}

    accuracy, by_student, behaviour, segs = {}, {}, {}, {}
    for scope, name, units in scopes:
        acc = {}
        for metric in METRICS:
            acc[metric] = {"levels": {a: level(_points(T, E, scope, name, units, metric, (a,)), a) for a in ARMS}}
            for a, b in CONTRASTS:
                pts = _points(T, E, scope, name, units, metric, (a, b))
                acc[metric][f"{a}-{b}"] = paired(pts, a, b)
                if scope == "domain":
                    for s in students:
                        by_student.setdefault(name, {}).setdefault(s, {}).setdefault(metric, {})[f"{a}-{b}"] = \
                            paired(pts, a, b, student=s)
        accuracy[name] = {"scope": scope, "units": units, **acc}
        beh = {}
        for field in BEHAVIOUR:
            beh[field] = {"levels": {a: level(_points(T, E, scope, name, units, field, (a,)), a) for a in ARMS}}
            for a, b in BEHAVIOUR_CONTRASTS:
                beh[field][f"{a}-{b}"] = paired(_points(T, E, scope, name, units, field, (a, b)), a, b, tests=False)
        behaviour[name] = {"scope": scope, "units": units, "convention": CONVENTION[domain_name(units[0])], **beh}
        segs[name] = {"scope": scope, "units": units, **segment_table(T, S, scope, name, units)}

    sources = {}
    for rec in E.values():
        if rec is not None:
            sources[rec["behaviour_source"]] = sources.get(rec["behaviour_source"], 0) + 1
    seg_sources = {}
    for rec in S.values():
        if rec is not None:
            seg_sources[rec["source"]] = seg_sources.get(rec["source"], 0) + 1
    no_tokens = sum(rec is not None and rec["token_share"] is None for rec in S.values())
    rows = [[tr["student"], tr["teacher"], tr["unit"], tr["seed"]]
            + [_value(E, tr, a, m) for m in METRICS for a in ARMS] for tr in T]
    return {"note": NOTE, "domains": D, "students": students, "pairs": pairs, "accuracy": accuracy,
            "accuracy_by_student": by_student, "behaviour": behaviour,
            "behaviour_note": {"columns": "format, c, truncated in percent of the evaluation responses; tokens = mean "
                                          "response tokens; r in percent (MGSM units only)",
                               "convention": CONVENTION, "source_evaluations": sources,
                               "r_recorded_for": sorted(n for n, v in behaviour.items()
                                                        if any(v["r"]["levels"][a]["n"] for a in ARMS))},
            "segments": segs,
            "segments_note": {"segments": list(SEGMENTS),
                              "loss": "share of the summed per-token loss record of the run by response segment (fkl: "
                                      "forward KL at the position; rkl: one-sample reverse-KL estimate log p(x_t) - "
                                      "log q(x_t), negative at some tokens, so a share can fall outside 0-1)",
                              "token_share": ("recorded (tokens_by_segment in every update)" if S and not no_tokens
                                              else f"not recorded for {no_tokens} finished run(s): loss shares only "
                                                   "there" if S else "no OPD run in the queue"),
                              "concentration": "mean loss share / mean token share",
                              "labels": "first = the first train.opd.segment_first positions; answer = the last '####' "
                                        "line; boxed = \\boxed{} spans (math); fence = ``` lines, doc = docstrings and "
                                        "comments in fenced blocks (code); eos = the final EOS token; body = the rest",
                              "source_runs": seg_sources, "runs_without_token_counts": no_tokens},
            "rows_columns": ["student", "teacher", "unit", "seed"] + [f"{m}:{a}" for m in METRICS for a in ARMS],
            "rows": rows}


# ================================================================ report and files
def _n(x, d=2, sign=True):
    if x is None:
        return "-"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _p(x):
    return "-" if x is None else f"{x:.4f}"


def _cell(e):
    return (f"{_n(e['mean']):>7} ({_n(e['se'], 2, False):>5}) n {e['n']:>3}/{e['expected']:<3} "
            f"p {_p(e['p']):>6} sf {_p(e['signflip_p']):>6}")


def report(result):
    P = result["pairs"]
    runs = " ".join(f"{a} {v['finished']}/{v['in_queue']}" for a, v in P["runs"].items())
    out = ["== by task and domain (paired; exploratory, not a registered test)",
           f"pairs: {P['cells']} cells x {P['units']} units x {len(P['seeds'])} grid seeds = {P['triples']} triples "
           f"(fkl, rkl, rl, start); complete {P['complete']}; finished evaluations {runs}; ids not in the queue "
           f"{P['ids_not_in_queue']}",
           "domains: " + "; ".join(f"{d} = {', '.join(us)}" for d, us in result["domains"].items()),
           result["note"],
           "cell format: mean (SE) n pairs/expected, two-sided paired t p, sf = exact sign-flip p; pp"]
    names = list(result["accuracy"])
    groups = (("against RLVR and between the two OPD objectives", CONTRASTS[:3]),
              ("change from the start point", CONTRASTS[3:]))
    k = 0
    for metric in METRICS:
        for title, contrasts in groups:
            k += 1
            out += ["", f"1.{k} {metric}: {title}",
                    f"   {'unit / domain':16} " + " | ".join(f"{a + ' - ' + b:<52}" for a, b in contrasts)]
            for name in names:
                e = result["accuracy"][name][metric]
                mark = "  " if result["accuracy"][name]["scope"] == "unit" else "= "
                out.append(f"   {mark + name:16} " + " | ".join(_cell(e[f"{a}-{b}"]) for a, b in contrasts))
    out += ["", "2. domain differences per student size (acc and strict_acc; mean (SE) n/expected, t p, sf over the "
                "student's seeds)"]
    for contrasts in (CONTRASTS[:3], CONTRASTS[3:]):
        for metric in METRICS:
            for d, per in result["accuracy_by_student"].items():
                for s, e in per.items():
                    out.append(f"   {metric:10} {d:9} {s:8} " + " | ".join(
                        f"{a}-{b} {_n(x['mean']):>7} ({_n(x['se'], 2, False):>5}) {x['n']}/{x['expected']} "
                        f"p {_p(x['p'])} sf {_p(x['signflip_p'])}"
                        for (a, b) in contrasts for x in [e[metric][f"{a}-{b}"]]))
    B = result["behaviour_note"]
    out += ["", "3. what is passed on besides accuracy (final evaluation responses; " + B["columns"] + ")"]
    out += [f"   {d}: {text}" for d, text in B["convention"].items() if d in result["domains"]]
    out.append(f"   evaluations read from: {B['source_evaluations'] or 'none finished'}; r recorded for: "
               f"{', '.join(B['r_recorded_for']) or 'no unit'}")
    for field in BEHAVIOUR:
        d = 0 if field == "tokens" else 1
        out.append(f"   -- {field}: level start / fkl / rkl / rl (n), then fkl - rl and rkl - rl as mean (SE) n/expected")
        for name in names:
            e = result["behaviour"][name][field]
            if not any(e["levels"][a]["n"] for a in ARMS):
                continue
            mark = "  " if result["behaviour"][name]["scope"] == "unit" else "= "
            lv = " ".join(f"{_n(e['levels'][a]['mean'], d, False):>7}" for a in ARMS)
            ns = "/".join(str(e["levels"][a]["n"]) for a in ARMS)
            df = " | ".join(f"{a}-{b} {_n(x['mean'], d):>7} ({_n(x['se'], d, False)}) {x['n']}/{x['expected']}"
                            for a, b in BEHAVIOUR_CONTRASTS for x in [e[f"{a}-{b}"]])
            out.append(f"   {mark + name:16} {lv}  (n {ns})  {df}")
    G = result["segments_note"]
    out += ["", "4. OPD training loss by response segment (updates.jsonl of the OPD runs; percent of the run's summed "
                "loss, percent of its tokens, x = concentration = loss share / token share)",
            f"   {G['loss']}", f"   {G['labels']}",
            f"   token shares: {G['token_share']}; runs read from: {G['source_runs'] or 'none finished'}"]
    for name in names:
        for arm in ("fkl", "rkl"):
            e = result["segments"][name][arm]
            mark = "  " if result["segments"][name]["scope"] == "unit" else "= "
            head = f"   {mark + name:16} {arm} runs {e['runs']}/{e['runs_expected']}"
            if not e["loss_share"]:
                out.append(head + "  (no loss share)")
                continue
            parts = []
            for seg in SEGMENTS:
                ls, ts = e["loss_share"][seg], (e["token_share"] or {}).get(seg)
                cx = (e["concentration"] or {}).get(seg)
                if not ls and not ts:
                    continue
                parts.append(f"{seg} {100 * ls:.1f}%" + (f" of {100 * ts:.1f}% tok" if ts is not None else "")
                             + (f" x{cx:.2f}" if cx is not None else ""))
            lack = e["runs_without_token_counts"]
            out.append(head + "  " + " · ".join(parts)
                       + ("" if e["token_share"] else "  (token counts not recorded)")
                       + (f"  ({lack} run(s) without token counts)" if lack and e["token_share"] else ""))
    return "\n".join(out)


def write_domains(ctx, out=None, workers=None):
    """runs-grid/analysis/domains.json: the tables first, then one line per (cell, unit, seed) with the eight
    accuracy values, so the head of the file that the report includes holds every table."""
    result = analyze(ctx, workers)
    path = Path(out) if out else ctx.runs / "analysis" / "domains.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    head = {k: v for k, v in result.items() if k != "rows"}
    text = json.dumps(head, ensure_ascii=False, separators=(",", ":"))[:-1] + ',"rows":[\n'
    text += ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in result["rows"]) + "\n]}\n"
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)
    return path, result
