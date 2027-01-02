"""Registered analysis, intermediate records and the existing-data record of design v8
(docs/DESIGN-v8-stage-order-language-2026-12-05.md): which stage sets the student's reasoning language.

Value: target-language ratio r of the final E_u evaluation in pp (grid.rows_language: per-set mean of the per-response
ratio r of the repo's language identifier, then the mean of the MGSM and MSVAMP set means), per (arm, student, unit,
seed). Units mgsm-de, mgsm-ja, mgsm-bn; teacher 30B-A3B. Accuracy (lenient = last number, strict = answer line) is
secondary.

Arms (train id -> label)
  start / start+ten        handoff SFT on T-def targets (grid) / on T-en targets for the v8 units (v8-setup)
  fkl_tdef, fkl_ten        v3 forward-KL OPD, T-def / T-en teacher prompt (from the T-def handoff)
  rkl_tdef, rkl_ten        sampled-token reverse-KL OPD, T-def (v4/v5) / T-en (v8-cross)
  rl, rl+ten               RLVR (strict answer-line reward) from the T-def / T-en handoff

Primary family (Holm over three, alpha 0.05)
  V1  cross seeds: D = [r(fkl_tdef) - r(fkl_ten)] - [r(rkl_tdef) - r(rkl_ten)] > 0, one-sided paired t
      (forward KL moves r toward the teacher's prompt language more than sampled-token reverse KL)
  V2  keep seeds (501-531, never exported): r(rl) - r(start) within +-margin (TOST); the one-sided p of each
      direction is reported with it (negative = toward English, the Cross-lingual Collapse prediction)
  V3  T-en seeds: r(rl+ten) - r(start+ten) within +-margin (TOST); positive = back toward the target language.
      Manipulation check (registered): mean r(start) - r(start+ten) >= manipulation_min_pp, else V3 is a record
Secondary family (Holm over three)
  V4  cross seeds: r(rkl_tdef) - r(rkl_ten) within +-margin (TOST): reverse KL keeps the stage-1 language
  V5  keep seeds, per (student, seed): dr(low-resource unit) - mean dr(other units), two-sided
  V6  cross seeds: lenient acc(rkl_ten) - acc(rkl_tdef), two-sided
A family has verdicts only when every registered pair of every test in it is present; missing pairs are counted,
never filled. Sensitivity: exact sign-flip test on (student, seed) cluster means.
Measured only: transfer ratios (OPD teacher-prompt effect / SFT effect), r and accuracy tables per arm, student and
unit, held-out r curves, training-batch r.
"""
from __future__ import annotations

import json
from pathlib import Path

from .grid import PAIR, build_queue, rows_language, tag, v8_runs_planned
from .stats import holm, paired_t
from .util import read_json, read_jsonl, write_json
from .v5 import tost
from .v6 import check_records, export_records, signflip

ALPHA = 0.05
PRIMARY = ("V1", "V2", "V3")
SECONDARY = ("V4", "V5", "V6")
METRICS = ("r", "acc", "strict_acc")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ================================================================ values
def eval_values(ctx, id):
    """{"r", "language_match", "acc", "strict_acc"} in pp of a finished evaluation task (None if not finished).
    r comes from the COMPLETE record (v8 evaluations store it) or from the rows file (older evaluations)."""
    cache = ctx.__dict__.setdefault("_v8_values", {})
    if id in cache:
        return cache[id]
    c = ctx.complete(id)
    if c is None:
        return None
    lang = c.get("language")
    if lang is None:
        rows = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
        lang = rows_language(rows) if rows.exists() else {}
    pp = lambda x: None if x is None else 100 * x  # noqa: E731
    out = {"r": pp(lang.get("r")), "language_match": pp(lang.get("language_match")),
           "acc": pp(c.get("acc", c.get("combined", {}).get("acc"))),
           "strict_acc": pp(c.get("strict_acc", c.get("combined", {}).get("strict_acc")))}
    cache[id] = out
    return out


def arm_ids(cfg):
    """{(label, student, unit, seed): final evaluation id} for every arm a v8 test or table reads."""
    V = cfg["v8"]
    T = tag(V["teacher"])
    out = {}
    seeds = sorted(set(V["cross"]["seeds"]) | set(V["ten"]["seeds"]) | set(V["keep"]["seeds"]))
    for s in V["students"]:
        S = tag(s)
        for u in V["units"]:
            for seed in seeds:
                out[("start", s, u, seed)] = f"start/{S}/s{seed}/{u}"
                out[("rl", s, u, seed)] = f"rl/{S}/{u}/s{seed}/eval"
            for seed in V["cross"]["seeds"]:
                for lab, cond in (("fkl_tdef", "T-def"), ("fkl_ten", "T-en"), ("rkl_tdef", "T-def+rkl_sample"),
                                  ("rkl_ten", "T-en+rkl_sample")):
                    out[(lab, s, u, seed)] = f"opd/{S}/{T}/{cond}/{u}/s{seed}/eval"
            for seed in V["ten"]["seeds"]:
                out[("start+ten", s, u, seed)] = f"start+ten/{S}/s{seed}/{u}"
                out[("rl+ten", s, u, seed)] = f"rl{V['ten']['variant']}/{S}/{u}/s{seed}/eval"
    return out


def collect(ctx):
    """values[metric][(label, student, unit, seed)] = pp; only finished evaluations."""
    values = {m: {} for m in METRICS}
    for key, id in arm_ids(ctx.cfg).items():
        v = eval_values(ctx, id)
        if v is None:
            continue
        for m in METRICS:
            if v.get(m) is not None:
                values[m][key] = v[m]
    return values


def diffs_of(v, cfg, seeds, f):
    """[((student tag, unit, seed), value)] for every student, unit and seed where f(get) is not None."""
    out = []
    for s in cfg["v8"]["students"]:
        for u in cfg["v8"]["units"]:
            for seed in seeds:
                x = f(lambda lab: v.get((lab, s, u, seed)))
                if x is not None:
                    out.append(((tag(s), u, seed), x))
    return out


def _sub(*pairs):
    def f(get):
        vals = [(get(a), get(b)) for a, b in pairs]
        if any(x is None or y is None for x, y in vals):
            return None
        return sum(sign * (x - y) for sign, (x, y) in zip((1, -1, 1, -1), vals))
    return f


def test_result(diffs, expected, kind, margin=None):
    """kind: greater / less / two-sided (paired t) or tost (+-margin)."""
    xs = [d for _, d in diffs]
    if kind == "tost":
        r = tost(xs, margin) if len(xs) >= 2 else {"n": len(xs), "mean": None, "se": None, "p": None}
        g, l = (paired_t(xs, "greater"), paired_t(xs, "less")) if len(xs) >= 2 else ({}, {})
        out = {k: r.get(k) for k in ("n", "mean", "se", "p")}
        out.update(margin=margin, p_lower=r.get("p_lower"), p_upper=r.get("p_upper"),
                   p_positive=g.get("p"), p_negative=l.get("p"), sd=g.get("sd"))
        alt = "equivalence"
        sf = signflip(diffs, "two-sided")
    else:
        r = paired_t(xs, kind) if len(xs) >= 2 else {"n": len(xs), "mean": None, "p": None}
        out = {k: r.get(k) for k in ("n", "mean", "sd", "se", "p")}
        alt = kind
        sf = signflip(diffs, kind)
    out.update(alternative=alt, pairs=len(xs), pairs_expected=expected, missing=expected - len(xs),
               complete=len(xs) == expected and expected > 0, signflip=sf)
    return out


def analyze(ctx):
    cfg = ctx.cfg
    V = cfg["v8"]
    values = collect(ctx)
    R, A = values["r"], values["acc"]
    m = float(V["margin_pp"])
    n_s, n_u = len(V["students"]), len(V["units"])
    cs, ks, ts = V["cross"]["seeds"], V["keep"]["seeds"], V["ten"]["seeds"]
    tests = {}
    d1 = diffs_of(R, cfg, cs, _sub(("fkl_tdef", "fkl_ten"), ("rkl_tdef", "rkl_ten")))
    tests["V1"] = {**test_result(d1, n_s * n_u * len(cs), "greater"), "metric": "r",
                   "estimand": "[r(fkl T-def) - r(fkl T-en)] - [r(rkl T-def) - r(rkl T-en)], cross seeds"}
    d2 = diffs_of(R, cfg, ks, _sub(("rl", "start")))
    tests["V2"] = {**test_result(d2, n_s * n_u * len(ks), "tost", m), "metric": "r",
                   "estimand": "r(rl) - r(start), T-def handoff, keep seeds"}
    d3 = diffs_of(R, cfg, ts, _sub(("rl+ten", "start+ten")))
    tests["V3"] = {**test_result(d3, n_s * n_u * len(ts), "tost", m), "metric": "r",
                   "estimand": "r(rl+ten) - r(start+ten), T-en handoff"}
    man = diffs_of(R, cfg, ts, _sub(("start", "start+ten")))
    mm = _mean([d for _, d in man])
    manipulation = {"mean_pp": mm, "pairs": len(man), "pairs_expected": n_s * n_u * len(ts),
                    "threshold_pp": float(V["manipulation_min_pp"]),
                    "ok": None if len(man) < n_s * n_u * len(ts) or mm is None else mm >= float(V["manipulation_min_pp"])}
    d4 = diffs_of(R, cfg, cs, _sub(("rkl_tdef", "rkl_ten")))
    tests["V4"] = {**test_result(d4, n_s * n_u * len(cs), "tost", m), "metric": "r",
                   "estimand": "r(rkl T-def) - r(rkl T-en), cross seeds"}
    low = set(V["low_resource_units"])
    d5 = []
    for s in V["students"]:
        for seed in ks:
            dr = {u: (R.get(("rl", s, u, seed)), R.get(("start", s, u, seed))) for u in V["units"]}
            if any(a is None or b is None for a, b in dr.values()):
                continue
            lo = _mean([a - b for u, (a, b) in dr.items() if u in low])
            hi = _mean([a - b for u, (a, b) in dr.items() if u not in low])
            d5.append(((tag(s), "low-other", seed), lo - hi))
    tests["V5"] = {**test_result(d5, n_s * len(ks), "two-sided"), "metric": "r",
                   "estimand": f"dr(rl - start) of {sorted(low)} minus the mean of the other units, keep seeds"}
    d6 = diffs_of(A, cfg, cs, _sub(("rkl_ten", "rkl_tdef")))
    tests["V6"] = {**test_result(d6, n_s * n_u * len(cs), "two-sided"), "metric": "acc",
                   "estimand": "lenient acc(rkl T-en) - acc(rkl T-def), cross seeds"}
    families = {}
    for fam, names in (("primary", PRIMARY), ("secondary", SECONDARY)):
        complete = all(tests[k]["complete"] for k in names)
        adjusted = holm({k: tests[k]["p"] for k in names if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            r = tests[k]
            r["family"], r["p_holm"] = fam, adjusted.get(k)
            r["verdict"] = verdict(r, fam, complete)
        families[fam] = {"tests": list(names), "complete": complete, "alpha": ALPHA}
    if manipulation["ok"] is False and tests["V3"]["verdict"] not in ("no test",) \
            and not tests["V3"]["verdict"].startswith("partial"):
        tests["V3"]["verdict"] = "record (manipulation check failed): " + tests["V3"]["verdict"]
    return {"design": V.get("design"), "metric": "target-language ratio r (pp)", "margin_pp": m, "tests": tests,
            "families": families, "manipulation": manipulation, "measured": measured(cfg, values),
            "note": "V1-V3 Holm over three, V4-V6 Holm over three (alpha 0.05); measured parts have no verdicts"}


def verdict(r, fam, complete):
    if not complete:
        return f"partial ({r['pairs']}/{r['pairs_expected']} pairs; no verdict until the {fam} family is complete)"
    if r["p_holm"] is None:
        return "no test"
    if r["alternative"] == "equivalence":
        if r["p_holm"] < ALPHA:
            return f"equivalent within +-{r['margin']:g} pp"
        side = "negative" if (r["mean"] or 0) < 0 else "positive"
        return f"not shown equivalent (mean {r['mean']:+.2f}, {side})"
    if r["alternative"] in ("greater", "less"):
        return "supported" if r["p_holm"] < ALPHA else "not supported"
    return ("differs, " + ("positive" if r["mean"] > 0 else "negative")) if r["p_holm"] < ALPHA \
        else "no difference shown"


def measured(cfg, values):
    """Transfer ratios, means per arm (and per unit and student), accuracy; no tests."""
    V = cfg["v8"]
    R = values["r"]
    cs, ts = V["cross"]["seeds"], V["ten"]["seeds"]
    sft = _mean([d for _, d in diffs_of(R, cfg, ts, _sub(("start", "start+ten")))])
    tf = _mean([d for _, d in diffs_of(R, cfg, cs, _sub(("fkl_tdef", "fkl_ten")))])
    tr = _mean([d for _, d in diffs_of(R, cfg, cs, _sub(("rkl_tdef", "rkl_ten")))])
    ratio = lambda x: None if x is None or not sft else x / sft  # noqa: E731
    out = {"sft_effect_pp": sft, "fkl_teacher_effect_pp": tf, "rkl_teacher_effect_pp": tr,
           "transfer_ratio_fkl": ratio(tf), "transfer_ratio_rkl": ratio(tr), "tables": {}}
    labels = ("start", "start+ten", "rl", "rl+ten", "fkl_tdef", "fkl_ten", "rkl_tdef", "rkl_ten")
    for metric in METRICS:
        tab = {}
        for (lab, s, u, seed), x in values[metric].items():
            tab.setdefault(f"{lab}|{tag(s)}|{u}", []).append(x)
        out["tables"][metric] = {k: {"mean": _mean(v), "n": len(v)} for k, v in sorted(tab.items())
                                 if k.split("|")[0] in labels}
    by = {}
    for name, seeds, pair in (("rl - start (keep seeds)", V["keep"]["seeds"], ("rl", "start")),
                              ("rl - start (cross seeds, existing runs, exploratory)", cs, ("rl", "start")),
                              ("rl+ten - start+ten", ts, ("rl+ten", "start+ten")),
                              ("start - start+ten (SFT effect)", ts, ("start", "start+ten")),
                              ("fkl_tdef - fkl_ten", cs, ("fkl_tdef", "fkl_ten")),
                              ("rkl_tdef - rkl_ten", cs, ("rkl_tdef", "rkl_ten")),
                              ("fkl_ten - start", cs, ("fkl_ten", "start")),
                              ("rkl_ten - start", cs, ("rkl_ten", "start"))):
        d = diffs_of(R, cfg, seeds, _sub(pair))
        e = {"all": {"n": len(d), "mean": _mean([x for _, x in d])}}
        for u in V["units"]:
            e[u] = {"n": sum(k[1] == u for k, _ in d), "mean": _mean([x for k, x in d if k[1] == u])}
        for s in V["students"]:
            e[tag(s)] = {"n": sum(k[0] == tag(s) for k, _ in d), "mean": _mean([x for k, x in d if k[0] == tag(s)])}
        by[name] = e
    out["differences_r"] = by
    return out


# ================================================================ records
def v8_runs(ctx):
    """[(arm dict, train id, train task)] for every training run v8 adds (records rule applies to these)."""
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    have = {t["id"] for t in tasks if not t["block"].startswith("v8")}
    out = []
    for id, a in v8_runs_planned(ctx.cfg, have):
        arm = dict(a, variant="", objective=a.get("objective") or "fkl")
        out.append((arm, id, by[id]))
    return out


def _label(id):
    parts = id.split("/")
    return parts[3] if parts[0] == "opd" else parts[0]


def records(ctx, path=None):
    """Export runs-grid/analysis/v8-records.jsonl (v6 series layout plus language: r, language_match in every
    measured train_batch / heldout point) and verify it."""
    runs = v8_runs(ctx)
    R = ctx.cfg["v8"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v8")
    ups_cache = {}
    for row in rows:
        row["arm"] = _label(row["run"])
        if row["status"] != "measured":
            continue
        if row["series"] == "train_batch":
            if row["run"] not in ups_cache:
                ups_cache[row["run"]] = read_jsonl(ctx.runs / PAIR / row["run"] / "updates.jsonl")
            u = ups_cache[row["run"]][row["update"] - 1]
            rs = [x for x in (u.get("r") or []) if x is not None]
            cs = [x for x in (u.get("c") or []) if x is not None]
            row["train_r"] = 100 * sum(rs) / len(rs) if rs else None
            row["train_language_match"] = 100 * (1 - sum(cs) / len(cs)) if cs else None
        elif row["series"] == "heldout_eval":
            pt = ((ctx.complete(f"{row['run']}/curve") or {}).get("points") or {}).get(str(row["update"])) or {}
            lang = pt.get("language") or {}
            row["r"] = None if lang.get("r") is None else 100 * lang["r"]
            row["language_match"] = None if lang.get("language_match") is None else 100 * lang["language_match"]
        elif row["series"] == "heldout_eval_full":
            v = eval_values(ctx, f"{row['run']}/eval") or {}
            row["r"], row["language_match"] = v.get("r"), v.get("language_match")
    with open(path, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=R, name="v8")
    for r in rows:   # language: every measured point of an MGSM run carries r; a missing point carries none
        if r["status"] == "missing" and any(r.get(k) is not None for k in ("r", "train_r", "language_match")):
            check["problems"].append(f"{r['run']}: a missing {r['series']} point carries a language value")
        if r["status"] == "measured" and r["series"] != "train_batch" and r.get("r") is None:
            check["problems"].append(f"{r['run']}: measured {r['series']} point {r.get('update')} has no r")
    check["ok"] = not check["problems"]
    return path, rows, check


def curves(ctx):
    """Mean held-out r and training-batch r per 25-update window by arm (measured only)."""
    path, rows, _ = records(ctx)
    out = {}
    for r in rows:
        if r["status"] != "measured":
            continue
        key = f"{r['arm']}|{r['student']}"
        if r["series"] == "heldout_eval" and r.get("r") is not None:
            out.setdefault(key, {}).setdefault("heldout_r", {}).setdefault(str(r["update"]), []).append(r["r"])
        if r["series"] == "train_batch" and r.get("train_r") is not None:
            every = int(ctx.cfg["v8"]["record"]["snapshot_every"])
            w = str(((r["update"] - 1) // every + 1) * every)
            out.setdefault(key, {}).setdefault("train_r", {}).setdefault(w, []).append(r["train_r"])
    return {k: {s: {w: _mean(v) for w, v in sorted(ws.items(), key=lambda x: int(x[0]))} for s, ws in e.items()}
            for k, e in out.items()}


# ================================================================ existing runs (exploratory, step 1)
def existing(ctx, mlopd_runs=None):
    """Exploratory record (post hoc, not registered) of r before / after the second stage in runs that already
    exist: (a) grid v3-v5 runs on the v8 units at the grid seeds (every arm the queue lists there, start = the
    T-def handoff); (b) the multilingual study (src/mlopd, 0.6B student, 1.7B teacher) under `mlopd_runs`
    (runs/main/...: handoff -> RL / OPD T-def / T-en / T-priv / SFT continue, block C, washout W/N + English RL).
    Values are pp; d = arm - start of the same seed (and language)."""
    cfg = ctx.cfg
    V = cfg["v8"]
    tasks = build_queue(ctx)
    trains = {t["id"]: t for t in tasks if t["kind"] == "train"}
    grid = {}
    for t in tasks:
        p = t["params"]
        if t["kind"] != "eval" or p.get("curve") or p.get("snapshot") or p.get("split") or t["id"].endswith("/passk"):
            continue
        if t["block"].startswith(("v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")) or p.get("unit") not in V["units"]:
            continue
        if t["id"].startswith("start/"):
            lab, seed = "start", int(t["id"].split("/")[2][1:])
        else:
            tr = trains.get(p["adapter"])
            if tr is None or tr["params"]["plan"] == "handoff":
                continue
            parts = tr["id"].split("/")
            lab = parts[0] if tr["params"]["plan"] == "rl" else f"{parts[3]} @{parts[2]}"
            seed = int(tr["params"]["seed"])
        v = eval_values(ctx, t["id"])
        if v is not None and v.get("r") is not None:
            grid[(lab, tag(p["student"]), p["unit"], seed)] = v
    out = {"note": "exploratory (post hoc): r of runs that exist; not a registered test", "grid": summarize(grid)}
    if mlopd_runs and Path(mlopd_runs, "main").exists():
        out["mlopd"] = mlopd_existing(Path(mlopd_runs))
    else:
        out["mlopd"] = {"status": "missing", "reason": f"no multilingual runs under {mlopd_runs}"}
    return out


def summarize(values, start="start"):
    """{arm|student|unit: mean r, n, d = arm - start (paired by seed): mean, se, p two-sided}; and per arm over
    every student and unit."""
    by, pooled = {}, {}
    for (lab, s, u, seed), v in values.items():
        by.setdefault((lab, s, u), {})[seed] = v
    out = {}
    for (lab, s, u), seeds in sorted(by.items()):
        base = by.get((start, s, u), {})
        d = [seeds[k]["r"] - base[k]["r"] for k in seeds if k in base and lab != start]
        pooled.setdefault(lab, []).extend(d)
        e = {"n": len(seeds), "r": _mean([x["r"] for x in seeds.values()]),
             "acc": _mean([x.get("acc") for x in seeds.values()])}
        if d:
            t = paired_t(d, "two-sided") if len(d) >= 2 else {"mean": d[0], "se": None, "p": None}
            e["d_r"] = {"n": len(d), "mean": t["mean"], "se": t.get("se"), "p": t.get("p")}
        out[f"{lab}|{s}|{u}"] = e
    arms = {}
    for lab, d in sorted(pooled.items()):
        if len(d) >= 2:
            t = paired_t(d, "two-sided")
            arms[lab] = {"n": len(d), "d_r_mean": t["mean"], "sd": t["sd"], "se": t["se"], "p": t["p"]}
        elif d:
            arms[lab] = {"n": 1, "d_r_mean": d[0]}
    return {"cells": out, "arms_pooled": arms}


def mlopd_existing(runs):
    main = runs / "main"
    vals, wash = {}, []

    def r_of(id):
        p = main / id / "COMPLETE.json"
        if not p.exists():
            return None
        c = read_json(p).get("combined") or {}
        return None if c.get("r_acc") is None else {"r": 100 * c["r_acc"], "acc": 100 * c["acc"]}

    for d in sorted((main / "start").glob("s*-u*")) if (main / "start").exists() else []:
        seed = int(d.name[1:].split("-")[0])
        for ld in sorted(d.iterdir()):
            lang = ld.name
            v = r_of(f"start/{d.name}/{lang}")
            if v is None:
                continue
            vals[("start", "0.6b", lang, seed)] = v
            prefix = "c/" if seed >= 400 else ""
            names = {"rl": f"{prefix or 'g/'}rl-{lang}-s{seed}", "fkl T-def": f"{prefix or 'g/'}opd-{lang}-s{seed}",
                     "fkl T-en": f"{prefix or 'i/'}opd-ten-{lang}-s{seed}",
                     "fkl T-priv": f"{prefix or 'k/'}opd-tpriv-{lang}-s{seed}",
                     "sft T-def": f"gref/sft-{lang}-s{seed}", "sft T-en": f"i/sft-ten-{lang}-s{seed}"}
            for lab, run in names.items():
                v = r_of(f"{run}/eval-{lang}")
                if v is not None:
                    vals[(lab, "0.6b", lang, seed)] = v
    for prefix in ("w", "c/w"):
        root = main / prefix
        for d in sorted(root.glob("rl-*-s*")) if root.exists() else []:
            arm, seed = d.name.split("-")[1], int(d.name.split("-s")[-1])
            for e in sorted(d.glob("eval-*")):
                lang = e.name[len("eval-"):]
                after = r_of(f"{prefix}/{d.name}/{e.name}")
                before = r_of(f"{prefix}/sft-{arm}-s{seed}/eval-a-{lang}")
                if after and before:
                    wash.append({"arm": arm, "seed": seed, "lang": lang, "r_sft": before["r"], "r_rl": after["r"],
                                 "d_r": after["r"] - before["r"]})
    w = {}
    for arm in ("W", "N"):
        d = [x["d_r"] for x in wash if x["arm"] == arm and x["lang"] != "en"]
        if len(d) >= 2:
            t = paired_t(d, "two-sided")
            w[arm] = {"n": len(d), "d_r_mean": t["mean"], "se": t["se"], "p": t["p"]}
    return {"handoff_stage2": summarize(vals), "washout_english_rl": {"by_arm_non_english": w, "rows": wash}}


# ================================================================ report and files
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = [f"== design v8 (target-language ratio r, pp; equivalence margin +-{result['margin_pp']:g} pp)"]
    for fam in ("primary", "secondary"):
        info = result["families"][fam]
        lines.append(f"-- {fam} family (Holm over {len(info['tests'])}, alpha {ALPHA}); "
                     f"{'complete' if info['complete'] else 'not complete'}")
        for k in info["tests"]:
            r = result["tests"][k]
            extra = (f"  p(+) {g(r.get('p_positive'), 4)} p(-) {g(r.get('p_negative'), 4)}"
                     if r["alternative"] == "equivalence" else "")
            lines.append(f"{k:3s} {r['verdict']:<44s} {r['metric']:<4s} {r['alternative']:<11s} "
                         f"estimate {f(r.get('mean'))}pp SE {g(r.get('se'))}  p {g(r.get('p'), 4)}  "
                         f"Holm {g(r.get('p_holm'), 4)}{extra}  sign-flip {g((r.get('signflip') or {}).get('p'), 4)}"
                         f"  pairs {r['pairs']}/{r['pairs_expected']}  ({r['estimand']})")
    man = result["manipulation"]
    lines.append(f"manipulation check (V3): r(start) - r(start+ten) {f(man['mean_pp'])}pp over "
                 f"{man['pairs']}/{man['pairs_expected']} pairs, threshold {man['threshold_pp']:g}: "
                 f"{ {True: 'ok', False: 'FAILED', None: 'not complete'}[man['ok']] }")
    m = result["measured"]
    lines.append(f"-- measured: SFT effect {f(m['sft_effect_pp'])}pp, teacher-prompt effect fKL "
                 f"{f(m['fkl_teacher_effect_pp'])} rKL {f(m['rkl_teacher_effect_pp'])}; transfer ratio fKL "
                 f"{g(m['transfer_ratio_fkl'])} rKL {g(m['transfer_ratio_rkl'])}")
    for name, e in m["differences_r"].items():
        lines.append(f"   d r {name:<52s} all {f(e['all']['mean'])} (n {e['all']['n']})  "
                     + "  ".join(f"{k} {f(v['mean'])}" for k, v in e.items() if k != "all"))
    if result.get("records"):
        c = result["records"]
        lines.append(f"v8 records: {c['runs']} runs, {c['finished']} finished, {c['curves']} held-out curves, "
                     f"{c['missing']} not finished; {'ok' if c['ok'] else 'PROBLEMS ' + str(len(c['problems']))}")
    return "\n".join(lines)


def report_existing(ex):
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["== existing runs: target-language ratio r before / after stage 2 (exploratory, post hoc; pp)"]
    for name, part in (("grid v3-v5, T-def handoff -> arm, v8 units, grid seeds", ex["grid"]),
                       ("multilingual study (0.6B), handoff -> arm", (ex.get("mlopd") or {}).get("handoff_stage2"))):
        lines.append(f"-- {name}")
        if not part or not part.get("arms_pooled"):
            lines.append("   (no finished runs found)")
            continue
        for lab, a in part["arms_pooled"].items():
            lines.append(f"   {lab:<34s} d r {f(a.get('d_r_mean'))} SE {g(a.get('se'))} p {g(a.get('p'), 4)} n {a['n']}")
    w = ((ex.get("mlopd") or {}).get("washout_english_rl") or {}).get("by_arm_non_english") or {}
    for arm, a in w.items():
        lines.append(f"-- washout {arm} -> English RL, non-English r: d r {f(a['d_r_mean'])} SE {g(a['se'])} "
                     f"p {g(a['p'], 4)} n {a['n']}")
    if (ex.get("mlopd") or {}).get("status") == "missing":
        lines.append(f"-- multilingual study: {ex['mlopd']['reason']}")
    return "\n".join(lines)


def write_v8(ctx, path=None, mlopd_runs=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v8.json"
    result = analyze(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    result["curves"] = curves(ctx)
    result["existing"] = existing(ctx, mlopd_runs)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
