"""Contrasts and verdicts (design §4, §7). Reads only finished task files under runs/.

Units of measure: accuracies and rates are fractions in the task files; every contrast here is in points (x 100), so
a difference of the convention rate c of 0.05 is 5 points. Primary verdict rule: one-sided paired t, alpha 0.05, no
multiplicity correction for verdicts; Holm-adjusted p recorded over the primary verdicts present
(M1b, M2b, M3a, M3a-p, M4, M5, M6a, M6b). Unit-level hypotheses (M3) use the Spearman permutation test.

Metrics: acc = lenient pass@1 on E_t, c = convention marker rate (c_box for math, c_doc for code), format = the
student-convention format rate (math: a "####" line; code: a closed ```python block), strict, pass4.

Status values: "supported", "not supported", "not measured (gate no-go)", "not run (condition not met)",
"record" (M3 with fewer than 6 units, M2a, M3d, G-x), "incomplete" (inputs missing).
Reporting condition: M1a/M1b/M4 are "supported" only if the pair-level test is significant, at least 3 of the 4
unit means are positive, and the seed-aggregated mean (units averaged within seed) is positive; otherwise a
significant pair test is reported as "pair test significant; reporting condition not met".
"""
from __future__ import annotations

import statistics


from . import stats
from .records import read_rows
from .util import domain_of, read_jsonl, write_json

PRIMARY = ("M1b", "M2b", "M3a", "M3a-p", "M4", "M5", "M6a", "M6b")


def _eval(ctx, id, pair="main"):
    return ctx.complete(pair, id)


def _metric(summary, key):
    c = summary["combined"]
    return {"acc": c["acc"], "c": c["c_acc"], "format": c["format_acc"], "strict": c["strict_acc"],
            "pass4": c["lenient_pass_at_k"]}[key]


def _item_vector(rows, key):
    """{(set, id): mean over samples}. A sample whose value is None is left out, as in the run-level means; an item
    whose samples are all None is absent."""
    out = {}
    for r in rows:
        if r.get(key) is None:
            continue
        out.setdefault((r.get("set"), r["id"]), []).append(float(r[key]))
    return {k: sum(v) / len(v) for k, v in out.items()}


def _bootstrap(ctx, pairs, key, cfg):
    """pairs: [(eval id of arm 1, eval id of arm 2)]; item bootstrap of the mean difference in points."""
    column = {"acc": "lenient", "c": "c", "format": "format"}.get(key)
    if column is None:
        return None
    vectors = []
    for a, b in pairs:
        vectors.append((_item_vector(read_rows(_eval(ctx, a)["rows"]), column),
                        _item_vector(read_rows(_eval(ctx, b)["rows"]), column)))
    # Items present in every arm of every pair, so that column k is the same item in every row of the matrix.
    common = sorted(set.intersection(*[set(va) & set(vb) for va, vb in vectors])) if vectors else []
    if not common:
        return None
    matrix = [[100 * (va[k] - vb[k]) for k in common] for va, vb in vectors]
    A = cfg["analysis"]
    out = stats.item_bootstrap(matrix, iterations=A["bootstrap"], seed=A["seed"])
    if isinstance(out, dict):
        out["items"] = len(common)
    return out


def paired_contrast(ctx, cfg, pairs, key, *, alternative="greater", reporting=False, bootstrap=True):
    """pairs: [{"unit", "seed", "a": eval id, "b": eval id}] -> contrast a - b in points."""
    missing = [p for p in pairs if _eval(ctx, p["a"]) is None or _eval(ctx, p["b"]) is None]
    if missing or not pairs:
        return {"status": "incomplete", "missing": [(p["a"], p["b"]) for p in missing]}
    values = [100 * (_metric(_eval(ctx, p["a"]), key) - _metric(_eval(ctx, p["b"]), key)) for p in pairs]
    test = stats.paired_t(values, alternative)
    out = {"test": test, "pairs": [{**p, "value": v} for p, v in zip(pairs, values)], "metric": key,
           "mde": stats.mde(test["sd"], test["n"], alpha=cfg["analysis"]["alpha"], power=cfg["analysis"]["power"])}
    out["collapsed_arms"] = sum(int(bool(_eval(ctx, p[k]).get("collapse"))) for p in pairs for k in ("a", "b"))
    for extra in ("strict", "pass4"):
        out[f"{extra}_mean_diff"] = statistics.fmean(
            100 * (_metric(_eval(ctx, p["a"]), extra) - _metric(_eval(ctx, p["b"]), extra)) for p in pairs)
    if bootstrap:
        out["item_bootstrap"] = _bootstrap(ctx, [(p["a"], p["b"]) for p in pairs], key, cfg)
    units = sorted({p["unit"] for p in pairs if p.get("unit")})
    seeds = sorted({p["seed"] for p in pairs})
    by_unit = {u: statistics.fmean(v for p, v in zip(pairs, values) if p.get("unit") == u) for u in units}
    out["per_unit_mean"] = by_unit
    out["positive_units"] = sum(v > 0 for v in by_unit.values())
    seed_means = [statistics.fmean(v for p, v in zip(pairs, values) if p["seed"] == s) for s in seeds]
    out["seed_aggregate"] = stats.paired_t(seed_means, alternative) if len(seed_means) > 1 else {"mean": seed_means[0] if seed_means else None}
    significant = test["p"] is not None and test["p"] < cfg["analysis"]["alpha"]
    if not significant:
        out["status"] = "not supported"
    elif reporting:
        agree = out["positive_units"] >= 3 and (out["seed_aggregate"]["mean"] or 0) > 0
        out["reporting_condition"] = agree
        out["status"] = "supported" if agree else "pair test significant; reporting condition not met"
    else:
        out["status"] = "supported"
    return out


def _runs_seeds(ctx):
    b = ctx.gate("main", "b")
    count = b["grid_seed_count"] if b else len(ctx.cfg["seeds"]["grid"])
    if not count:
        # Gate B said no-go or hold (grid_seed_count 0). In parallel mode the grid ran anyway; its results are
        # records on the pre-registered seeds, and m3_verdicts labels them so. Without this the seed list was empty
        # and every mean over seeds raised StatisticsError (gates/m5 failed on the H100 run, 2026-11-27).
        count = len(ctx.cfg["seeds"]["grid"])
    return (ctx.cfg["seeds"]["grid"] + ctx.cfg["seeds"]["grid_extra"])[:count]


def collect_grid(ctx, a):
    seeds = _runs_seeds(ctx)
    updates = a["handoff_updates"]
    acc = {"opd": {}, "rl": {}}
    start, D, G0 = {}, {}, {"opd": {}, "rl": {}}
    complete_units = []
    for u in a["included"]:
        ok = True
        for method in acc:
            acc[method][u] = {}
            for s in seeds:
                e = _eval(ctx, f"g/{method}-{u}-s{s}/eval-{u}")
                acc[method][u][s] = e["acc"] if e else None
                ok &= e is not None
        start[u] = {}
        for s in seeds:
            e = _eval(ctx, f"start/s{s}-u{updates}/{u}")
            start[u][s] = e["acc"] if e else None
            ok &= e is not None
        if not ok:
            continue
        complete_units.append(u)
        D[u] = {s: 100 * (acc["opd"][u][s] - acc["rl"][u][s]) for s in seeds}
        for method in G0:
            G0[method][u] = statistics.fmean(100 * (acc[method][u][s] - start[u][s]) for s in seeds)
    return {"seeds": seeds, "units": complete_units, "acc": acc, "start": start, "D": D,
            "D_mean": {u: statistics.fmean(D[u].values()) for u in D}, "G0_mean": G0}


def _parallel(cfg):
    return bool(cfg.get("queue", {}).get("parallel_blocks", False))


def _as_record(result, gate):
    """Parallel mode ran a block whose gate said no-go: the result is reported, but only as a record."""
    if isinstance(result, dict) and result.get("test"):
        result = {**result, "status": "record (gate no-go)", "verdict_if_gate_had_passed": result.get("status"),
                  "gate": gate}
    return result


def _spearman(cfg, x, y, alternative="greater"):
    A = cfg["analysis"]
    return stats.spearman_permutation(x, y, alternative=alternative, exact_max_n=A["exact_max_n"],
                                      permutations_count=A["permutations"], seed=A["seed"])


def m3_verdicts(cfg, grid, a, b=None):
    units = grid["units"]
    out = {}
    if len(units) < len(a["included"]):
        for h in ("M3a", "M3a-p", "M3b", "M3c"):
            out[h] = {"status": "incomplete", "units_complete": units}
        return out
    g, p = a["g"], a["p"]
    # M3a has two pre-registered predictors of D: the teacher gap g (rho > 0) and the student solve rate p
    # (rho < 0: RL gets no reward signal where p is low, OPD still gets a dense signal). Each is tested on its own;
    # the pair is Holm-adjusted and each is supported when its adjusted p < alpha.
    tests = {"M3a": ([grid["D_mean"][u] for u in units], [g[u] for u in units], "greater"),
             "M3a-p": ([grid["D_mean"][u] for u in units], [p[u] for u in units], "less"),
             "M3b": ([grid["G0_mean"]["rl"][u] for u in units], [p[u] for u in units], "greater"),
             "M3c": ([grid["G0_mean"]["opd"][u] for u in units], [g[u] for u in units], "greater")}
    p_incl = [p[u] for u in a["included"]]
    p_range = (max(p_incl) - min(p_incl)) if p_incl else None
    ranges = {"M3a": a["range"]["pass"],
              "M3a-p": p_range is not None and p_range >= cfg["gates"]["range_min"]}
    pilot = (b or {}).get("_m3_pilot")
    for h, (y, x, alternative) in tests.items():
        result = _spearman(cfg, y, x, alternative)
        entry = {"test": result, "units": units, "outcome": dict(zip(units, y)), "predictor": dict(zip(units, x)),
                 "alternative": alternative}
        if h == "M3a-p":
            entry["predictor_range"] = {"max_minus_min": p_range, "threshold": cfg["gates"]["range_min"]}
        if a["m3_mode"] != "verdict":
            entry["status"] = "record"
        elif b is not None and not b.get("grid_seed_count"):
            entry["status"] = "record (gate B: %s)" % b.get("decision")
        elif h in ranges and not ranges[h]:
            entry["status"] = "not measured (gate no-go)"
        else:
            entry["status"] = "supported" if result["p"] is not None and result["p"] < cfg["analysis"]["alpha"] else "not supported"
            if h.startswith("M3a") and b is not None and not b.get("rl_sd_pass"):
                entry["note"] = "RL rerun SD above the gate threshold; grid seeds were increased to 6"
        if h.startswith("M3a") and pilot is not None:
            entry["m3_pilot"] = {k: pilot.get(k) for k in ("spread_pp", "threshold_pp", "go")}
        out[h] = entry
    family = {h: out[h]["test"]["p"] for h in ("M3a", "M3a-p")
              if out[h].get("status") in ("supported", "not supported") and out[h]["test"].get("p") is not None}
    for h, adjusted in stats.holm(family).items():
        out[h]["p_holm_m3a_pair"] = adjusted
        out[h]["status"] = "supported" if adjusted < cfg["analysis"]["alpha"] else "not supported"
    ys, xs, la, se = [], [], [], []
    for u in units:
        for s, v in grid["D"][u].items():
            ys.append(v); xs.append(g[u]); la.append(u); se.append(s)
    try:
        out["M3a"]["mixed_model_slope"] = stats.mixed_slope(ys, xs, la, se)
    except Exception as error:  # recorded secondary; a failed fit never blocks the verdict
        out["M3a"]["mixed_model_slope"] = {"error": repr(error)}
    try:
        out["M3a-p"]["mixed_model_slope"] = stats.mixed_slope(ys, [p[u] for u in la], la, se)
    except Exception as error:  # noqa: BLE001
        out["M3a-p"]["mixed_model_slope"] = {"error": repr(error)}
    return out


def _early(ctx, run_id, key, count=16):
    """Mean of an update-record field over the first `count` updates of a finished training run."""
    path = ctx.runs / "main" / run_id / "updates.jsonl"
    if not path.exists():
        return None
    values = [r.get(key) for r in read_jsonl(path)[:count]]
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def verdict_M3d(ctx, a, grid):
    """M3d (record): which pre-training quantity orders D best: p, s(p) = 1 - p^4 - (1 - p)^4, g, the mean reward of
    the first 16 RL updates, the mean OPD loss of the first 16 OPD updates (two-sided Spearman each)."""
    units = grid["units"]
    if not units:
        return {"status": "incomplete"}
    p = a["p"]
    def seed_mean(prefix, key, u):
        values = [x for x in (_early(ctx, f"{prefix}-{u}-s{s}", key) for s in grid["seeds"]) if x is not None]
        return statistics.fmean(values) if values else None
    early_reward = {u: seed_mean("g/rl", "reward_mean", u) for u in units}
    early_loss = {u: seed_mean("g/opd", "loss", u) for u in units}
    predictors = {"p": {u: p[u] for u in units}, "s_p": {u: 1 - p[u] ** 4 - (1 - p[u]) ** 4 for u in units},
                  "g": {u: a["g"][u] for u in units}, "early_rl_reward": early_reward, "early_opd_loss": early_loss}
    out = {"status": "record", "D_mean": {u: grid["D_mean"][u] for u in units}, "predictors": predictors, "tests": {}}
    for name, values in predictors.items():
        keep = [u for u in units if values.get(u) is not None]
        if len(keep) >= 3:
            out["tests"][name] = _spearman(ctx.cfg, [grid["D_mean"][u] for u in keep], [values[u] for u in keep],
                                           "two-sided")
    return out


def _m1_pairs(a, seeds, arm_a, arm_b):
    return [{"unit": u, "seed": s, "a": arm_a.format(u=u, s=s), "b": arm_b.format(u=u, s=s)}
            for u in a["selection"]["M1"] for s in seeds[:4]]


def verdict_M1a(ctx, a, seeds):
    """c(SFT | T-conv targets) - c(SFT | T-def targets), (unit, seed) pairs, one-sided t + reporting condition."""
    outcome = a["imprint"]["outcome"]
    if outcome != "go" and not _parallel(ctx.cfg):
        return {"status": "not measured (gate no-go)", "gate": a["imprint"]}
    out = paired_contrast(ctx, ctx.cfg, _m1_pairs(a, seeds, "i/sft-tconv-{u}-s{s}/eval-{u}", "gref/sft-{u}-s{s}/eval-{u}"),
                          "c", reporting=True)
    return out if outcome == "go" else _as_record(out, a["imprint"])


def verdict_M1b(ctx, a, seeds):
    """c(OPD | T-conv) - c(OPD | T-def). M1c (transfer ratio) and M1d (accuracy difference) are recorded with it."""
    outcome = a["imprint"]["outcome"]
    if outcome != "go" and not _parallel(ctx.cfg):
        return {"status": "not measured (gate no-go)", "gate": a["imprint"]}
    pairs = _m1_pairs(a, seeds, "i/opd-tconv-{u}-s{s}/eval-{u}", "g/opd-{u}-s{s}/eval-{u}")
    out = paired_contrast(ctx, ctx.cfg, pairs, "c", reporting=True)
    if out.get("test"):
        out["M1d_accuracy_difference"] = paired_contrast(ctx, ctx.cfg, pairs, "acc", alternative="two-sided",
                                                         bootstrap=False).get("test")
    return out if outcome == "go" else _as_record(out, a["imprint"])


def verdict_M1c(m1a, m1b):
    if not (m1a.get("test") and m1b.get("test")):
        return {"status": "incomplete"}
    return {"status": "record", "transfer_ratio": (m1b["test"]["mean"] / m1a["test"]["mean"])
            if m1a["test"]["mean"] else None}


def verdict_M2a(ctx, a, seeds):
    """M2a (record): the KL share at convention positions (targets.CONVENTION_SEGMENTS) and in the first positions,
    against the token share there, for the T-def OPD grid runs of every unit and the T-conv OPD runs of block I;
    plus the paired difference (T-conv - T-def) of the convention KL share on the M1 units."""
    def share(run_id):
        c = ctx.complete("main", run_id)
        o = (c or {}).get("records", {}).get("opd")
        if not o:
            return None
        return {"kl_convention": o.get("kl_share_convention"), "token_convention": o.get("token_share_convention"),
                "kl_first": o["kl_share"].get("first"), "token_first": o["token_share"].get("first")}
    per_unit = {}
    for u in a["included"]:
        values = [x for x in (share(f"g/opd-{u}-s{s}") for s in seeds) if x]
        if values:
            per_unit[u] = {k: statistics.fmean(v[k] for v in values if v[k] is not None)
                           if any(v[k] is not None for v in values) else None for k in values[0]}
    diffs = []
    for u in a["selection"]["M1"]:
        for s in seeds[:4]:
            x, y = share(f"i/opd-tconv-{u}-s{s}"), share(f"g/opd-{u}-s{s}")
            if x and y and x["kl_convention"] is not None and y["kl_convention"] is not None:
                diffs.append(100 * (x["kl_convention"] - y["kl_convention"]))
    out = {"status": "record" if per_unit else "incomplete", "T-def_by_unit": per_unit}
    if len(diffs) > 1:
        out["T-conv_minus_T-def_convention_kl_share_pp"] = stats.paired_t(diffs, "greater")
    return out


def verdict_M3(ctx, a, b):
    """M3a, M3b, M3c from the grid (Spearman one-sided permutation tests; mixed-model slope recorded for M3a)."""
    grid = collect_grid(ctx, a)
    b = {**(b or {}), "_m3_pilot": ctx.gate("main", "m3-pilot")} if (b or ctx.gate("main", "m3-pilot")) else b
    return m3_verdicts(ctx.cfg, grid, a, b), grid


def verdict_M4(ctx, a, seeds):
    """Acc(OPD | T-priv) - Acc(OPD | T-def) on the M4 units; the change of the convention rate c recorded."""
    if a["gap"]["outcome"] != "go" and not _parallel(ctx.cfg):
        return {"status": "not measured (gate no-go)", "gate": a["gap"]}
    pairs = [{"unit": u, "seed": s, "a": f"k/opd-tpriv-{u}-s{s}/eval-{u}", "b": f"g/opd-{u}-s{s}/eval-{u}"}
             for u in a["selection"]["M4"] for s in seeds[:4]]
    out = paired_contrast(ctx, ctx.cfg, pairs, "acc", reporting=True)
    if out.get("test"):
        out["convention_rate_change"] = paired_contrast(ctx, ctx.cfg, pairs, "c", alternative="two-sided",
                                                        bootstrap=False)["test"]
    return out if a["gap"]["outcome"] == "go" else _as_record(out, a["gap"])


def verdict_M5(ctx, a):
    """Mean accuracy over the four A/B units, matched - swapped, 8 new seeds."""
    cfg = ctx.cfg
    m5 = ctx.gate("main", "m5")
    if m5 is None:
        return {"status": "incomplete"}
    if not m5.get("go") and not _parallel(cfg):
        return {"status": "not run (condition not met)", "gate": m5}
    units = a["selection"]["M5"]["A"] + a["selection"]["M5"]["B"]
    values, missing = [], []
    for s in cfg["seeds"]["allocation"]:
        ea = [_eval(ctx, f"a/matched-s{s}/eval-{u}") for u in units]
        eb = [_eval(ctx, f"a/swapped-s{s}/eval-{u}") for u in units]
        if None in ea or None in eb:
            missing.append(s)
            continue
        values.append(100 * (statistics.fmean(e["acc"] for e in ea) - statistics.fmean(e["acc"] for e in eb)))
    if missing:
        return {"status": "incomplete", "missing_seeds": missing}
    out = _simple(cfg, values, "greater")
    return out if m5.get("go") else _as_record(out, m5)


def verdict_M2b(ctx, a, seeds, m1b):
    """Non-inferiority (margin 3 points): masked OPD under T-conv keeps the convention rate c at the handoff level,
    values = c(handoff) - c(masked OPD T-conv); accuracy against plain OPD (T-conv) recorded."""
    cfg = ctx.cfg
    par = _parallel(cfg)
    if m1b.get("status") != "supported" and not par:
        return {"status": "not run (condition not met)", "condition": "M1b supported"}
    gate = ctx.gate("main", "m2b")
    if gate is None or not (gate.get("go") or par):
        return {"status": "incomplete"}
    condition_met = m1b.get("status") == "supported" and gate.get("go")
    updates = a["handoff_updates"]
    values, pairs = [], []
    for u in a["selection"]["B"]:
        for s in seeds[:4]:
            e, h = _eval(ctx, f"b/opdmask-tconv-{u}-s{s}/eval-{u}"), _eval(ctx, f"start/s{s}-u{updates}/{u}")
            if e is None or h is None:
                return {"status": "incomplete"}
            values.append(100 * (h["combined"]["c_acc"] - e["combined"]["c_acc"]))
            pairs.append({"unit": u, "seed": s})
    test = stats.noninferiority(values, cfg["analysis"]["noninferiority_margin_pp"])
    out = {"test": test, "pairs": pairs, "mde": stats.mde(test["sd"], test["n"]),
           "status": "supported" if test["p"] is not None and test["p"] < cfg["analysis"]["alpha"] else "not supported",
           "acc_vs_plain_opd_T-conv": paired_contrast(
               ctx, cfg, [{"unit": u, "seed": s, "a": f"b/opdmask-tconv-{u}-s{s}/eval-{u}",
                           "b": f"i/opd-tconv-{u}-s{s}/eval-{u}"} for u in a["selection"]["B"] for s in seeds[:4]],
               "acc", alternative="two-sided", bootstrap=False).get("test")}
    return out if condition_met else _as_record(out, {"condition": "M1b supported", "m2b_gate": gate})


def cross_domain_record(ctx, a):
    """G-x (record): change of accuracy on the other domain's sets (math runs: mbpp and HumanEval; code runs: gsm8k)
    from the handoff checkpoint, per method and training domain, base grid seeds."""
    cfg = ctx.cfg
    updates = a["handoff_updates"]
    from .experiment import cross_sets
    cells = {}
    for u in a["handoff_units"]:
        for method in ("opd", "rl"):
            for s in cfg["seeds"]["grid"]:
                for x in cross_sets(cfg, u):
                    e, h = _eval(ctx, f"g/{method}-{u}-s{s}/eval-{x}"), _eval(ctx, f"start/s{s}-u{updates}/{x}")
                    if e is None or h is None:
                        continue
                    cells.setdefault((domain_of(u), method, x), []).append(100 * (e["acc"] - h["acc"]))
    if not cells:
        return {"status": "incomplete"}
    return {"status": "record", "change_pp": {f"{d} {m} -> {x}": {"mean": statistics.fmean(v), "n": len(v),
                                                                  "test": stats.paired_t(v, "two-sided") if len(v) > 1 else None}
                                              for (d, m, x), v in sorted(cells.items())}}


def verdicts(ctx):
    from .experiment import final_stage0
    a, b = final_stage0(ctx), ctx.gate("main", "b")
    if a is None:
        return {"status": "stage 0 not finished"}
    seeds = _runs_seeds(ctx)
    out = {"M1a": verdict_M1a(ctx, a, seeds), "M1b": verdict_M1b(ctx, a, seeds)}
    out["M1c"] = verdict_M1c(out["M1a"], out["M1b"])
    out["M2a"] = verdict_M2a(ctx, a, seeds)
    m3, grid = verdict_M3(ctx, a, b)
    out.update(m3)
    out["M3d"] = verdict_M3d(ctx, a, grid)
    out["grid"] = {"D_mean": grid["D_mean"], "G0_mean": grid["G0_mean"], "units": grid["units"]}
    out["M4"] = verdict_M4(ctx, a, seeds)
    out["M5"] = verdict_M5(ctx, a)
    out.update(washout_verdicts(ctx, a))
    out["M2b"] = verdict_M2b(ctx, a, seeds, out["M1b"])
    out["G-x"] = cross_domain_record(ctx, a)
    pvalues = {h: out[h]["test"]["p"] for h in PRIMARY if isinstance(out.get(h), dict) and out[h].get("test")
               and out[h]["test"].get("p") is not None and out[h].get("status") in ("supported", "not supported")}
    adjusted = stats.holm(pvalues)
    for h, p in adjusted.items():
        out[h]["p_holm"] = p
    out["holm_family"] = sorted(adjusted)
    return out


def _simple(cfg, values, alternative):
    test = stats.paired_t(values, alternative)
    return {"test": test, "mde": stats.mde(test["sd"], test["n"]),
            "status": "supported" if test["p"] is not None and test["p"] < cfg["analysis"]["alpha"] else "not supported"}


def washout_verdicts(ctx, a):
    """M6a (accuracy) and M6b (code format: a closed ```python block): (W - N) at SFT end (eval seed b) - (W - N)
    after the gsm8k RL, mean over the M6 code evaluation units, 8 seeds."""
    cfg = ctx.cfg
    gate = ctx.gate("main", "m6")
    if gate is None:
        return {"M6a": {"status": "incomplete"}, "M6b": {"status": "incomplete"}}
    if not gate.get("go") and not _parallel(cfg):
        return {h: {"status": "not measured (gate no-go)", "gate": gate} for h in ("M6a", "M6b")}
    sets = a["selection"]["M6"]["eval"]
    rows = {"acc": [], "format": []}
    record = []
    for s in cfg["seeds"]["washout"]:
        def mean_of(prefix, key, which=None):
            values = []
            for x in sets:
                id = f"{prefix}/eval-{which}-{x}" if which else f"{prefix}/eval-{x}"
                e = _eval(ctx, id)
                if e is None:
                    return None
                values.append(_metric(e, key))
            return statistics.fmean(values)
        entry = {"seed": s}
        for key in rows:
            sft_w, sft_n = mean_of(f"w/sft-W-s{s}", key, "b"), mean_of(f"w/sft-N-s{s}", key, "b")
            rl_w, rl_n = mean_of(f"w/rl-W-s{s}", key), mean_of(f"w/rl-N-s{s}", key)
            base_w, base_n = mean_of(f"w/sft-W-s{s}", key, "a"), mean_of(f"w/sft-N-s{s}", key, "a")
            if None in (sft_w, sft_n, rl_w, rl_n):
                return {h: {"status": "incomplete"} for h in ("M6a", "M6b")}
            rows[key].append(100 * ((sft_w - sft_n) - (rl_w - rl_n)))
            entry[key] = {"sft_end_diff": 100 * (sft_w - sft_n), "after_rl_diff": 100 * (rl_w - rl_n),
                          "rl_change_W": 100 * (rl_w - base_w) if base_w is not None else None,
                          "rl_change_N": 100 * (rl_n - base_n) if base_n is not None else None}
        record.append(entry)
    out = {"M6a": {**_simple(cfg, rows["acc"], "greater"), "per_seed": record},
           "M6b": {**_simple(cfg, rows["format"], "greater"), "per_seed": record}}
    return out if gate.get("go") else {h: _as_record(v, gate) for h, v in out.items()}


def write_verdicts(ctx, path=None):
    result = verdicts(ctx)
    path = path or ctx.runs / "analysis" / "verdicts.json"
    write_json(path, result)
    return path, result
