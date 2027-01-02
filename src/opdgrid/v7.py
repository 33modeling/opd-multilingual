"""Registered analysis and intermediate records of design v7 (docs/DESIGN-v7-followup-2026-12-03.md).

Values: pass@1 in pp on E_u (4 samples per item, every item) per (arm, student, teacher, unit, seed). Primary metric
strict pass@1 (answer line, "strict_acc"); secondary lenient pass@1 (last number, "acc"). Pairs are student x unit x
seed (one teacher per student in every v7 family, so no teacher mean). Missing pairs are counted, never filled; a
family gets verdicts only when every registered pair of every test in it is present.

Arms (arm labels as opdgrid.v6.arm_of_train)
  rkl_sample, rl                    controls: v5/v4 reverse-KL and v3 RL (grid seeds), v6-replicate (seeds 501-531)
  rkl_sample+lenE, rl+lenE          v7-length: rollout cap = the unit's evaluation cap (768 / 1024)
  rkl_sample_rew                    v7-repair: reverse KL + group-normalised strict reward advantage, w = 1
  rkl_sample+lr<v>, rl+lr<v>        v7-lr-a: seeds A (87, 97), candidates other than the existing 1e-4
  rkl_sample+lrsel, rl+lrsel        v7-lr-b: seeds B (501-531) at the lr each arm-cell picked on S0

Primary family (Holm over three, alpha 0.05, all strict)
  K1  4B x 8B, 3 units x seeds 501-531 (length.k1_seeds): dD = [rkl_sample+lenE - rl+lenE] - [rkl_sample - rl] > 0,
      one-sided paired t (12). The cell was chosen from the v5 strict result at seeds 87-127, so the 512-token
      controls of those seeds may be low by chance (regression to the mean); they are left out of the test.
  K2  3 cells x 9 units x 4 seeds: rkl_sample_rew - rl > 0, one-sided paired t (108)
  K3  2 cells x 9 units x 4 seeds B: rkl_sample+lrsel - rl+lrsel (same student), two-sided paired t (72)
Secondary family (Holm over five, alpha 0.05)
  K4  K1 on lenient (two-sided)      K5  rkl_sample_rew - rkl_sample, strict (one-sided; regression-to-the-mean caveat)
  K6  K2 on lenient (two-sided)      K7  K3 on lenient (two-sided)
  K8  rkl_sample_rew - rl+u128 (v6, 128 updates, same seeds), strict, two-sided (108; repair.matched_updates_control)
Sensitivity (not used for verdicts): exact sign-flip test on the (cell, seed) cluster means.
Measured only: dD over all 8 seeds (24 pairs, regression-to-the-mean caveat) and over seeds 87-127 alone, per-unit
dD and D_r tables (also 0.6B x 1.7B), training rollout truncation and length, evaluation
truncation and length, F2 training records (|a_t|, |A_hat|, mixed groups, answer-segment KL share), rkl_sample_rew
- rl+u128 (v6), the S0 learning-rate table and the lr picked (recomputed and as recorded by the selection task),
seed-A E_u values by lr, 8B seed-B lr* runs - the v6 lr 1e-4 runs, training GPU-hours per run.
Intermediate records: the v6 export/check (train_batch, heldout_eval, heldout_eval_full) on the v7 runs, file
runs-grid/analysis/v7-records.jsonl.
"""
from __future__ import annotations

from pathlib import Path

from .grid import PAIR, build_queue, select_lr, tag, v7_arms, v7_dev_runs, v7_run_id
from .stats import holm, paired_t
from .util import read_jsonl, write_json
from .v6 import arm_of_train, check_records, export_records, signflip, train_series

ALPHA = 0.05
PRIMARY = ("K1", "K2", "K3")
SECONDARY = ("K4", "K5", "K6", "K7", "K8")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def cell_label(s, t=None):
    return tag(s) + (f" x {tag(t)}" if t else "")


# ================================================================ values
def collect(ctx):
    """values[metric][(arm, student, teacher or None, unit, seed)] = pp on E_u (every block, final evaluations only),
    dev[metric][(arm, student, teacher, unit, seed)] = pp on S0 (v7-lr-dev), evals[key] = COMPLETE of the E_u eval,
    runs[key] = train task id."""
    tasks = build_queue(ctx)
    trains = {t["id"]: t for t in tasks if t["kind"] == "train"}
    values = {"acc": {}, "strict_acc": {}}
    dev = {"acc": {}, "strict_acc": {}}
    evals, runs = {}, {}
    for t in tasks:
        p = t["params"]
        if t["kind"] != "eval" or p.get("curve") or p.get("snapshot") or t["id"].endswith("/passk") \
                or t["block"].startswith(("v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")):   # design v8-v14 tasks: their modules only
            continue
        if t["id"].startswith("start/"):
            key = ("start", p["student"], None, p["unit"], int(t["id"].split("/")[2][1:]))
        else:
            tr = trains.get(p["adapter"])
            if tr is None:
                continue
            arm = arm_of_train(tr["id"], tr["params"])
            if arm is None:
                continue
            teacher = tr["params"].get("teacher") if tr["params"]["plan"] == "opd" else None
            key = (arm, p["student"], teacher, p["unit"], int(tr["params"]["seed"]))
            runs[key] = tr["id"]
        done = ctx.complete(t["id"])
        if done is None:
            continue
        target = dev if p.get("split") == "dev" else values
        for metric in ("acc", "strict_acc"):
            v = done.get(metric, done.get("combined", {}).get(metric))
            if v is not None:
                target[metric][key] = 100 * v
        if p.get("split") != "dev":
            evals[key] = done
    return values, dev, evals, runs


def pair_test(diffs, expected, alternative, metric):
    r = paired_t([d for _, d in diffs], alternative) if len(diffs) >= 2 else {"n": len(diffs), "mean": None, "p": None}
    out = {k: r.get(k) for k in ("n", "mean", "sd", "se", "p")}
    out.update(alternative=alternative, metric=metric, pairs=len(diffs), pairs_expected=expected,
               missing=expected - len(diffs), complete=len(diffs) == expected and expected > 0,
               signflip=signflip(diffs, alternative))
    return out


def length_diffs(v, cfg, cells, seeds, units=None):
    """[((cell, unit, seed), dD)] with dD = D_r(lenE) - D_r(512) of one student, unit and seed; and the D_r lists."""
    L = cfg["v7"]["length"]
    var = L["variant"]
    out, d_new, d_old = [], [], []
    for s, t in cells:
        for u in units or L["units"]:
            for seed in seeds:
                x1, y1 = v.get(("rkl_sample" + var, s, t, u, seed)), v.get(("rl" + var, s, None, u, seed))
                x0, y0 = v.get(("rkl_sample", s, t, u, seed)), v.get(("rl", s, None, u, seed))
                if x1 is not None and y1 is not None:
                    d_new.append(x1 - y1)
                if x0 is not None and y0 is not None:
                    d_old.append(x0 - y0)
                if None not in (x1, y1, x0, y0):
                    out.append(((cell_label(s, t), u, seed), (x1 - y1) - (x0 - y0)))
    return out, d_new, d_old


def arm_diffs(v, cfg, cells, seeds, a, b, b_teacher=True):
    """[((cell, unit, seed), a - b)]: a in the cell (student, teacher); b the same cell (b_teacher) or the student."""
    out = []
    for s, t in cells:
        for u in cfg["grid"]["units"]:
            for seed in seeds:
                x, y = v.get((a, s, t, u, seed)), v.get((b, s, t if b_teacher else None, u, seed))
                if x is not None and y is not None:
                    out.append(((cell_label(s, t), u, seed), x - y))
    return out


def lr_pair_diffs(v, cfg, metric_seeds):
    F = cfg["v7"]["lr"]
    var = F["variant_selected"]
    out = []
    for (arm_a, s, t), (arm_b, s2, _) in F["pairs"]:
        for u in cfg["grid"]["units"]:
            for seed in metric_seeds:
                x = v.get((arm_a + var, s, t, u, seed))
                y = v.get((arm_b + var, s2, None, u, seed))
                if x is not None and y is not None:
                    out.append(((cell_label(s, t), u, seed), x - y))
    return out


def analyze(ctx):
    cfg = ctx.cfg
    v7, g = cfg["v7"], cfg["grid"]
    values, dev, evals, runs = collect(ctx)
    S, A = values["strict_acc"], values["acc"]
    tests = {}
    L, R, F = v7.get("length"), v7.get("repair"), v7.get("lr")
    measured = {}
    if L:
        k1_seeds = L.get("k1_seeds", L["test_seeds"])
        n = len(L["units"]) * len(k1_seeds)
        for name, v, alt, metric in (("K1", S, "greater", "strict_acc"), ("K4", A, "two-sided", "acc")):
            diffs, _, _ = length_diffs(v, cfg, [L["test_cell"]], k1_seeds)
            tests[name] = {**pair_test(diffs, n, alt, metric), "cell": cell_label(*L["test_cell"]),
                           "seeds": list(k1_seeds),
                           "estimand": "dD = D_r(rollout cap = evaluation cap) - D_r(512), D_r = rkl_sample - rl"}
        other = [x for x in L["test_seeds"] if x not in k1_seeds]
        for label_, seeds in (("dD all seeds", L["test_seeds"]), ("dD seeds the cell was chosen on", other)):
            if not seeds or list(seeds) == list(k1_seeds):
                continue
            for metric, v in (("strict_acc", S), ("acc", A)):
                diffs, _, _ = length_diffs(v, cfg, [L["test_cell"]], seeds)
                r = pair_test(diffs, len(L["units"]) * len(seeds), "two-sided", metric)
                measured[f"{label_} ({metric})"] = {
                    **{k: r[k] for k in ("n", "mean", "se", "p", "pairs", "pairs_expected")}, "seeds": list(seeds),
                    "caveat": "measured only: the 4B x 8B cell was chosen from the v5 strict result at seeds 87-127, "
                              "so their 512-token controls may be low by chance (regression to the mean)"}
    if R:
        n = len(R["cells"]) * len(g["units"]) * len(R["seeds"])
        arm = R["objective"]
        specs = [("K2", S, "rl", False, "greater", "strict_acc"),
                 ("K5", S, "rkl_sample", True, "greater", "strict_acc"),
                 ("K6", A, "rl", False, "two-sided", "acc")]
        if R.get("matched_updates_control"):   # K8: v6 rl+u128, the same 128 updates as the OPD arm
            specs.append(("K8", S, R["matched_updates_control"], False, "two-sided", "strict_acc"))
        for name, v, b, bt, alt, metric in specs:
            diffs = arm_diffs(v, cfg, R["cells"], R["seeds"], arm, b, bt)
            tests[name] = {**pair_test(diffs, n, alt, metric), "estimand": f"{arm} - {b}"}
        tests["K5"]["caveat"] = ("cells were chosen from the v5 strict results: the v5 rkl_sample controls may have "
                                 "been low by chance, so K5 can be inflated (regression to the mean)")
    if F:
        n = len(F["pairs"]) * len(g["units"]) * len(F["seeds_b"])
        for name, v, metric in (("K3", S, "strict_acc"), ("K7", A, "acc")):
            diffs = lr_pair_diffs(v, cfg, F["seeds_b"])
            tests[name] = {**pair_test(diffs, n, "two-sided", metric),
                           "estimand": "rkl_sample - rl, each at the lr it picked on S0 (seeds B)"}
    families = {}
    for fam, names in (("primary", PRIMARY), ("secondary", SECONDARY)):
        present = [k for k in names if k in tests]
        complete = bool(present) and all(tests[k]["complete"] for k in present)
        adjusted = holm({k: tests[k]["p"] for k in present if tests[k]["p"] is not None}) if complete else {}
        for k in present:
            r = tests[k]
            r["family"] = fam
            r["p_holm"] = adjusted.get(k)
            if not complete:
                r["verdict"] = (f"partial ({r['pairs']}/{r['pairs_expected']} pairs; no verdict until the "
                                f"{fam} family is complete)")
            elif r["p_holm"] is None:
                r["verdict"] = "no test"
            elif r["alternative"] == "greater":
                r["verdict"] = "supported" if r["p_holm"] < ALPHA else "not supported"
            else:
                r["verdict"] = (("differs, " + ("positive" if r["mean"] > 0 else "negative"))
                                if r["p_holm"] < ALPHA else "no difference shown")
        families[fam] = {"tests": present, "complete": complete, "alpha": ALPHA}
    return {"design": v7.get("design"), "primary_metric": "strict_acc", "tests": tests, "families": families,
            "length": length_table(ctx, values, evals, runs) if L else None,
            "repair": repair_table(ctx, values, runs) if R else None,
            "lr": lr_table(ctx, values, dev) if F else None,
            "measured": measured, "gpu_hours": gpu_hours(ctx),
            "note": "K1-K3 Holm over three, K4-K8 Holm over the secondary tests present (alpha 0.05); measured-only "
                    "parts have no verdicts"}


# ================================================================ measured-only tables
def _train_records(ctx, id):
    c = ctx.complete(id) if id else None
    return (c or {}).get("records") or {}


def length_table(ctx, values, evals, runs):
    cfg = ctx.cfg
    L = cfg["v7"]["length"]
    var = L["variant"]
    cells = [(L["test_cell"], L["test_seeds"], True)] + [(c, L["measured_seeds"], False)
                                                         for c in L.get("measured_cells", [])]
    rows = []
    for (s, t), seeds, tested in cells:
        for u in L["units"]:
            row = {"cell": cell_label(s, t), "tested": tested, "unit": u, "seeds": len(seeds)}
            for metric in ("strict_acc", "acc"):
                d, new, old = length_diffs(values[metric], cfg, [(s, t)], seeds, [u])
                row[metric] = {"dD": _mean([x for _, x in d]), "D_r_lenE": _mean(new), "D_r_512": _mean(old),
                               "pairs": len(d)}
            for arm, teacher in (("rkl_sample", t), ("rl", None), ("rkl_sample" + var, t), ("rl" + var, None)):
                keys = [(arm, s, teacher, u, seed) for seed in seeds]
                rec = [_train_records(ctx, runs.get(k)) for k in keys]
                ev = [evals.get(k, {}).get("combined", {}) for k in keys]
                row[arm] = {"train_truncation": _mean([r.get("rollout_truncation_rate") for r in rec]),
                            "train_tokens": _mean([r.get("mean_rollout_tokens") for r in rec]),
                            "eval_truncation": _mean([e.get("truncated") for e in ev]),
                            "eval_tokens": _mean([e.get("mean_tokens") for e in ev])}
            rows.append(row)
    return rows


def repair_table(ctx, values, runs):
    cfg = ctx.cfg
    R = cfg["v7"]["repair"]
    arm = R["objective"]
    u128 = ((cfg.get("v6") or {}).get("updates") or {}).get("variant", "+u128")
    out = []
    for s, t in R["cells"]:
        for u in cfg["grid"]["units"]:
            row = {"cell": cell_label(s, t), "unit": u}
            for metric in ("strict_acc", "acc"):
                v = values[metric]
                row[metric] = {a: _mean([v.get((a, s, t if a.startswith("rkl") else None, u, seed))
                                         for seed in R["seeds"]])
                               for a in ("start", "rl", "rkl_sample", arm, "rl" + u128)}
            tok, rew, mixed, share = [], [], [], []
            for seed in R["seeds"]:
                id = runs.get((arm, s, t, u, seed))
                c = ctx.complete(id) if id else None
                if c is None:
                    continue
                for r in read_jsonl(ctx.runs / PAIR / id / "updates.jsonl"):
                    tok.append(r.get("token_advantage_abs_mean"))
                    rew.append(r.get("reward_advantage_abs_mean"))
                    mixed.append(r.get("mixed_rewards"))
                share.append(((c.get("records") or {}).get("opd") or {}).get("kl_share", {}).get("answer"))
            row["train"] = {"token_advantage_abs_mean": _mean(tok), "reward_advantage_abs_mean": _mean(rew),
                            "mixed_group_share": _mean(mixed), "answer_kl_share": _mean(share)}
            out.append(row)
    return out


def lr_table(ctx, values, dev):
    """Per arm-cell: S0 means by lr (recomputed from the dev evaluations) and the lr they pick, the lr the selection
    task recorded, E_u means by lr at seeds A (measured only: was the S0 pick also best on E_u), and for the 8B
    seed-B runs the difference to the v6 lr 1e-4 run of the same seed."""
    cfg = ctx.cfg
    F = cfg["v7"]["lr"]
    metric = F["select_metric"]
    out = {}
    for sel, (arm, s, t, by) in v7_dev_runs(cfg).items():
        teacher = t if arm != "rl" else None
        S0, Eu, n = {}, {}, {}
        for value in by:
            lab = arm if abs(value - float(F["existing"])) < 1e-12 else f"{arm}+lr{value:g}"
            keys = [(lab, s, teacher, u, seed) for u in cfg["grid"]["units"] for seed in F["seeds_a"]]
            got = [dev[metric].get(k) for k in keys]
            n[f"{value:g}"] = sum(x is not None for x in got)
            S0[f"{value:g}"] = _mean(got) if all(x is not None for x in got) else None
            Eu[f"{value:g}"] = _mean([values[metric].get(k) for k in keys])
        pick = select_lr({float(k): v for k, v in S0.items()}, float(F["existing"]))
        done = ctx.complete(sel)
        best_eu = max((k for k in Eu if Eu[k] is not None), key=lambda k: Eu[k], default=None)
        sb = {}
        for u in cfg["grid"]["units"]:
            for seed in F["seeds_b"]:
                x = values[metric].get((arm + F["variant_selected"], s, teacher, u, seed))
                y = values[metric].get((arm, s, teacher, u, seed))   # v6-replicate (8B) at lr 1e-4, if any
                if x is not None and y is not None:
                    sb.setdefault("diffs", []).append(x - y)
        out[sel] = {"arm": arm, "cell": cell_label(s, t), "metric": metric, "S0_by_lr": S0, "S0_items_n": n,
                    "lr_recomputed": pick, "lr_recorded": done.get("lr") if done else None,
                    "consistent": (done is None or pick is None or abs(float(done["lr"]) - pick) < 1e-12),
                    "E_u_seedA_by_lr": Eu, "E_u_best_lr": best_eu,
                    "seedB_minus_lr1e-4": {"n": len(sb.get("diffs", [])), "mean": _mean(sb.get("diffs", []))}}
    return out


def gpu_hours(ctx):
    """Measured training GPU-hours per run (train_seconds x GPUs) by v7 block and arm."""
    out = {}
    for a, id, t in v7_runs(ctx):
        c = ctx.complete(id)
        key = f"{a['block']}|{label(a)}|{cell_label(a['student'], a['teacher'])}"
        e = out.setdefault(key, {"runs": 0, "finished": 0, "gpu_hours": [], "planned": t["hours"] * t["gpus"]})
        e["runs"] += 1
        if c is not None and c.get("train_seconds") is not None:
            e["finished"] += 1
            e["gpu_hours"].append(c["train_seconds"] * t["gpus"] / 3600)
    return {k: {**e, "gpu_hours": _mean(e["gpu_hours"])} for k, e in out.items()}


# ================================================================ runs and records
def label(a):
    if a["method"] == "rl":
        return "rl" + a["variant"]
    return a["objective"] + a["variant"]


def v7_runs(ctx):
    tasks = {t["id"]: t for t in build_queue(ctx)}
    return [(a, v7_run_id(a), tasks[v7_run_id(a)]) for a in v7_arms(ctx.cfg)]


def records(ctx, path=None):
    """Export runs-grid/analysis/v7-records.jsonl (v6 series layout) and verify it."""
    runs = v7_runs(ctx)
    R = ctx.cfg["v7"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v7")
    return path, rows, check_records(ctx, path, runs=runs, record=R, name="v7")


def train_curves(ctx):
    """Mean training-batch strict reward per 25-update window by block and arm (measured only)."""
    every = int(ctx.cfg["v7"]["record"]["snapshot_every"])
    out = {}
    for a, id, t in v7_runs(ctx):
        if ctx.complete(id) is None:
            continue
        e = out.setdefault(f"{a['block']}|{label(a)}|{cell_label(a['student'], a['teacher'])}", {})
        for r in train_series(read_jsonl(ctx.runs / PAIR / id / "updates.jsonl")):
            w = str(((r["update"] - 1) // every + 1) * every)
            if r["train_strict_reward"] is not None:
                e.setdefault(w, []).append(r["train_strict_reward"])
    return {k: {w: _mean(v) for w, v in sorted(e.items(), key=lambda x: int(x[0]))} for k, e in out.items()}


# ================================================================ report and files
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lr_text = lambda x: "-" if x is None else f"{float(x):g}"  # noqa: E731
    lines = ["== design v7 (primary strict pass@1 = answer line; secondary lenient = last number)"]
    for fam in ("primary", "secondary"):
        info = result["families"].get(fam) or {}
        lines.append(f"-- {fam} family (Holm over {len(info.get('tests', []))}, alpha {ALPHA}); "
                     f"{'complete' if info.get('complete') else 'not complete'}")
        for k in info.get("tests", []):
            r = result["tests"][k]
            sf = (r.get("signflip") or {}).get("p")
            lines.append(f"{k:3s} {r['verdict']:<36s} {r['metric']:<10s} {r['alternative']:<9s} "
                         f"estimate {f(r.get('mean'))}pp SE {g(r.get('se'))}  p {g(r.get('p'), 4)}  "
                         f"Holm {g(r.get('p_holm'), 4)}  sign-flip {g(sf, 4)}  pairs {r['pairs']}/{r['pairs_expected']}"
                         f"  ({r['estimand']})")
    for k, r in (result.get("measured") or {}).items():
        lines.append(f"measured {k}: estimate {f(r.get('mean'))}pp SE {g(r.get('se'))} p {g(r.get('p'), 4)} "
                     f"pairs {r['pairs']}/{r['pairs_expected']} (not a test; regression to the mean possible)")
    if result.get("length"):
        lines.append("-- F1 length (measured; strict / lenient): dD, D_r(lenE), D_r(512); training truncation "
                     "rkl / rl at 512 -> at the evaluation cap")
        for r in result["length"]:
            s, a = r["strict_acc"], r["acc"]
            trunc = "  ".join(f"{x}: {g(r[x]['train_truncation'])}" for x in r if isinstance(r[x], dict)
                              and "train_truncation" in r[x])
            lines.append(f"{r['cell']:<12s} {r['unit']:<14s} {'K1' if r['tested'] else 'measured'}  "
                         f"strict dD {f(s['dD'])} ({f(s['D_r_lenE'])} vs {f(s['D_r_512'])}, n {s['pairs']})  "
                         f"lenient dD {f(a['dD'])}  | {trunc}")
    if result.get("repair"):
        lines.append("-- F2 answer-line repair (measured; strict pp per cell and unit; training |a_t|, |A_hat|, "
                     "mixed groups, answer KL share)")
        for r in result["repair"]:
            m = r["strict_acc"]
            tr = r["train"]
            lines.append(f"{r['cell']:<16s} {r['unit']:<14s} " + "  ".join(f"{k} {g(v, 1)}" for k, v in m.items())
                         + f"  | |a| {g(tr['token_advantage_abs_mean'], 3)} |A| {g(tr['reward_advantage_abs_mean'], 3)}"
                         f" mixed {g(tr['mixed_group_share'], 2)} answer-KL {g(tr['answer_kl_share'], 3)}")
    if result.get("lr"):
        lines.append("-- F4 learning rate chosen on S0 (seeds A), strict pp")
        for sel, r in result["lr"].items():
            lines.append(f"{sel:<34s} S0 " + "  ".join(f"{k}: {g(v, 2)}" for k, v in r["S0_by_lr"].items())
                         + f"  -> lr* {lr_text(r['lr_recomputed'])} (task: {lr_text(r['lr_recorded'])}"
                         + ("" if r["consistent"] else " DIFFERS") + ")  E_u seeds A "
                         + "  ".join(f"{k}: {g(v, 2)}" for k, v in r["E_u_seedA_by_lr"].items())
                         + f"  seed B lr* - lr 1e-4 {f(r['seedB_minus_lr1e-4']['mean'])} "
                         f"(n {r['seedB_minus_lr1e-4']['n']})")
    if result.get("gpu_hours"):
        lines.append("-- training GPU-hours per run (measured / planned)")
        for k, e in result["gpu_hours"].items():
            lines.append(f"{k:<60s} {e['finished']}/{e['runs']} runs  {g(e['gpu_hours'], 3)} / {g(e['planned'], 3)}")
    return "\n".join(lines)


def write_v7(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v7.json"
    result = analyze(ctx)
    result["train_curves"] = train_curves(ctx)
    _, _, check = records(ctx)
    result["records"] = check
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
