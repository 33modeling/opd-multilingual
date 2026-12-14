"""Every value the paper still shows as a pending box, in one JSON file, from finished run files only (no GPU).

Sections (paper box IDs of paper/PENDING.md):
  S0-b      English-reasoning advantage a_l and the one-line prompt controls (s0b/<condition>/<lang>)
  NORM      initial student and teacher (T-def) on S0 under strict, lenient_norm, lenient_ascii, lenient_trim;
            rule-4 (dual reading) counts
  M2a       OPD KL share and token share by segment (first 16 tokens, body, answer line, EOS), runs of G and I
  M3d       per language p, s(p) = 1 - p^4 - (1 - p)^4, g, first-16-update RL reward and OPD loss; Spearman of each
            with D (OPD - RLVR) and with the OPD and RLVR change from start
  G-x       English OPD and RLVR runs of G evaluated in the M1 languages
  PAIRS     the verdicts (analysis.verdicts) with every pair's arm values (lenient, strict, pass@4, r), the
            per-language D, p, g of M3 and the seed values of M5
  COLLAPSE  per block and arm: truncation rate, collapse count, lenient_trim - lenient_norm
  COMPUTE   measured hours from runs/queue.log per block, per block and language, per task kind
  REG       registration time and amendments (configs/prereg-multilingual.json) and first start / last finish per
            block from runs/queue.log
  LID       annotation sample: 50 responses per non-English language (25 from the S0 initial student, 25 from the
            block I evaluations), with the automatic label, for the human check
A section that fails records its error and the others still run.
"""
from __future__ import annotations

import datetime as dt
import json
import random
import statistics
import time
import traceback
from collections import defaultdict
from pathlib import Path

from . import stats
from .records import read_rows
from .util import read_json, read_jsonl

SEGMENTS = ("first", "body", "answer", "eos")
FIRST_UPDATES = 16
LID_PER_SOURCE = 25


def _fmean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def _pp(x):
    return None if x is None else 100 * x


def _evals(ctx, id, pair="main"):
    return ctx.complete(pair, id)


def _arm_values(e):
    if e is None:
        return None
    c = e["combined"]
    return {"acc": c["acc"], "strict": c["strict_acc"], "pass4": c["lenient_norm_pass_at_k"], "r": c["r_acc"],
            "match": c["match_acc"], "truncated": c.get("truncated"), "collapse": e.get("collapse")}


def s0b(ctx, a):
    cfg = ctx.cfg
    keys = ("strict", "lenient_norm", "lenient_ascii", "language_match", "language_consistent", "r_mean",
            "truncated", "responses")
    out = {"conditions": {}, "advantage_pp": {}, "advantage_strict_pp": {}}
    for c in cfg["stage0"]["s0b_conditions"]:
        out["conditions"][c] = {}
        for l in cfg["languages"]:
            e = ctx.complete("main", f"s0b/{c}/{l}")
            out["conditions"][c][l] = {k: e["summary"].get(k) for k in keys} if e else None
    en, nat = out["conditions"].get("solve_en", {}), out["conditions"].get("solve_native", {})
    for l in cfg["languages"]:
        if en.get(l) and nat.get(l):
            out["advantage_pp"][l] = _pp(en[l]["lenient_norm"] - nat[l]["lenient_norm"])
            out["advantage_strict_pp"][l] = _pp(en[l]["strict"] - nat[l]["strict"])
    if a is not None:
        out["gate_value"] = a.get("english_solving_advantage")
    return out


def norm(ctx, a):
    cfg = ctx.cfg
    keys = ("strict", "lenient_norm", "lenient_ascii", "lenient_trim", "strict_dual_decided_count",
            "lenient_dual_decided_count", "truncated", "responses")
    out = {}
    for role, prefix in (("initial_student", "s0a/student"), ("teacher_T-def", "s0a/teacher-T-def")):
        out[role] = {}
        for l in cfg["languages"]:
            e = ctx.complete("main", f"{prefix}/{l}")
            out[role][l] = {k: e["summary"].get(k) for k in keys} if e else None
    return out


def _train_runs(tasks, block, plan_names):
    return [t for t in tasks if t["block"] == block and t["kind"] == "train"
            and t["params"].get("plan") in plan_names]


def m2a(ctx, tasks):
    out = {"runs": [], "mean": {}}
    groups = defaultdict(list)
    for block in ("G", "I"):
        for t in _train_runs(tasks, block, ("opd",)):
            e = ctx.complete(t["pair"], t["id"])
            opd = ((e or {}).get("records") or {}).get("opd")
            if not opd:
                continue
            row = {"run": t["id"], "pair": t["pair"], "block": block, "lang": t["params"].get("lang"),
                   "seed": t["params"].get("seed"), "condition": t["params"].get("condition"),
                   "kl_share": opd["kl_share"], "token_share": opd["token_share"],
                   "kl_to_token_share_ratio": opd["kl_to_token_share_ratio"], "kl_mean": opd["kl_mean"]}
            out["runs"].append(row)
            groups[f"{t['pair']}:{block}:{row['condition']}"].append(row)
            groups[f"{t['pair']}:{block}:{row['condition']}:{row['lang']}"].append(row)
    for key, rows in groups.items():
        out["mean"][key] = {"runs": len(rows), **{
            field: {s: _fmean([r[field][s] for r in rows]) for s in SEGMENTS}
            for field in ("kl_share", "token_share", "kl_to_token_share_ratio")}}
    return out


def _first_updates(ctx, pair, id, field):
    path = ctx.runs / pair / id / "updates.jsonl"
    if not path.exists():
        return None
    rows = read_jsonl(path)[:FIRST_UPDATES]
    return _fmean([r.get(field) for r in rows]) if rows else None


def m3d(ctx, a):
    from .analysis import _spearman, collect_grid
    grid = collect_grid(ctx, a)
    langs = grid["languages"]
    per = {}
    for l in langs:
        p = a["p"][l]
        per[l] = {"p": p, "s_p": 1 - p ** 4 - (1 - p) ** 4, "g": a["g"][l], "D_mean_pp": grid["D_mean"][l],
                  "opd_change_pp": grid["G0_mean"]["opd"][l], "rl_change_pp": grid["G0_mean"]["rl"][l],
                  "rl_reward_first16": _fmean([_first_updates(ctx, "main", f"g/rl-{l}-s{s}", "reward_mean")
                                               for s in grid["seeds"]]),
                  "opd_loss_first16": _fmean([_first_updates(ctx, "main", f"g/opd-{l}-s{s}", "loss")
                                              for s in grid["seeds"]])}
    predictors = ("p", "s_p", "g", "rl_reward_first16", "opd_loss_first16")
    targets = ("D_mean_pp", "opd_change_pp", "rl_change_pp")
    corr = {}
    for x in predictors:
        for y in targets:
            usable = [l for l in langs if per[l][x] is not None and per[l][y] is not None]
            corr[f"{x}~{y}"] = _spearman(ctx.cfg, [per[l][x] for l in usable], [per[l][y] for l in usable],
                                         alternative="two-sided")
    return {"seeds": grid["seeds"], "languages": langs, "per_language": per, "spearman_two_sided": corr}


def gx(ctx, a, tasks):
    m1 = a["selection"]["M1"]
    runs = {}
    for t in tasks:
        if t["block"] != "G-x" or t["kind"] != "eval":
            continue
        e = ctx.complete(t["pair"], t["id"])
        runs[t["id"]] = _arm_values(e)
    mean = {}
    for method in ("opd", "rl"):
        for l in m1:
            values = [v for k, v in runs.items() if k.startswith(f"g/{method}-en-") and k.endswith(f"/eval-{l}")
                      and v is not None]
            mean[f"{method}:{l}"] = {"runs": len(values), **{k: _fmean([v[k] for v in values])
                                                             for k in ("acc", "strict", "pass4", "r", "match")}}
    for l in m1:
        o, r = mean.get(f"opd:{l}"), mean.get(f"rl:{l}")
        if o and r and o["acc"] is not None and r["acc"] is not None:
            mean[f"opd-rl:{l}"] = {"acc_pp": _pp(o["acc"] - r["acc"]), "r_pp": _pp(o["r"] - r["r"])}
    return {"languages": m1, "runs": runs, "mean": mean}


def _enrich_pairs(ctx, value):
    if not isinstance(value, dict):
        return value
    out = dict(value)
    if isinstance(value.get("pairs"), list):
        out["pairs"] = [{**p, "arm_a": _arm_values(_evals(ctx, p["a"])), "arm_b": _arm_values(_evals(ctx, p["b"]))}
                        if isinstance(p, dict) and "a" in p and "b" in p else p for p in value["pairs"]]
    for key, sub in value.items():
        if isinstance(sub, dict) and key not in ("test", "gate"):
            out[key] = _enrich_pairs(ctx, sub)
    return out


def pairs(ctx, a):
    from .analysis import collect_grid, verdicts
    v = verdicts(ctx)
    out = {h: _enrich_pairs(ctx, x) for h, x in v.items()}
    grid = collect_grid(ctx, a)
    out["M3_per_language"] = {l: {"D_mean_pp": grid["D_mean"][l], "D_by_seed_pp": grid["D"][l], "p": a["p"][l],
                                  "g": a["g"][l]} for l in grid["languages"]}
    langs = a["selection"]["M5"]["A"] + a["selection"]["M5"]["B"]
    seeds = []
    for s in ctx.cfg["seeds"]["allocation"]:
        row = {"seed": s}
        for arm in ("matched", "swapped"):
            vals = [_arm_values(_evals(ctx, f"a/{arm}-s{s}/eval-{l}")) for l in langs]
            row[arm] = None if None in vals else {k: _fmean([x[k] for x in vals]) for k in ("acc", "strict", "pass4", "r")}
        if row["matched"] and row["swapped"]:
            row["acc_diff_pp"] = _pp(row["matched"]["acc"] - row["swapped"]["acc"])
        seeds.append(row)
    out["M5_seeds"] = {"languages": langs, "seeds": seeds}
    return out


def _arm_of(train):
    p = train["params"]
    plan = p.get("plan", "?")
    cond = p.get("condition") or ""
    return f"{plan}" + (f" {cond}" if cond and cond != "T-def" else "")


def collapse(ctx, tasks):
    train = {(t["pair"], t["id"]): t for t in tasks if t["kind"] == "train"}
    groups = defaultdict(list)
    for t in tasks:
        if t["kind"] != "eval":
            continue
        e = ctx.complete(t["pair"], t["id"])
        if e is None:
            continue
        adapter = t["params"].get("adapter")
        tr = train.get((t["pair"], adapter)) if adapter else None
        arm = _arm_of(tr) if tr else ("start" if t["id"].startswith("start/") else "measure")
        groups[(t["pair"], t["block"], arm)].append(e)
    for t in tasks:  # start and stage-0 measurements (kind measure)
        if t["kind"] != "measure":
            continue
        e = ctx.complete(t["pair"], t["id"])
        if e is not None and isinstance(e.get("summary"), dict):
            groups[(t["pair"], t["block"], "measure")].append({"combined": e["summary"]})
    out = []
    for (pair, block, arm), rows in sorted(groups.items()):
        comb = [r["combined"] for r in rows]
        flags = [r.get("collapse") for r in rows if r.get("collapse") is not None]
        out.append({"pair": pair, "block": block, "arm": arm, "evaluations": len(rows),
                    "truncation_rate": _fmean([c.get("truncated") for c in comb]),
                    "collapse_count": sum(bool(f) for f in flags), "collapse_checked": len(flags),
                    "lenient_norm": _fmean([c.get("lenient_norm") for c in comb]),
                    "lenient_trim": _fmean([c.get("lenient_trim") for c in comb]),
                    "trim_minus_norm_pp": _fmean([_pp(c["lenient_trim"] - c["lenient_norm"]) for c in comb
                                                  if c.get("lenient_trim") is not None
                                                  and c.get("lenient_norm") is not None])})
    return out


def _queue_rows(ctx):
    path = ctx.runs / "queue.log"
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _ts(text):
    try:
        return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S%z")
    except (TypeError, ValueError):
        return None


def compute(ctx, tasks, rows):
    index = {(t["pair"], t["id"]): t for t in tasks}
    by_block, by_lang, by_kind = defaultdict(float), defaultdict(float), defaultdict(float)
    count, unknown = defaultdict(int), defaultdict(float)
    seen = {}
    for r in rows:
        seen[(r.get("pair", "main"), r["task"])] = r  # a task logged twice (rerun after a move) counts once: last
    for key, r in seen.items():
        t = index.get(key)
        if t is None:  # a gate or setup task that the queue lists only while it is pending
            unknown[f"{key[0]}:{key[1]}"] += r["hours"]
            continue
        by_block[f"{t['pair']}:{t['block']}"] += r["hours"]
        count[f"{t['pair']}:{t['block']}"] += 1
        by_lang[f"{t['pair']}:{t['block']}:{t['params'].get('lang') or '-'}"] += r["hours"]
        by_kind[t["kind"]] += r["hours"]
    return {"unit": "worker-hours from runs/queue.log (wall clock per task; workers share a GPU, see "
                    "workers_per_gpu)", "workers_per_gpu": None,
            "total": sum(r["hours"] for r in seen.values()), "tasks_logged": len(seen), "log_lines": len(rows),
            "not_in_current_queue": dict(unknown), "per_block": dict(by_block), "tasks_per_block": dict(count),
            "per_block_language": dict(by_lang), "per_kind": dict(by_kind),
            "peak_gpu_gb": max([r.get("peak_gpu_gb") or 0 for r in rows], default=None)}


def reg(ctx, tasks, rows):
    root = Path(__file__).resolve().parents[2]
    prereg = read_json(root / "configs" / "prereg-multilingual.json")
    index = {(t["pair"], t["id"]): t for t in tasks}
    first, last = {}, {}
    for r in rows:
        t = index.get((r.get("pair", "main"), r["task"]))
        end = _ts(r.get("finished"))
        if t is None or end is None:
            continue
        start = end - dt.timedelta(hours=r["hours"])
        key = f"{t['pair']}:{t['block']}"
        first[key] = min(first.get(key, start), start)
        last[key] = max(last.get(key, end), end)
    return {"registered_at": prereg.get("registered_at"), "registered_commit": prereg.get("registered_commit"),
            "registration_record": prereg.get("registration_record"),
            "amendments": prereg.get("amendments"), "changes_after_registration": prereg.get("changes_after_registration"),
            "blocks": {k: {"first_start": first[k].isoformat(), "last_finish": last[k].isoformat()} for k in sorted(first)}}


def lid_sample(ctx, a, tasks):
    out = {}
    m1 = set(a["selection"]["M1"]) if a else set()
    for l in ctx.cfg["languages"]:
        if l == "en":
            continue
        picked = []
        sources = [("baseline s0a/student", [f"s0a/student/{l}"])]
        if l in m1:
            sources.append(("H1 block I", [t["id"] for t in tasks if t["block"] == "I" and t["kind"] == "eval"
                                           and t["params"].get("lang") == l]))
        for name, ids in sources:
            pool = []
            for id in ids:
                e = ctx.complete("main", id)
                path = (e or {}).get("rows")
                if path and Path(path).exists():
                    pool += [{**r, "_run": id} for r in read_rows(path)]
            rng = random.Random(f"lid-annotation:{l}:{name}")
            take = LID_PER_SOURCE if len(sources) > 1 else 2 * LID_PER_SOURCE
            for r in rng.sample(pool, min(take, len(pool))):
                picked.append({"source": name, "run": r["_run"], "id": r["id"], "set": r.get("set"),
                               "auto_r": r.get("r"), "auto_language_match": r.get("language_match"),
                               "auto_lines": r.get("line_pass"), "text": r["text"]})
        out[l] = picked
    return out


def export(ctx, *, workers_per_gpu=None, log=print):
    from .experiment import build_queue, final_stage0
    started = time.time()
    a = final_stage0(ctx)
    tasks = build_queue(ctx)
    rows = _queue_rows(ctx)
    result = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "runs": str(ctx.runs), "tasks_listed": len(tasks),
              "tasks_done": sum(ctx.done(t) for t in tasks)}
    jobs = [("S0-b", lambda: s0b(ctx, a)), ("NORM", lambda: norm(ctx, a)), ("M2a", lambda: m2a(ctx, tasks)),
            ("M3d", lambda: m3d(ctx, a)), ("G-x", lambda: gx(ctx, a, tasks)), ("PAIRS", lambda: pairs(ctx, a)),
            ("COLLAPSE", lambda: collapse(ctx, tasks)), ("COMPUTE", lambda: compute(ctx, tasks, rows)),
            ("REG", lambda: reg(ctx, tasks, rows)), ("LID", lambda: lid_sample(ctx, a, tasks))]
    for name, job in jobs:
        t0 = time.time()
        try:
            result[name] = job()
            log(f"{name:9s} ok ({time.time() - t0:.0f}s)")
        except Exception as error:  # one missing input must not hide the other sections
            result[name] = {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()[-3000:]}
            log(f"{name:9s} FAILED: {type(error).__name__}: {error}")
    if isinstance(result.get("COMPUTE"), dict) and "per_block" in result["COMPUTE"]:
        result["COMPUTE"]["workers_per_gpu"] = workers_per_gpu
    result["seconds"] = round(time.time() - started)
    return result
