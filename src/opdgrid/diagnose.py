"""Diagnosis of the finished grid (exploratory, after the pre-registered analysis; no new hypothesis test).

Why does OPD fall below its start point and below RL? Reads only what the queue wrote:
  eval rows   runs-grid/grid/<task>/eval.rows.jsonl.gz   (start, opd/.../eval, rl/.../eval)
  train runs  runs-grid/grid/<task>/COMPLETE.json         (rollout truncation, correctness by quarter, KL shares)
Writes runs-grid/analysis/diagnose.json and prints a text report:
  1. per method x student: accuracy, strict, format, truncation, length, accuracy of untruncated responses
  2. per unit: OPD and RL change from the start point (accuracy, truncation, length)
  3. OPD loss split: from responses that became truncated vs wrong answers that finished
  4. training side: rollout truncation and correctness by quarter, where the KL sits (segments), teacher mass
  5. across OPD runs: correlation of the accuracy change with the truncation and length changes
  6. examples: endings of truncated OPD responses in the worst unit next to the start response to the same item"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from math import sqrt
from pathlib import Path

from .grid import build_queue, tag
from .records import read_rows
from .util import read_json, read_jsonl


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _corr(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    mx, my = _mean([p[0] for p in pairs]), _mean([p[1] for p in pairs])
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    sx = sqrt(sum((x - mx) ** 2 for x, _ in pairs))
    sy = sqrt(sum((y - my) ** 2 for _, y in pairs))
    return sxy / (sx * sy) if sx and sy else None


def run_stats(rows):
    """Summary of one evaluation (all responses)."""
    n = len(rows)
    if not n:
        return None
    done = [r for r in rows if not r.get("truncated")]
    return {"n": n, "acc": 100 * _mean([r["lenient"] for r in rows]),
            "strict": 100 * _mean([r["strict"] for r in rows]),
            "format": 100 * _mean([float(bool(r.get("format"))) if not isinstance(r.get("format"), list)
                                   else float(any(r["format"])) for r in rows]),
            "trunc": 100 * _mean([float(r.get("truncated", 0)) for r in rows]),
            "tokens": _mean([r.get("tokens") for r in rows]),
            "acc_untruncated": 100 * _mean([r["lenient"] for r in done]) if done else None,
            "lenient_not_strict": 100 * _mean([float(r["lenient"] and not r["strict"]) for r in rows])}


def _key(t):
    p, parts = t["params"], t["id"].split("/")
    method = parts[0] if parts[0] in ("start", "rl", "opd") else parts[0]
    teacher = tag(p["teacher"]) if method == "opd" and p.get("teacher") else (parts[2] if method == "opd" else None)
    cond = parts[3] if method == "opd" else None
    seed = int(next(x[1:] for x in parts if x.startswith("s") and x[1:].isdigit()))
    return {"method": method, "student": tag(p["student"]), "teacher": teacher, "condition": cond,
            "unit": p["unit"], "seed": seed}


def collect(ctx, workers=16):
    tasks = build_queue(ctx)
    evals = [t for t in tasks if t["kind"] == "eval" and not t["id"].endswith("/passk") and not t["block"].startswith(("v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40"))
             and ctx.done(t)]
    by_id = {t["id"]: t for t in tasks}

    def load(t):
        path = ctx.dir(t) / "eval.rows.jsonl.gz"
        if not path.exists():
            return None
        rows = read_rows(path)
        rec = {**_key(t), "task": t["id"], "stats": run_stats(rows),
               "items": {}}
        for r in rows:
            rec["items"].setdefault(r["id"], []).append(r)
        train_id = t["params"].get("adapter")
        tr = by_id.get(train_id)
        if tr is not None and tr["id"].split("/")[0] in ("opd", "rl") and ctx.done(tr):
            c = read_json(ctx.dir(tr) / "COMPLETE.json").get("records") or {}
            rec["train"] = {k: c.get(k) for k in ("rollout_truncation_rate", "mean_rollout_tokens", "rollout_c_rate",
                                                  "rollout_format_rate", "rollout_c_by_quarter")}
            ups = read_jsonl(ctx.dir(tr) / "updates.jsonl") if (ctx.dir(tr) / "updates.jsonl").exists() else []
            per = []
            for u in ups:   # strict reward of the rollouts each update trained on (OPD: its 4 samples; RL: last try)
                rw = u.get("strict_rewards")
                if rw is None and u.get("tries"):
                    rw = u["tries"][-1].get("rewards")
                if rw:
                    per.append(sum(rw) / len(rw))
            n = len(per)
            rec["train"]["reward_by_quarter"] = [_mean(per[i * n // 4:(i + 1) * n // 4]) for i in range(4)] if n >= 4 else None
            rec["train"]["reward_mean"] = _mean(per)
            if c.get("opd"):
                rec["train"]["kl_share"] = c["opd"].get("kl_share")
                rec["train"]["teacher_mass_mean"] = c["opd"].get("teacher_mass_mean")
        return rec

    with ThreadPoolExecutor(workers) as pool:
        return [r for r in pool.map(load, evals) if r is not None]


def _group(recs, keys, field):
    out = {}
    for r in recs:
        k = " ".join(str(r[x]) for x in keys)
        out.setdefault(k, []).append(r["stats"][field] if field in r["stats"] else r.get(field))
    return {k: _mean(v) for k, v in out.items()}


def diagnose(ctx, workers=16):
    recs = collect(ctx, workers)
    start = {(r["student"], r["unit"], r["seed"]): r for r in recs if r["method"] == "start"}
    fields = ("acc", "strict", "format", "trunc", "tokens", "acc_untruncated", "lenient_not_strict")

    def label(r):
        return "start" if r["method"] == "start" else ("RL" if r["method"] == "rl" else f"OPD {r['condition']}")

    table = {}
    for r in recs:
        table.setdefault((label(r), r["student"]), []).append(r["stats"])
    method_student = {f"{m} | {s}": {f: _mean([x[f] for x in v]) for f in fields} | {"runs": len(v)}
                      for (m, s), v in sorted(table.items())}

    deltas = []
    for r in recs:
        s = start.get((r["student"], r["unit"], r["seed"]))
        if r["method"] == "start" or s is None:
            continue
        d = {f"d_{f}": (r["stats"][f] - s["stats"][f]) if r["stats"][f] is not None and s["stats"][f] is not None
             else None for f in ("acc", "strict", "trunc", "tokens", "acc_untruncated")}
        # loss split on items: responses wrong here but right at the start, by whether they ended truncated
        lost_trunc = lost_done = gained = 0
        total = 0
        for item, rows in r["items"].items():
            base = s["items"].get(item)
            if not base:
                continue
            for a, b in zip(rows, base):
                total += 1
                if b["lenient"] and not a["lenient"]:
                    if a.get("truncated"):
                        lost_trunc += 1
                    else:
                        lost_done += 1
                elif a["lenient"] and not b["lenient"]:
                    gained += 1
        if total:
            d.update(lost_truncated=100 * lost_trunc / total, lost_finished=100 * lost_done / total,
                     gained=100 * gained / total)
        deltas.append({k: r[k] for k in ("method", "student", "teacher", "condition", "unit", "seed", "task")}
                      | {"label": label(r)} | d | {"train": r.get("train")})

    def agg(rows, keys):
        out = {}
        for d in rows:
            out.setdefault(" | ".join(str(d[k]) for k in keys), []).append(d)
        names = ("d_acc", "d_strict", "d_trunc", "d_tokens", "d_acc_untruncated", "lost_truncated", "lost_finished",
                 "gained")
        return {k: {n: _mean([x.get(n) for x in v]) for n in names} | {"runs": len(v)} for k, v in sorted(out.items())}

    by_unit = agg(deltas, ("label", "unit"))
    by_cell = agg([d for d in deltas if d["method"] == "opd"], ("student", "teacher", "condition"))

    def train_agg(keys, method):
        out = {}
        for d in deltas:
            if d["method"] != method or not d.get("train"):
                continue
            out.setdefault(" | ".join(str(d[k]) for k in keys), []).append(d["train"])
        res = {}
        for k, v in sorted(out.items()):
            quarters = [x["reward_by_quarter"] for x in v if x.get("reward_by_quarter")]
            q = [_mean([qq[i] for qq in quarters if len(qq) > i]) for i in range(4)] if quarters else None
            share = {}
            for x in v:
                for seg, val in (x.get("kl_share") or {}).items():
                    share.setdefault(seg, []).append(val)
            res[k] = {"rollout_trunc": _mean([x.get("rollout_truncation_rate") for x in v]),
                      "rollout_tokens": _mean([x.get("mean_rollout_tokens") for x in v]),
                      "rollout_convention": _mean([x.get("rollout_c_rate") for x in v]),
                      "rollout_reward": _mean([x.get("reward_mean") for x in v]),
                      "rollout_reward_by_quarter": q,
                      "kl_share": {s: _mean(vals) for s, vals in share.items()} or None,
                      "teacher_mass": _mean([x.get("teacher_mass_mean") for x in v]), "runs": len(v)}
        return res

    opd = [d for d in deltas if d["method"] == "opd" and d["condition"] == "T-def"]
    corr = {"d_acc~d_trunc": _corr([d["d_acc"] for d in opd], [d["d_trunc"] for d in opd]),
            "d_acc~d_tokens": _corr([d["d_acc"] for d in opd], [d["d_tokens"] for d in opd]),
            "d_acc~d_acc_untruncated": _corr([d["d_acc"] for d in opd], [d["d_acc_untruncated"] for d in opd]),
            "runs": len(opd)}

    # examples from the unit with the largest mean OPD loss
    worst = min((k for k in by_unit if k.startswith("OPD T-def")), key=lambda k: by_unit[k]["d_acc"] or 0,
                default=None)
    examples = []
    if worst:
        unit = worst.split(" | ")[1]
        cand = sorted((r for r in recs if r["method"] == "opd" and r["unit"] == unit and r["condition"] == "T-def"),
                      key=lambda r: r["stats"]["acc"])[:3]
        for r in cand:
            s = start.get((r["student"], r["unit"], r["seed"]))
            for item, rows in r["items"].items():
                a = rows[0]
                b = (s["items"].get(item) or [None])[0] if s else None
                if b and b["lenient"] and not a["lenient"]:
                    examples.append({"task": r["task"], "item": item, "opd_truncated": a.get("truncated"),
                                     "opd_tokens": a.get("tokens"), "start_tokens": b.get("tokens"),
                                     "opd_end": a["text"][-400:], "start_end": b["text"][-300:]})
                    break
    return {"note": "exploratory diagnosis after the pre-registered analysis (DESIGN-v3); not a registered test",
            "method_student": method_student, "by_unit": by_unit, "by_cell": by_cell,
            "train_opd_by_unit": train_agg(("unit",), "opd"), "train_rl_by_unit": train_agg(("unit",), "rl"),
            "train_opd_by_cell": train_agg(("student", "teacher"), "opd"),
            "correlations_opd_tdef": corr, "worst_unit": worst, "examples": examples, "runs": len(recs)}


def _f(x, w=6, d=1):
    return f"{x:{w}.{d}f}" if isinstance(x, (int, float)) else " " * (w - 1) + "-"


def report(result):
    out = ["== diagnosis (exploratory; not a registered test)", f"eval runs read: {result['runs']}", "",
           "1. method x student (means over units, seeds, teachers; percent, tokens)",
           f"   {'method | student':26} {'acc':>6} {'strict':>6} {'format':>6} {'trunc':>6} {'tokens':>7} "
           f"{'acc|done':>8} {'len-strict':>10} runs"]
    for k, v in result["method_student"].items():
        out.append(f"   {k:26} {_f(v['acc'])} {_f(v['strict'])} {_f(v['format'])} {_f(v['trunc'])} "
                   f"{_f(v['tokens'], 7, 0)} {_f(v['acc_untruncated'], 8)} {_f(v['lenient_not_strict'], 10)} {v['runs']}")
    out += ["", "2. change from the start point, per unit (pp; tokens)  lost_trunc / lost_done = share of responses right at",
            "   the start and wrong now, ending truncated / finished; gained = wrong at the start, right now",
            f"   {'method | unit':28} {'d_acc':>6} {'d_strict':>8} {'d_trunc':>7} {'d_tok':>6} {'d_acc|done':>10} "
            f"{'lost_tr':>7} {'lost_dn':>7} {'gained':>6}"]
    for k, v in result["by_unit"].items():
        out.append(f"   {k:28} {_f(v['d_acc'])} {_f(v['d_strict'], 8)} {_f(v['d_trunc'], 7)} {_f(v['d_tokens'], 6, 0)} "
                   f"{_f(v['d_acc_untruncated'], 10)} {_f(v['lost_truncated'], 7)} {_f(v['lost_finished'], 7)} "
                   f"{_f(v['gained'])}")
    out += ["", "3. OPD change from the start per cell (student | teacher | condition)"]
    for k, v in result["by_cell"].items():
        out.append(f"   {k:28} {_f(v['d_acc'])} {_f(v['d_strict'], 8)} {_f(v['d_trunc'], 7)} {_f(v['d_tokens'], 6, 0)} "
                   f"{_f(v['d_acc_untruncated'], 10)} {_f(v['lost_truncated'], 7)} {_f(v['lost_finished'], 7)} "
                   f"{_f(v['gained'])}")
    out += ["", "4. training rollouts per unit: truncation, tokens, convention c (MGSM: not the input language; math: boxed;",
            "   code: its convention), strict reward mean and by quarter of the run; OPD KL share by response segment"]
    for name in ("train_opd_by_unit", "train_rl_by_unit"):
        out.append(f"   {name}")
        for k, v in result[name].items():
            q = " ".join(_f(100 * x, 5) if x is not None else "    -" for x in (v["rollout_reward_by_quarter"] or []))
            kl = " ".join(f"{s}={100 * x:.0f}%" for s, x in (v["kl_share"] or {}).items() if x is not None)
            out.append(f"     {k:16} trunc {_f(100 * v['rollout_trunc'] if v['rollout_trunc'] is not None else None)} "
                       f"tok {_f(v['rollout_tokens'], 6, 0)} c {_f(100 * v['rollout_convention'] if v['rollout_convention'] is not None else None)} "
                       f"reward {_f(100 * v['rollout_reward'] if v['rollout_reward'] is not None else None)} by quarter [{q}]  {kl}")
    c = result["correlations_opd_tdef"]
    out += ["", f"5. across {c['runs']} OPD T-def runs: corr(d_acc, d_trunc) {_f(c['d_acc~d_trunc'], 6, 2)} · "
                f"corr(d_acc, d_tokens) {_f(c['d_acc~d_tokens'], 6, 2)} · corr(d_acc, d_acc|done) "
                f"{_f(c['d_acc~d_acc_untruncated'], 6, 2)}",
            "", f"6. examples from the worst unit ({result['worst_unit']})"]
    for e in result["examples"]:
        out += [f"   -- {e['task']} item {e['item']}: OPD truncated={e['opd_truncated']} tokens {e['opd_tokens']} "
                f"(start {e['start_tokens']})",
                "   OPD end:   " + json.dumps(e["opd_end"], ensure_ascii=False),
                "   start end: " + json.dumps(e["start_end"], ensure_ascii=False)]
    return "\n".join(out)


def write_diagnosis(ctx, out=None, workers=16):
    result = diagnose(ctx, workers)
    path = Path(out) if out else ctx.runs / "analysis" / "diagnose.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    return path, result
