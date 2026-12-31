"""Replicate the first 25 Bengali OPD updates in Figure 1B and evaluate after every problem."""
from pathlib import Path
from statistics import fmean

from .grid import PAIR, build_plan, build_queue, eval_hours, tag, task
from .util import read_json, read_jsonl, write_json, write_jsonl
from .v28 import _audit_evaluation
from .v36 import _training


def experiment(ctx, existing):
    cfg = ctx.cfg
    v = cfg["v38"]
    n, unit, limit, samples = v["updates"], v["unit"], v["items"], v["samples"]
    tr, ref = cfg["train"]["opd"], cfg["v12"]["relay"]
    if (not 0 < n <= tr["updates"] or tr["samples"] != 4 or samples != 4 or
            cfg["eval"]["eval_seed"] != v["eval_seed"] or limit < 1):
        raise ValueError("v38: wrong evaluation or training budget")
    by = {t["id"]: t for t in existing}
    jobs, seen = [], set()
    for original in existing:
        p = original["params"]
        if (original["block"] != "v12-relay" or original["kind"] != "train" or p["unit"] != unit
                or p.get("relay") != {"stage": 2, "first": "rl", "second": "rkl_sample"}):
            continue
        src = original["id"]
        q = by[src + "/curve"]["params"]
        s, seed = p["student"], p["seed"]
        name = f"v38/opd/{tag(s)}/{unit}/s{seed}"
        if ((s, seed) in seen or name in by or name + "/curve" in by or p["start"] not in by or
                (p["plan"], p["condition"], p["objective"], p["cycle_offset"]) != ("opd", "T-def", "rkl_sample", 1)
                or (q["adapter"], q["samples"], q["limit"], q["language"], q.get("split")) !=
                (src, samples, limit, True, None)):
            raise ValueError("v38: incompatible source " + src)
        seen.add((s, seed))
        train = dict(p, updates=n, rollout_budget=n*4, record_cost=True, snapshot_every=1, v38_source=src)
        jobs.append(task(name, "v38-opd", "train", [p["start"]], original["hours"] * n / tr["updates"],
                         original["gpus"], **train))
        jobs.append(task(name + "/curve", "v38-curve", "eval", [name],
                         (n+1) * eval_hours(cfg, s, unit, samples, limit), **dict(q, adapter=name)))
    if not jobs or seen != {(s, k) for s in ref["students"] for k in ref["seeds"]}:
        raise ValueError("v38: incomplete v12 source cohort")
    return jobs


def _reference(ctx, src, k, measured):
    """Read historical endpoints separately. A matching aggregate alone cannot verify a trajectory."""
    old = ctx.complete(src + "/curve")
    point = ((old or {}).get("points") or {}).get(str(k))
    if not point:
        return {"status": "missing"}
    r = (point.get("language") or {}).get("r")
    history = ctx.complete(src) or {}
    policy = (history.get("start_policy_hash") if k == 0 else
              history.get("update_snapshots", {}).get(str(k), {}).get("policy_hash"))
    return {"status": "available", "r": None if r is None else 100*r, "policy_hash": policy,
            "rows_sha256": point.get("rows_sha256"),
            "policy_match": None if not policy else policy == measured["policy_hash"],
            "delta_pp": None if r is None or measured["r"] is None else measured["r"] - 100*r}


def records(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v38-records.jsonl"
    by = {t["id"]: t for t in build_queue(ctx)}
    runs = [t for t in by.values() if t["block"] == "v38-opd"]
    n = ctx.cfg["v38"]["updates"]
    missing, finished, errors, rows = 0, 0, [], []
    for t in runs:
        p, run = t["params"], t["id"]
        src, ev = p["v38_source"], run + "/curve"
        base = dict(run=run, source=p["start"], original=src, model=p["student"], seed=p["seed"], unit=p["unit"])
        train = dict(base, series="train_batch", scale="fraction")
        held = dict(base, series="heldout_eval", scale="percent", evaluation=ev)
        done, curve = ctx.complete(run), ctx.complete(ev)
        try:
            if not done:
                if curve:
                    raise ValueError("curve without training")
                rows.append(dict(train, status="missing"))
            else:
                planned = build_plan(ctx, by[src])["steps"][:n]
                if (read_json(ctx.runs / PAIR / run / "plan.json")["steps"] != planned or
                        len({step["item"] for step in planned}) != n):
                    raise ValueError("wrong v12 problem order")
                rows.extend(_training(ctx, t, done, train))
            if not curve:
                rows.append(dict(held, status="missing"))
                missing += 1
                continue
            if (set(curve["points"]) != set(map(str, range(n+1))) or
                    (curve["items"], curve["samples"]) != (ctx.cfg["v38"]["items"], 4)):
                raise ValueError("incomplete held-out curve")
            points = []
            for k in range(n+1):
                pt = dict(held, update=k, status="measured", **_audit_evaluation(ctx, by[ev], step=k))
                r = curve["points"][str(k)]["language"]["r"]
                if (r is None) != (pt["r"] is None) or (r is not None and abs(100*r - pt["r"]) > 1e-7):
                    raise ValueError(f"inconsistent Bengali score at {k}")
                if k in (0, n):
                    pt["reference"] = _reference(ctx, src, k, pt)
                points.append(pt)
            rows.extend(points)
            finished += 1
        except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, EOFError) as exc:
            errors.append(f"{run}: {exc}")
            rows.append(dict(held, status="invalid", error=str(exc)))
    write_jsonl(path, rows)
    if read_jsonl(path) != rows:
        raise ValueError("v38: record export mismatch")
    return path, rows, {"file": str(path), "runs": len(runs), "finished": finished, "missing": missing,
                        "invalid": len(errors), "problems": errors, "ok": not errors}


def write_v38(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v38.json"
    _, rows, check = records(ctx)
    held = [r for r in rows if r["series"] == "heldout_eval" and r["status"] == "measured"]
    points = []
    for k in range(ctx.cfg["v38"]["updates"] + 1):
        pts = [r for r in held if r["update"] == k]
        point = {"update": k, "runs": len(pts)}
        for f in ("r", "acc", "strict_acc", "numeric_joint"):
            xs = [r[f] for r in pts if r[f] is not None]
            point[f] = fmean(xs) if len(xs) == check["runs"] and xs else None
        points.append(point)
    result = {"records": check, "measured": points, "references": [
        {k: r[k] for k in ("run", "update", "reference")} for r in held if "reference" in r]}
    write_json(path, result)
    return path, result


def report(result):
    check = result["records"]
    header = f"== design v38 (Bengali OPD replication, {check['finished']}/{check['runs']} complete curves)"
    lines = [header, "Held-out means (%) over the full cohort only. Historical values excluded."]
    for p in result["measured"]:
        if p["r"] is not None:
            lines.append(f"  {p['update']} problems -> r {p['r']:.2f}  acc {p['acc']:.2f}  strict {p['strict_acc']:.2f}")
    refs = [x["reference"] for x in result["references"]]
    lines.append(f"Historical policy checks: {sum(r.get('policy_match') is True for r in refs)} matched, "
                 f"{sum(r.get('policy_match') is False for r in refs)} differed, "
                 f"{2*check['runs']-sum(r.get('policy_match') is not None for r in refs)} unavailable")
    return "\n".join(lines)
