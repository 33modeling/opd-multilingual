"""Paired SFT and RLVR evaluations with and without a language instruction."""
from pathlib import Path

from . import v27
from .grid import max_new, tag, task
from .util import read_jsonl, write_json, write_jsonl

ARMS = ("sft_default", "sft_prompt", "rl_default", "rl_prompt")
METRICS = ("r", "match", "strict_acc", "acc", "joint", "truncated", "no_letters", "target_lid_r", "english_r")


def cells(cfg):
    languages = cfg["v29"]["languages"]
    if (len(set(languages)) != 2 or len(languages) != 2 or
            not set(languages) <= set(cfg.get("v27", {}).get("languages", []))):
        raise ValueError("v29 needs two distinct v27 languages")
    for c in v27.cells(cfg):
        if c["unit"] in languages:
            yield dict(c, explicit=f"v29/prompt/{c['suffix']}")


def experiment(ctx, existing):
    """Reuse three evaluations per seed. The fourth needs just the original SFT adapter."""
    by = {t["id"]: t for t in existing}
    out = []
    for c in cells(ctx.cfg):
        for key, source in (("before", "handoff"), ("after", "rl"), ("prompt", "rl")):
            entry = by.get(c[key], {})
            p = entry.get("params", {})
            if (entry.get("kind") != "eval" or c[source] not in by or p.get("adapter") != c[source]
                    or p.get("unit") != c["unit"] or p.get("student") != c["student"]
                    or p.get("samples") != ctx.cfg["eval"]["samples"] or not p.get("language")
                    or p.get("prompt_line") != ("control_language" if key == "prompt" else None)):
                raise ValueError(f"v29 missing or mismatched control {c[key]}")
        template = by[c["prompt"]]
        out.append(task(c["explicit"], "v29-prompt", "eval", [c["handoff"]], template["hours"],
                        **dict(template["params"], adapter=c["handoff"])))
    return out


def collect(ctx, *, audit):
    rows, problems = [], []
    for c in cells(ctx.cfg):
        settings = (("before", "handoff"), ("explicit", "handoff"), ("after", "rl"), ("prompt", "rl"))
        for arm, (key, source) in zip(ARMS, settings):
            adapter, unit, ev = c[source], c["unit"], c[key]
            policy = (ctx.complete(adapter) or {}).get("final_policy_hash")
            prompt = arm.endswith("_prompt")
            row = dict(series="heldout_eval", student=tag(c["student"]), seed=c["seed"], unit=unit, arm=arm,
                       evaluation=ev, adapter=adapter, policy_hash=policy, status="missing",
                       eval_seed=ctx.cfg["eval"]["eval_seed"], samples=ctx.cfg["eval"]["samples"],
                       max_new_tokens=max_new(ctx.cfg, "eval", unit), prompt_line="control_language" if prompt else None)
            try:
                metrics = v27.point(ctx, unit, ev, adapter, policy, prompt=prompt, audit=audit)
                if metrics is not None:
                    row.update(metrics, status="measured", rows_sha256=ctx.complete(ev)["rows_sha256"])
            except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
                row["status"] = "invalid"
                problems.append(f"{ev}: {exc}")
            rows.append(row)
    return rows, problems


def records(ctx, path=None):
    path = Path(path) if path else ctx.runs / "analysis" / "v29-records.jsonl"
    rows, problems = collect(ctx, audit=True)
    write_jsonl(path, rows)
    if read_jsonl(path) != rows:
        problems.append("v29 exported rows do not match the audited evaluations")
    added = [r for r in rows if r["arm"] == "sft_prompt"]
    done = sum(r["status"] == "measured" for r in added)
    return path, rows, dict(file=str(path), ok=not problems, problems=problems, runs=len(added),
                            finished=done, missing=len(added)-done, total_evaluations=len(rows),
                            missing_controls=sum(r["arm"] != "sft_prompt" and r["status"] != "measured" for r in rows))


def summarize(cfg, rows):
    """Compute both changes on the same seeds. Language contrasts pair the same seed again."""
    a, b = cfg["v29"]["languages"]
    seeds = cfg["v27"]["seeds"]
    paired = {}
    for row in rows:
        key = (row["student"], row["unit"], row["seed"], row["arm"])
        if key in paired:
            raise ValueError(f"duplicate v29 row {key}")
        paired[key] = row
    results = {}
    for student in cfg["v27"]["students"]:
        s = tag(student)
        result = results[s] = {}
        for metric in METRICS:
            contrasts = {}
            values = result[metric] = {}
            for u in (a, b):
                by_seed = {}
                for seed in seeds:
                    quartet = [paired.get((s, u, seed, arm), {}) for arm in ARMS]
                    if not all(r.get("status") == "measured" and r.get(metric) is not None for r in quartet):
                        continue
                    x, y, z, w = [r[metric] for r in quartet]
                    by_seed[seed] = dict(zip(ARMS, (x, y, z, w)), default_change=z-x, prompt_change=w-y,
                                         attenuation=(w-y)-(z-x))
                contrasts[u] = {seed: data["attenuation"] for seed, data in by_seed.items()}
                values[u] = {k: v27.paired([p[k] for p in by_seed.values()])
                             for k in (*ARMS, "default_change", "prompt_change", "attenuation")}
            values["attenuation_difference"] = v27.paired(
                [contrasts[a][i]-contrasts[b][i] for i in seeds if i in contrasts[a] and i in contrasts[b]])
    return dict(measured=results, languages=[a, b], seeds_per_group=len(seeds))


def analyze(ctx):
    """Recompute from rows for the corrected scorers, whose checksums differ by construction."""
    rows, problems = collect(ctx, audit=False)
    if problems:
        raise ValueError(problems[0])
    return summarize(ctx.cfg, rows)


def write_v29(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v29.json"
    _, rows, check = records(ctx)
    result = summarize(ctx.cfg, rows)
    result["records"] = check
    write_json(out, result)
    return out, result


def report(result):
    def fmt(value):
        return "?" if value is None else f"{value:.2f}"
    a, b = result["languages"]
    lines = ["== design v29 (question language before and after RLVR, descriptive paired seed means)",
             "  Default SFT -> RLVR | instructed SFT -> RLVR (%) | change difference in points (95% CI)"]
    if not result["records"]["ok"]:
        return lines[0] + "\n  Invalid records. Check the v29 export."
    for s, metrics in result["measured"].items():
        for name in ("r", "joint", "strict_acc"):
            item = metrics[name]
            for u in (a, b):
                v = item[u]
                diff = v["attenuation"]
                lo, hi = diff["ci95"] or (None, None)
                x, y, z, w = [fmt(v[k]["mean"]) for k in ARMS]
                lines.append(f"  {s} {u} {name} {x} -> {z} | {y} -> {w} | {fmt(diff['mean'])} "
                             f"[{fmt(lo)}, {fmt(hi)}] pairs {diff['pairs']}/{result['seeds_per_group']}")
            diff = item["attenuation_difference"]
            lines.append(f"  {s} {name} {a} minus {b} {fmt(diff['mean'])} points, "
                         f"pairs {diff['pairs']}/{result['seeds_per_group']}")
    return "\n".join(lines)
