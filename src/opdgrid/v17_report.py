"""Paired v17 analysis. Read only complete, aligned, response-level evidence. Never train."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .grid import Context, PAIR, build_queue, load_config, tag
from .records import read_rows
from .stats import holm, noninferiority, paired_t
from .util import read_json, read_jsonl, write_json
from .v17 import ARMS, experiment


def summarize(rows, unit, cap, items=250, samples=4):
    """Same response, not a product of rates. Equal-sized sets and full sample panels required."""
    keys, counts = set(), Counter()
    total = Counter()
    for row in rows:
        key = (row["set"], row["id"], row["sample"])
        if key in keys or row["sample"] not in range(samples) or row["unit"] != unit:
            raise ValueError(f"unpaired or duplicate row {key} for {unit}")
        if row["set"] not in ("msvamp", "mgsm") or not 0 <= row["tokens"] <= cap:
            raise ValueError("unexpected dataset or token count")
        keys.add(key)
        counts[key[:2]] += 1
        r = row["r"]
        if r is not None and not 0 <= r <= 1:
            raise ValueError("invalid language ratio")
        lang = r is not None and r >= 0.5
        if lang != row["language_match"]:
            raise ValueError("language flag disagrees with r")
        if any(row[f] not in (0, 1) for f in ("strict", "lenient", "format", "truncated")):
            raise ValueError("non-binary score")
        total.update(acc=row["lenient"], strict=row["strict"], format=row["format"], match=lang,
                     joint=lang and row["lenient"], strict_joint=lang and row["strict"],
                     delivered=lang and row["strict"] and not row["truncated"],
                     joint90=r is not None and r >= 0.9 and row["lenient"],
                     missing=r is None, truncated=row["truncated"], tokens=row["tokens"])
    if set(counts.values()) != {samples} or Counter(k[0] for k in counts) != {"mgsm": items, "msvamp": items}:
        raise ValueError("incomplete problem/sample panel")
    return keys, {k: v * (1 if k == "tokens" else 100) / len(keys) for k, v in total.items()}


def measure(ctx, addresses, by):
    reference, values, missing = {}, {}, []
    for key, name in addresses.items():
        _, _, _, _, unit, cap = key
        folder = ctx.runs / PAIR / name
        if ctx.complete(name) is None:
            missing.append(name)
            continue
        header = read_json(folder / "eval.json")
        adapter = by[name]["params"]["adapter"]
        source = ctx.complete(adapter)
        if (not source or not source.get("final_policy_hash") or header["task"] != name or header["unit"] != unit
                or header["max_new_tokens"] != cap or header["eval_seed"] != ctx.cfg["eval"]["eval_seed"]
                or header["adapter_task"] != adapter or header["policy_hash"] != source["final_policy_hash"]
                or header["samples"] != 4 or header.get("decoding")):
            raise ValueError(f"unmatched checkpoint or sampling settings for {name}")
        keys, values[key] = summarize(read_rows(folder / "eval.rows.jsonl.gz"), unit, cap)
        if keys != reference.setdefault(unit, keys):
            raise ValueError("different evaluation problems for " + name)
    return values, missing


def contrasts(cfg, values):
    """Per seed, weight students equally. Do not pool evaluation responses as independent replicates."""
    v = cfg["v17"]
    bn = "mgsm-bn"
    report = {}

    def test(family, label, terms, margin=None, alternative="greater"):
        deltas = []
        for seed in v["seeds"]:
            per_student = []
            for student in v["students"]:
                total = 0.
                for sign, unit, arm, target, cap, metric in terms:
                    row = values.get((student, seed, unit, arm, target, cap))
                    if row is None:
                        raise ValueError("missing paired cell for " + label)
                    total += sign * row[metric]
                per_student.append(total)
            deltas.append(mean(per_student))
        res = noninferiority(deltas, margin) if margin is not None else paired_t(deltas, alternative)
        report.setdefault(family, {})[label] = {k: res[k] for k in ("mean", "se", "values", "n", "p", "alternative")}
        report[family][label]["margin"] = margin

    def diff(unit, left, right, metric, cap=768, target=None):
        return [(sign, unit, arm, target or unit, cap, metric) for sign, arm in ((1, left), (-1, right))]

    for metric in ("strict_joint", "acc", "truncated"):
        a = diff(bn, "or", "ro", metric)
        b = diff(bn, "ro", "or", metric, 2048)
        test("order", "short-minus-long/" + metric, a + b, alternative="two-sided")
    if v.get("stage") == "order":
        return adjust(report)
    for metric in ("match", "joint"):
        test("warmup", "opd-minus-sft2/cap-interaction/" + metric,
             diff(bn, "or", "sft2-short", metric) + diff(bn, "sft2-long", "plain", metric),
             alternative="two-sided")
        for arm, other in (("or", "sft2-short"), ("plain", "sft2-long")):
            test("warmup", arm + "/change/" + metric,
                 diff(bn, arm, other, metric) + diff(bn, "sft2", "opd", metric))
    for unit in v["units"]:
        for ref in ARMS:
            if ref == "matched-time":
                continue
            for metric in ("acc", "joint", "strict_joint"):
                test("main", f"{unit}/{ref}/{metric}", diff(unit, "matched-time", ref, metric),
                     margin=1.0 if metric == "acc" else None)
        for metric in ("acc", "strict_joint"):
            test("long", f"{unit}/{metric}", diff(unit, "matched-time", "pooled-time", metric, 2048),
                 margin=1.0 if metric == "acc" else None)
    for metric in ("acc", "joint", "strict_joint"):
        direct = diff(bn, "direct-matched-time", "direct-pooled-time", metric)
        test("direct", "direct/" + metric, direct, margin=1.0 if metric == "acc" else None)
        test("direct", "timing-by-start/" + metric, direct + diff(bn, "pooled-time", "matched-time", metric),
             alternative="two-sided")
    for target in [*v["units"], v["transfer"]]:
        if target != bn:
            for metric in ("acc", "joint", "strict_joint"):
                test("transfer", f"{target}/{metric}", diff(bn, "matched-time", "plain", metric, target=target),
                     margin=1.0 if metric == "acc" else None)
    return adjust(report)


def adjust(report):
    for family in report.values():
        adjusted = holm({k: r["p"] for k, r in family.items()})
        for k, r in family.items():
            r["holm"] = adjusted.get(k)
    return report


def diagnostic(rows, rule, budget=512):
    """How often could the timing contrast change credit? Include discarded retry costs."""
    if rule not in ("matched-time", "pooled-time"):
        raise ValueError("need a timing arm")
    counts = Counter()
    for row in rows:
        tries = row["tries"]
        if not tries or row["reward"] != rule or row["responses"] != 4 * len(tries):
            raise ValueError("wrong training log or retry count")
        for j, attempt in enumerate(tries):
            c, l, t, a = [attempt[k] for k in ("strict_rewards", "language_ok", "early", "timing_adv")]
            tokens, cut = attempt["response_tokens"], attempt["truncated"]
            if (any(len(x) != 4 for x in (c, l, t, a, tokens, cut))
                    or any(x not in (0, 1) for x in [*c, *l, *t, *cut])
                    or any(not 0 <= n <= 2048 for n in tokens)
                    or t != [int(not stop and n <= 512) for stop, n in zip(cut, tokens)]
                    or any(not -0.31 <= x <= 0.31 or (x and not ok) for x, ok in zip(a, c))
                    or abs(sum(a)) > 1e-6):
                raise ValueError("inconsistent timing log")
            credit = sum(x for x, ok in zip(a, l) if ok)
            if rule == "matched-time" and abs(credit) > 1e-6:
                raise ValueError("timing credit leaked across language strata")
            counts.update(attempts=1, tokens=sum(tokens), truncated=sum(cut), strict=sum(c))
            if j != len(tries) - 1 or row["zero_advantage"]:
                continue
            passed = [i for i in range(4) if c[i]]
            mixed = len({l[i] for i in passed}) == 2
            eligible = mixed and len({t[i] for i in passed}) == 2
            counts.update(active=1, singleton=len(passed) == 1, mixed=mixed, eligible=eligible,
                          timing_active=any(a), language_credit=credit, abs_language_credit=abs(credit))
    if counts["attempts"] * 4 != budget:
        raise ValueError("incomplete response budget")
    n = counts["active"]
    return {**counts, "active": n, "eligible": counts["eligible"],
            "eligible_rate": counts["eligible"] / n if n else None,
            "no_contrast": not counts["eligible"]}


def analyze(ctx):
    base = [t for t in build_queue(ctx) if not t["block"].startswith("v17-")]
    tasks, addresses = experiment(ctx, base)
    by = {t["id"]: t for t in base + tasks}
    values, missing = measure(ctx, addresses, by)
    result = {"stage": ctx.cfg["v17"].get("stage", "full"),
              "expected": len(addresses), "available": len(values), "missing": missing,
              "status": "incomplete" if missing else "complete", "cells": [
                  {"student": tag(s), "seed": seed, "trained_on": u, "arm": a, "evaluated_on": t, "cap": c,
                   "source": addresses[key], **row}
                  for key, row in values.items() for s, seed, u, a, t, c in [key]]}
    result["training"] = {}
    for task in tasks:
        rule = task["params"].get("reward")
        if rule in ("matched-time", "pooled-time") and ctx.complete(task["id"]) is not None:
            path = ctx.runs / PAIR / task["id"] / "updates.jsonl"
            result["training"][task["id"]] = diagnostic(read_jsonl(path), rule)
    # Apply Holm only to whole families, never to a subset selected by run availability.
    if not missing:
        result["tests"] = contrasts(ctx.cfg, values)
    return result


ORDER_NAMES = {"or": "OPD then RLVR", "ro": "RLVR then OPD"}


def report(result):
    """Text of the report. Means are over student-seed cells; the tests pair within seed (two students averaged)."""
    out = ["== design v17 (order stage: do the two training orders differ in the same way when responses can finish): "
           "configs/prereg-v17-order.json" if result["stage"] == "order" else "== design v17 (full stage, not registered)",
           f"evaluations {result['available']} of {result['expected']}, status {result['status']}"]
    if result["stage"] != "order":
        return "\n".join(out + ["values: v17.json"])
    cells = result["cells"]
    for cap in (768, 2048):
        for arm in ("or", "ro"):
            rows = [c for c in cells if c["arm"] == arm and c["cap"] == cap]
            line = f"  {ORDER_NAMES[arm]:14s} {cap:4d} tokens  cells {len(rows):2d}/16"
            if rows:
                line += "  " + "  ".join(f"{k} {mean(c[k] for c in rows):.2f}"
                                         for k in ("acc", "strict_joint", "match", "truncated"))
            out.append(line)
    out.append("  (percent; acc = last number correct, strict_joint = correct on the answer line and explanation in "
               "Bengali script, match = explanation in Bengali script, truncated = cut at the limit)")
    tests = result.get("tests")
    if not tests:
        return "\n".join(out + [f"tests wait for {len(result['missing'])} evaluations (no partial test)"])
    out.append("family order (Holm 3; two-sided paired t over 8 seeds): [OPD then RLVR - RLVR then OPD] at 768 minus the "
               "same at 2048 tokens")
    for name, t in tests["order"].items():
        p, h = t["p"], t["holm"]
        verdict = ("no verdict (p undefined)" if h is None else
                   "the difference between the orders changes with the limit" if h < 0.05 else
                   "no change shown (this does not show that the orders differ equally)")
        num = lambda x: "n/a" if x is None else f"{x:.4f}"    # noqa: E731
        out.append(f"  {name.split('/')[1]}: mean {t['mean']:+.2f} pp se {t['se']:.2f} seeds {t['n']} "
                   f"p {num(p)} Holm {num(h)} -> {verdict}")
    return "\n".join(out)


def write_v17(ctx, path=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v17.json"
    result = analyze(ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    ctx = Context(load_config(args.config), root=args.root)
    if args.plan:
        tasks = build_queue(ctx)
        summary = Counter(t["block"] for t in tasks if t["block"].startswith("v17-"))
        if not summary:
            parser.error("include configs/v17.json")
        print(json.dumps(summary, sort_keys=True))
    else:
        print(json.dumps(analyze(ctx), allow_nan=False))


if __name__ == "__main__":
    main()
