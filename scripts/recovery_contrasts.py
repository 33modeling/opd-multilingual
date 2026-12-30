"""Table 3 exploratory accuracy check and planned paired recovery analysis.

All differences are percentage points. One observation per seed within size.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import fmean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opdgrid.stats import noninferiority, t_ppf

MARGIN = 1.0


def contrast(differences, margin=0.0):
    """One-sided H0: mean <= -margin. Exact test assumes symmetric seed errors."""
    n = len(differences)
    if not 2 <= n <= 16 or not all(math.isfinite(x) and -100 <= x <= 100 for x in differences):
        raise ValueError("need 2 to 16 finite paired differences in percentage points")
    test = noninferiority(differences, margin)
    mean, se = test["mean"], test["se"]
    lo = mean - t_ppf(.95, n - 1) * se
    half = t_ppf(.975, n - 1) * se
    shifted = [d + margin for d in differences]
    observed = math.fsum(shifted)
    count = sum(math.fsum(s * v for s, v in zip(signs, shifted)) >= observed - 1e-12
                for signs in itertools.product((-1, 1), repeat=n))
    return dict(n=n, mean_pp=mean, ci95=[mean - half, mean + half],
                lower95=lo, margin_pp=margin, p_t=test["p"], p_flip=count / (2 ** n),
                p_max=max(test["p"], count / (2 ** n)), values_pp=differences)


def table3(audit):
    """OPD vs its own pre-intervention checkpoint. Keep the 7-pair control separate."""
    results = {}
    for size in ("0.6b", "4b"):
        rows = [r for r in audit["runs"] if r["size"] == size]
        if sorted(r["seed"] for r in rows) != [87, 97, 117, 127]:
            raise ValueError("unexpected Table 3 seeds")
        diffs = {}
        for row in rows:
            pts = row["rl>rkl"].get("points", {})
            a, b = [pts.get(k, {}).get("S") for k in ("0", "25")]
            if a is not None and b is not None:
                diffs[row["seed"]] = b - a
        results[size] = dict(delta_S=diffs, test=contrast(list(diffs.values()), MARGIN)
                             if len(diffs) == 4 else None)
    return dict(analysis="exploratory", by_size=results)


def decompose(a0, a1, j0, j1):
    """Displayed or unrounded percentages in, additive components in points out."""
    if not (0 <= j0 <= a0 <= 100 and 0 <= j1 <= a1 <= 100):
        raise ValueError("joint successes must be a subset of correct answers")
    if not a0 or not a1:
        return None
    before, after = j0 / a0, j1 / a1
    return {"C0": before * 100, "C1": after * 100,
            "accuracy_term": before * (a1 - a0), "language_term": a1 * (after - before)}


def table2(records):
    """Use endpoints in v33-records.jsonl. Its 'joint' is the complete strict outcome."""
    units = ["mgsm-" + code for code in ("en", "es", "zh", "bn", "de", "fr", "ja", "th")]
    seeds = list(range(581, 652, 10))
    index = {}
    for row in records:
        if row["series"] != "endpoint" or row["student"] != "Qwen/Qwen3-1.7B":
            continue
        key = row["unit"], row["seed"], row["arm"]
        if (key in index or row["status"] != "measured" or row["scale"] != "percent"
                or row["responses"] != 800 or not row["rows_sha256"] or row["numeric_joint"] != row["j50"]
                or any(not 0 <= row[k] <= 100 for k in ("r", "joint", "acc", "j50"))):
            raise ValueError("invalid endpoint")
        index[key] = row
    if set(index) != set(itertools.product(units, seeds, ("sft", "rl"))):
        raise ValueError("incomplete paired evaluations")
    result = {}
    for u in units:
        values = []
        for seed in seeds:
            a, b = (index[u, seed, k] for k in ("sft", "rl"))
            pieces = decompose(a["acc"], b["acc"], a["j50"], b["j50"])
            values.append(dict(A=b["acc"] - a["acc"], r=b["r"] - a["r"],
                               J=b["j50"] - a["j50"], J_strict=b["joint"] - a["joint"],
                               **{k: pieces[k] if pieces else None for k in ("accuracy_term", "language_term")}))
        result[u] = values
    def mean(xs):
        return fmean(xs) if None not in xs else None
    result["non_english"] = [{k: mean([result[u][i][k] for u in units[1:]]) for k in result[units[0]][i]}
                             for i in range(len(seeds))]
    def describe(xs):
        if None in xs:
            return None
        stats = contrast(xs)
        return {k: stats[k] for k in ("values_pp", "mean_pp", "ci95")}
    return {"seeds": seeds, "changes": {u: {k: describe([v[k] for v in vs]) for k in vs[0]}
                                         for u, vs in result.items()}}


def bootstrap(items, expected):
    """Sensitivity only. Count successes per source over four responses, then
    resample seeds and original questions, preserving 100 items per benchmark.
    The same draws apply to each arm through the paired differences.
    """
    import numpy as np
    keys = [f"{part}:{i}" for part in ("mgsm", "msvamp") for i in range(100)]
    if len(items) != 8 or any(set(row) != set(keys) for row in items):
        raise ValueError("expected eight aligned sets of 200 source items")
    x = np.asarray([[row[k] for k in keys] for row in items])
    if x.dtype.kind not in "iu" or np.any((x < -4) | (x > 4)):
        raise ValueError("expected differences of four binary outcomes")
    if not np.allclose(x.mean(axis=1) * 25, expected, atol=1e-8, rtol=0):
        raise ValueError("item and seed contrasts disagree")
    rng = np.random.default_rng(20261231)
    means = []
    for _ in range(100):
        seeds = rng.integers(0, 8, (100, 8))
        cols = rng.integers(0, 100, (100, 200))
        cols[:, 100:] += 100
        means.extend(x[seeds[:, :, None], cols[:, None, :]].mean(axis=(1, 2)) * 25)
    return np.quantile(means, [.025, .975]).tolist()


def primary(rows, design):
    """Planned E1. Accept only the complete, matched Bengali panel of seed means."""
    seeds = list(range(581, 652, 10))
    if design["parents_verified"] is not True:
        raise ValueError("parent verification required")
    if sorted(row["seed"] for row in rows) != seeds:
        raise ValueError("E1 requires eight unique reference seeds")
    values = {k: [] for k in ("strict_joint_vs_sft", "S_vs_parent", "S_vs_sft", "r_vs_initial")}
    for row in sorted(rows, key=lambda row: row["seed"]):
        initial, parent, sft, opd = [row[k] for k in ("initial", "rl", "e1_sft", "e1_opd")]
        plan = design["seed_plans"][str(row["seed"])]
        if (parent["checkpoint"] != plan["parent"] or initial["checkpoint"] != plan["reference"]
                or parent["adapter_sha256"] != plan["parent_hash"]
                or initial["adapter_sha256"] != plan["reference_hash"]
                or parent["eval_sha256"] != design["evaluation"]["items_sha256"]["mgsm-bn"]
                or sft["order"] != plan["orders"]["e1_sft"] or opd["order"] != plan["orders"]["e1_opd"]
                or row["unit"] != "mgsm-bn" or not parent["checkpoint"] or not sft["order"]
                or not (opd["parent"] == sft["parent"] == parent["checkpoint"])
                or opd["order"] != sft["order"] or len(set(opd["order"])) != 25
                or len(opd["order"]) != 25 or not parent["eval_sha256"]):
            raise ValueError("unmatched E1 source, order or unit")
        for arm in (initial, parent, sft, opd):
            if (arm["eval_sha256"] != parent["eval_sha256"] or arm["responses"] != 800
                    or any(type(arm[k]) not in (int, float) or not 0 <= arm[k] <= 100
                           for k in ("S", "J_strict", "r")) or arm["J_strict"] > arm["S"]):
                raise ValueError("invalid evaluation or metric")
        values["strict_joint_vs_sft"].append(opd["J_strict"] - sft["J_strict"])
        values["S_vs_parent"].append(opd["S"] - parent["S"])
        values["S_vs_sft"].append(opd["S"] - sft["S"])
        values["r_vs_initial"].append(opd["r"] - initial["r"])
    results = {k: contrast(v, MARGIN if k == "S_vs_parent" else 0.) for k, v in values.items()}
    for key in ("strict_joint_vs_sft", "S_vs_parent"):
        items = [r.get("item_diffs", {}).get(key) for r in sorted(rows, key=lambda r: r["seed"])]
        if any(x is not None for x in items) and any(x is None for x in items):
            raise ValueError("incomplete bootstrap panel")
        results[key]["bootstrap_ci95"] = bootstrap(items, values[key]) if items[0] is not None else None
    j, s = results["strict_joint_vs_sft"], results["S_vs_parent"]
    return dict(seeds=seeds, contrasts=results, both_criteria_met=(
        j["ci95"][0] > 0 and s["lower95"] > -MARGIN and s["p_max"] < .05))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["table2", "table3", "e1"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--design", type=Path, help="frozen manifest with verified parent hashes")
    args = parser.parse_args()
    if args.analysis == "e1" and not args.design:
        parser.error("e1 requires --design")
    if args.analysis == "table2":
        with args.input.open() as stream:
            print(json.dumps(table2(json.loads(line) for line in stream), indent=2, allow_nan=False))
        sys.exit(0)
    data = json.loads(args.input.read_text())
    result = table3(data) if args.analysis == "table3" else primary(data, json.loads(args.design.read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
