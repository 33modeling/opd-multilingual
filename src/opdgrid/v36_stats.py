"""Post hoc opd-v36 comparisons in percentage points, paired by training seed."""
from __future__ import annotations

from itertools import product
import math
from statistics import fmean, stdev

FIELDS = ("r", "acc", "numeric_joint")
ANCHORS = ("en", "es", "zh", "ja")
COMMON = ("mgsm-de", "mgsm-fr", "mgsm-th", "mgsm-bn")
UNEXPOSED = (*COMMON, "mgsm-zh", "mgsm-ja")
FAMILY = tuple((name, scope) for name in ("es-32 minus en-32", "matched-es-32 minus matched-en-32",
                                         "resume-es-100 minus resume-en-100")
               for scope in ("mgsm-bn", "common4"))
# Student t quantiles at .975, indexed by df. The design has at most eight paired seeds.
T975 = (None, 12.7062047362, 4.3026527297, 3.1824463053, 2.7764451052,
        2.5705818356, 2.4469118511, 2.3646242516)


def _comparisons():
    """Yield the two arms and whether the six-language Spanish/English average applies."""
    yield "rl", "sft", False
    for lang in ANCHORS:
        for n in (8, 32):
            arm = f"{lang}-{n}"
            yield arm, "rl", False
            yield f"matched-{arm}", "rl", False
            yield f"matched-{arm}", arm, False
            if lang != "en":
                for prefix in ("", "matched-"):
                    yield prefix + arm, f"{prefix}en-{n}", lang == "es"
    for step in (25, 50, 75, 100):
        yield f"resume-rl-{step}", "rl", False
        for lang in ANCHORS:
            arm = f"resume-{lang}-{step}"
            yield arm, "rl", False
            yield arm, f"matched-{lang}-32", False
            yield arm, f"resume-rl-{step}", False
            if lang != "en":
                yield arm, f"resume-en-{step}", lang == "es"


def _endpoints(rows, arms, seeds, units):
    """Reject the entire cell on duplication, independent of arrival order."""
    values, seen, problems = {}, set(), []
    for row in rows:
        if row.get("series") != "endpoint" or row.get("arm") not in arms:
            continue
        arm, unit, seed = row["arm"], row.get("unit"), row.get("seed")
        key = arm, unit, seed
        if type(seed) is not int or seed not in seeds or unit not in units:
            problems.append(f"unexpected unit or seed {key}")
            continue
        if key in seen:
            problems.append(f"duplicate endpoint {key}")
            values.pop(key, None)
            continue
        seen.add(key)
        if row.get("status") == "missing":
            continue
        if (row.get("status") != "measured" or row.get("scale", "percent") != "percent"
                or any(type(row.get(f)) not in (int, float) or not 0 <= row[f] <= 100 for f in FIELDS)
                or row["numeric_joint"] > row["acc"]):
            problems.append(f"invalid endpoint {key}")
            continue
        values[key] = row
    return values, problems


def _paired(by_seed):
    xs = list(by_seed.values())
    n = len(xs)
    mean = fmean(xs) if n else None
    ci = p = None
    if n >= 2:
        half = T975[n - 1] * stdev(xs) / math.sqrt(n)
        ci = [mean - half, mean + half]
    if n:
        # The denominator is constant over sign assignments. Include ties despite roundoff.
        threshold = abs(math.fsum(xs)) - 1e-12
        hits = sum(abs(math.fsum(signed)) >= threshold for signed in product(*[(x, -x) for x in xs]))
        p = hits / (2 ** n)
    return {"pairs": n, "by_seed": by_seed, "mean": mean, "ci95": ci, "p_signflip": p, "p_holm": None}


def summarize(rows, seeds, units):
    """Use only measured endpoints. Each language in a within-seed average has equal weight."""
    seeds, units = list(seeds), list(units)
    if not 1 <= len(seeds) <= 8 or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("opd-v36 requires one to eight distinct integer seeds")
    if (not units or any(not isinstance(u, str) or not u.startswith("mgsm-") for u in units)
            or len(set(units)) != len(units)):
        raise ValueError("opd-v36 requires distinct MGSM languages")
    scopes = {u: [u] for u in units}
    scopes.update(common4=list(COMMON), unexposed6=list(UNEXPOSED))
    comparisons = list(_comparisons())
    arms = sorted({arm for a, b, _ in comparisons for arm in (a, b)})
    english_spanish = {arm for a, b, use_six in comparisons if use_six for arm in (a, b)}
    values, problems = _endpoints(rows, arms, seeds, units)
    scores, levels = {}, {}
    for arm in arms:
        levels[arm] = {}
        for scope, languages in scopes.items():
            if scope == "unexposed6" and arm not in english_spanish:
                continue
            points = {}
            for seed in seeds:
                cells = [values.get((arm, u, seed)) for u in languages]
                if all(cells):
                    points[seed] = {f: fmean(c[f] for c in cells) for f in FIELDS}
            scores[arm, scope] = points
            levels[arm][scope] = {"seeds": len(points), **{
                f: fmean(p[f] for p in points.values()) if points else None for f in FIELDS}}

    differences = {}
    for a, b, spanish_english in comparisons:
        contrast = differences[f"{a} minus {b}"] = {}
        for scope in scopes:
            if scope == "unexposed6" and not spanish_english:
                continue
            left, right = scores[a, scope], scores[b, scope]
            paired = [s for s in seeds if s in left and s in right]
            contrast[scope] = {f: _paired({str(s): left[s][f] - right[s][f] for s in paired}) for f in FIELDS}

    tests = [differences[name][scope]["r"] for name, scope in FAMILY if scope in scopes]
    complete = len(tests) == len(FAMILY) and all(t["pairs"] == 8 for t in tests)
    if complete:
        adjusted = 0.
        for i, t in enumerate(sorted(tests, key=lambda x: x["p_signflip"])):
            adjusted = max(adjusted, min(1., (len(tests) - i) * t["p_signflip"]))
            t["p_holm"] = adjusted
    family = {"tests": [{"contrast": name, "scope": scope, "metric": "r"} for name, scope in FAMILY],
              "complete": complete}
    return {"expected": len(seeds), "seeds": seeds, "scopes": scopes, "levels": levels,
            "differences": differences, "family": family, "problems": problems,
            "note": "Post hoc exploration. Paired t intervals and two-sided exact seed sign flips. "
                    "Holm over six r comparisons only with all eight seeds. No confirmatory inference."}


def summary_lines(result):
    """Compact report of the six post hoc tests. The full comparisons stay in the JSON."""
    def show(x):
        return "-" if x is None else f"{x:.4f}"

    family = result["family"]
    lines = ["Post hoc exploration, paired differences in pp. common4 = de/fr/th/bn. "
             "Holm over six two-sided exact sign-flip tests " + ("complete" if family["complete"] else "pending")]
    if result["problems"]:
        lines.append(f"WARNING excluded endpoints, {len(result['problems'])} problems")
    for test in family["tests"]:
        name, scope = test["contrast"], test["scope"]
        metrics = result["differences"][name].get(scope)
        if not metrics or not metrics["r"]["pairs"]:
            continue
        r = metrics["r"]
        ci = r["ci95"]
        interval = f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "-"
        lines.append(f"  {name} {scope}  r {r['mean']:+.2f} 95% t CI {interval}  "
                     f"acc {metrics['acc']['mean']:+.2f}  joint {metrics['numeric_joint']['mean']:+.2f}  "
                     f"pairs {r['pairs']}/{result['expected']}  r p {show(r['p_signflip'])}  Holm {show(r['p_holm'])}")
    return lines
