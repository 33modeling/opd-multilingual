"""Post hoc OPD diagnostics. Read raw update fields before dropping sketches from the export."""
from __future__ import annotations

from itertools import combinations
import math
from statistics import fmean


ANCHORS = ("en", "es", "zh", "ja")
PREFIXES = ("", "matched-")
ARMS = tuple(prefix + lang for prefix in PREFIXES for lang in ANCHORS)
UPDATES = range(1, 33)
RATES = ("r", "english_r", "target_lid_r", "no_letters", "truncated")
LENGTHS = ("response_tokens", "prompt_tokens", "teacher_prompt_tokens", "loss_tokens", "loss_tokens_per_response")
FIELDS = (*RATES, *LENGTHS, "kl_mean", "loss_kl", "teacher_logprob_gap", "gradient_norm")
PREDICTORS = ("response_tokens", "kl_mean", "loss_kl", "gradient_norm", "english_r")


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _mean(xs):
    values = [x for x in xs if x is not None]
    return fmean(values) if values else None


def _measurement(row, field):
    """Within an update, give each measured response equal weight. Never reconstruct absent fields."""
    raw = row.get(field)
    values = raw if isinstance(raw, (list, tuple)) else [raw]
    if field in RATES:
        return _mean(x for x in values if _finite(x) and 0 <= x <= 1)
    if field in LENGTHS or field == "gradient_norm":
        return _mean(x for x in values if _finite(x) and x > 0)
    return _mean(x for x in values if _finite(x))


def _index(rows):
    seeds, batches, bengali = set(), {}, {}
    endpoints = {f"{arm}-32": arm for arm in ("en", "es", "matched-en", "matched-es")}
    for row in rows:
        arm, seed, step = row.get("arm"), row.get("seed"), row.get("update")
        if type(seed) is not int:
            continue
        if row.get("series") == "train_batch" and arm in ARMS:
            seeds.add(seed)
            if type(step) is not int or step not in UPDATES:
                continue
            key = arm, seed, step
            batches[key] = row if key not in batches and row.get("status") == "measured" else None
        elif row.get("series") == "endpoint" and arm in endpoints and row.get("unit") == "mgsm-bn":
            seeds.add(seed)
            key = endpoints[arm], seed
            r = row.get("r")
            valid = (row.get("status") == "measured" and row.get("scale", "percent") == "percent"
                     and _finite(r) and 0 <= r <= 100)
            bengali[key] = r if key not in bengali and valid else None
    return sorted(seeds), {k: row for k, row in batches.items() if row is not None}, bengali


def _training(arm, seeds, batches):
    by_seed = {}
    for seed in seeds:
        steps = {i: {f: _measurement(row, f) for f in FIELDS} for i in UPDATES
                 if (row := batches.get((arm, seed, i))) is not None}
        by_seed[str(seed)] = {
            "updates": len(steps),
            "mean": {f: _mean(s[f] for s in steps.values()) for f in FIELDS},
            "first": steps.get(1, dict.fromkeys(FIELDS)),
            "missing_updates": {f: len(UPDATES) - sum(s[f] is not None for s in steps.values()) for f in FIELDS},
        }
    return {"by_seed": by_seed,
            "mean": {f: _mean(s["mean"][f] for s in by_seed.values()) for f in FIELDS},
            "first": {f: _mean(s["first"][f] for s in by_seed.values()) for f in FIELDS},
            "missing_updates": {f: sum(s["missing_updates"][f] for s in by_seed.values()) for f in FIELDS}}


def _projection(row):
    """Return a reference to the original sketch, never a second copy of its 4096 coordinates."""
    layout, vector, norm = row.get("gradient_layout"), row.get("gradient_sketch"), row.get("gradient_norm")
    if (not isinstance(layout, str) or not layout or not _finite(norm) or norm <= 0
            or not isinstance(vector, (list, tuple)) or len(vector) != 4096 or not all(map(_finite, vector))):
        return None
    size = math.hypot(*vector)
    return (layout, vector, size) if size > 0 and math.isfinite(size) else None


def _same_item(a, b):
    return bool(a and b and a.get("item") not in (None, "") and a["item"] == b.get("item"))


def _cosine(x, y, nx, ny):
    # Normalizing each coordinate first avoids overflow in the dot product.
    value = math.fsum((a / nx) * (b / ny) for a, b in zip(x, y))
    return max(-1., min(value, 1.))


def _gradients(a, b, seeds, batches, projections):
    by_seed = {}
    for seed in seeds:
        angles = {}
        for step in UPDATES:
            left, right = (a, seed, step), (b, seed, step)
            x, y = projections.get(left), projections.get(right)
            if x and y and x[0] == y[0] and _same_item(batches[left], batches[right]):
                angles[step] = _cosine(x[1], y[1], x[2], y[2])
        by_seed[str(seed)] = {"mean": _mean(angles.values()), "first": angles.get(1),
                              "pairs": len(angles), "missing_updates": len(UPDATES) - len(angles)}
    return {"by_seed": by_seed, "mean": _mean(s["mean"] for s in by_seed.values()),
            "first": _mean(s["first"] for s in by_seed.values()),
            "missing_updates": sum(s["missing_updates"] for s in by_seed.values())}


def _pearson(pairs):
    if len(pairs) < 3:
        return None
    x, y = zip(*pairs)
    mx, my = fmean(x), fmean(y)
    dx, dy = [v - mx for v in x], [v - my for v in y]
    nx, ny = math.hypot(*dx), math.hypot(*dy)
    if min(x) == max(x) or min(y) == max(y) or not nx or not ny:
        return None
    return _cosine(dx, dy, nx, ny)


def _association(a, b, seeds, batches, bengali, training):
    """Compare the same 32 OPD problems for each predictor before relating it to the endpoint."""
    by_seed = {}
    for seed in seeds:
        x, y = bengali.get((a, seed)), bengali.get((b, seed))
        deltas = {"bengali_r_pp": x - y if x is not None and y is not None else None}
        same = all(_same_item(batches.get((a, seed, i)), batches.get((b, seed, i))) for i in UPDATES)
        left, right = (training[arm]["by_seed"][str(seed)] for arm in (a, b))
        for f in PREDICTORS:
            complete = same and not left["missing_updates"][f] and not right["missing_updates"][f]
            deltas[f] = left["mean"][f] - right["mean"][f] if complete else None
        by_seed[str(seed)] = deltas
    correlations = {}
    for f in PREDICTORS:
        pairs = [(d[f], d["bengali_r_pp"]) for d in by_seed.values()
                 if d[f] is not None and d["bengali_r_pp"] is not None]
        correlations[f] = {"pairs": len(pairs), "pearson": _pearson(pairs)}
    return {"by_seed": by_seed, "correlations": correlations}


def diagnostics(rows):
    """Summarize measured OPD training batches and same-seed Bengali endpoint differences."""
    seeds, batches, bengali = _index(rows)
    training = {arm: _training(arm, seeds, batches) for arm in ARMS}
    projections = {k: _projection(row) for k, row in batches.items()}
    gradients, associations = {}, {}
    for prefix in PREFIXES:
        for left, right in combinations(ANCHORS, 2):
            a, b = prefix + right, prefix + left
            gradients[f"{a} vs {b}"] = _gradients(a, b, seeds, batches, projections)
        a, b = prefix + "es", prefix + "en"
        associations[f"{a} minus {b}"] = _association(a, b, seeds, batches, bengali, training)
    return {"training": training, "gradient_cosine": gradients, "bengali_association": associations,
            "note": "Training rates are fractions. Average observed responses, then updates, then seeds. "
                    "First means update 1 only. Cosines use paired pre-clipping sketches. "
                    "Bengali r differences are held-out percentage points after 32 problems. "
                    "Descriptive Pearson correlations require all 32 paired updates and at least three seeds. "
                    "These associations do not establish causation."}
