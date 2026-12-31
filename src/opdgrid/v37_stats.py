"""Compare anchors within a student, target, OPD budget and matched set of seeds."""
from statistics import fmean

from . import v34
from .stats import holm
from .v36_stats import FIELDS, _paired


def _index(rows):
    values = {}
    for row in rows:
        if row["series"] != "endpoint" or row["status"] != "measured":
            continue
        key = (row["model"], row["unit"], row["update"], row["arm"], row["seed"])
        if key in values or row["scale"] != "percent" or any(
                row[f] is not None and not 0 <= row[f] <= 100 for f in FIELDS):
            raise ValueError(f"v37: duplicate or invalid endpoint {key}")
        values[key] = row
    return values


def _target(data, model, unit, k, seeds, anchors, own, final, alpha):
    def get(arm, seed):
        step = 0 if arm in ("sft", "rl") else k
        return data.get((model, unit, step, arm, seed))

    def valid(arm, seed):
        row = get(arm, seed)
        return row and all(row[f] is not None for f in FIELDS)

    direct = "direct-" + unit
    arms = ["sft", "rl", *anchors, direct, "anchors", "all"]
    common = [s for s in seeds if all(valid(a, s) for a in [*anchors, "rl"])]
    result = {"own": own, "expected": len(seeds), "seeds": common, "leader": [],
              "rank": {}, "levels": {}, "contrasts": {}, "superior": None}
    if not common:
        return result

    def compare(a, b, selected):
        return {f: _paired({str(s): get(a, s)[f] - get(b, s)[f] for s in selected}) for f in FIELDS}

    for a in arms:
        matched = [s for s in common if valid(a, s)]
        if not matched:
            continue
        result["levels"][a] = {f: fmean(get(a, s)[f] for s in matched) for f in FIELDS}
        result["levels"][a]["gain"] = compare(a, "rl", matched)
        if a != own:
            result["contrasts"][a] = compare(own, a, matched)
    if not final or len(common) != len(seeds):
        return result
    scores = {a: result["levels"][a]["r"] for a in anchors}
    ranks = {a: 1 + sum(x > value + 1e-10 for x in scores.values()) for a, value in scores.items()}
    result["rank"] = ranks
    result["leader"] = [a for a in anchors if ranks[a] == 1]
    rivals = {a: result["contrasts"][a]["r"] for a in anchors if a != own}
    for a, p in holm({a: c["p_signflip"] for a, c in rivals.items()}).items():
        rivals[a]["p_holm"] = p
    result["superior"] = (result["leader"] == [own] and
                          all(c["p_holm"] < alpha and c["mean"] > 0 for c in rivals.values()))
    return result


def summarize(cfg, rows):
    spec = cfg["v37"]
    ref = cfg[spec["groups_from"]]
    anchors, targets = v34.anchors(ref), v34.tested(ref)
    data = _index(rows)
    if spec["primary"] != "r" or not 0 < spec["alpha"] < 1:
        raise ValueError("v37: invalid primary test")
    out = {}
    for model, m in ref["models"].items():
        by_step = {}
        for k in spec["schedule"]:
            final = k == ref["problems"]
            by_step[str(k)] = {
                u: _target(data, model, u, k, m["seeds"], anchors, own, final, spec["alpha"])
                for u, own in targets.items()}
        endpoints = by_step[str(ref["problems"])]
        ranked = [r for r in endpoints.values() if r["rank"]]
        out[model] = {"steps": by_step, "ranked": len(ranked), "targets": len(targets),
                      "first": sum(r["leader"] == [r["own"]] for r in ranked),
                      "tied_first": sum(r["own"] in r["leader"] and len(r["leader"]) > 1 for r in ranked),
                      "superior": sum(r["superior"] for r in ranked)}
    return out


def report(result):
    lines = ["== design v37 (same-group anchor vs each rival; exploratory)",
             "Final rank by language share. All five anchors and RLVR must share all seeds.",
             "r / accuracy / joint (%), gain vs RLVR in points. direct = target-only OPD."]
    details = []
    for model, part in result["measured"].items():
        lines.append(f"-- {model}: ranked {part['ranked']}/{part['targets']}, own first {part['first']}, "
                     f"tied first {part['tied_first']}, above every rival after Holm {part['superior']}")
        step = max(part["steps"], key=int)
        for u, row in part["steps"][step].items():
            own, levels = row["own"], row["levels"]
            prefix = f"{model} {own}->{u} n={len(row['seeds'])}/{row['expected']}"
            if not row["rank"]:
                lines.append(f"  {prefix} incomplete")
                continue
            rank = row["rank"]
            rivals = [a for a in rank if a != own]
            leaders = ",".join(row["leader"])
            gain = levels[own]["gain"]["r"]["mean"]
            gains = " ".join(f"{a}={levels[a]['gain']['r']['mean']:+.2f}" for a in rank)
            lines.append(f"  {prefix} rank {rank[own]}/{len(rank)} best={leaders} gain={gain:+.2f} | {gains}")
            details.append(prefix)
            for a, scores in levels.items():
                d = scores["gain"]["r"]
                details.append(f"  {a} n={d['pairs']} " + "/".join(f"{scores[f]:.2f}" for f in FIELDS)
                               + f" gain={d['mean']:+.2f}")
            for a in [*rivals, "direct-" + u]:
                c = row["contrasts"].get(a)
                if c is None:
                    details.append(f"  {own} minus {a}: missing")
                    continue
                r = c["r"]
                ci = r["ci95"]
                interval = f"[{ci[0]:.2f},{ci[1]:.2f}]" if ci else "-"
                adj = f" Holm p={r['p_holm']:.4f}" if a in rivals else ""
                details.append(f"  {own} minus {a} n={r['pairs']} r={r['mean']:+.2f} CI95={interval}"
                               f" acc={c['acc']['mean']:+.2f} joint={c['numeric_joint']['mean']:+.2f}{adj}")
    return "\n".join(lines + details)
