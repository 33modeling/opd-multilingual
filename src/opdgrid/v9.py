"""Registered analysis, intermediate records and the two CPU-only measurements of design v9
(docs/DESIGN-v9-replication-family-2026-12-08.md): what the finished v3-v8 grid leaves open.

Families (Holm within each family, alpha 0.05; a family has verdicts only when every registered pair of every test in
it is present; missing pairs are counted, never filled; sensitivity: exact sign-flip test on cluster means)

  olmo primary     O1  lenient acc(rkl_sample) - acc(rl), TOST +-margin_pp (1 pp), 9 units x 8 seeds
                   O2  lenient acc(rkl_sample) - acc(fkl) > 0, one-sided, 9 units x 4 grid seeds
                   O3  strict acc(rkl_sample) - acc(rl), two-sided, 9 units x 8 seeds
  olmo secondary   O4  lenient acc(rkl_sample) - acc(rl+u128), two-sided, 9 x 8
                   O5  r(rkl_sample T-def) - r(rkl_sample T-en), TOST +-language_margin_pp (10 pp), 3 MGSM units x 8
                   O6  lenient acc(rl) - acc(start) > 0, one-sided, 9 x 8
  lrseed           L1  strict acc(rkl_sample+lrsel) - acc(rl+lrsel), two-sided, 2 cells x 9 units x 4 new seeds
                   L2  the same, lenient
  sizelang         S1  slope of d = r(rkl T-def) - r(rkl T-en) on log2(student size) > 0: one OLS slope per
                       (unit, seed) cluster over the five students at the grid seeds, one-sided t over the 12 slopes
  sizelang-new     S2  S1 at seeds 501-531 over 1.7B-14B (0.6B has no T-def control there)
  tenstrong        T1  r(rl+tenstrong) - r(start+tenstrong), TOST +-10 pp, 4 students x 3 units x 4 seeds; only when
                       the gate (mean r(start) - r(start+tenstrong) >= 30 pp) passed, else "not run"
  lowres           W1  per (student, seed): mean dr(rl - start) over bn, th, sw minus the mean over de, ja,
                       two-sided, seeds 501-531
  matched          M1  lenient: acc(rkl_sample, curve items) - acc(rl+u128 interpolated at the rkl_sample run's
                       training GPU-seconds) > -margin (non-inferiority, 1 pp), 5 students x 9 units x 4 grid seeds
                   M2  the same, strict
Measured only (no verdicts): L3 pooled with the v7 seed-B pairs (16 clusters; 4 of those seeds were seen), per-size
transfer, SFT effect per unit, English-target yield, per-language drift, GPU-hours RL needs to reach the rkl_sample
value, GlotLID agreement with the repo language rule (lid).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .grid import PAIR, V9_GATE, build_queue, tag, v9_run_id, v9_runs
from .stats import holm, noninferiority, paired_t
from .util import read_json, read_jsonl, sha256_file, write_json
from .v6 import check_records, export_records, signflip
from .v8 import _mean, eval_values, test_result

ALPHA = 0.05
FAMILIES = {"olmo primary": ("O1", "O2", "O3"), "olmo secondary": ("O4", "O5", "O6"), "lrseed": ("L1", "L2"),
            "sizelang": ("S1",), "sizelang-new": ("S2",), "tenstrong": ("T1",), "lowres": ("W1",),
            "matched": ("M1", "M2")}


# ================================================================ helpers
def _val(ctx, id, metric):
    v = eval_values(ctx, id)
    return None if v is None else v.get(metric)


def _pairs(ctx, keys, a_id, b_id, metric, sign=1.):
    """[(key, sign * (value(a) - value(b)))] over keys where both evaluations are finished."""
    out = []
    for key in keys:
        a, b = _val(ctx, a_id(*key), metric), _val(ctx, b_id(*key), metric)
        if a is not None and b is not None:
            out.append((key, sign * (a - b)))
    return out


def _verdict(r, fam, complete):
    if r.get("not_run"):
        return r["not_run"]
    if not complete:
        return f"partial ({r['pairs']}/{r['pairs_expected']} pairs; no verdict until the {fam} family is complete)"
    if r.get("p_holm") is None:
        return "no test"
    alt = r["alternative"]
    if alt == "equivalence":
        if r["p_holm"] < ALPHA:
            return f"equivalent within +-{r['margin']:g} pp"
        return f"not shown equivalent (mean {r['mean']:+.2f}, {'negative' if (r['mean'] or 0) < 0 else 'positive'})"
    if alt == "non-inferiority":
        return "non-inferior" if r["p_holm"] < ALPHA else "non-inferiority not shown"
    if alt in ("greater", "less"):
        return "supported" if r["p_holm"] < ALPHA else "not supported"
    return ("differs, " + ("positive" if r["mean"] > 0 else "negative")) if r["p_holm"] < ALPHA \
        else "no difference shown"


def _noninf(diffs, expected, margin):
    xs = [d for _, d in diffs]
    r = noninferiority(xs, margin) if len(xs) >= 2 else {"n": len(xs), "mean": None, "se": None, "p": None}
    return {"n": len(xs), "mean": r.get("mean"), "se": r.get("se"), "p": r.get("p"), "margin": margin,
            "alternative": "non-inferiority", "pairs": len(xs), "pairs_expected": expected,
            "missing": expected - len(xs), "complete": len(xs) == expected and expected > 0,
            "signflip": signflip(diffs, "greater", shift=-margin)}


def _slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else None


# ================================================================ olmo
def olmo_ids(cfg):
    O = cfg["v9"]["olmo"]
    S, T = tag(O["student"]), tag(O["teacher"])
    return {"rl": lambda u, seed: f"rl/{S}/{u}/s{seed}/eval",
            "rl+u128": lambda u, seed: f"rl{O['u128']['variant']}/{S}/{u}/s{seed}/eval",
            "rkl": lambda u, seed: f"opd/{S}/{T}/T-def+rkl_sample/{u}/s{seed}/eval",
            "fkl": lambda u, seed: f"opd/{S}/{T}/T-def+fkl/{u}/s{seed}/eval",
            "rkl_ten": lambda u, seed: f"opd/{S}/{T}/T-en+rkl_sample/{u}/s{seed}/eval",
            "start": lambda u, seed: f"start/{S}/s{seed}/{u}"}


def olmo_tests(ctx):
    cfg = ctx.cfg
    O, units = cfg["v9"]["olmo"], cfg["grid"]["units"]
    S = tag(O["student"])
    ids = olmo_ids(cfg)
    keyed = lambda f: lambda s, u, seed: f(u, seed)  # noqa: E731
    all_keys = [(S, u, seed) for u in units for seed in O["seeds"]]
    fkl_keys = [(S, u, seed) for u in units for seed in O["fkl_seeds"]]
    ten_keys = [(S, u, seed) for u in O["ten_units"] for seed in O["seeds"]]
    m, lm = float(O["margin_pp"]), float(O["language_margin_pp"])
    t = {}
    d = _pairs(ctx, all_keys, keyed(ids["rkl"]), keyed(ids["rl"]), "acc")
    t["O1"] = {**test_result(d, len(all_keys), "tost", m), "metric": "acc",
               "estimand": "lenient acc(rkl_sample) - acc(rl), OLMo 7B x 32B"}
    d = _pairs(ctx, fkl_keys, keyed(ids["rkl"]), keyed(ids["fkl"]), "acc")
    t["O2"] = {**test_result(d, len(fkl_keys), "greater"), "metric": "acc",
               "estimand": "lenient acc(rkl_sample) - acc(fkl), grid seeds"}
    d = _pairs(ctx, all_keys, keyed(ids["rkl"]), keyed(ids["rl"]), "strict_acc")
    t["O3"] = {**test_result(d, len(all_keys), "two-sided"), "metric": "strict_acc",
               "estimand": "strict acc(rkl_sample) - acc(rl)"}
    d = _pairs(ctx, all_keys, keyed(ids["rkl"]), keyed(ids["rl+u128"]), "acc")
    t["O4"] = {**test_result(d, len(all_keys), "two-sided"), "metric": "acc",
               "estimand": "lenient acc(rkl_sample) - acc(rl+u128)"}
    d = _pairs(ctx, ten_keys, keyed(ids["rkl"]), keyed(ids["rkl_ten"]), "r")
    t["O5"] = {**test_result(d, len(ten_keys), "tost", lm), "metric": "r",
               "estimand": "r(rkl_sample T-def) - r(rkl_sample T-en), MGSM de/ja/bn"}
    d = _pairs(ctx, all_keys, keyed(ids["rl"]), keyed(ids["start"]), "acc")
    t["O6"] = {**test_result(d, len(all_keys), "greater"), "metric": "acc",
               "estimand": "lenient acc(rl) - acc(start)"}
    table = {}
    for lab, f in ids.items():
        for metric in ("acc", "strict_acc", "r"):
            xs = [_val(ctx, f(u, seed), metric) for u in units for seed in O["seeds"]]
            xs = [x for x in xs if x is not None]
            table[f"{lab}|{metric}"] = {"mean": _mean(xs), "n": len(xs)}
    return t, {"means": table}


# ================================================================ lrseed
def lr_ids(cfg, seeds):
    """[(rkl eval id, rl eval id, key)] pairing each rkl_sample arm-cell with the rl arm of the same student."""
    lr = cfg["v7"]["lr"]
    v = lr["variant_selected"]
    out = []
    for (a1, s1, t1), (a2, s2, _) in lr["pairs"]:
        S, T = tag(s1), tag(t1)
        for u in cfg["grid"]["units"]:
            for seed in seeds:
                out.append((f"opd/{S}/{T}/T-def+{a1}{v}/{u}/s{seed}/eval", f"rl{v}/{tag(s2)}/{u}/s{seed}/eval",
                            (S, u, seed)))
    return out


def lr_tests(ctx):
    cfg = ctx.cfg
    new = cfg["v9"]["lrseed"]["seeds"]
    t = {}
    for name, metric in (("L1", "strict_acc"), ("L2", "acc")):
        pairs = lr_ids(cfg, new)
        d = []
        for a, b, key in pairs:
            x, y = _val(ctx, a, metric), _val(ctx, b, metric)
            if x is not None and y is not None:
                d.append((key, x - y))
        t[name] = {**test_result(d, len(pairs), "two-sided"), "metric": metric,
                   "estimand": "rkl_sample - rl, each at the lr its v7 selection picked on S0, new seeds"}
    pooled = {}
    for metric in ("strict_acc", "acc"):
        pairs = lr_ids(cfg, list(cfg["v7"]["lr"]["seeds_b"]) + list(new))
        d = []
        for a, b, key in pairs:
            x, y = _val(ctx, a, metric), _val(ctx, b, metric)
            if x is not None and y is not None:
                d.append((key, x - y))
        r = paired_t([x for _, x in d], "two-sided") if len(d) >= 2 else {}
        pooled[metric] = {"pairs": len(d), "pairs_expected": len(pairs), "mean": r.get("mean"), "se": r.get("se"),
                          "p": r.get("p"), "signflip": signflip(d, "two-sided"),
                          "note": "measured only: includes the v7 seed-B pairs whose K3 result was already seen"}
    return t, {"pooled_with_v7_seed_b": pooled}


# ================================================================ sizelang
def size_d(ctx, students, seeds, units, teacher):
    """{(student, unit, seed): r(rkl T-def) - r(rkl T-en)} where both are finished."""
    T = tag(teacher)
    out = {}
    for s in students:
        for u in units:
            for seed in seeds:
                a = _val(ctx, f"opd/{tag(s)}/{T}/T-def+rkl_sample/{u}/s{seed}/eval", "r")
                b = _val(ctx, f"opd/{tag(s)}/{T}/T-en+rkl_sample/{u}/s{seed}/eval", "r")
                if a is not None and b is not None:
                    out[(s, u, seed)] = a - b
    return out


def slope_test(d, students, units, seeds):
    from .util import model_size
    slopes = []
    for u in units:
        for seed in seeds:
            if all((s, u, seed) in d for s in students):
                xs = [math.log2(model_size(s)) for s in students]
                b = _slope(xs, [d[(s, u, seed)] for s in students])
                if b is not None:
                    slopes.append((("all", u, seed), b))
    expected = len(units) * len(seeds)
    r = test_result(slopes, expected, "greater")
    r["signflip"] = _signflip_plain([b for _, b in slopes], "greater")
    r["per_student"] = {tag(s): _mean([v for k, v in d.items() if k[0] == s]) for s in students}
    return r


def _signflip_plain(values, alternative):
    """Exact sign-flip test over independent cluster values (here: one slope per unit x seed cluster)."""
    import numpy as np
    m = np.asarray(values, float)
    k = len(m)
    if k < 2 or k > 22:
        return {"clusters": k, "p": None}
    codes = np.arange(2 ** k, dtype=np.int64)[:, None]
    stats = ((1 - 2 * ((codes >> np.arange(k)) & 1)) @ m) / k
    obs = m.mean()
    hits = np.sum(stats >= obs - 1e-12) if alternative == "greater" else np.sum(np.abs(stats) >= abs(obs) - 1e-12)
    return {"clusters": k, "mean": float(obs), "p": float(hits / len(stats))}


def size_tests(ctx):
    Z = ctx.cfg["v9"]["sizelang"]
    t = {}
    d1 = size_d(ctx, Z["all_students"], Z["seeds"], Z["units"], Z["teacher"])
    t["S1"] = {**slope_test(d1, Z["all_students"], Z["units"], Z["seeds"]), "metric": "r",
               "estimand": "slope of [r(rkl T-def) - r(rkl T-en)] on log2(student size), grid seeds, 0.6B-14B"}
    d2 = size_d(ctx, Z["new_seed_students"], Z["new_seeds"], Z["units"], Z["teacher"])
    t["S2"] = {**slope_test(d2, Z["new_seed_students"], Z["units"], Z["new_seeds"]), "metric": "r",
               "estimand": "the same slope at seeds 501-531, 1.7B-14B"}
    return t, {}


# ================================================================ tenstrong
def strong_tests(ctx):
    cfg = ctx.cfg
    T = cfg["v9"]["tenstrong"]
    keys = [(tag(s), u, seed) for s in T["students"] for u in T["units"] for seed in T["seeds"]]
    d = _pairs(ctx, keys, lambda S, u, seed: f"rl{T['variant']}/{S}/{u}/s{seed}/eval",
               lambda S, u, seed: f"start+tenstrong/{S}/s{seed}/{u}", "r")
    t = {"T1": {**test_result(d, len(keys), "tost", float(T["margin_pp"])), "metric": "r",
                "estimand": "r(rl+tenstrong) - r(start+tenstrong), English-only T-en handoff"}}
    gate = ctx.complete(V9_GATE)
    if gate is not None and gate.get("passed") is False:
        t["T1"]["not_run"] = f"not run: {gate.get('reason')}"
    sft = _pairs(ctx, keys, lambda S, u, seed: f"start/{S}/s{seed}/{u}",
                 lambda S, u, seed: f"start+tenstrong/{S}/s{seed}/{u}", "r")
    yield_ = {}
    ht = tag(cfg["grid"]["handoff_teacher"])
    for u in T["units"]:
        for seed in T["seeds"]:
            c = ctx.complete(f"targets/{ht}/{u}/s{seed}/T-en-strong")
            if c is not None:
                yield_[f"{u}|s{seed}"] = {"verified": c.get("verified"), "items": c.get("items")}
    return t, {"gate": gate, "sft_effect_pp": {"all": _mean([x for _, x in sft]), "n": len(sft),
                                               **{u: _mean([x for k, x in sft if k[1] == u]) for u in T["units"]}},
               "english_targets": yield_}


# ================================================================ lowres
def lowres_tests(ctx):
    L = ctx.cfg["v9"]["lowres"]
    units = list(L["low"]) + list(L["high"])
    dr = {}
    for s in L["students"]:
        for u in units:
            for seed in L["seeds"]:
                a = _val(ctx, f"rl/{tag(s)}/{u}/s{seed}/eval", "r")
                b = _val(ctx, f"start/{tag(s)}/s{seed}/{u}", "r")
                if a is not None and b is not None:
                    dr[(s, u, seed)] = a - b
    d = []
    for s in L["students"]:
        for seed in L["seeds"]:
            if all((s, u, seed) in dr for u in units):
                lo = _mean([dr[(s, u, seed)] for u in L["low"]])
                hi = _mean([dr[(s, u, seed)] for u in L["high"]])
                d.append(((tag(s), "low-high", seed), lo - hi))
    t = {"W1": {**test_result(d, len(L["students"]) * len(L["seeds"]), "two-sided"), "metric": "r",
                "estimand": "dr(rl - start) of bn, th, sw minus that of de, ja, seeds 501-531"}}
    per = {u: _mean([v for k, v in dr.items() if k[1] == u]) for u in units}
    return t, {"dr_per_unit": per, "n": len(dr)}


# ================================================================ matched (CPU, existing runs)
def _gpu_seconds(ctx, id, gpus):
    path = ctx.runs / PAIR / id / "updates.jsonl"
    if not path.exists():
        return None
    return [float(r.get("seconds", 0.)) * gpus for r in read_jsonl(path)]


def _item_acc(ctx, eval_id, items):
    """Lenient and strict pass@1 of a finished evaluation restricted to the (set, id) items."""
    from .records import read_rows, summarize_eval
    path = ctx.runs / PAIR / eval_id / "eval.rows.jsonl.gz"
    if not path.exists():
        return None
    rows = [r for r in read_rows(path) if (str(r.get("set")), r["id"]) in items]
    if not rows:
        return None
    c = summarize_eval(rows)["combined"]
    return {"acc": 100 * c["acc"], "strict_acc": 100 * c["strict_acc"], "items": c["items"]}


def _interp(points, x):
    """Linear interpolation of [(x, y)] (x increasing) at x; beyond the last point: the last value, censored."""
    if x <= points[0][0]:
        return points[0][1], False
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return (y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1), False
    return points[-1][1], True


def _reach(points, y):
    """First x where the piecewise-linear curve reaches y, or None."""
    if points[0][1] >= y:
        return points[0][0]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if y1 >= y > y0:
            return x0 + (x1 - x0) * (y - y0) / (y1 - y0)
    return None


def matched_rows(ctx):
    cfg = ctx.cfg
    M = cfg["v9"]["matched"]
    gpus = {t["id"]: t["gpus"] for t in build_queue(ctx) if t["kind"] == "train"}
    T = tag(M["teacher"])
    variant = cfg["v6"]["updates"]["variant"]
    rows = []
    for s in M["students"]:
        S = tag(s)
        for u in cfg["grid"]["units"]:
            for seed in M["seeds"]:
                o = f"opd/{S}/{T}/T-def+rkl_sample/{u}/s{seed}"
                r = f"rl{variant}/{S}/{u}/s{seed}"
                cv = ctx.complete(f"{r}/curve")
                if cv is None or ctx.complete(o) is None or o not in gpus or r not in gpus:
                    continue
                go, gr = _gpu_seconds(ctx, o, gpus[o]), _gpu_seconds(ctx, r, gpus[r])
                c0 = ctx.runs / PAIR / f"{r}/curve" / "curve-u0.rows.jsonl.gz"
                if not go or not gr or not c0.exists():
                    continue
                from .records import read_rows
                items = {(str(x.get("set")), x["id"]) for x in read_rows(c0)}
                acc = _item_acc(ctx, f"{o}/eval", items)
                if acc is None:
                    continue
                cum = [0.] + [sum(gr[:k]) for k in range(1, len(gr) + 1)]
                row = {"student": S, "unit": u, "seed": seed, "rkl_gpu_hours": sum(go) / 3600,
                       "rl_gpu_hours_total": cum[-1] / 3600}
                for metric in ("acc", "strict_acc"):
                    pts = sorted((cum[int(k)], 100 * p[metric]) for k, p in cv["points"].items())
                    y, censored = _interp(pts, sum(go))
                    need = _reach(pts, acc[metric])
                    row[metric] = {"rkl": acc[metric], "rl_at_equal_gpu": y, "d": acc[metric] - y,
                                   "censored": censored, "rl_gpu_hours_to_reach": None if need is None else need / 3600,
                                   "ratio_to_rkl": None if need is None else need / sum(go)}
                rows.append(row)
    return rows


def matched_tests(ctx):
    M = ctx.cfg["v9"]["matched"]
    rows = matched_rows(ctx)
    expected = len(M["students"]) * len(ctx.cfg["grid"]["units"]) * len(M["seeds"])
    t = {}
    for name, metric in (("M1", "acc"), ("M2", "strict_acc")):
        d = [((r["student"], r["unit"], r["seed"]), r[metric]["d"]) for r in rows]
        t[name] = {**_noninf(d, expected, float(M["margin_pp"])), "metric": metric,
                   "estimand": "rkl_sample (curve items) - rl+u128 at equal training GPU-seconds"}
    per = {}
    for s in M["students"]:
        rs = [r for r in rows if r["student"] == tag(s)]
        ratios = sorted(r["acc"]["ratio_to_rkl"] for r in rs if r["acc"]["ratio_to_rkl"] is not None)
        per[tag(s)] = {"n": len(rs), "d_acc": _mean([r["acc"]["d"] for r in rs]),
                       "d_strict": _mean([r["strict_acc"]["d"] for r in rs]),
                       "rkl_gpu_hours": _mean([r["rkl_gpu_hours"] for r in rs]),
                       "rl_gpu_hours_total": _mean([r["rl_gpu_hours_total"] for r in rs]),
                       "median_rl_gpu_ratio_to_reach_rkl": ratios[len(ratios) // 2] if ratios else None,
                       "never_reached": sum(r["acc"]["ratio_to_rkl"] is None for r in rs),
                       "censored": sum(r["acc"]["censored"] for r in rs)}
    return t, {"per_student": per, "rows": rows}


# ================================================================ lid (CPU, measurement check)
ISO3 = {"eng": "en", "deu": "de", "jpn": "ja", "ben": "bn", "tha": "th", "swh": "sw", "swa": "sw", "rus": "ru",
        "cmn": "zh", "zho": "zh", "yue": "zh", "spa": "es", "fra": "fr"}


class GlotIdentifier:
    """GlotLID (fastText format, labels __label__<iso639-3>_<Script>) -> ISO 639-1 for the repo languages."""

    def __init__(self, path):
        import fasttext
        self.model = fasttext.load_model(str(path))

    def predict(self, text):
        text = text.replace("\n", " ")
        try:
            pairs = self.model.f.predict(text, 1, 0.0, "strict")
            labels = [label for _, label in pairs]
        except AttributeError:
            labels, _ = self.model.predict(text, k=1)
        if not labels:
            return "unk"
        code = labels[0].replace("__label__", "").split("_")[0]
        return ISO3.get(code, code)


GLOT_CHILD = r"""
import json, sys
from huggingface_hub import hf_hub_download
repo, revision = sys.argv[1], sys.argv[2]
hf_hub_download(repo, FILE, revision=revision)
print(json.dumps({"revision": revision}))
"""


def glotlid_path(cfg, *, log=None):
    """Download (once) and verify the pinned GlotLID file; returns the path or raises with a plain reason.
    The download goes through the model downloader (opdgrid.models.download: a child process, 60 s Hub timeouts,
    up to 8 tries alternating $HF_ENDPOINT and huggingface.co, a lock shared by the nodes); a single direct call
    with the default 10 s timeout failed on the cluster in the 2026-12-14 report (LocalEntryNotFoundError)."""
    import sys
    G = cfg["v9"]["lid"]
    if not G.get("repo") or G["repo"] == "none":
        raise FileNotFoundError("v9.lid.repo is not set")
    from huggingface_hub import hf_hub_download
    try:
        path = Path(hf_hub_download(G["repo"], G["file"], revision=G["revision"], local_files_only=True))
    except Exception:   # noqa: BLE001 - not in the cache yet
        from .models import download
        download(G["repo"], G["revision"], child_code=GLOT_CHILD.replace("FILE", repr(G["file"])),
                 log=log or (lambda m: print("glotlid:", m, file=sys.stderr, flush=True)))
        path = Path(hf_hub_download(G["repo"], G["file"], revision=G["revision"], local_files_only=True))
    if sha256_file(path) != G["sha256"]:
        raise ValueError(f"{path}: sha256 differs from the pinned {G['sha256'][:12]}")
    return path


def lid_eval_ids(ctx):
    """Every finished MGSM evaluation that v8 or v9 reads for r."""
    from .v8 import arm_ids
    ids = set(arm_ids(ctx.cfg).values()) if ctx.cfg.get("v8") else set()
    for t in build_queue(ctx):
        if t["kind"] == "eval" and t["block"].startswith("v9") and t["params"].get("language") \
                and not t["params"].get("curve") and str(t["params"].get("unit", "")).startswith("mgsm-"):
            ids.add(t["id"])
    return sorted(i for i in ids if ctx.complete(i) is not None and not (ctx.complete(i) or {}).get("skipped"))


def lid(ctx, identifier=None):
    """GlotLID r (sentence rule of lid.176, applied to every language) next to the repo r (lid.176 for Latin
    script, script share for bn/ja/th/...), per evaluation (cached by rows sha256) and per language."""
    from .records import read_rows
    from .tasks.langid import MATCH_THRESHOLD, body_text, clean, lid_ratio
    from .util import language_of
    ids = lid_eval_ids(ctx)
    if not ids:
        # A fresh node can report a partial queue before the first evaluation.
        # There is nothing to score yet, so do not block on a model download.
        return {"status": "pending", "evaluations": 0, "languages": {},
                "reason": "no eligible evaluation has finished", "action": "checked again on the next report"}
    if identifier is None:
        try:
            path = glotlid_path(ctx.cfg)
        except Exception as error:   # noqa: BLE001 (any download / file problem: reported, analysis continues)
            return {"status": "missing", "reason": f"{type(error).__name__}: {error}",
                    "action": "the node needs network access to $HF_ENDPOINT or huggingface.co for cis-lmu/glotlid (one "
                              "780 MB file); the next report tries again"}
        try:
            identifier = GlotIdentifier(path)
        except Exception as error:   # noqa: BLE001 (fastText missing or the file does not load)
            return {"status": "missing", "reason": f"{type(error).__name__}: {error}",
                    "action": f"the file is there ({path}) but fastText could not load it; the run python needs "
                              "fasttext-wheel (run.sh setup installs it)"}
    cache_dir = ctx.runs / "analysis" / "v9-lid"
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_eval, by_lang = {}, {}
    for id in ids:
        rows_path = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
        if not rows_path.exists():
            continue
        sha = sha256_file(rows_path)
        cache = cache_dir / (hashlib.sha256(id.encode()).hexdigest()[:24] + ".json")
        got = read_json(cache) if cache.exists() else None
        if not got or got.get("rows_sha256") != sha:
            pairs = []
            for r in read_rows(rows_path):
                lang = language_of(r["unit"])
                g = lid_ratio(clean(body_text(r["text"])), lang, identifier)
                pairs.append([str(r.get("set")), r.get("r"), g])
            got = {"rows_sha256": sha, "lang": language_of(read_rows(rows_path)[0]["unit"]), "pairs": pairs}
            write_json(cache, got)
        sets_repo, sets_glot = {}, {}
        for st, a, b in got["pairs"]:
            if a is not None:
                sets_repo.setdefault(st, []).append(a)
            if b is not None:
                sets_glot.setdefault(st, []).append(b)
        mean_sets = lambda d: (sum(sum(v) / len(v) for v in d.values()) / len(d)) if d else None  # noqa: E731
        per_eval[id] = {"lang": got["lang"], "r_repo": mean_sets(sets_repo), "r_glot": mean_sets(sets_glot)}
        by_lang.setdefault(got["lang"], []).extend((a, b) for _, a, b in got["pairs"] if a is not None and b is not None)
    langs = {}
    for lang, pairs in sorted(by_lang.items()):
        n = len(pairs)
        ma = [a >= MATCH_THRESHOLD for a, _ in pairs]
        mb = [b >= MATCH_THRESHOLD for _, b in pairs]
        agree = sum(x == y for x, y in zip(ma, mb)) / n
        pa, pb = sum(ma) / n, sum(mb) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        langs[lang] = {"responses": n, "r_repo": 100 * sum(a for a, _ in pairs) / n,
                       "r_glot": 100 * sum(b for _, b in pairs) / n,
                       "mean_abs_diff_pp": 100 * sum(abs(a - b) for a, b in pairs) / n,
                       "match_agreement": agree, "kappa": None if pe >= 1 else (agree - pe) / (1 - pe)}
    out = {"status": "ok", "evaluations": len(per_eval), "languages": langs}
    if ctx.cfg.get("v8"):
        out["v8_estimates_with_glot_r"] = v8_with(ctx, {k: 100 * v["r_glot"] for k, v in per_eval.items()
                                                        if v["r_glot"] is not None})
    return out


def v8_with(ctx, r_of):
    """Means of the v8 V1-V4 differences with another r per evaluation (measured only)."""
    from .v8 import _sub, arm_ids, diffs_of
    cfg = ctx.cfg
    V = cfg["v8"]
    R = {key: r_of[id] for key, id in arm_ids(cfg).items() if id in r_of}
    out = {}
    for name, seeds, pairs in (("V1", V["cross"]["seeds"], (("fkl_tdef", "fkl_ten"), ("rkl_tdef", "rkl_ten"))),
                               ("V2", V["keep"]["seeds"], (("rl", "start"),)),
                               ("V3", V["ten"]["seeds"], (("rl+ten", "start+ten"),)),
                               ("V4", V["cross"]["seeds"], (("rkl_tdef", "rkl_ten"),)),
                               ("SFT effect", V["ten"]["seeds"], (("start", "start+ten"),))):
        d = diffs_of(R, cfg, seeds, _sub(*pairs))
        out[name] = {"n": len(d), "mean": _mean([x for _, x in d])}
    return out


# ================================================================ analysis
def analyze(ctx, *, lid_identifier=None, with_lid=True):
    V = ctx.cfg["v9"]
    tests, measured = {}, {}
    for name, part, f in (("olmo", "olmo", olmo_tests), ("lrseed", "lrseed", lr_tests),
                          ("sizelang", "sizelang", size_tests), ("tenstrong", "tenstrong", strong_tests),
                          ("lowres", "lowres", lowres_tests), ("matched", "matched", matched_tests)):
        if not V.get(part):
            continue
        t, m = f(ctx)
        tests.update(t)
        measured[name] = m
    families = {}
    for fam, names in FAMILIES.items():
        names = [k for k in names if k in tests]
        if not names:
            continue
        run = [k for k in names if not tests[k].get("not_run")]
        complete = all(tests[k]["complete"] for k in run) and bool(run)
        adjusted = holm({k: tests[k]["p"] for k in run if tests[k]["p"] is not None}) if complete else {}
        for k in names:
            tests[k]["family"], tests[k]["p_holm"] = fam, adjusted.get(k)
            tests[k]["verdict"] = _verdict(tests[k], fam, complete)
        families[fam] = {"tests": names, "complete": complete, "alpha": ALPHA}
    out = {"design": V.get("design"), "tests": tests, "families": families, "measured": measured,
           "note": "Holm within each family (alpha 0.05); measured parts have no verdicts"}
    if with_lid and V.get("lid"):
        out["lid"] = lid(ctx, lid_identifier)
    return out


# ================================================================ records
def v9_train_runs(ctx):
    """[(arm dict, train id, train task)] for every v9 training run, and the ids of runs that recorded skipped."""
    tasks = {t["id"]: t for t in build_queue(ctx)}
    runs, skipped = [], []
    for a in v9_runs(ctx.cfg):
        id = v9_run_id(a)
        c = ctx.complete(id)
        if c is not None and c.get("skipped"):
            skipped.append(id)
            continue
        runs.append((dict(a, objective=a.get("objective") or "rl"), id, tasks[id]))
    return runs, skipped


def records(ctx, path=None):
    """Export runs-grid/analysis/v9-records.jsonl (v6 series: train_batch with training-batch rewards, heldout_eval
    curve points, heldout_eval_full; MGSM runs also r at every measured point) and verify it. Runs that recorded
    skipped (gate failed) are listed, not checked."""
    runs, skipped = v9_train_runs(ctx)
    R = ctx.cfg["v9"]["record"]
    path, rows = export_records(ctx, path, runs=runs, record=R, name="v9")
    lang = {id: a["language"] for a, id, _ in runs}
    ups_cache = {}
    for row in rows:
        if row["status"] != "measured" or not lang.get(row["run"]):
            continue
        if row["series"] == "train_batch":
            if row["run"] not in ups_cache:
                ups_cache[row["run"]] = read_jsonl(ctx.runs / PAIR / row["run"] / "updates.jsonl")
            u = ups_cache[row["run"]][row["update"] - 1]
            rs = [x for x in (u.get("r") or []) if x is not None]
            row["train_r"] = 100 * sum(rs) / len(rs) if rs else None
        elif row["series"] == "heldout_eval":
            pt = ((ctx.complete(f"{row['run']}/curve") or {}).get("points") or {}).get(str(row["update"])) or {}
            r = (pt.get("language") or {}).get("r")
            row["r"] = None if r is None else 100 * r
        elif row["series"] == "heldout_eval_full":
            row["r"] = (eval_values(ctx, f"{row['run']}/eval") or {}).get("r")
    with open(path, "w") as handle:
        for r in rows:
            handle.write(json.dumps(r) + "\n")
    check = check_records(ctx, path, runs=runs, record=R, name="v9")
    for r in rows:
        if r["status"] == "missing" and any(r.get(k) is not None for k in ("r", "train_r")):
            check["problems"].append(f"{r['run']}: a missing {r['series']} point carries a language value")
        if r["status"] == "measured" and lang.get(r["run"]) and r["series"] != "train_batch" and r.get("r") is None:
            check["problems"].append(f"{r['run']}: measured {r['series']} point {r.get('update')} has no r")
    check["ok"] = not check["problems"]
    check["skipped"] = len(skipped)
    return path, rows, check


# ================================================================ report and files
def report(result):
    g = lambda x, d=2: "-" if x is None else f"{x:.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    f = lambda x, d=2: "-" if x is None else f"{x:+.{d}f}" if isinstance(x, float) else str(x)  # noqa: E731
    lines = ["== design v9 (OLMo family, new lr seeds, size trend, English-only SFT, th/sw, matched GPU-hours)"]
    for fam, info in result["families"].items():
        lines.append(f"-- {fam} (Holm over {len(info['tests'])}, alpha {ALPHA}); "
                     f"{'complete' if info['complete'] else 'not complete'}")
        for k in info["tests"]:
            r = result["tests"][k]
            sf = (r.get("signflip") or {}).get("p")
            lines.append(f"{k:3s} {r['verdict']:<46s} {r['metric']:<10s} {r['alternative']:<16s} "
                         f"estimate {f(r.get('mean'))} SE {g(r.get('se'))} p {g(r.get('p'), 4)} "
                         f"Holm {g(r.get('p_holm'), 4)} sign-flip {g(sf, 4)} pairs {r['pairs']}/{r['pairs_expected']}"
                         f"  ({r['estimand']})")
    m = result["measured"]
    if "olmo" in m:
        t = m["olmo"]["means"]
        lines.append("-- OLMo means (pp): " + "  ".join(f"{k} {g(v['mean'])} (n {v['n']})" for k, v in t.items()
                                                       if k.endswith("|acc") or k.endswith("|r")))
    if "lrseed" in m:
        for metric, p in m["lrseed"]["pooled_with_v7_seed_b"].items():
            lines.append(f"-- lr pooled with v7 seeds B ({metric}, measured): {f(p['mean'])} SE {g(p['se'])} "
                         f"p {g(p['p'], 4)} sign-flip {g((p['signflip'] or {}).get('p'), 4)} "
                         f"({(p['signflip'] or {}).get('clusters')} clusters) pairs {p['pairs']}/{p['pairs_expected']}")
    for k in ("S1", "S2"):
        if k in result["tests"]:
            lines.append(f"-- {k} mean d per student: " + "  ".join(
                f"{s} {f(v)}" for s, v in (result["tests"][k].get("per_student") or {}).items()))
    if "tenstrong" in m:
        s = m["tenstrong"]
        gate = s["gate"] or {}
        lines.append(f"-- English-only SFT: gate {gate.get('reason', 'not run yet')}; SFT effect "
                     f"{f(s['sft_effect_pp']['all'])} pp (n {s['sft_effect_pp']['n']})")
    if "lowres" in m:
        lines.append("-- dr(rl - start) per unit, seeds 501-531: " + "  ".join(
            f"{u} {f(v)}" for u, v in m["lowres"]["dr_per_unit"].items()))
    if "matched" in m:
        for s, e in m["matched"]["per_student"].items():
            lines.append(f"-- matched {s}: rkl - rl+u128 at equal GPU-h lenient {f(e['d_acc'])} strict "
                         f"{f(e['d_strict'])} (n {e['n']}); rkl GPU-h {g(e['rkl_gpu_hours'], 3)}, RL needs "
                         f"{g(e['median_rl_gpu_ratio_to_reach_rkl'])}x (median; never {e['never_reached']}, "
                         f"censored {e['censored']})")
    L = result.get("lid")
    if L:
        if L["status"] != "ok":
            lines.append(f"-- lid: DIAGNOSIS: {L['reason']} ACTION: {L['action']}")
        else:
            for lang, e in L["languages"].items():
                lines.append(f"-- lid {lang}: r repo {g(e['r_repo'])} glot {g(e['r_glot'])} |diff| "
                             f"{g(e['mean_abs_diff_pp'])} pp, match agreement {g(e['match_agreement'], 3)} kappa "
                             f"{g(e['kappa'], 3)} (n {e['responses']})")
            for k, e in (L.get("v8_estimates_with_glot_r") or {}).items():
                lines.append(f"   v8 {k} with GlotLID r: {f(e['mean'])} (n {e['n']})")
    if result.get("records"):
        c = result["records"]
        lines.append(f"v9 records: {c['runs']} runs, {c['finished']} finished, {c['curves']} held-out curves, "
                     f"{c['missing']} not finished, {c.get('skipped', 0)} skipped by the gate; "
                     f"{'ok' if c['ok'] else 'PROBLEMS ' + str(len(c['problems']))}")
    return "\n".join(lines)


def write_v9(ctx, path=None, *, lid_identifier=None):
    out = Path(path) if path else ctx.runs / "analysis" / "v9.json"
    result = analyze(ctx, lid_identifier=lid_identifier)
    _, _, check = records(ctx)
    result["records"] = check
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return out, result
