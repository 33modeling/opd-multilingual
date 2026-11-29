"""Stage-0 gates and selection rules (design §6), computed only from stage-0 files.

Every function here is pure: it takes numbers already read from stage-0 files and returns decisions. The file-level
wrappers in experiment.py record the sha256 of every input file and of this module next to the decisions.

Choices where §6 is not explicit (recorded in the output as `rules`):
  * Handoff units: a unit enters the handoff SFT mix when its verified-target count in F is >= 32 for every grid seed
    (the minimum over seeds), so that all grid seeds share one composition. This is also the "F verified >= 32"
    part of the inclusion gate.
  * p_t, c^S_t: means over the grid seeds of the handoff student measured on the stage-0 items S0 (strict pass@1,
    convention rate); q_t: initial teacher (T-def) lenient pass@1 on the same S0 items;
    g_t = q_t - (handoff lenient pass@1 on S0).
  * Format gate: the seed-mean strict pass@1 / seed-mean lenient pass@1 of the handoff student on S0.
  * Convention-manipulation gate (M1): c of the T-conv teacher's own S0 samples minus c of the T-def teacher's,
    >= 0.30 in at least 3 of the 4 M1 units. The convention shift on student prefixes (conv_shift) is recorded with it.
  * Ties in selection rules break by the T10 order.
  * M1: the two included math units and the two included code units with the highest p. M4: the four included
    units with the lowest p (any domain). M5: A = the two included units with the highest g, B = the two remaining
    included units with the highest p. B (M2b): the first math and the first code unit of M1. S0-d and X: the
    units named in the config (gsm8k, mbpp) that entered the handoff. M6: W = every handoff unit, N = the math
    handoff units, evaluation on the configured code units, RL on gsm8k.
"""
from __future__ import annotations

import statistics

from .util import T10, domain_of


def _order(unit):
    return T10.index(unit)


def _at_least(a, b, gap):
    """a - b >= gap; a missing value (None) fails."""
    return a is not None and b is not None and (a - b) >= gap


def handoff_units(verified, minimum):
    """verified: {seed: {unit: count of F items with a verified teacher target}}."""
    units = sorted({u for counts in verified.values() for u in counts}, key=_order)
    low = {u: min(counts.get(u, 0) for counts in verified.values()) for u in units}
    keep = [u for u in units if low[u] >= minimum]
    return {"units": keep, "excluded": [u for u in units if u not in keep], "min_verified": low,
            "rule": f"min over grid seeds of verified F targets >= {minimum}"}


def scorer_gate(rates, gates):
    """rates: {unit or eval set: share of reference solutions that pass (code) / that the scorer accepts (math)}."""
    out = {"rates": rates, "code_threshold": gates["scorer_code_pass"], "math_threshold": gates["scorer_math_agreement"]}
    fail = [u for u, r in rates.items()
            if r < (gates["scorer_code_pass"] if domain_of(u) == "code" else gates["scorer_math_agreement"])]
    out["fail"] = sorted(fail)
    out["pass"] = bool(rates) and not fail
    return out


def select_m1(included, p, k):
    out = []
    for domain in ("math", "code"):
        units = [u for u in included if domain_of(u) == domain]
        out += sorted(units, key=lambda u: (-p[u], _order(u)))[:k]
    return out


def select_m4(included, p, k):
    return sorted(included, key=lambda u: (p[u], _order(u)))[:k]


def select_m5(included, g, p, k):
    a = sorted(included, key=lambda u: (-g[u], _order(u)))[:k]
    b = sorted([u for u in included if u not in a], key=lambda u: (-p[u], _order(u)))[:k]
    return {"A": a, "B": b}


def select_b(m1, k):
    out = []
    for domain in ("math", "code"):
        out += [u for u in m1 if domain_of(u) == domain][:k]
    return out


def select_m6(units, cfg):
    W = cfg["washout"]
    return {"W": list(units), "N": [u for u in units if domain_of(u) == "math"],
            "eval": [u for u in W["eval_units"] if u in units], "rl": W["rl_unit"]}


def stage0_a(cfg, *, handoff, q, c_teacher, p_strict, p_lenient, c_student, shift, scorer, handoff_updates):
    """q, c_teacher: {condition: {unit: value}} (initial teacher on S0). p_strict, p_lenient, c_student:
    {seed: {unit: value}} (handoff student on S0). shift: {unit: conv_shift result}."""
    G = cfg["gates"]
    units = handoff["units"]
    seeds = sorted(p_strict)
    p = {u: statistics.fmean(p_strict[s][u] for s in seeds) for u in units}
    p_len = {u: statistics.fmean(p_lenient[s][u] for s in seeds) for u in units}
    c_s = {u: statistics.fmean(c_student[s][u] for s in seeds) for u in units}
    qd = q["T-def"]
    g = {u: qd[u] - p_len[u] for u in units}
    inclusion = {u: {"p": p[u], "q": qd[u], "pass": p[u] >= G["p_min"] and qd[u] >= G["q_min"]} for u in units}
    ratio = {u: (p[u] / p_len[u] if p_len[u] else 0.) for u in units}
    format_fail = [u for u in units if inclusion[u]["pass"] and ratio[u] < G["format_ratio"]]
    extend = bool(format_fail) and handoff_updates < cfg["train"]["handoff"]["extended_updates"]
    included = [u for u in units if inclusion[u]["pass"] and (extend or u not in format_fail)]
    out = {"handoff_updates": handoff_updates, "handoff_units": units,
           "scorer": scorer, "inclusion": inclusion,
           "format": {"ratio": ratio, "fail": format_fail, "threshold": G["format_ratio"],
                      "action": ("extend handoff SFT to %d updates and measure again"
                                 % cfg["train"]["handoff"]["extended_updates"]) if extend else
                      ("drop failing units" if format_fail else "none")},
           "extend_handoff": extend, "included": included,
           "p": p, "p_lenient": p_len, "q": q, "g": g, "c_student": c_s, "c_teacher": c_teacher,
           "s_p": {u: 1 - p[u] ** 4 - (1 - p[u]) ** 4 for u in units}}
    out["m3_mode"] = ("verdict" if len(included) >= G["min_units_for_m3"]
                      else "record (fewer than %d units)" % G["min_units_for_m3"])
    g_incl = [g[u] for u in included]
    out["range"] = {"max_minus_min": (max(g_incl) - min(g_incl)) if g_incl else None, "threshold": G["range_min"]}
    out["range"]["pass"] = out["range"]["max_minus_min"] is not None and out["range"]["max_minus_min"] >= G["range_min"]
    S = cfg["selection"]
    m1 = select_m1(included, p, S["m1_per_domain"])
    m4 = select_m4(included, p, S["m4_count"])
    selection = {"M1": m1, "M4": m4, "M5": select_m5(included, g, p, S["m5_group"]), "M6": select_m6(units, cfg),
                 "S0d": [u for u in cfg["stage0"]["s0d_units"] if u in units],
                 "X": list(S["x_units"]), "B": select_b(m1, S["b_per_domain"])}
    out["selection"] = selection
    conv_ok = {u: _at_least(c_teacher["T-conv"][u], c_teacher["T-def"][u], G["teacher_c_gap"]) for u in m1}
    need = G["imprint_units_needed"]
    out["imprint"] = {"teacher_c_gap": {u: c_teacher["T-conv"][u] - c_teacher["T-def"][u] for u in m1},
                      "ok": conv_ok, "needed": need,
                      "shift_on_student_prefixes": {u: shift.get(u) for u in m1},
                      "outcome": "go" if sum(conv_ok.values()) >= need else "no-go"}
    gap_ok = {u: _at_least(q["T-priv"][u], q["T-def"][u], G["gap_manipulation"]) for u in m4}
    out["gap"] = {"per_unit": {u: q["T-priv"][u] - q["T-def"][u] for u in m4}, "ok": gap_ok,
                  "outcome": "go" if sum(gap_ok.values()) >= G["gap_units_needed"] else "no-go"}
    out["proceed"] = bool(scorer["pass"]) and not extend
    return out


def stage0_b(cfg, *, s0d, start):
    """s0d: {method: {unit: [acc of the reruns (fraction)]}}; start: {unit: handoff acc (fraction)}."""
    G = cfg["gates"]
    out = {"rl": {}, "opd": {}}
    collapses = 0
    for method in ("rl", "opd"):
        for unit, values in s0d.get(method, {}).items():
            sd = statistics.stdev(values) * 100 if len(values) > 1 else None
            above = sum(v > start[unit] for v in values)
            below = sum(100 * (start[unit] - v) > G["collapse_pp"] for v in values)
            if method == "rl":
                collapses += below
            out[method][unit] = {"values": values, "sd_pp": sd, "above_start": above, "collapses": below,
                                 "start": start[unit]}
    rl_sd_ok = all(v["sd_pp"] is not None and v["sd_pp"] <= G["rl_sd_max_pp"] for v in out["rl"].values())
    gsm8k_ok = out["rl"].get("gsm8k", {}).get("above_start", 0) >= G["rl_gsm8k_above_start"]
    opd_ok = all(v["sd_pp"] is not None and v["sd_pp"] <= G["opd_sd_max_pp"] for v in out["opd"].values())
    out.update(rl_sd_pass=rl_sd_ok, rl_gsm8k_pass=gsm8k_ok, opd_sd_pass=opd_ok, rl_collapses=collapses,
               collapse_risk=collapses >= 2)
    base = len(cfg["seeds"]["grid"])
    more = base + len(cfg["seeds"]["grid_extra"])
    if not gsm8k_ok:
        out["decision"], out["grid_seed_count"] = "no-go: gsm8k RL not above start in 3 of 4 (check the setting)", 0
    elif not opd_ok and not G.get("override_opd_noise_gate"):
        out["decision"], out["grid_seed_count"] = "hold: OPD rerun SD above threshold (check the cause; set gates.override_opd_noise_gate to continue)", 0
    elif not rl_sd_ok:
        out["decision"], out["grid_seed_count"] = f"go with {more} grid seeds (RL rerun SD above threshold)", more
    else:
        out["decision"], out["grid_seed_count"] = "go", base
    return out


def allocation_gate(cfg, *, m3a_supported, d_mean):
    """M5 runs only if M3a is supported and mean D over group A - mean D over group B >= 6pp (d_mean in pp)."""
    gap = (d_mean["A"] - d_mean["B"]) if d_mean.get("A") is not None and d_mean.get("B") is not None else None
    go = bool(m3a_supported) and gap is not None and gap >= cfg["gates"]["allocation_d_gap_pp"]
    return {"m3a_supported": bool(m3a_supported), "d_gap_pp": gap, "go": go}


def washout_gate(cfg, *, pilot_diffs_pp):
    """pilot_diffs_pp: SFT-end (W - N) code accuracy differences of the pilot seeds, in pp."""
    G = cfg["gates"]
    mean = statistics.fmean(pilot_diffs_pp) if pilot_diffs_pp else None
    positive = sum(v > 0 for v in pilot_diffs_pp)
    go = mean is not None and mean >= G["washout_sft_gap_pp"] and positive >= G["washout_positive_pilots"]
    return {"pilot_diffs_pp": pilot_diffs_pp, "mean_pp": mean, "positive": positive, "go": go}


def m3_pilot_gate(cfg, *, d_mean_pp):
    """Before the full grid: D (OPD - RL, pp) on the highest-p and lowest-p included units, first two seeds.
    The remaining grid runs only if |D(low p) - D(high p)| >= m3_pilot_spread_pp: a smaller spread between the two
    extremes leaves the unit-level correlation of M3 without the range it needs."""
    values = list(d_mean_pp.values())
    spread = (d_mean_pp["low_p"] - d_mean_pp["high_p"]) if None not in values else None
    threshold = cfg["gates"]["m3_pilot_spread_pp"]
    return {"d_mean_pp": d_mean_pp, "spread_pp": spread, "threshold_pp": threshold,
            "go": spread is not None and abs(spread) >= threshold}
