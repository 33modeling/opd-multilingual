import json
from pathlib import Path

from mcopd import gates as G
from mcopd.util import T10

CFG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text())
UNITS = list(T10)


def synthetic(p_values, q_values, c_gap=0.5, priv_gap=0.2):
    seeds = [1, 2]
    p_strict = {s: dict(p_values) for s in seeds}
    p_len = {s: {u: v / 0.95 for u, v in p_values.items()} for s in seeds}
    c_s = {s: {u: 0.1 for u in UNITS} for s in seeds}
    q = {"T-def": dict(q_values), "T-conv": dict(q_values), "T-priv": {u: v + priv_gap for u, v in q_values.items()}}
    c_t = {"T-def": {u: 0.2 for u in UNITS}, "T-conv": {u: 0.2 + c_gap for u in UNITS}, "T-priv": {u: 0.2 for u in UNITS}}
    return dict(q=q, c_teacher=c_t, p_strict=p_strict, p_lenient=p_len, c_student=c_s, shift={})


def test_handoff_unit_rule():
    out = G.handoff_units({1: {"gsm8k": 60, "kc-taco": 33}, 2: {"gsm8k": 59, "kc-taco": 31}}, 32)
    assert out["units"] == ["gsm8k"] and out["excluded"] == ["kc-taco"] and out["min_verified"]["kc-taco"] == 31


def test_scorer_gate():
    rates = {u: 1.0 for u in UNITS}
    assert G.scorer_gate(rates, CFG["gates"])["pass"]
    assert not G.scorer_gate({**rates, "kc-taco": 0.97}, CFG["gates"])["pass"]
    assert not G.scorer_gate({**rates, "geometry": 0.985}, CFG["gates"])["pass"]
    assert G.scorer_gate({**rates, "mbpp": 0.985}, CFG["gates"])["pass"]


def test_stage0_a_inclusion_selection_and_manipulation_gates():
    p = dict(zip(UNITS, [0.5, 0.4, 0.45, 0.2, 0.15, 0.1, 0.35, 0.3, 0.04, 0.12]))
    q = dict(zip(UNITS, [0.8, 0.7, 0.75, 0.5, 0.4, 0.3, 0.6, 0.6, 0.3, 0.5]))
    scorer = {"pass": True}
    out = G.stage0_a(CFG, handoff={"units": UNITS}, scorer=scorer, handoff_updates=32, **synthetic(p, q))
    assert "kc-algorithm" not in out["included"]          # p 0.04 < 0.05
    assert out["selection"]["M1"] == ["gsm8k", "prealgebra", "mbpp", "kc-leetcode"]
    assert out["selection"]["M4"] == ["geometry", "kc-taco", "counting_and_probability", "number_theory"]
    assert out["selection"]["B"] == ["gsm8k", "mbpp"]
    assert out["selection"]["S0d"] == ["gsm8k", "mbpp"] and out["selection"]["X"] == ["gsm8k", "mbpp"]
    m6 = out["selection"]["M6"]
    assert m6["W"] == UNITS and m6["N"] == UNITS[:6] and m6["eval"] == ["mbpp", "kc-leetcode"] and m6["rl"] == "gsm8k"
    g = out["g"]
    assert out["selection"]["M5"]["A"] == sorted(out["included"], key=lambda u: (-g[u], UNITS.index(u)))[:2]
    assert not set(out["selection"]["M5"]["A"]) & set(out["selection"]["M5"]["B"])
    assert out["imprint"]["outcome"] == "go" and out["gap"]["outcome"] == "go" and out["proceed"]
    assert out["range"]["pass"] == (max(g[u] for u in out["included"]) - min(g[u] for u in out["included"]) >= 0.15)
    none = G.stage0_a(CFG, handoff={"units": UNITS}, scorer=scorer, handoff_updates=32,
                      **synthetic(p, q, c_gap=0.1, priv_gap=0.05))
    assert none["imprint"]["outcome"] == "no-go" and none["gap"]["outcome"] == "no-go"
    bad = G.stage0_a(CFG, handoff={"units": UNITS}, scorer={"pass": False}, handoff_updates=32, **synthetic(p, q))
    assert not bad["proceed"]


def test_format_gate_extends_once_then_drops():
    p = {u: 0.3 for u in UNITS}
    q = {u: 0.6 for u in UNITS}
    inputs = synthetic(p, q)
    inputs["p_lenient"] = {s: {u: (0.6 if u == "kc-taco" else 0.32) for u in UNITS} for s in inputs["p_strict"]}
    first = G.stage0_a(CFG, handoff={"units": UNITS}, scorer={"pass": True}, handoff_updates=32, **inputs)
    assert first["extend_handoff"] and not first["proceed"] and "kc-taco" in first["format"]["fail"]
    second = G.stage0_a(CFG, handoff={"units": UNITS}, scorer={"pass": True}, handoff_updates=48, **inputs)
    assert not second["extend_handoff"] and "kc-taco" not in second["included"] and second["proceed"]


def test_stage0_b_noise_rules():
    start = {"gsm8k": 0.50, "mbpp": 0.20}
    ok = G.stage0_b(CFG, s0d={"rl": {"gsm8k": [0.52, 0.53, 0.55, 0.51], "mbpp": [0.21, 0.22, 0.20, 0.23]},
                              "opd": {"gsm8k": [0.50, 0.505, 0.51, 0.50], "mbpp": [0.2, 0.2, 0.21, 0.2]}}, start=start)
    assert ok["decision"] == "go" and ok["grid_seed_count"] == 4
    noisy = G.stage0_b(CFG, s0d={"rl": {"gsm8k": [0.52, 0.60, 0.55, 0.51], "mbpp": [0.21, 0.22, 0.20, 0.23]},
                                 "opd": {"gsm8k": [0.5] * 4, "mbpp": [0.2] * 4}}, start=start)
    assert noisy["grid_seed_count"] == 6
    bad = G.stage0_b(CFG, s0d={"rl": {"gsm8k": [0.49, 0.48, 0.55, 0.41], "mbpp": [0.21] * 4},
                               "opd": {"gsm8k": [0.5] * 4, "mbpp": [0.2] * 4}}, start=start)
    assert bad["grid_seed_count"] == 0 and bad["rl_collapses"] == 1


def test_conditional_gates():
    assert G.allocation_gate(CFG, m3a_supported=True, d_mean={"A": 5.0, "B": -2.0})["go"]
    assert not G.allocation_gate(CFG, m3a_supported=True, d_mean={"A": 3.0, "B": -2.0})["go"]
    assert not G.allocation_gate(CFG, m3a_supported=False, d_mean={"A": 9.0, "B": -2.0})["go"]
    assert G.washout_gate(CFG, pilot_diffs_pp=[3, 2, -1, 4])["go"]
    assert not G.washout_gate(CFG, pilot_diffs_pp=[3, -2, -1, 4])["go"]


def test_m3_pilot_gate():
    from mcopd.experiment import load_config
    from mcopd.gates import m3_pilot_gate
    cfg = load_config()
    assert m3_pilot_gate(cfg, d_mean_pp={"high_p": -5.0, "low_p": 1.0})["go"]          # spread +6
    assert m3_pilot_gate(cfg, d_mean_pp={"high_p": 2.0, "low_p": -3.0})["go"]          # spread -5 (g direction)
    out = m3_pilot_gate(cfg, d_mean_pp={"high_p": -2.0, "low_p": 0.5})
    assert not out["go"] and out["spread_pp"] == 2.5
