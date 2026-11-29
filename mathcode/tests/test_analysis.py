"""Verdict functions on synthetic run files (no models): M1a/M1b reporting condition, M3a-c Spearman, M4, gates."""
import json
import random

from mcopd.records import write_rows
from mcopd.util import T10, write_json


def put_eval(runs, id, acc, c, *, pair="main", items=10, fmt=0.9):
    folder = runs / pair / id
    rows = []
    for k in range(items):
        rows.append({"id": f"x:{k}", "set": "x", "lenient": float(k < round(acc * items)), "c": float(k < round(c * items)),
                     "format": 1.0})
    write_rows(folder / "eval.rows.jsonl.gz", rows)
    combined = {"acc": acc, "c_acc": c, "format_acc": fmt, "strict_acc": acc / 2, "lenient_pass_at_k": min(1., acc * 1.5)}
    write_json(folder / "COMPLETE.json", {"acc": acc, "combined": combined, "rows": str(folder / "eval.rows.jsonl.gz")})


def make_runs(tmp_path, *, m1_sign_flip=False):
    from mcopd.experiment import Context, load_config
    cfg = load_config(overrides={"paths": {"runs": "runs", "data": "unused.json"}, "analysis": {"bootstrap": 100}})
    ctx = Context(cfg, root=tmp_path)
    runs = ctx.runs
    rng = random.Random(1)
    units = list(T10)
    g = {u: 0.05 * i for i, u in enumerate(units)}
    p = {u: 0.6 - 0.05 * i for i, u in enumerate(units)}
    sel = {"M1": ["gsm8k", "algebra", "mbpp", "kc-leetcode"], "M4": ["kc-taco", "kc-algorithm", "geometry", "number_theory"],
           "M5": {"A": ["kc-taco", "kc-algorithm"], "B": ["gsm8k", "algebra"]},
           "M6": {"W": units, "N": units[:6], "eval": ["mbpp", "kc-leetcode"], "rl": "gsm8k"},
           "B": ["gsm8k", "mbpp"], "S0d": ["gsm8k", "mbpp"], "X": ["gsm8k", "mbpp"]}
    a = {"handoff_updates": 32, "handoff_units": units, "included": units, "selection": sel,
         "imprint": {"outcome": "go"}, "gap": {"outcome": "go"}, "g": g, "p": p, "range": {"pass": True},
         "m3_mode": "verdict", "proceed": True}
    write_json(runs / "main/gates/a-u32/COMPLETE.json", a)
    write_json(runs / "main/gates/b/COMPLETE.json", {"grid_seed_count": 4, "rl_sd_pass": True, "rl_gsm8k_pass": True})
    write_json(runs / "main/gates/m5/COMPLETE.json", {"go": False})
    write_json(runs / "main/gates/m6/COMPLETE.json", {"go": False})
    seeds = cfg["seeds"]["grid"]
    for u in units:
        for s in seeds:
            start = 0.4
            put_eval(runs, f"start/s{s}-u32/{u}", start, 0.1)
            rl = start + 0.05 + rng.gauss(0, 0.005)
            opd = rl - 0.05 + g[u] * 0.6 + rng.gauss(0, 0.005)
            put_eval(runs, f"g/rl-{u}-s{s}/eval-{u}", rl, 0.1)
            put_eval(runs, f"g/opd-{u}-s{s}/eval-{u}", opd, 0.1)
            put_eval(runs, f"gref/sft-{u}-s{s}/eval-{u}", 0.45, 0.12)
            cross = ["mbpp", "humaneval"] if u in units[:6] else ["gsm8k"]
            for x in cross:
                put_eval(runs, f"g/rl-{u}-s{s}/eval-{x}", 0.3, 0.1)
                put_eval(runs, f"start/s{s}-u32/{x}", 0.32, 0.1)
            write_json(runs / f"main/g/opd-{u}-s{s}/COMPLETE.json",
                       {"records": {"opd": {"kl_share_convention": 0.2, "token_share_convention": 0.1,
                                            "kl_share": {"first": 0.3}, "token_share": {"first": 0.1}}}})
    for i, u in enumerate(sel["M1"]):
        for s in seeds:
            shift = -0.05 if (m1_sign_flip and i < 2) else 0.2
            put_eval(runs, f"i/sft-tconv-{u}-s{s}/eval-{u}", 0.45, 0.12 + 0.3)
            put_eval(runs, f"i/opd-tconv-{u}-s{s}/eval-{u}", 0.44, 0.1 + shift + rng.gauss(0, 0.002))
            write_json(runs / f"main/i/opd-tconv-{u}-s{s}/COMPLETE.json",
                       {"records": {"opd": {"kl_share_convention": 0.3 + rng.gauss(0, 0.01), "token_share_convention": 0.1,
                                            "kl_share": {"first": 0.3}, "token_share": {"first": 0.1}}}})
    for u in sel["M4"]:
        for s in seeds:
            base = json.loads((runs / f"main/g/opd-{u}-s{s}/eval-{u}/COMPLETE.json").read_text())["acc"]
            put_eval(runs, f"k/opd-tpriv-{u}-s{s}/eval-{u}", base + 0.03 + rng.gauss(0, 0.004), 0.08)
    return ctx


def test_verdicts_on_synthetic_runs(tmp_path):
    from mcopd.analysis import verdicts
    v = verdicts(make_runs(tmp_path))
    assert v["M1a"]["status"] == "supported" and v["M1b"]["status"] == "supported"
    assert v["M1b"]["test"]["n"] == 16 and v["M1b"]["test"]["df"] == 15
    assert v["M1c"]["transfer_ratio"] is not None
    assert v["M2a"]["status"] == "record" and v["M2a"]["T-conv_minus_T-def_convention_kl_share_pp"]["mean"] > 5
    assert v["M3a"]["status"] == "supported" and v["M3a"]["test"]["method"] == "exact"
    assert v["M3a"]["test"]["rho"] > 0.9 and v["M3a"]["mixed_model_slope"]["beta"] > 0
    assert v["M3c"]["status"] == "supported"
    assert v["M3d"]["status"] == "record" and v["M3d"]["tests"]["g"]["rho"] > 0.9 and "s_p" in v["M3d"]["predictors"]
    assert v["M4"]["status"] == "supported" and v["M4"]["item_bootstrap"] is not None
    assert v["M5"]["status"] == "not run (condition not met)"
    assert v["M6a"]["status"] == "not measured (gate no-go)"
    assert v["M2b"]["status"] == "incomplete"          # M1b supported but block B not run
    gx = v["G-x"]
    assert gx["status"] == "record" and abs(gx["change_pp"]["math rl -> mbpp"]["mean"] + 10) < 1e-9  # 0.30 vs the start 0.40
    assert set(v["holm_family"]) == {"M1b", "M3a", "M3a-p", "M4"}
    assert all(v[h]["p_holm"] >= v[h]["test"]["p"] for h in v["holm_family"])


def test_reporting_condition_blocks_support(tmp_path):
    from mcopd.analysis import verdicts
    v = verdicts(make_runs(tmp_path, m1_sign_flip=True))
    m1b = v["M1b"]
    assert m1b["positive_units"] == 2
    assert m1b["status"] in ("pair test significant; reporting condition not met", "not supported")


def test_allocation_gate_from_files(tmp_path):
    from mcopd.experiment import gate_allocation
    ctx = make_runs(tmp_path)
    out = gate_allocation(ctx, None)
    assert out["m3a_supported"] and out["d_gap_pp"] is not None


def test_allocation_gate_when_gate_b_says_no_go(tmp_path):
    # Multilingual H100 run 2026-11-27: gate B returned grid_seed_count 0, the seed list came out empty and gates/m5
    # raised StatisticsError. The grid now is read on the pre-registered seeds as a record.
    from mcopd.analysis import verdicts
    from mcopd.experiment import gate_allocation
    ctx = make_runs(tmp_path)
    write_json(ctx.runs / "main/gates/b/COMPLETE.json",
               {"grid_seed_count": 0, "decision": "no-go: gsm8k RL not above start in 3 of 4 (check the setting)",
                "rl_sd_pass": True, "rl_gsm8k_pass": False})
    out = gate_allocation(ctx, None)
    assert out["go"] is False and out["d_gap_pp"] is not None and out["gate_b"].startswith("no-go")
    assert out["M3a"]["status"].startswith("record (gate B")
    v = verdicts(ctx)
    assert v["M3a"]["status"].startswith("record (gate B") and "M3a" not in v["holm_family"]
