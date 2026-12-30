"""opd-v26 preregistration, parallel problem alignment, projection and statistical controls."""
import math
from itertools import product
from pathlib import Path

import pytest
from test_v25 import OLD

from opdgrid import grid, v26
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.rescore import tests_of as extract_tests
from opdgrid.status import BLOCK_LABEL
from opdgrid.util import read_json, sha256_file, sha256_json

PREVIOUS = OLD + ",configs/v25.json,configs/v22.json,configs/v23.json"


def context(tmp_path, config=PREVIOUS + ",configs/v26.json"):
    return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}), root=".")


def test_registered_queue_preserves_earlier_plans(tmp_path):
    ctx = context(tmp_path)
    prev = grid.build_queue(context(tmp_path, PREVIOUS))
    tasks = grid.build_queue(ctx)
    assert tasks[:len(prev)] == prev
    added = tasks[len(prev):]
    reg = read_json("configs/prereg-v26.json")
    assert len(added) == reg["new_tasks"] == 576
    assert [t["id"] for t in added] == reg["tasks"]
    assert sha256_json(added) == reg["queue_sha256"]
    assert sum(t["kind"] == "train" for t in added) == reg["new_training_runs"] == 192
    assert {k: sha256_file(k) for k in reg["sha256"]} == reg["sha256"]
    before = {t["id"] for t in prev}
    for t in added:
        assert t["block"] in BLOCK_LABEL and t["id"] not in before
        assert set(t["deps"]) <= before
        before.add(t["id"])
    assert "v26" in GRID_DESIGNS
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v26" in STUDIES and "opdgrid.report_all" in script
    for text in ("CONFIG=$CONFIG,configs/v26.json", "v26 --records", "analysis/v26.json"):
        assert text in script
    with pytest.raises(ValueError, match="handoff"):
        v26.experiment(ctx, [t for t in prev if t["id"] != "handoff/1.7b/s661"])


def test_parallel_data_and_plans(tmp_path):
    ctx = context(tmp_path)
    V = ctx.cfg["v26"]
    a, b = V["languages"]
    items = [[(q["id"], q["gold"]) for q in ctx.dataset.eval_problems(u)] for u in [a, b]]
    assert items[0] == items[1] and len(items[0]) == 500
    seen = {}
    for arm, _, t in v26.train_runs(ctx):
        p = t["params"]
        s, seed = arm["student"], arm["seed"]
        assert p["start"] == f"handoff/{grid.tag(s)}/s{seed}"
        assert p["rollout_samples"] == 4 and p["rollout_budget"] == 512
        assert p["updates"] == 128 and p["snapshot_every"] == 25
        steps = v26.fixed_steps(ctx, p, 128)
        order = [x["item"] for x in steps]
        assert all("candidates" not in x for x in steps)
        assert len(set(order)) == 128 and seen.setdefault(seed, order) == order
    assert len(seen) == 8
    original = ctx.splits
    ctx.splits = lambda seed, lang: {**original(seed, lang), "U": []} if lang == a else original(seed, lang)
    with pytest.raises(ValueError, match="aligned"):
        v26.fixed_steps(ctx, p, 128)


def test_all_binary_groups():
    from opdgrid.train import grpo_advantages
    from opdgrid.v21 import without_language_mean
    for r in product((0, 1), repeat=4):
        raw = grpo_advantages(r).tolist()
        for labels in product((0, 1), repeat=4):
            plain, within, scaled = (v26.advantages(r, labels, a).tolist() for a in v26.ARMS)
            assert plain == raw
            assert within == pytest.approx(without_language_mean(raw, labels), abs=1e-6)
            for label in (0, 1):
                assert abs(sum(x for x, m in zip(within, labels) if m == label)) < 1e-6
            assert math.hypot(*scaled) == pytest.approx(math.hypot(*within))
            assert math.hypot(*within) <= math.hypot(*raw) + 1e-6
            if len(set(labels)) == 1:
                assert within == scaled == plain
            if list(r) == list(labels):
                assert scaled == within == [0.] * 4


def test_paired_estimates_aggregate_sizes_and_withhold_partial_families(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    synthetic = {}
    for c in v26.cells(ctx.cfg):
        for p, ev in c["evals"].items():
            r = 96
            if c["unit"] == "mgsm-bn" and p != "start":
                r = {"plain-512": 60, "within-512": 92, "scaled-512": 67}.get(p, 65)
                r += 2 * int("4B" in c["student"])
            synthetic[ev] = {"r": r, "acc": 50}
    monkeypatch.setattr(v26, "record", lambda ctx, ev: synthetic.get(ev))
    result = v26.analyze(ctx)
    assert len(extract_tests(result)) == 5
    assert [t["mean"] for t in result["tests"].values()] == [35, 32, 32, 25, 5]
    for t in result["tests"].values():
        assert t["seeds"] == 8 and t["p"] == 1 / 256 and t["p_holm"] == 5 / 256
        assert t["verdict"] == "supported"
    synthetic.pop("v26/plain-512/4b/mgsm-de/s661/eval")
    partial = v26.analyze(ctx)
    assert partial["tests"]["D1"]["seeds"] == 7
    assert all(t["verdict"] == "incomplete" and t["p_holm"] is None for t in partial["tests"].values())
    assert "7/8 seeds" in v26.report(partial)
