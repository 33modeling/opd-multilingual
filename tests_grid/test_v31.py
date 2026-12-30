"""opd-v31: registered queue, equal problems in every arm, every anchor on every target and one tiny run. No downloads."""
from collections import Counter
import json
from pathlib import Path

import pytest
from test_v30 import BEFORE

from opdgrid import grid, v31
from opdgrid.cli import main
from opdgrid.report_all import STUDIES
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.status import BLOCK_LABEL
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

PREVIOUS = BEFORE + ",configs/v30.json"


def test_registered_queue_is_only_added_to(tmp_path):
    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))
    prev, study = grid.build_queue(ctx(PREVIOUS)), ctx(PREVIOUS + ",configs/v31.json")
    tasks = grid.build_queue(study)
    assert tasks[:len(prev)] == prev
    new, reg = tasks[len(prev):], read_json("configs/prereg-v31.json")
    assert len(new) == reg["new_tasks"] and sum(t["kind"] == "train" for t in new) == reg["new_training_runs"] == 48
    assert sha256_json(new) == reg["queue_sha256"] and sha256_json([t["id"] for t in new]) == reg["ids_sha256"]
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}
    assert all(t["block"] in BLOCK_LABEL for t in new)
    by = {t["id"]: t["params"] for t in new}
    for seed in (581, 651):
        steps = {a: v31.fixed_steps(study, by[f"v31/{a}/1.7b/s{seed}"]) for a in v31.arms(study.cfg)}
        items = [x["item"] for x in steps["all"]]
        assert len(set(items)) == 32 and all([x["item"] for x in s] == items for s in steps.values())
        assert Counter(x["unit"] for x in steps["four"]) == dict.fromkeys(("mgsm-en", "mgsm-es", "mgsm-zh", "mgsm-ja"), 8)
        assert set(Counter(x["unit"] for x in steps["all"]).values()) == {4}
        assert Counter(x["unit"] for x in steps["all"][:8]) == dict.fromkeys(
            study.cfg["v31"]["targets"] + study.cfg["v31"]["anchors"], 1)
    order = [t["block"].split("-")[0] for t in grid.run_order(tasks)]
    assert order.index("v31") < min(order.index(b) for b in grid.AFTER_V30)
    assert max(k for k, b in enumerate(order) if b == "v31") < min(order.index("v30"), len(order))   # the abstract first
    assert "v31" in STUDIES and "v31" in GRID_DESIGNS
    script = Path("scripts/grid/run.sh").read_text()
    assert "CONFIG=$CONFIG,configs/v31.json" in script and "analysis/v31.json" in script
    with pytest.raises(ValueError, match="missing control"):
        v31.experiment(study, [t for t in prev if t["id"] != "v22/rl/1.7b/s581"])


def test_every_anchor_is_read_on_every_target_and_missing_is_never_zero():
    cfg = {"v31": read_json("configs/v31.json")["v31"], "v22": read_json("configs/v22.json")["v22"]}
    cfg["v31"]["budgets"] = [8]
    every = v31.languages(cfg["v22"])
    names = ("sft", "rl", *(f"{a}-8" for a in v31.arms(cfg)))
    panels = [{"seed": s, "points": {a: {u: f"{a}/{u}/{s}" for u in every} for a in names}} for s in (1, 2)]
    values = {f"{a}/{u}/1": {"r": 70., "acc": 50., "numeric_joint": 40., "truncated": 1.} for a in names for u in every}
    values["ja-8/mgsm-bn/1"] = {"r": 90., "acc": 50., "numeric_joint": 45., "truncated": 1.}
    m = v31.summarize(cfg, panels, values)
    assert m["transfer"]["ja->bn at 8"]["r"]["mean"] == 20 and len(m["transfer"]) == 16
    assert set(m["same_branch_minus_other_anchors"]) == {"en->de at 8", "es->fr at 8"}
    assert m["same_branch_minus_other_anchors"]["en->de at 8"]["r"] == {"mean": 0, "pairs": 1, "ci95": None}
    text = v31.report({"measured": m})
    assert "bn[1] 90.00/50.00/45.00" in text and "seeds 1/2" in text
    assert "no finished evaluation yet" in v31.report({"measured": v31.summarize(cfg, panels, {})})


def test_tiny_run(grid_env, grid_overrides, tmp_path, capsys):
    over = grid_overrides(grid_env, tmp_path / "runs")
    s, teacher = grid_env["models"]["Qwen3-0.6B"], grid_env["models"]["Qwen3-1.7B"]
    over["eval"].update(samples=4)
    over["v22"] = {**read_json("configs/v22.json")["v22"], "students": [s], "teacher": teacher, "seeds": [1],
                   "groups": {"a": ["mgsm-en"], "b": ["mgsm-ru"]}, "mismatched": {"m": ["mgsm-en", "mgsm-ru"]},
                   "other_route": "a", "other_units": ["gsm8k"], "code_units": ["mbpp"],
                   "teacher_updates_per_language": 1, "student_updates_per_language": 1,
                   "eval": {"language_limit": 2, "other_limit": 1, "teacher_limit": 2},
                   "record": {"snapshot_every": 2, "max_gap_updates": 2}}
    over["v31"] = {**read_json("configs/v31.json")["v31"], "student": s, "teacher": teacher, "seeds": [1],
                   "anchors": ["mgsm-en"], "targets": ["mgsm-ru"], "same_branch": {}, "budgets": [1, 2],
                   "record": {"snapshot_every": 1, "max_gap_updates": 1}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    for t in grid.build_queue(ctx):
        if t["block"] in ("targets", "handoff") or t["id"].startswith(("v22/start/", "v22/rl/", "v31/")):
            grid.execute(ctx, t)
            assert ctx.done(t), t["id"]
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v31"]
    main(args)
    out = capsys.readouterr().out
    result = read_json(ctx.runs / "analysis" / "v31.json")
    check = result["records"]
    assert check["ok"], check["problems"]
    assert check["finished"] == len(v31.arms(ctx.cfg)) and not check["missing_evaluations"]
    assert result["measured"] == v31.analyze(ctx)["measured"] and "four-1 minus rl: r " in out
    end = "0.6b/s1"
    ups = read_jsonl(ctx.runs / grid.PAIR / f"v31/four/{end}" / "updates.jsonl")
    assert [u["unit"] for u in ups] == ["mgsm-en"] * 2
    assert [u["unit"] for u in read_jsonl(ctx.runs / grid.PAIR / f"v31/all/{end}" / "updates.jsonl")] == ["mgsm-en", "mgsm-ru"]
    assert ctx.complete(f"v31/four/{end}")["start_policy_hash"] == ctx.complete(f"v22/rl/{end}")["final_policy_hash"]
    path = ctx.runs / grid.PAIR / f"v31/four/{end}/eval/mgsm-en/eval.json"
    write_json(path, {**read_json(path), "policy_hash": "incorrect"})
    with pytest.raises(SystemExit):
        main([*args, "--records"])
