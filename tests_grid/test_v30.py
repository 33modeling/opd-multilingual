"""opd-v30: registered queue, paired problems, worker order and one tiny run of every step. No downloads."""
from collections import Counter
import json
from pathlib import Path

import pytest
from test_v29 import PREVIOUS

from opdgrid import grid, v30
from opdgrid.cli import main
from opdgrid.report_all import STUDIES
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.status import BLOCK_LABEL, SOLO_BLOCKS
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = PREVIOUS + ",configs/v29.json"


def test_registered_queue_is_only_added_to(tmp_path):
    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))
    prev, study = grid.build_queue(ctx(BEFORE)), ctx(BEFORE + ",configs/v30.json")
    tasks = grid.build_queue(study)
    assert tasks[:len(prev)] == prev
    new, reg = tasks[len(prev):], read_json("configs/prereg-v30.json")
    assert len(new) == reg["new_tasks"] and sum(t["kind"] == "train" for t in new) == reg["new_training_runs"] == 128
    assert sha256_json(new) == reg["queue_sha256"] and sha256_json([t["id"] for t in new]) == reg["ids_sha256"]
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}
    assert Counter(t["params"]["plan"] for t in new if t["kind"] == "train") == {"opd": 64, "rl": 64}
    by = {t["id"]: t for t in tasks}
    for t in new:
        p = t["params"]
        assert t["block"] in BLOCK_LABEL
        if t["kind"] == "train" and p["seed"] in (581, 651):
            items = [x["item"] for x in v30.fixed_steps(study, p)]
            assert len(set(items)) == len(items) == p["updates"]
            pair = by[f"v30/own/{t['id'].split('/', 2)[2]}"]["params"]
            opd = [x["item"] for x in v30.fixed_steps(study, pair)]
            assert items == opd if p["plan"] == "opd" else not set(items) & set(opd)
    order = [t["block"].split("-")[0] for t in grid.run_order(tasks)]
    assert order.index("v30") > max(k for k, b in enumerate(order) if b == "v25")
    assert order.index("v30") < min(order.index(b) for b in grid.AFTER_V30)
    assert "v30" in STUDIES and "v30" in GRID_DESIGNS and "v30-prompt" in SOLO_BLOCKS
    script = Path("scripts/grid/run.sh").read_text()
    assert "CONFIG=$CONFIG,configs/v30.json" in script and "analysis/v30.json" in script
    with pytest.raises(ValueError, match="missing control"):
        v30.experiment(study, [t for t in prev if t["id"] != "rl/4b/mgsm-es/s581"])


def test_partial_seeds_are_counted_and_never_zero():
    cfg = {"v30": {"budgets": [2]}}
    arms = ("sft", "rl", "prompt", "own-2", "en-2", "resume-0", "resume-2")
    panels = [{"unit": "mgsm-zh", "student": "1.7b", "seed": s, "points": {a: f"{a}/{s}" for a in arms}} for s in (1, 2)]
    values = {"rl/1": {"r": 70.}, "rl/2": {"r": 80.}, "own-2/1": {"r": 95.}}
    cell = v30.summarize(cfg, panels, values)["mgsm-zh 1.7b"]
    assert cell["levels"]["own-2"]["seeds"] == 1 and cell["levels"]["en-2"]["r"] is None
    assert cell["differences"]["own-2 minus rl"]["r"]["mean"] == 25 and cell["differences"]["en-2 minus rl"]["r"]["pairs"] == 0
    text = v30.report({"measured": {"mgsm-zh 1.7b": cell}})
    assert "own-2 [1/2] r 95.00" in text and "en-2" not in text.split("mgsm-zh 1.7b", 1)[1]


def test_tiny_run_of_every_step(grid_env, grid_overrides, tmp_path, capsys):
    over = grid_overrides(grid_env, tmp_path / "runs")
    s = grid_env["models"]["Qwen3-0.6B"]
    over["grid"].update(students=[s], units=["mgsm-ru", "mgsm-en"], seeds=[1])
    over["grid"]["t_en"]["units"] = ["mgsm-ru"]
    over["eval"].update(samples=4)
    over["splits"]["mgsm"]["U"] = 6
    over["v30"] = {**read_json("configs/v30.json")["v30"], "students": [s], "seeds": [1], "languages": ["mgsm-ru"],
                   "teacher": over["grid"]["handoff_teacher"], "budgets": [1, 2], "replay_updates": 2,
                   "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    for t in grid.build_queue(ctx):
        if (t["block"] in ("targets", "handoff", "start") or t["id"].startswith("v30/")
                or t["id"] in ("rl/0.6b/mgsm-ru/s1", "rl/0.6b/mgsm-ru/s1/eval")):
            grid.execute(ctx, t)
            assert ctx.done(t)
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v30"]
    main(args)
    out = capsys.readouterr().out
    result = read_json(ctx.runs / "analysis" / "v30.json")
    check = result["records"]
    assert check["ok"], check["problems"]
    assert check["finished"] == check["curves"] == 4 and not check["missing_evaluations"]
    assert result["measured"] == v30.analyze(ctx)["measured"]
    for arm in ("prompt", "own-1", "en-2", "resume-0", "resume-2"):
        assert f"  {arm} [1/1] r " in out
    done = ctx.complete
    first = done("v30/en/0.6b/mgsm-ru/s1")
    assert done("v30/own/0.6b/mgsm-ru/s1")["start_policy_hash"] == first["start_policy_hash"]
    assert done("v30/resume-2/0.6b/mgsm-ru/s1")["start_policy_hash"] == done("v30/own/0.6b/mgsm-ru/s1")["final_policy_hash"]
    ups = read_jsonl(ctx.runs / grid.PAIR / "v30/en/0.6b/mgsm-ru/s1" / "updates.jsonl")
    assert {u["unit"] for u in ups} == {"mgsm-en"}
    ends = {r["arm"]: r for r in read_jsonl(check["file"]) if r["series"] == "endpoint"}
    assert ends["en-1"]["unit"] == "mgsm-ru" and ends["en-1"]["policy_hash"] == first["update_snapshots"]["1"]["policy_hash"]
    path = ctx.runs / grid.PAIR / "v30/en/0.6b/mgsm-ru/s1/eval/eval.json"
    write_json(path, {**read_json(path), "policy_hash": "incorrect"})
    with pytest.raises(SystemExit):
        main([*args, "--records"])
