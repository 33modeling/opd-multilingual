"""opd-v35: registered queue, the prefix of opd-v31, new solutions for a repeated problem and one tiny run."""
import json
from pathlib import Path

import pytest
from test_v34 import BEFORE as BASE

from opdgrid import grid, v31, v35
from opdgrid.cli import main
from opdgrid.report_all import STUDIES
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.status import BLOCK_LABEL
from opdgrid.train import rollout_seeds
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = BASE + ",configs/v34.json"


def test_registered_queue_is_only_added_to(tmp_path):
    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))
    prev, study = grid.build_queue(ctx(BEFORE)), ctx(BEFORE + ",configs/v35.json")
    tasks = grid.build_queue(study)
    assert tasks[:len(prev)] == prev
    new, reg = tasks[len(prev):], read_json("configs/prereg-v35.json")
    assert len(new) == reg["new_tasks"] and sum(t["kind"] == "train" for t in new) == reg["new_training_runs"] == 16
    assert sha256_json(new) == reg["queue_sha256"] and sha256_json([t["id"] for t in new]) == reg["ids_sha256"]
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}
    assert all(t["block"] in BLOCK_LABEL for t in new)
    by = {t["id"]: t["params"] for t in tasks}
    for seed in (581, 651):
        a, b, old = (v35.fixed_steps(study, by[f"v35/{x}/1.7b/s{seed}"]) for x in ("new", "same", "new"))
        old = v31.fixed_steps(study, by[f"v31/en/1.7b/s{seed}"])
        assert a == old[:4] and len({x["item"] for x in a}) == 4   # the same problems and rollout seeds as opd-v31
        assert b[0] == a[0] and len(b) == 8 and {x["item"] for x in b} == {a[0]["item"]}
        seeds = [s for x in b for s in rollout_seeds(seed, "r", x["item"], x["unit"], x["cycle"], 4)]
        assert len(set(seeds)) == 32   # every repetition samples new solutions
    blocks = [t["block"].split("-")[0] for t in grid.run_order(tasks)]
    assert max(k for k, b in enumerate(blocks) if b == "v31") < blocks.index("v35") < blocks.index("v30")
    assert "v35" in STUDIES and "v35" in GRID_DESIGNS
    script = Path("scripts/grid/run.sh").read_text()
    assert all(x in script for x in ("CONFIG=$CONFIG,configs/v35.json", "v35 --records", "analysis/v35.json"))
    with pytest.raises(ValueError, match="missing or different control"):
        v35.experiment(study, [t for t in prev if t["id"] != "v31/en/1.7b/s581/eval-u8/mgsm-bn"])


def test_partial_seeds_are_counted_and_never_zero():
    cfg = {k: read_json(f"configs/{k}.json")[k] for k in ("v22", "v31", "v35")}
    every = v35.languages(cfg["v22"])
    panels = [{"seed": s, "points": {a: {u: f"{a}/{u}/{s}" for u in every} for a in v35.order(cfg)}} for s in (1, 2)]
    values = {f"{a}/{u}/1": {"r": 90. if a != "rl" else 60., "acc": 50., "numeric_joint": 40., "truncated": 0.}
              for a in ("rl", "new-1", "new-4", "same-4") for u in every}
    values["rl/mgsm-bn/2"] = values["rl/mgsm-bn/1"]
    m = v35.summarize(cfg, panels, values)
    bn = m["differences"]["bn"]
    assert bn["new-1 minus rl"]["r"] == {"mean": 30, "pairs": 1, "ci95": None}
    assert bn["new-4 minus same-4"]["r"]["mean"] == 0 and bn["new-8 minus same-8"]["r"]["pairs"] == 0
    text = v35.report({"measured": m})
    assert "seeds 1/2" in text and "new-8" not in text.split("brackets", 1)[1]
    assert "no finished evaluation yet" in v35.report({"measured": v35.summarize(cfg, panels, {})})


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
                   "anchors": ["mgsm-en"], "targets": ["mgsm-ru"], "same_branch": {}, "budgets": [2, 4],
                   "record": {"snapshot_every": 1, "max_gap_updates": 1}}
    over["v35"] = {**read_json("configs/v35.json")["v35"], "student": s, "teacher": teacher, "seeds": [1],
                   "arms": {"new": {"updates": 2, "evaluate": [1, 2]},
                            "same": {"updates": 4, "evaluate": [2, 4]}}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    for t in grid.build_queue(ctx):
        if t["block"] in ("targets", "handoff") or t["id"].startswith(("v22/start/", "v22/rl/", "v31/", "v35/")):
            grid.execute(ctx, t)
            assert ctx.done(t), t["id"]
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v35"]
    main([*args, "--records"])
    check_out = capsys.readouterr().out
    assert "2 finished" in check_out and "PROBLEM" not in check_out
    root, end = ctx.runs / grid.PAIR, "0.6b/s1"
    ups = read_jsonl(root / f"v35/same/{end}/updates.jsonl")
    assert len({u["item"] for u in ups}) == 1 and [u["cycle"] for u in ups] == [2, 3, 4, 5]
    # the arm "new" is the beginning of the opd-v31 run: the same adapters after 1 and 2 updates
    mine, old = ctx.complete(f"v35/new/{end}"), ctx.complete(f"v31/en/{end}")
    assert mine["update_snapshots"]["1"]["policy_hash"] == old["update_snapshots"]["1"]["policy_hash"]
    assert mine["start_policy_hash"] == ctx.complete(f"v22/rl/{end}")["final_policy_hash"]
    path = root / f"v35/same/{end}/eval/mgsm-en/eval.json"
    write_json(path, {**read_json(path), "policy_hash": "incorrect"})
    with pytest.raises(SystemExit):
        main([*args, "--records"])
