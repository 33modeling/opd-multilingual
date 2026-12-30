"""opd-v33: independent units, unchanged queue, threshold boundaries and tiny CPU replication."""
from pathlib import Path

import pytest
from test_v32 import BEFORE as BASE

from opdgrid import grid, v33
from opdgrid.cli import main
from opdgrid.report_all import STUDIES
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.status import BLOCK_LABEL, SOLO_BLOCKS
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = BASE + ",configs/v32.json"


def test_queue(tmp_path):
    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))
    old = grid.build_queue(ctx(BEFORE))
    study = ctx(BEFORE + ",configs/v33.json")
    tasks = grid.build_queue(study)
    new = tasks[len(old):]
    assert tasks[:len(old)] == old and grid.run_order(tasks)[:len(old)] == grid.run_order(old)
    assert len(new) == 864 and len({t["id"] for t in tasks}) == len(tasks)
    assert all(t["block"] in BLOCK_LABEL for t in new)
    assert "v33-start" in SOLO_BLOCKS and "v33" in STUDIES and "v33" in GRID_DESIGNS
    script = Path("scripts/grid/run.sh").read_text()
    assert all(s in script for s in ("CONFIG=$CONFIG,configs/v33.json", "v33 --records", "analysis/v33.json"))
    by = {t["id"]: t for t in tasks}
    assert sum(t["kind"] == "train" for t in new) == 48
    for t in new:
        p = t["params"]
        if t["kind"] == "train":
            original = by[f"v22/rl/1.7b/s{p['seed']}"]["params"]
            assert p == {**original, "student": p["student"], "start": t["deps"][0], "snapshot_every": 25}
            assert by[p["start"]]["params"]["student"] == p["student"]
            assert p["rollout_budget"] == 1024 and len(p["units"]) == 8
        elif not p.get("curve"):
            assert p["samples"] == 4 and p["limit"] == 200 and p["language"]
    with pytest.raises(ValueError, match="control"):
        v33.experiment(study, [t for t in old if t["id"] != "v22/start/1.7b/s581/mgsm-en"])
    reg = read_json("configs/prereg-v33.json")
    assert sha256_json(new) == reg["queue_sha256"]
    assert sha256_json([t["id"] for t in new]) == reg["ids_sha256"]
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}


def test_same_responses_at_all_four_cutoffs():
    rows = [{"r": r, "lenient": 1} for r in (None, .249, .25, .499, .5, .75, .90)]
    rows.append({"r": 1., "lenient": 0})
    assert v33.sensitivity(rows) == dict(responses=8, correct=7, correct_below_or_missing=4,
                                         j25=62.5, j50=37.5, j75=25., j90=12.5)
    with pytest.raises(ValueError):
        v33.sensitivity([{"r": float("nan"), "lenient": 1}])


def test_unpaired_runs_do_not_change_means():
    cfg = {"v22": {**read_json("configs/v22.json")["v22"], "students": ["s"], "seeds": [1, 2, 3]},
           "v33": {"students": ["t"]}}
    rows = [dict(series="endpoint", student=s, unit="mgsm-en", seed=k, arm=arm, status="measured",
                 responses=10, correct=9, correct_below_or_missing=0, **{f: x for f in v33.FIELDS})
            for s, k, arm, x in (("s", 1, "sft", 80), ("s", 1, "rl", 90), ("s", 2, "rl", 30),
                                 ("s", 3, "sft", 10), ("t", 2, "sft", 20))]
    data = v33.summarize(cfg, rows)
    c = data["s"]["mgsm-en"]
    assert c["sft"]["acc"] == 80 and c["rl"]["acc"] == 90 and c["pairs"] == 1
    assert c["change"]["j50"]["mean"] == 10
    assert data["t"]["mgsm-en"]["pairs"] == 0 and data["t"]["mgsm-en"]["sft"]["correct"] is None


def test_reference_and_replication_tiny_cpu(grid_env, grid_overrides, tmp_path, capsys):
    m = grid_env["models"]
    over = grid_overrides(grid_env, tmp_path / "runs")
    s, new, teacher = m["Qwen3-0.6B"], m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]
    over["grid"]["seeds"] = [1]
    over["v22"] = {**read_json("configs/v22.json")["v22"], "students": [s], "teacher": teacher, "seeds": [1],
                   "groups": {"germanic": ["mgsm-en"], "han": ["mgsm-ru", "mgsm-zh"]},
                   "mismatched": {"m1": ["mgsm-en", "mgsm-ru"], "m2": ["mgsm-zh"]},
                   "other_units": ["gsm8k", "mbpp"], "code_units": ["mbpp"],
                   "teacher_updates_per_language": 2, "student_updates_per_language": 2,
                   "eval": {"language_limit": 2, "other_limit": 1, "teacher_limit": 2},
                   "record": {"snapshot_every": 2, "max_gap_updates": 2}}
    over["v33"] = {"students": [new], "curve_unit": "mgsm-ru",
                   "record": {"snapshot_every": 1, "max_gap_updates": 1, "curve_items": 2, "curve_samples": 2}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    for t in grid.build_queue(ctx):
        if t["block"] in ("targets", "handoff") or t["id"].startswith(("v22/start/", "v22/rl/", "v33/")):
            if t["kind"] == "eval" and not t["params"]["unit"].startswith("mgsm"):
                continue
            grid.execute(ctx, t)
            assert ctx.done(t)
    config = tmp_path / "tiny.json"
    write_json(config, over)
    args = ["--config", str(config), "--root", str(tmp_path), "v33"]
    main(args)
    assert "joint changes" in capsys.readouterr().out
    result = read_json(ctx.runs / "analysis" / "v33.json")
    c = result["records"]
    assert c["ok"] and c["finished"] == c["curves"] == 1 and not c["missing_evaluations"]
    rows = read_jsonl(c["file"])
    assert sum(r["series"] == "endpoint" for r in rows) == 12
    for model in (s, new):
        assert result["measured"][model]["mgsm-en"]["pairs"] == 1
    path = ctx.runs / grid.PAIR / "v22/start/0.6b/s1/mgsm-en/eval.json"
    write_json(path, {**read_json(path), "policy_hash": "wrong"})
    with pytest.raises(SystemExit):
        main(args)
    assert not read_json(ctx.runs / "analysis" / "v33.json")["measured"]
