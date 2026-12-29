"""CPU verification of frozen inputs, continued training, transfer, record separation and matching."""
import json
from collections import Counter

import pytest
from test_v27 import OLD

from opdgrid import grid, v28, v28_indic
from opdgrid.cli import main
from opdgrid.rescore import Study
from opdgrid.status import BLOCK_LABEL, SOLO_BLOCKS
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = OLD + ",configs/v27.json"


def test_design_preserves_old_queue_and_records(tmp_path):
    def context(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}), root=".")
    ctx = context(BEFORE + ",configs/v28.json")
    old, tasks = grid.build_queue(context(BEFORE)), grid.build_queue(ctx)
    assert tasks[:len(old)] == old
    added = tasks[len(old):]
    assert Counter(t["kind"] for t in added) == {"train": 544, "eval": 1456}
    assert {"v28-transfer", "v28-external"} <= set(SOLO_BLOCKS)
    reg = read_json("configs/prereg-v28.json")
    assert reg["queue_sha256"] == sha256_json(added)
    assert reg["ids_sha256"] == sha256_json([t["id"] for t in added])
    assert reg["sha256"] == {path: sha256_file(path) for path in reg["sha256"]}
    seen = {t["id"] for t in old}
    orders = {}
    for t in added:
        assert t["id"] not in seen and set(t["deps"]) <= seen and t["block"] in BLOCK_LABEL
        seen.add(t["id"])
        p = t["params"]
        if t["kind"] != "train":
            continue
        steps = v28.fixed_steps(ctx, p)
        items = [s["item"] for s in steps]
        assert len(set(items)) == len(items) == p["updates"]
        key = p["target"], p["seed"], p["plan"]
        assert orders.setdefault(key, items) == items
        if p["plan"] == "rl":
            source = dict(p, plan="opd", v27_arm="full", objective="rkl_sample", condition="T-def", rollout_budget=100)
            from opdgrid.v27 import fixed_steps
            assert set(items).isdisjoint(step["item"] for step in fixed_steps(ctx, source, 25))
    with pytest.raises(ValueError, match="missing dependency"):
        v28.experiment(ctx, [t for t in old if t["id"] != "v27/full-25/1.7b/mgsm-bn/s581"])


def test_no_partial_pairs():
    group = [{"student": "1.7b", "seed": i, "comparison": "resume-2", "unit": "mgsm-bn",
              "points": {p: f"{p}-{i}" for p in ("rl", "sft", "opd", "resumed", "control")}}
             for i in (1, 2)]
    values = {"resumed-1": {"r": 90}, "control-1": {"r": 77}, "resumed-2": {"r": 85}}

    def pair(valid=True):
        return v28.summarize(group, values, [1, 2], valid)["resume-2 mgsm-bn 1.7b"]["resumed minus control"]["r"]
    assert pair()["estimate"] is None and pair()["pairs"] == 1
    values["control-2"] = {"r": 80}
    assert pair()["estimate"] == 9
    assert pair(False)["estimate"] is None
    with pytest.raises(ValueError):
        v28.summarize(group * 2, values, [1, 2])


def test_offline_input_integrity(tmp_path, monkeypatch):
    assert len(read_json(v28_indic.INDEX)["answers"]) == 64
    data = [{"id": "indic:test", "question": "অ", "gold": "5"}]
    index = tmp_path / "index"
    write_json(index, v28_indic.manifest(data))
    monkeypatch.setattr(v28_indic, "INDEX", index)
    monkeypatch.setattr(v28_indic, "download", lambda: data)
    assert v28_indic.problems(tmp_path) == data
    v28_indic.problems.cache_clear()
    saved = next((tmp_path / "data/cache").glob("*.json"))
    write_json(saved, [{**data[0], "question": "অন্য"}])
    with pytest.raises(ValueError, match="digest"):
        v28_indic.problems(tmp_path)


def test_external_rescore():
    study = object.__new__(Study)
    study.name, study._problems = "grid", {}
    key, gold = next(iter(read_json(v28_indic.INDEX)["answers"].items()))
    assert study.problem({"set": v28_indic.SPLIT, "id": key, "unit": "mgsm-bn"})["gold"] == gold


def test_tiny_queue_with_prefix_and_control(grid_env, grid_overrides, tmp_path, monkeypatch):
    over = grid_overrides(grid_env, tmp_path / "runs")
    s = grid_env["models"]["Qwen3-0.6B"]
    over["grid"].update(students=[s], units=["mgsm-ru", "mgsm-en"], seeds=[1])
    over["grid"]["t_en"]["units"] = ["mgsm-ru"]
    over["eval"].update(samples=4)
    over["splits"]["mgsm"]["U"] = 6
    record = {"snapshot_every": 1, "max_gap_updates": 1, "curve_items": 2, "curve_samples": 2}
    over["v27"] = {**read_json("configs/v27.json")["v27"], "students": [s], "seeds": [1],
                   "teacher": over["grid"]["handoff_teacher"], "languages": ["mgsm-ru"], "budgets": [2, 3],
                   "record": record}
    over["v28"] = {"record": record, "replay_updates": 2, "anchor_items": 2, "external": False,
                   "anchor_languages": {"mgsm-ru": ["mgsm-en", "mgsm-ru"]}, "transfer_source": "mgsm-ru",
                   "transfer_targets": ["mgsm-en"]}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    tasks = grid.build_queue(ctx)
    for t in tasks:
        if (t["block"] in ("targets", "handoff", "start") or t["id"].startswith(("v27/full-", "v28/"))
                or t["id"] in ("rl/0.6b/mgsm-ru/s1", "rl/0.6b/mgsm-ru/s1/eval")):
            grid.execute(ctx, t)
            assert ctx.done(t)
    prefix = "v28/resume-2/0.6b/mgsm-ru/s1"
    step2 = ctx.complete("v27/full-3/0.6b/mgsm-ru/s1")["update_snapshots"]["2"]
    assert ctx.complete(prefix)["start_policy_hash"] == step2["policy_hash"]
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v28"]
    main(args)
    result = read_json(ctx.runs / "analysis" / "v28.json")
    check = result["records"]
    assert check["ok"] and check["finished"] == check["curves"] == 5 and not check["missing_evaluations"]
    assert result["diagnostics"][0]["status"] == "measured"
    assert "examples" not in result["diagnostics"][0]["diagnostics"]
    assert result["measured"] == v28.analyze(ctx)["measured"]
    rows = read_jsonl(check["file"])
    he = [r for r in rows if r.get("run") == prefix and r["series"] == "heldout_eval"]
    assert [r["update"] for r in he] == [0, 1, 2]
    assert he[0]["policy_hash"] == step2["policy_hash"]
    assert all("r" in r and "train_strict_reward" not in r for r in he)
    anchored = [r for r in rows if r["run"].endswith("/mgsm-en") and "anchor/" in r["run"]]
    full = next(r for r in anchored if r["series"] == "heldout_eval_full")
    ep = next(r for r in anchored if r["series"] == "endpoint")
    assert full["acc"] == ep["acc"] and full["scale"] == ep["scale"] == "percent"
    assert full["unit"] == ep["unit"] == "mgsm-ru" and full["training_unit"] == "mgsm-en"
    train = [r for r in rows if r["series"] == "train_batch"]
    assert len(train) == 10 and all(r["train_strict_reward"] is not None and "acc" not in r for r in train)
    examples = [{"id": "indic:test", "set": v28_indic.SPLIT, "domain": "mgsm", "unit": "mgsm-bn",
                 "lang": "bn", "question": "এক আর এক কত?", "gold": "2", "english_question": "What is one plus one?"}]
    monkeypatch.setattr(v28_indic, "problems", lambda root: examples)
    ext = grid.task("v28/demo/indic", "v28-external", "eval", [prefix], 0.1, student=s, unit="mgsm-bn",
                    adapter=prefix, samples=4, language=True, split=v28_indic.SPLIT)
    grid.execute(ctx, ext)
    assert v28._audit_evaluation(ctx, ext)["rows_sha256"] == ctx.complete(ext["id"])["rows_sha256"]
    path = ctx.runs / grid.PAIR / prefix / "curve/curve-u0.json"
    write_json(path, {**read_json(path), "policy_hash": "incorrect"})
    with pytest.raises(SystemExit):
        main([*args, "--records"])
