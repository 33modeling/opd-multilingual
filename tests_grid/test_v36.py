"""opd-v36 scheduling, baseline isolation and an end-to-end CPU export audit."""
import json
from pathlib import Path

import pytest
from test_v35 import BEFORE as BASE

from opdgrid import grid, v31, v36
from opdgrid.cli import main
from opdgrid.report_all import STUDIES
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.status import BLOCK_LABEL
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json, write_jsonl

BEFORE = BASE + ",configs/v35.json"


def test_queue(tmp_path):
    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))

    prev, study = grid.build_queue(ctx(BEFORE)), ctx(BEFORE + ",configs/v36.json")
    tasks = grid.build_queue(study)
    assert tasks[:len(prev)] == prev
    new = tasks[len(prev):]
    assert len(new) == 1864 and sum(t["kind"] == "train" for t in new) == 72
    assert grid.run_order(tasks)[-len(new):] == new
    assert all(t["block"] in BLOCK_LABEL for t in new)
    by = {t["id"]: t["params"] for t in tasks}
    for seed in study.cfg["v31"]["seeds"]:
        end = f"1.7b/s{seed}"
        start = f"v22/rl/{end}"
        question_ids = v31.problems(study, seed)
        for lang in ("en", "es", "zh", "ja"):
            name = f"v36/matched-{lang}/{end}"
            original = by[f"v31/{lang}/{end}"]
            assert by[name]["start"] == original["start"] == start
            steps = v36.fixed_steps(study, by[name])
            assert steps == [dict(step, v36={"tokens": 64}) for step in v31.fixed_steps(study, original)]
            assert by[f"{name}/eval-u8/mgsm-bn"]["v27_update"] == 8
        resume = []
        for lang in ("rl", "en", "es", "zh", "ja"):
            run = f"v36/resume-{lang}/{end}"
            p = by[run]
            assert p["start"] == (start if lang == "rl" else f"v36/matched-{lang}/{end}")
            assert p["snapshot_every"] == 25
            resume.append(v36.fixed_steps(study, p))
            for k in (25, 50, 75, 100):
                for unit in p["units"]:
                    endpoint = by[f"{run}/eval" + (f"-u{k}" if k < 100 else "") + f"/{unit}"]
                    assert endpoint.get("v27_update", 100) == k and endpoint["adapter"] == run
        assert all(steps == resume[0] for steps in resume)
        steps = resume[0]
        assert len({(x["unit"], x["item"]) for x in steps}) == len(steps) == 100
        assert not set(question_ids).intersection(x["item"] for x in steps)
        assert all("candidates" not in x for x in steps)
        for unit in p["units"]:
            items = {x["item"] for x in steps if x["unit"] == unit}
            assert len(items) in (12, 13) and items <= set(study.splits(seed, unit)["U"])
    assert "v36" in STUDIES and "v36" in GRID_DESIGNS
    script = Path("scripts/grid/run.sh").read_text()
    assert all(x in script for x in ("CONFIG=$CONFIG,configs/v36.json", "v36 --records", "analysis/v36.json"))
    with pytest.raises(ValueError, match="missing or different control"):
        v36.experiment(study, [t for t in prev if t["id"] != "v31/en/1.7b/s581/eval-u8/mgsm-bn"])
    study.cfg["v36"]["resume_every"] = 50
    with pytest.raises(ValueError, match="recording schedule"):
        v36.design(study)


def test_registration(tmp_path):
    ctx = grid.Context(grid.load_config(BEFORE + ",configs/v36.json", {"paths": {"runs": str(tmp_path)}}))
    new = v36.design(ctx)[0]
    reg = read_json("configs/prereg-v36.json")
    assert len(new) == reg["new_tasks"] and reg["new_training_runs"] == 72
    assert sha256_json(new) == reg["queue_sha256"] and sha256_json([t["id"] for t in new]) == reg["ids_sha256"]
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}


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
    over["splits"]["mgsm"].update(F=4, U=6)
    over["lengths"]["rollout"] = 32
    over["v36"] = {**read_json("configs/v36.json")["v36"], "anchors": ["mgsm-en"],
                   "resume_updates": 4, "resume_every": 2}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    _, empty, pending = v36.records(ctx)
    assert pending["missing"] == 4 and pending["ok"] and all(r["status"] == "missing" for r in empty)
    for t in grid.build_queue(ctx):
        if t["block"] in ("targets", "handoff") or t["id"].startswith(("v22/start/", "v22/rl/", "v31/en/", "v36/")):
            grid.execute(ctx, t)
            assert ctx.done(t), t["id"]
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v36"]
    main([*args, "--records"])
    main(args)
    out = capsys.readouterr().out
    assert "4 finished" in out and "PROBLEM" not in out and "== design v36" in out
    root, end = ctx.runs / grid.PAIR, "0.6b/s1"
    report = read_json(ctx.runs / "analysis" / "v36.json")
    records = read_jsonl(ctx.runs / "analysis" / "v36-records.jsonl")
    train = [r for r in records if r["series"] == "train_batch"]
    held = [r for r in records if r["series"] == "endpoint"]
    assert len(train) == 16 and len(held) == 20
    assert all(r["status"] == "measured" for r in records)
    assert all(r["scale"] == "fraction" and 0 <= r["train_strict_reward"] <= 1 for r in train)
    assert all(r["scale"] == "percent" and 0 <= r["strict_acc"] <= 100 for r in held)
    assert report["records"]["ok"] and "diagnostics" in report
    for arm in ("resume-rl", "resume-en"):
        assert [r["update"] for r in train if r["arm"] == arm and r["checkpoint"]] == [2, 4]
        assert [r["update"] for r in held if r["arm"].startswith(arm) and r["unit"] == "mgsm-ru"] == [2, 4]
    folder = root / f"v36/matched-en/{end}"
    up = folder / "updates.jsonl"
    updates = read_jsonl(up)
    assert all(len(r["gradient_sketch"]) == 4096 and r["loss_tokens"] == 64 for r in updates)
    write_jsonl(up, [{**updates[0], "loss_tokens": 63}, *updates[1:]])
    _, rows, check = v36.records(ctx)
    assert not check["ok"] and check["invalid"] == 2
    assert all(r["status"] == "invalid" for r in rows if r["arm"].startswith(("matched-en", "resume-en")))
    write_jsonl(up, updates)
    path = folder / "eval-u2/mgsm-en/eval.json"
    write_json(path, {**read_json(path), "policy_hash": "incorrect"})
    with pytest.raises(SystemExit):
        main([*args, "--records"])


def test_registered_intermediate_exports(tmp_path, monkeypatch):
    """Exercise the full 32/100-step clocks for all nine new arms. No model scores are involved."""
    ctx = grid.Context(grid.load_config(BEFORE + ",configs/v36.json", {"paths": {"runs": str(tmp_path)}}))
    ctx.cfg["v31"]["seeds"] = [581]
    tasks, panels = v36.design(ctx)
    old = v31.design(ctx)[0]
    by = {t["id"]: t for t in old + tasks}
    fake = tmp_path / "adapter"
    fake.write_bytes(b"fixture")
    source = {"adapter": str(fake), "adapter_sha256": sha256_file(fake)}
    history = {}
    for arm, ids in panels[0]["points"].items():
        for name in ids.values():
            if arm in ("sft", "rl"):
                run = "v22/rl/1.7b/s581" if arm == "rl" else "fixture/sft"
                history[run] = dict(source, final_policy_hash=run, updates=128)
                by[run] = dict(kind="source", params={"updates": 128}, id=run)
                by[name] = dict(kind="eval", id=name, params={"adapter": run})
            history[name] = {"fixture": True}
    ctx.complete = history.get
    monkeypatch.setattr(v36, "build_queue", lambda _: list(by.values()))
    monkeypatch.setattr(v36, "_audit_evaluation", lambda ctx, t: dict(strict_acc=25., acc=50., numeric_joint=25., r=50.))
    for name, t in by.items():
        if t["kind"] != "train" or name.split("/")[1] in ("four", "all"):
            continue
        p = t["params"]
        plan = grid.build_plan(ctx, t)
        folder = tmp_path / grid.PAIR / name
        write_json(folder / "plan.json", plan)
        updates, snaps = [], {}
        for k, step in enumerate(plan["steps"], 1):
            row = {**step, "step": k - 1, "responses": 4, "gradient_norm": 1., "lenient": [1, 1, 0, 0]}
            if step["method"] == "rl":
                row.update(rewards=[1, 0, 0, 0], tries=[{"rewards": [1, 0, 0, 0]}])
            else:
                row.update(strict_rewards=[1, 0, 0, 0], r=[1.] * 4, truncated=[0] * 4, response_tokens=[16] * 4,
                           kl_mean=.1, prompt_tokens=12, teacher_prompt_tokens=16)
                if "v36" in step:
                    row.update(gradient_sketch=[1.] + [0.] * 4095, gradient_layout="a" * 64, loss_kl=.1,
                               teacher_logprob_gap=-.1, english_r=[.25] * 4, target_lid_r=[.75] * 4, no_letters=[0] * 4,
                               loss_tokens=64, loss_tokens_per_response=[16] * 4)
            updates.append(row)
            if k % p["snapshot_every"] == 0:
                snaps[str(k)] = dict(source, step=k, responses=4*k, policy_hash=f"{name}-{k}")
        write_jsonl(folder / "updates.jsonl", updates)
        history[name] = dict(source, updates=k, responses=k*4, start_policy_hash=history[p["start"]]["final_policy_hash"],
                             plan_hash=sha256_json(plan), update_snapshots=snaps, final_policy_hash=f"{name}-{k}")
    path, result = v36.write_v36(ctx)
    assert path.exists() and result["records"]["ok"], result["records"]["problems"][:2]
    assert "Bengali resume-en-100 minus resume-rl-100" in v36.report(result)
    assert result["diagnostics"]["gradient_cosine"]["matched-es vs matched-en"]["first"] == 1.
    rows = read_jsonl(result["records"]["file"])
    assert len(rows) == 8 * 32 + 5 * 100 + 38 * 8
    for t in tasks:
        if t["kind"] != "train":
            continue
        train = [r for r in rows if r["run"] == t["id"] and r["series"] == "train_batch"]
        held = [r for r in rows if r["run"] == t["id"] and r["series"] == "endpoint" and r["unit"] == "mgsm-bn"]
        opd = t["params"]["plan"] == "opd"
        assert [r["update"] for r in train] == list(range(1, 33 if opd else 101))
        assert [r["update"] for r in train if r["checkpoint"]] == ([8, 16, 24, 32] if opd else [25, 50, 75, 100])
        assert [r["update"] for r in held] == ([8, 32] if opd else [25, 50, 75, 100])
        assert all(r["train_strict_reward"] == .25 and "strict_acc" not in r for r in train)
        assert all(r["strict_acc"] == 25. and "train_strict_reward" not in r for r in held)
