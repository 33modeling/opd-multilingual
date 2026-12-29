"""opd-v26 on a tiny CPU grid. Only the training scores are synthetic."""
import json
import math

import pytest

from opdgrid import grid
from opdgrid.util import read_json, read_jsonl, write_jsonl


def test_v26_training_curves_and_audit(grid_env, grid_overrides, tmp_path, monkeypatch, capsys):
    from opdgrid.cli import main
    from opdgrid.train import Unit

    over = grid_overrides(grid_env, tmp_path / "runs")
    student = grid_env["models"]["Qwen3-0.6B"]
    units, caps = ["mgsm-ru", "mgsm-en"], [6, 9]  # script and sentence rules
    over["grid"].update(students=[student], seeds=[1], units=units)
    over["train"]["checkpoint_every"] = 2
    over["train"]["rl"]["samples"] = 4
    over["train"]["rollout_budget"] = 16
    over["v26"] = {**read_json("configs/v26.json")["v26"], "students": [student], "seeds": [1],
                   "languages": units, "caps": caps, "updates": 4,
                   "record": {"snapshot_every": 3, "max_gap_updates": 3, "curve_items": 2, "curve_samples": 2}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    tasks = grid.build_queue(ctx)
    items = sorted(ctx.splits(1, units[0])["U"])
    # Partial, perfect, absent and reversed association between strict success and language match.
    scores = dict(zip(items, ([1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0])))
    sample = Unit.rollouts

    def rollouts(self, spec):
        problem, prompt, samples = sample(self, spec)
        for k, response in enumerate(samples):
            reward = scores[spec["item"]][k]
            response["score"].update(strict=reward, lenient=reward, r=float(k < 2), language_match=int(k < 2), c=int(k >= 2))
        return problem, prompt, samples

    monkeypatch.setattr(Unit, "rollouts", rollouts)
    checkpoint = Unit._checkpoint

    def interrupt(self, optimizer, step):
        checkpoint(self, optimizer, step)
        if step == 2:
            raise InterruptedError("test interruption")

    runs = []
    for task in tasks:
        if task["block"] in {"targets", "handoff", "start"} or task["id"].startswith("v26/"):
            saved = None
            if task["id"].startswith("v26/within-6/") and task["kind"] == "train":
                with monkeypatch.context() as patch:
                    patch.setattr(Unit, "_checkpoint", interrupt)
                    with pytest.raises(InterruptedError):
                        grid.execute(ctx, task)
                saved = read_jsonl(ctx.dir(task) / "updates.jsonl")
                assert len(saved) == 2 and not ctx.done(task)
            grid.execute(ctx, task)
            if saved:
                assert read_jsonl(ctx.dir(task) / "updates.jsonl")[:2] == saved
            assert ctx.done(task), task["id"]
            if task["kind"] == "train" and task["block"] != "handoff":
                runs.append(task["id"])

    root = ctx.runs / grid.PAIR
    order, vectors, first = set(), {}, {}
    for run in runs:
        assert ctx.complete(run)["start_policy_hash"] == ctx.complete("handoff/0.6b/s1")["final_policy_hash"]
        rows = read_jsonl(root / run / "updates.jsonl")
        assert len(rows) == 4 and sorted(r["item"] for r in rows) == items
        order.add(tuple(r["item"] for r in rows))
        first[run] = rows[0]["response_ids"]
        for row in rows:
            assert row["responses"] == 4 and len(row["tries"]) == 1
            assert row["rewards"] == scores[row["item"]]
            assert len(row["response_ids"]) == len(row["english_r"]) == 4
            assert [len(ids) for ids in row["response_ids"]] == row["response_tokens"]
            vectors[run, row["item"]] = row["advantages"]
    assert len(order) == 1
    for cap in caps:
        for unit in units:
            ids = [f"v26/{arm}-{cap}/0.6b/{unit}/s1" for arm in ("plain", "within", "scaled")]
            assert all(first[run] == first[ids[0]] for run in ids)
            assert len({ctx.complete(run)["final_policy_hash"] for run in ids}) == 3
            for item in items:
                plain, within, scaled = (vectors[run, item] for run in ids)
                assert sum(within[:2]) == pytest.approx(0, abs=1e-6)
                assert sum(within[2:]) == pytest.approx(0, abs=1e-6)
                assert math.hypot(*within) == pytest.approx(math.hypot(*scaled))
                if item in (items[0], items[3]):
                    assert 0 < math.hypot(*within) < math.hypot(*plain)
                    ratio = math.hypot(*within) / math.hypot(*plain)
                    assert scaled == pytest.approx([a * ratio for a in plain])
                else:
                    assert within == scaled == [0.] * 4

    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v26", "--records"]
    main(args)
    assert "PROBLEM" not in capsys.readouterr().out
    exported = read_jsonl(ctx.runs / "analysis" / "v26-records.jsonl")
    assert len(runs) == 12
    for run in runs:
        records = [r for r in exported if r["run"] == run]
        for series in ("train_batch", "credit", "heldout_eval"):
            points = [r for r in records if r["series"] == series]
            assert [r["update"] for r in points] == ([0, 3, 4] if series == "heldout_eval" else [1, 2, 3, 4])
            assert all(r["status"] == "measured" for r in points)
        assert all(r["strict_acc"] is not None for r in records if r["series"] == "heldout_eval")
        assert sorted(r["train_strict_reward"] for r in records if r["series"] == "train_batch") == [0, .25, .25, .5]

    main(args[:-1])
    result = read_json(ctx.runs / "analysis" / "v26.json")
    assert result["records"]["ok"] and result["records"]["curves"] == 12
    assert all(t["verdict"] == "incomplete" for t in result["tests"].values())
    assert len(result["training"]) == 12
    assert all("target_lid_r" in r for r in result["measured"].values())
    # A complete evaluation of the wrong checkpoint is not evidence for this arm.
    meta = root / runs[0] / "eval" / "eval.json"
    before = meta.read_text()
    meta.write_text(json.dumps({**json.loads(before), "policy_hash": "unrelated-policy"}))
    with pytest.raises(SystemExit):
        main(args)
    assert "wrong model" in capsys.readouterr().out
    meta.write_text(before)
    # Correct rewards and adapter files alone cannot vouch for the intervention used in the gradient.
    path = root / runs[0] / "updates.jsonl"
    rows = read_jsonl(path)
    rows[0]["advantages"][0] += 1
    write_jsonl(path, rows)
    with pytest.raises(SystemExit) as failed:
        main(args)
    assert failed.value.code == 1
    assert "PROBLEM" in capsys.readouterr().out
