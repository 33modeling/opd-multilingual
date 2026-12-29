"""Queue, language coverage, independent budget selection and end-to-end proof of opd-v27."""
import json

import pytest
from test_v26 import PREVIOUS

from opdgrid import grid, v27
from opdgrid.cli import main
from opdgrid.status import BLOCK_LABEL
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_jsonl

OLD = PREVIOUS + ",configs/v26.json"


def test_v27_queue_and_parallel_languages(tmp_path):
    def context(cfg):
        return grid.Context(grid.load_config(cfg, {"paths": {"runs": str(tmp_path / "runs")}}), root=".")
    ctx = context(OLD + ",configs/v27.json")
    prev, tasks = grid.build_queue(context(OLD)), grid.build_queue(ctx)
    assert tasks[:len(prev)] == prev
    added = tasks[len(prev):]
    assert len(added) == 3392
    assert len([t for t in added if t["kind"] == "train"]) == 832
    reg = read_json("configs/prereg-v27.json")
    assert sha256_json(added) == reg["queue_sha256"]
    assert reg["sha256"] == {path: sha256_file(path) for path in reg["sha256"]}
    seen = {t["id"] for t in prev}
    orders = {}
    for t in added:
        assert t["id"] not in seen and set(t["deps"]) <= seen and t["block"] in BLOCK_LABEL
        seen.add(t["id"])
        if t["kind"] == "train":
            p = t["params"]
            steps = v27.fixed_steps(ctx, p, p["updates"])
            items = [s["item"] for s in steps]
            assert items == orders.setdefault(p["seed"], items)[:len(items)]
            assert len(set(items)) == p["updates"] and len(items)*4 == p["rollout_budget"]
    V = ctx.cfg["v27"]
    assert V["languages"] == ["mgsm-bn", "mgsm-sw", "mgsm-ru", "mgsm-de"]
    for problems, count in ((lambda u: v27.development(ctx, u), 64), (ctx.dataset.eval_problems, 500)):
        groups = [[(x["id"], x["gold"]) for x in problems(u) if x["question"].strip()] for u in V["languages"]]
        assert len(groups[0]) == count and all(x == groups[0] for x in groups)
    with pytest.raises(ValueError, match="RLVR control"):
        v27.experiment(ctx, [t for t in prev if t["id"] != "rl/1.7b/mgsm-sw/s581"])
    with pytest.raises(ValueError, match="increasing"):
        V["budgets"] = [4, 2]
        v27.experiment(ctx, prev)


def test_budget_selection_uses_development_only():
    V = {"seeds": [1, 2], "students": ["Qwen/Qwen3-4B"], "languages": ["mgsm-sw"], "budgets": [2, 4], "margin_pp": 1}
    rows = []
    def add(seed, dev, arm, n, r, strict=50):
        rows.append({"status": "measured", "series": "recovery_dev" if dev else "recovery_test", "seed": seed,
                         "unit": "mgsm-sw", "student": "4b", "policy_hash": "same", "arm": arm, "budget": n, "update": n or None,
                         "r": r, "strict_acc": strict, "joint": strict})
    for i in V["seeds"]:
        for dev in (True, False):
            add(i, dev, "before", 0, 95)
            add(i, dev, "after", 0, 50)
            for arm in v27.ARMS:
                add(i, dev, arm, 2, 95 if dev else 80, 50 if arm == "up" else 48)
                add(i, dev, arm, 4, 96)
    def results(valid=True):
        group = v27.summarize(V, rows, valid)["measured"]["mgsm-sw 4b"]
        assert group["exploratory"]
        return group["arms"]
    arms = results()
    assert arms["up"]["selected"] == 2 and arms["up"]["status"] == "missed on test"
    assert arms["medium"]["selected"] == 4
    from opdgrid.rescore import compare_tests
    pairs = compare_tests(arms, arms)
    assert len(pairs) == 5 and all(not x["flip"] and not x["waits"] for x in pairs)
    assert results(False)["weak"]["selected"] is None
    rows.pop(0)
    assert results()["up"]["status"] == "incomplete"


def test_v27_end_to_end_and_integrity(grid_env, grid_overrides, tmp_path, capsys):
    over = grid_overrides(grid_env, tmp_path / "runs")
    s = grid_env["models"]["Qwen3-0.6B"]
    over["grid"].update(students=[s], units=["mgsm-ru"], seeds=[1])
    over["grid"]["t_en"]["units"] = ["mgsm-ru"]
    over["v27"] = {**read_json("configs/v27.json")["v27"], "students": [s], "seeds": [1],
                   "teacher": over["grid"]["handoff_teacher"], "languages": ["mgsm-ru"], "budgets": [2, 3],
                   "record": {"snapshot_every": 1, "max_gap_updates": 1, "curve_items": 2, "curve_samples": 2}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    tasks = grid.build_queue(ctx)
    for t in tasks:
        if (t["block"] in ("targets", "handoff", "start") or t["id"].startswith("v27/")
                or t["id"] in ("rl/0.6b/mgsm-ru/s1", "rl/0.6b/mgsm-ru/s1/eval")):
            grid.execute(ctx, t)
            assert ctx.done(t)
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v27"]
    main(args)
    result = read_json(ctx.runs / "analysis" / "v27.json")
    check = result["records"]
    assert check["ok"] and check["finished"] == check["curves"] == 7 and not check["missing_evaluations"]
    rows = read_jsonl(check["file"])
    assert all(r["status"] == "measured" for r in rows)
    assert len([r for r in rows if r["series"] == "train_batch"]) == 19
    assert len([r for r in rows if r["series"] == "heldout_eval" and "S0" in r["protocol"]]) == 26
    assert len([r for r in rows if r["series"] == "recovery_test"]) == 13
    for run in (t["id"] for t in tasks if t["block"] == "v27-strength" and t["kind"] == "train"):
        pts = [r for r in rows if r.get("run") == run and r["series"] == "strength"]
        assert len(pts) == ctx.complete(run)["updates"] and pts[0]["v27_alpha"] in (.25, .625, 1.)
    root = ctx.runs / grid.PAIR
    meta = root / "v27/full-3/0.6b/mgsm-ru/s1/eval-u2/eval.json"
    orig = meta.read_text()
    meta.write_text(json.dumps({**json.loads(orig), "policy_hash": "wrong"}))
    with pytest.raises(SystemExit):
        main(args + ["--records"])
    assert "wrong model" in capsys.readouterr().out
    meta.write_text(orig)
    updates = root / "v27/up-2/0.6b/mgsm-ru/s1/updates.jsonl"
    data = read_jsonl(updates)
    data[0]["v27_alpha"] = 1.
    write_jsonl(updates, data)
    with pytest.raises(SystemExit):
        main(args + ["--records"])
    assert "wrong schedule" in capsys.readouterr().out


def test_swahili_and_cyrillic_use_different_evidence():
    from opdgrid.tasks.langid import language_metrics

    class FixtureIdentifier:
        def predict(self, text):
            return {"Jibu ni": "sw", "The answer is": "en", "Ответ": "ru", "Відповідь": "uk"}[text]

    detector = FixtureIdentifier()

    def row(language, text, truncated=False):
        label = language_metrics(text, language, identifier=detector)
        return {"set": "mgsm", "unit": "mgsm-" + language, "text": text, "r": label["r"],
                "strict": 1, "lenient": 1, "truncated": truncated}

    sw = v27.metrics([row("sw", t) for t in ("Jibu ni", "The answer is", "#### 2")], detector)
    assert sw["r"] == sw["target_lid_r"] == sw["english_r"] == 50
    assert sw["joint"] == sw["no_letters"] == pytest.approx(100 / 3)
    # A Cyrillic answer in Ukrainian passes the script rule, but the detector does not call it Russian.
    ru = v27.metrics([row("ru", "Ответ"), row("ru", "Відповідь", truncated=True)], detector)
    assert ru["r"] == 100 and ru["target_lid_r"] == ru["joint"] == 50
    assert ru["english_r"] == 0
