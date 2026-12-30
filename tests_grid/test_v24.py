"""Design v24: queue, registration, the reward of both starts, the tests on synthetic evaluations, and the whole path on
tiny models."""
import json
from pathlib import Path

import pytest

from opdgrid import grid, v24
from opdgrid.util import read_json, read_jsonl, sha256_file
from test_v21 import OLD as BEFORE, _write

OLD = BEFORE + ",configs/v21.json"


def _ctx(tmp_path, config=OLD + ",configs/v24.json"):
    return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "r")}}), root=".")


def test_queue_trains_only_the_new_reward_and_runs_before_v22(tmp_path):
    ctx = _ctx(tmp_path)
    old, tasks = grid.build_queue(_ctx(tmp_path, OLD)), grid.build_queue(ctx)
    assert tasks[:len(old)] == old
    new, reg = tasks[len(old):], json.load(open("configs/prereg-v24.json"))
    assert [t["id"] for t in new] == reg["tasks"] and len({t["id"] for t in tasks}) == len(tasks)
    train = [t for t in new if t["kind"] == "train"]
    assert (len(new), len(train)) == (reg["new_tasks"], reg["new_training_runs"]) == (264, 48)
    assert all(t["params"]["reward"] == "strict+lang" and t["params"]["unit"] == "mgsm-bn" for t in train)
    assert [t["block"] for t in train[:8]] == ["v24-olmo"] * 8 and all("after" in t["id"] for t in train[:24])
    before = {t["id"] for t in old}
    for t in new:
        assert set(t["deps"]) <= before, t["id"]
        before.add(t["id"])
    by = {t["id"]: t for t in tasks}
    for c in v24.cells(ctx.cfg):      # the reward is the only difference inside a pair
        for a, b in v24.NEW.items():
            x, y = by[c["ids"][a]]["params"], by[c["ids"][b]]["params"]
            assert {k: v for k, v in x.items() if k != "reward"} == y
        assert all(i in by for where in ("evals", "long") for i in c[where].values())
    whole = grid.build_queue(_ctx(tmp_path, OLD + ",configs/v24.json,configs/v22.json"))
    blocks = [t["block"][:3] for t in whole]
    assert blocks.index("v24") < blocks.index("v22") and whole[:len(tasks)] == tasks


def test_absent_or_changed_finished_runs_stop_the_queue(tmp_path):
    ctx = _ctx(tmp_path)
    old = json.loads(json.dumps(grid.build_queue(_ctx(tmp_path, OLD))))
    next(t for t in old if t["id"] == "rl+after-rkl_sample/olmo-3-7b-instruct/mgsm-bn/s87")["params"]["lr"] = 1
    for tasks in (old, []):
        with pytest.raises(ValueError, match="not in the queue with the settings"):
            v24.experiment(ctx, tasks)


def test_registration_hashes_and_default_script():
    from opdgrid.rescore import GRID_DESIGNS
    from opdgrid.status import BLOCK_LABEL
    for n, digest in json.load(open("configs/prereg-v24.json"))["sha256"].items():
        assert sha256_file(n) == digest, n
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v24" in STUDIES and "opdgrid.report_all" in script
    for text in ("CONFIG=$CONFIG,configs/v24.json", "v24 --records", "analysis/v24.json"):
        assert text in script, text
    assert "v24" in GRID_DESIGNS and {f"v24-{b}" for b in ("olmo", "qwen", "curve", "long")} <= set(BLOCK_LABEL)


def test_registered_tests_on_synthetic_evaluations(tmp_path):
    ctx = _ctx(tmp_path)
    res = v24.analyze(ctx)
    assert {k: F["holm"] for k, F in res["families"].items()} == {"olmo": 4, "qwen": 4, "accuracy": 4}
    assert not any(F["complete"] for F in res["families"].values()) and "0/8 pairs" in v24.report(res)
    level = {"start": (50, .9), "rkl": (60, 1.), "rl": (30, .4), "rkl>rl": (35, .45), "rl+lang": (55, .97),
             "rkl>rl+lang": (62, .8)}
    for k, c in enumerate(v24.cells(ctx.cfg)):
        for p, id in c["evals"].items():
            _write(ctx, id, level[p][0] + (k % 3 if p in v24.NEW else 0), r=level[p][1])
    res = v24.analyze(_ctx(tmp_path))
    T = res["tests"]
    assert all(F["complete"] for F in res["families"].values())
    # J needs r >= 0.5 on the response: the answer-only runs score 0 however often they are right
    assert T["olmo/J-sft"]["mean"] > 54 and T["olmo/J-sft"]["verdict"] == "higher"
    assert T["qwen/L-sft"]["mean"] == pytest.approx(57) and T["qwen/L-sft"]["verdict"] == "supported"
    assert T["olmo/K-opd"]["mean"] == pytest.approx(-20) and T["olmo/K-opd"]["verdict"] == "not shown to be kept"
    assert (T["olmo/K-opd"]["pairs"], T["qwen/K-opd"]["clusters"]) == (8, 16)
    assert T["accuracy/olmo-sft"]["verdict"] == "kept within the margin"
    assert "rkl>rl+lang" in v24.report(res)
    from opdgrid.rescore import tests_of
    assert len(tests_of(res)) == 12


def test_the_whole_path_on_tiny_models(grid_env, olmo_env, tmp_path, capsys):
    from opdgrid.cli import main
    from opdgrid.train import Unit
    from test_grid import _v9_overrides
    m = grid_env["models"]
    over = _v9_overrides(grid_env, olmo_env, tmp_path / "runs")
    rec = {"snapshot_every": 2, "max_gap_updates": 2}
    T = m["Qwen3-30B-A3B"]
    over["v19"] = {"design": "x", "margin_keep_pp": 10, "record": rec,
                   "groups": {"languages": {"students": [m["Qwen3-0.6B"], m["Qwen3-1.7B"]], "teacher": T,
                                            "units": ["mgsm-ru"], "seeds": [1]},
                              "olmo": {"students": [olmo_env["student"]], "teacher": olmo_env["teacher"],
                                       "units": ["mgsm-en"], "seeds": [1]}}}
    over["train"]["rollout_budget"], over["train"]["rl"]["samples"] = 16, 4
    over["v24"] = {**json.load(open("configs/v24.json"))["v24"], "unit": "mgsm-ru", "long_max_new": 24,
                   "record": {**rec, "curve_items": 2, "curve_samples": 2},
                   "groups": {"olmo": {"students": [m["Qwen3-0.6B"]], "teacher": T, "seeds": [1]},
                              "qwen": {"students": [m["Qwen3-1.7B"]], "teacher": T, "seeds": [1]}}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    by, need = {t["id"]: t for t in grid.build_queue(ctx)}, []

    def want(id):
        if id not in need:
            for d in by[id]["deps"]:
                want(d)
            need.append(id)
    for c in v24.cells(ctx.cfg):
        for id in (*c["evals"].values(), *c["long"].values(), *(f"{c['ids'][p]}/curve" for p in v24.LONG)):
            want(id)
    real = Unit.rollouts

    def rollouts(self, spec):   # tiny models never answer: two right answers, one of them in the wrong language
        problem, prompt, samples = real(self, spec)
        for k, x in enumerate(samples):
            x["score"].update(strict=int(k < 2), language_match=int(k % 2 == 0), c=int(k % 2))
        return problem, prompt, samples
    Unit.rollouts = rollouts
    try:
        for id in need:
            if ctx.complete(id) is None:
                grid.execute(ctx, by[id])
            assert ctx.done(by[id]), id
    finally:
        Unit.rollouts = real
    d = ctx.runs / grid.PAIR
    for c in v24.cells(ctx.cfg):
        for p, control in v24.NEW.items():
            a, b = (read_jsonl(d / c["ids"][x] / "updates.jsonl") for x in (p, control))
            assert all(r["rewards"] == [1, 0, 0, 0] and r["strict_rewards"] == [1, 1, 0, 0] for r in a)
            assert all(r["rewards"] == [1, 1, 0, 0] for r in b)
            x, y = ctx.complete(c["ids"][p]), ctx.complete(c["ids"][control])
            assert x["start_policy_hash"] == y["start_policy_hash"] and x["final_policy_hash"] != y["final_policy_hash"]
        assert ctx.complete(c["ids"]["rkl>rl+lang"])["start_policy_hash"] == ctx.complete(c["ids"]["rkl"])["final_policy_hash"]
    path, rows, check = v24.records(ctx)
    assert check["ok"], check["problems"]
    assert check["runs"] == check["finished"] == check["curves"] == 8
    train = [r for r in rows if r["series"] == "train_language"]
    held = [r for r in rows if r["series"] == "heldout_language"]
    assert train and all(r["language_share"] == 0.5 for r in train) and {r["reward"] for r in train} == {.25, .5}
    assert held and all(r["status"] == "measured" for r in held) and {r["update"] for r in held} >= {0, 2}
    config = tmp_path / "c.json"
    config.write_text(json.dumps(over))
    capsys.readouterr()
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v24"])
    out = capsys.readouterr().out
    assert "PROBLEM" not in out and "fail the language check" in out and "50.00 50.00" in out
    assert read_json(ctx.runs / "analysis" / "v24.json")["measured"]
    # a record that was not trained on the reward is reported
    f = d / v24.cells(ctx.cfg)[0]["ids"]["rl+lang"] / "updates.jsonl"
    f.write_text(f.read_text().replace('"rewards": [1, 0, 0, 0]', '"rewards": [1, 1, 0, 0]'))
    assert any("not trained on answer and language" in x for x in v24.records(grid.Context(ctx.cfg, root=tmp_path))[2]["problems"])


def test_a_v24_curve_does_not_break_the_records_of_the_design_that_trained_the_run(tmp_path):
    from opdgrid import v14, v16
    from opdgrid.util import write_json
    from opdgrid.v6 import curve_points
    ctx = _ctx(tmp_path)
    by = {t["id"]: t for t in grid.build_queue(ctx)}
    runs = ("rl/1.7b/mgsm-bn/s581", "rl+after-rkl_sample/1.7b/mgsm-bn/s581")
    assert [by[i]["block"][:3] for i in runs] == ["v14", "v16"] and by[runs[0] + "/curve"]["block"] == "v24-curve"
    for id in runs:
        d = ctx.runs / grid.PAIR / id
        d.mkdir(parents=True)
        (d / "a.pt").write_text("x")
        c = {"updates": 25, "adapter": str(d / "a.pt"), "adapter_sha256": sha256_file(d / "a.pt"), "final_policy_hash": "h",
             "update_snapshots": {"25": {"adapter": str(d / "a.pt"), "adapter_sha256": sha256_file(d / "a.pt"),
                                         "policy_hash": "h"}}}
        write_json(d / "COMPLETE.json", c)
        write_json(d / "plan.json", {"steps": [{}], "relay": {"stage1": by[id]["params"]["start"]}})
        (d / "updates.jsonl").write_text("".join(json.dumps({"step": k, "rewards": [1, 0], "c": [0, 0], "responses": 2,
                                                             "method": "rl"}) + "\n" for k in range(25)))
    before = [m.records(ctx)[2]["problems"] for m in (v14, v16)]
    for id in runs:
        pts = {str(k): {"acc": .5, "strict_acc": .5, "format": 1., "language": {"r": .5}}
               for k in [0] + [k for k, *_ in curve_points(read_json(ctx.runs / grid.PAIR / id / "COMPLETE.json"))]}
        write_json(ctx.runs / grid.PAIR / f"{id}/curve" / "COMPLETE.json", {"points": pts})
    after = [m.records(_ctx(tmp_path))[2]["problems"] for m in (v14, v16)]
    assert after == before
