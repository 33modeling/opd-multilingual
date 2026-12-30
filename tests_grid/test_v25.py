"""Design v25: queue, registration, what each new run changes, the tests on synthetic evaluations, and the whole path on
tiny models."""
import json
from pathlib import Path

import pytest

from opdgrid import grid, v25
from opdgrid.util import read_json, read_jsonl, sha256_file
from test_v21 import OLD as BEFORE, _write

OLD = BEFORE + ",configs/v21.json,configs/v24.json"


def _ctx(tmp_path, config=OLD + ",configs/v25.json"):
    return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "r")}}), root=".")


def test_queue_reuses_finished_runs_and_changes_only_the_named_settings(tmp_path):
    ctx = _ctx(tmp_path)
    old, tasks = grid.build_queue(_ctx(tmp_path, OLD)), grid.build_queue(ctx)
    assert tasks[:len(old)] == old
    new, reg = tasks[len(old):], json.load(open("configs/prereg-v25.json"))
    assert [t["id"] for t in new] == reg["tasks"] and len({t["id"] for t in tasks}) == len(tasks)
    assert (len(new), sum(t["kind"] == "train" for t in new)) == (reg["new_tasks"], reg["new_training_runs"]) == (376, 88)
    before = {t["id"] for t in old}
    for t in new:
        assert set(t["deps"]) <= before, t["id"]
        before.add(t["id"])
    by = {t["id"]: t for t in tasks}
    changed = {}
    for c in v25.cells(ctx.cfg):
        for p, (source, _) in c["new"].items():
            a, b = by[c["runs"][p]]["params"], by[c["runs"][source]]["params"]
            changed.setdefault((c["block"], c["unit"], p), set()).add(
                tuple(sorted((k, str(a.get(k))) for k in {*a, *b} if a.get(k) != b.get(k))))
        assert all(i in by for x in (c["runs"], c["evals"], c["long"]) for i in x.values())
        assert all(f"{c['runs'][p]}/curve" in by for p in v25.compared(c))
    gate, lid = ("reward", "strict+lang"), ("language_id", "True")
    assert changed == {
        ("languages", "mgsm-es", "rl+lang"): {(lid, gate)},
        ("languages", "mgsm-zh", "rl+lang"): {(gate,)}, ("schedule", "mgsm-bn", "rl+lang"): {(gate,)},
        ("schedule", "mgsm-bn", "scheduled"): {(("reward", "adaptive-lang"),)}, ("long", "mgsm-bn", "rl+lang"): {(gate,)},
        ("retain", "mgsm-bn", "rkl>rl+lang"): {(gate, ("rollout_budget", "2048"),
                                                ("snapshot_responses", "[512, 1024, 1536]"), ("updates", "512"))}}
    whole = grid.build_queue(_ctx(tmp_path, OLD + ",configs/v25.json,configs/v22.json"))
    assert whole[:len(tasks)] == tasks and whole[len(tasks)]["block"].startswith("v22")
    with pytest.raises(ValueError, match="not in the queue"):
        v25.experiment(ctx, [t for t in old if t["id"] != "v21/long-rl/4b/mgsm-bn/s651/eval"])


def test_registration_hashes_and_default_script():
    from opdgrid.rescore import GRID_DESIGNS
    from opdgrid.status import BLOCK_LABEL
    for n, digest in json.load(open("configs/prereg-v25.json"))["sha256"].items():
        assert sha256_file(n) == digest, n
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v25" in STUDIES and "opdgrid.report_all" in script
    for text in ("CONFIG=$CONFIG,configs/v25.json", "v25 --records", "analysis/v25.json"):
        assert text in script, text
    assert "v25" in GRID_DESIGNS and {f"v25-{b}" for b in (*v25.BLOCKS, "curve")} <= set(BLOCK_LABEL)


def test_registered_tests_on_synthetic_evaluations(tmp_path):
    ctx = _ctx(tmp_path)
    res = v25.analyze(ctx)
    assert {k: F["holm"] for k, F in res["families"].items()} == {"language_r": 2, "language_J": 2, "schedule": 3, "long": 2}
    assert not any(F["complete"] for F in res["families"].values()) and "0/16 pairs" in v25.report(res)
    level = {"start": (50, .9), "rl": (30, .4), "bonus": (40, .8), "scheduled": (52, .8), "rl+lang": (55, .97), "rkl": (60, 1.),
             "rkl>rl": (35, .45), "rkl>rl+lang": (62, .95)}
    for k, c in enumerate(v25.cells(ctx.cfg)):
        for p, id in c["evals"].items():
            _write(ctx, id, level[p][0] + (k % 3 if p in c["new"] else 0), r=level[p][1])
    res = v25.analyze(_ctx(tmp_path))
    T = res["tests"]
    assert all(F["complete"] for F in res["families"].values())
    assert T["L-zh"]["mean"] == pytest.approx(57) and T["L-zh"]["verdict"] == "supported"
    assert T["J-es"]["mean"] > 54 and T["J-es"]["verdict"] == "higher"          # r 0.4 fails the check: J of rl is 0
    assert T["gate-scheduled"]["mean"] == pytest.approx(3) and T["gate-scheduled"]["verdict"] == "higher"
    assert T["K-long"]["mean"] == pytest.approx(-5) and (T["K-long"]["pairs"], T["J-long"]["clusters"]) == (8, 16)
    assert T["K-long"]["verdict"] == "kept within the margin"
    x = res["thresholds"]["schedule bn"]["rl+lang - scheduled"]
    assert x["0.7"][0] == pytest.approx(3) and x["0.9"][0] > 54 and x["0.9"][1] == 16
    assert res["thresholds"]["languages zh"]["rl+lang - rl"]["0.3"][0] == pytest.approx(26, abs=1.1)
    text = v25.report(res)
    assert "r>=0.9" in text and "retain olmo-3-7b-instruct bn" in text
    from opdgrid.rescore import tests_of
    assert len(tests_of(res)) == 9


def test_reward_check_rejects_a_wrong_rule():
    ok = {"strict_rewards": [1, 1, 0, 0], "language_ok": [1, 0, 1, 0]}
    assert v25.reward_ok({**ok, "rewards": [1, 0, 0, 0]}, v25.GATE) and not v25.reward_ok({**ok, "rewards": [1, 1, 0, 0]}, v25.GATE)
    row = {**ok, "rewards": [1, 1, 0, 0], "language_weight": .2, "scaled_scores": [1.2, 1, 0, 0]}
    assert v25.reward_ok(row, v25.SCHEDULED) and not v25.reward_ok({**row, "scaled_scores": [1.2, 1.2, 0, 0]}, v25.SCHEDULED)
    assert not v25.reward_ok({"rewards": [1, 0]}, v25.GATE)


def test_the_whole_path_on_tiny_models(grid_env, olmo_env, tmp_path, monkeypatch, capsys):
    """The finished runs that v25 copies are built here by hand (their designs need large tiny grids)."""
    from opdgrid.cli import main
    from opdgrid.train import Unit
    from test_grid import _v9_overrides
    m = grid_env["models"]
    over = _v9_overrides(grid_env, olmo_env, tmp_path / "runs")
    over["train"]["rollout_budget"], over["train"]["rl"]["samples"] = 512, 4
    s, T, every = m["Qwen3-1.7B"], m["Qwen3-30B-A3B"], {"snapshot_every": 2}
    over["v25"] = {**json.load(open("configs/v25.json"))["v25"], "students": [s], "seeds": [1], "languages": ["mgsm-en"],
                   "main_unit": "mgsm-ru", "record": {**every, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                   "long": {"budget": 24, "updates": 5, "points": [8], "retain": {"student": s, "teacher": T, "seeds": [1]}}}
    cfg = grid.load_config(overrides=over)
    del cfg["v25"]
    base = grid.build_queue(grid.Context(cfg, root=tmp_path))
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    by = {t["id"]: t for t in base}
    rl = {"plan": "rl", "teacher": None, "condition": None, "student": s, "seed": 1, **every}

    def finished(id, params, dep):
        by[id] = grid.task(id, "old", "train", deps=[dep], hours=.1, gpus=1, **params)
        by[f"{id}/eval"] = grid.task(f"{id}/eval", "old", "eval", deps=[id], hours=.1, gpus=1, student=s, adapter=id,
                                     unit=params["unit"], samples=2, language=True)
    for c in v25.cells(ctx.cfg):
        h = f"handoff/{grid.tag(s)}/s1"
        p = {**rl, "unit": c["unit"], "start": h}
        if c["block"] == "retain":
            finished(c["runs"]["rkl"], {**p, "plan": "opd", "teacher": T, "condition": "T-def", "objective": "rkl_sample"}, h)
            finished(c["runs"]["rkl>rl"], {**p, "start": c["runs"]["rkl"], "cycle_offset": 1,
                                           "relay": {"stage": 2, "first": "rkl_sample", "second": "rl"}}, c["runs"]["rkl"])
        elif c["block"] == "long":
            finished(c["runs"]["rl"], {**p, "updates": 5, "rollout_budget": 24, "snapshot_responses": [8]}, h)
        elif c["block"] == "schedule":
            finished(c["runs"]["rl"], {**p, "rollout_max_new": 2048}, h)
            finished(c["runs"]["bonus"], {**p, "rollout_max_new": 2048, "reward": "bounded-lang"}, h)
            for x in ("rl", "bonus"):
                by[c["long"][x]] = {**by[f"{c['runs'][x]}/eval"], "id": c["long"][x]}
        else:
            finished(c["runs"]["rl"], p, h)
        by.setdefault(c["evals"]["start"], grid.task(c["evals"]["start"], "old", "eval", deps=[h], hours=.1, gpus=1, student=s,
                                                     adapter=h, unit=c["unit"], samples=2, language=True))
    new = v25.experiment(ctx, list(by.values()))
    tasks = [*by.values(), *new]
    monkeypatch.setattr(v25, "build_queue", lambda ctx: tasks)
    all_by, need = {t["id"]: t for t in tasks}, []

    def want(id):
        if id not in need:
            for d in all_by[id]["deps"]:
                want(d)
            need.append(id)
    for c in v25.cells(ctx.cfg):
        for id in (*c["runs"].values(), *c["evals"].values(), *(f"{c['runs'][p]}/curve" for p in v25.compared(c))):
            want(id)
    real = Unit.rollouts

    def rollouts(self, spec):   # tiny models never answer: two right answers, one of them in another language
        cap = self.plan["rollout"]["max_new"]
        self.plan["rollout"]["max_new"] = min(cap, 12)
        try:
            problem, prompt, samples = real(self, spec)
        finally:
            self.plan["rollout"]["max_new"] = cap
        for k, x in enumerate(samples):
            x["score"].update(strict=int(k < 2), language_match=int(k % 2 == 0), c=int(k % 2))
        return problem, prompt, samples
    monkeypatch.setattr(Unit, "rollouts", rollouts)
    for id in need:
        if ctx.complete(id) is None:
            grid.execute(ctx, all_by[id])
        assert ctx.done(all_by[id]), id
    d = ctx.runs / grid.PAIR
    cs = {c["block"]: c for c in v25.cells(ctx.cfg)}
    ups = lambda c, p: read_jsonl(d / c["runs"][p] / "updates.jsonl")  # noqa: E731
    assert all(u["rewards"] == [1, 0, 0, 0] for b in ("languages", "schedule", "long") for u in ups(cs[b], "rl+lang"))
    w = [u["language_weight"] for u in ups(cs["schedule"], "scheduled")]
    assert w == sorted(w) and w[0] == pytest.approx(.2) and all(u["advantages"][0] > u["advantages"][1] for u in ups(cs["schedule"], "scheduled"))
    assert sum(u["responses"] for u in ups(cs["retain"], "rkl>rl+lang")) == 20      # 5 updates; its source stops after 4
    assert len(ups(cs["retain"], "rkl>rl")) == 4
    x = {p: ctx.complete(id) for p, id in cs["retain"]["runs"].items()}
    assert x["rkl>rl+lang"]["start_policy_hash"] == x["rkl"]["final_policy_hash"]
    path, rows, check = v25.records(ctx)
    assert check["ok"], check["problems"]
    assert check["runs"] == check["finished"] == check["curves"] == 10
    held = [r for r in rows if r["series"] == "heldout_language"]
    assert held and all(r["status"] == "measured" for r in held)
    row = [r for r in rows if r["series"] == "train_language" and r["arm"] == "scheduled"][0]
    assert row["language_weight"] == pytest.approx(.2) and row["reward"] == pytest.approx(.55) and row["strict_reward"] == .5
    assert all("reward" not in r for r in rows if r["series"] == "train_language" and r["arm"] == "bonus")
    config = tmp_path / "c.json"
    config.write_text(json.dumps(over))
    capsys.readouterr()
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v25"])
    out = capsys.readouterr().out
    assert "PROBLEM" not in out and "schedule 1.7b" in out.lower()
    assert read_json(ctx.runs / "analysis" / "v25.json")["measured"]
