"""Only CPU-sized fixtures and design checks. No measured paper outcomes."""
import pytest
from test_v37 import BEFORE as BASE
from opdgrid import grid, v38
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = BASE + ",configs/v37.json"


def test_replay(grid_env, grid_overrides, tmp_path):
    over = grid_overrides(grid_env, tmp_path / "runs")
    student = grid_env["models"]["Qwen3-0.6B"]
    teacher = grid_env["models"]["Qwen3-30B-A3B"]
    over["grid"].update(students=[student], teachers=[teacher], t_en=None, seeds=[1], units=["mgsm-ru"])
    over["eval"]["passk"] = None
    over["v12"] = read_json("configs/v12.json")["v12"]
    over["v12"]["relay"].update(students=[student], teacher=teacher, sequences=[["rl", "rkl_sample"]],
                               seeds=[1], tail={}, language_units=["mgsm-ru"], low_resource_units=["mgsm-ru"])
    over["v12"]["record"].update(curve_items=2, curve_samples=4, snapshot_every=25)
    over["splits"]["mgsm"]["U"] = 25
    over["train"]["opd"].update(samples=4, updates=25)
    over["train"]["rollout_budget"] = 100
    over["v38"] = dict(read_json("configs/v38.json")["v38"], unit="mgsm-ru", items=2)
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    queue = grid.build_queue(ctx)
    by = {t["id"]: t for t in queue}
    job, ev = [t for t in queue if t["block"].startswith("v38-")]
    src = job["params"]["v38_source"]
    def run(name):
        if not ctx.complete(name):
            for dep in by[name]["deps"]:
                run(dep)
            grid.execute(ctx, by[name])
            assert ctx.complete(name)
    run(src + "/curve")
    run(ev["id"])
    path, data = v38.write_v38(ctx)
    assert data == read_json(path)
    assert "1/1 complete" in v38.report(data)
    assert data["records"]["ok"], data["records"]
    assert len(data["references"]) == 2
    assert all(r["reference"]["policy_match"] for r in data["references"])
    assert all(r["reference"]["delta_pp"] == pytest.approx(0) for r in data["references"])
    rows = read_jsonl(data["records"]["file"])
    batches = [r for r in rows if r["series"] == "train_batch"]
    assert len(batches) == 25 and all(r["checkpoint"] and r["train_strict_reward"] is not None for r in batches)
    assert [r["update"] for r in rows if r["series"] == "heldout_eval"] == list(range(26))
    meta = ctx.runs / grid.PAIR / ev["id"] / "curve-u1.json"
    write_json(meta, dict(read_json(meta), policy_hash="wrong"))
    broken = v38.write_v38(ctx)[1]
    assert not broken["records"]["ok"]
    assert all(p["r"] is None for p in broken["measured"])


def test_queue(tmp_path):
    def context(path):
        return grid.Context(grid.load_config(path, {"paths": {"runs": str(tmp_path)}}))

    earlier = grid.build_queue(context(BEFORE))
    ctx = context(BEFORE + ",configs/v38.json")
    full = grid.build_queue(ctx)
    assert full[:len(earlier)] == earlier
    extra = full[len(earlier):]
    assert len(extra) == 16
    assert grid.run_order(full)[:16] == extra
    reg = read_json("configs/prereg-v38.json")
    assert reg["queue_sha256"] == sha256_json(extra)
    assert reg["sha256"] == {f: sha256_file(f) for f in reg["sha256"]}
    old = {t["id"]: t for t in earlier}
    assert {t["params"]["seed"] for t in extra if t["kind"] == "train"} == {87, 97, 117, 127}
    assert {t["params"]["student"] for t in extra} == {"Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B"}
    for job, curve in zip(extra[::2], extra[1::2]):
        p, q = job["params"], curve["params"]
        src = p["v38_source"]
        assert p == dict(old[src]["params"], v38_source=src, snapshot_every=1, record_cost=True,
                         rollout_budget=100, updates=25)
        assert q == dict(old[src + "/curve"]["params"], adapter=job["id"])
        assert (p["unit"], p["teacher"], p["cycle_offset"], q["samples"], q["limit"]) == (
            "mgsm-bn", "Qwen/Qwen3-30B-A3B", 1, 4, 64)
        assert curve["deps"] == [job["id"]] and job["deps"] == [p["start"]]
    _, empty = v38.write_v38(ctx)
    assert empty["records"]["missing"] == 8
    assert len(empty["measured"]) == 26 and all(x["r"] is None for x in empty["measured"])
    ctx.cfg["v38"]["samples"] = 1
    with pytest.raises(ValueError):
        v38.experiment(ctx, earlier)
