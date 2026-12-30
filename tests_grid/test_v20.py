"""Design v20: queue, registration, tests on synthetic values, and the tiny-model path through the worker loop."""
import json
from pathlib import Path

import pytest

from opdgrid import grid, v20
from test_v16 import _noise, _write_eval

CONFIG = ",".join(f"configs/v{x}.json" for x in range(4, 18)) + \
    ",configs/v17-order.json,configs/v18-grid.json,configs/v19.json"


def _ctx(tmp_path, config=CONFIG + ",configs/v20.json"):
    return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "r")}}), root=".")


def test_queue_adds_the_missing_languages_after_every_earlier_design(tmp_path):
    ctx = _ctx(tmp_path)
    old, tasks = grid.build_queue(_ctx(tmp_path, CONFIG)), grid.build_queue(ctx)
    assert tasks[:len(old)] == old
    new = tasks[len(old):]
    reg = json.load(open("configs/prereg-v20.json"))
    assert [t["id"] for t in new] == reg["tasks"] and len({t["id"] for t in tasks}) == len(tasks)
    assert {t["block"] for t in new} == {"v20-languages"}
    assert (len(new), sum(t["kind"] == "train" for t in new)) == (reg["new_tasks"], reg["new_training_runs"]) == (624, 288)
    before = {t["id"] for t in old}
    for t in new:
        assert set(t["deps"]) <= before
        before.add(t["id"])
    by = {t["id"]: t for t in tasks}
    base = by["rl+after-rkl_sample/1.7b/mgsm-bn/s581"]["params"]
    for c in v20.cells(ctx.cfg):      # the plans of the v16 confirmation except language and start
        ids = c["ids"]
        relay = by[ids["rkl>rl"]]
        assert relay["deps"] == [ids["rkl"]] and by[ids["rl>rkl"]]["deps"] == [ids["rl"]]
        if c["key"][0] == "1.7b" and c["seed"] == 581:
            assert {**relay["params"], "unit": 0, "start": 0} == {**base, "unit": 0, "start": 0}
    # with v16 and v19, every language but English has both orders at every cell
    for u in ("bn", "de", "zh", "es", "ja", "th", "ru", "fr", "sw"):
        for s in ("1.7b", "4b"):
            assert f"opd/{s}/30b-a3b/T-def+rkl_sample+after-rl/mgsm-{u}/s651/eval" in by


def test_registration_hashes_and_default_script():
    from opdgrid.rescore import GRID_DESIGNS
    from opdgrid.status import BLOCK_LABEL
    from opdgrid.util import sha256_file
    reg = json.load(open("configs/prereg-v20.json"))
    for name, digest in reg["sha256"].items():
        assert sha256_file(name) == digest, name
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v20" in STUDIES and "opdgrid.report_all" in script
    for text in ("CONFIG=$CONFIG,configs/v20.json", "v20 --records", "analysis/v20.json"):
        assert text in script, text
    assert "v20" in GRID_DESIGNS and "v20-languages" in BLOCK_LABEL


def _synthetic(ctx, *, fall=20., after_opd=1., rise=25., flat=(), skip=()):
    for c in v20.cells(ctx.cfg):
        n = [_noise(*c["key"], x) for x in "abc"]
        f, a, up = (0., 5., 0.) if c["unit"] in flat else (fall, after_opd, rise)
        rl = 80. - f + n[0]
        v = {"start": 80., "rl": rl, "rkl": 85., "rkl>rl": 85. - a + n[1], "rl>rkl": rl + up + n[2]}
        for p, r in v.items():
            if c["evals"][p] not in skip:
                _write_eval(ctx, c["evals"][p], 50., r=r)


def test_registered_tests_on_synthetic_records(tmp_path):
    ctx = _ctx(tmp_path)
    res = v20.analyze(ctx)
    assert not any(F["complete"] for F in res["families"].values()) and "0/64 pairs" in v20.report(res)
    assert {k: F["holm"] for k, F in res["families"].items()} == {"pooled": 2, "language": 8}
    _synthetic(ctx, flat=("mgsm-ja",))
    res = v20.analyze(_ctx(tmp_path))
    T = res["tests"]
    assert (T["P"]["pairs"], T["P"]["clusters"], T["P-ja"]["pairs"], T["P-ja"]["clusters"]) == (64, 16, 16, 16)
    assert abs(T["P-th"]["mean"] - 19) < 1 and abs(T["R-fr"]["mean"] - 25) < 1 and abs(T["P-ja"]["mean"] + 5) < 1
    assert {k for k, t in T.items() if t["verdict"] == "not supported"} == {"P-ja", "R-ja"}
    assert {k for k, t in T.items() if t["verdict"] == "supported"} == \
        {"P", "R", "P-th", "R-th", "P-ru", "R-ru", "P-fr", "R-fr"}
    m = res["measured"]
    assert len(m) == 10 and not m["1.7b mgsm-sw"]["tested"] and m["1.7b mgsm-sw"]["protect_cells"] == 8
    assert "1.7b mgsm-sw (no test)" in v20.report(res)
    # one missing pair of one language: no verdict in either family; a missing Swahili pair changes nothing
    part = _ctx(tmp_path / "c")
    _synthetic(part, skip=("rl/4b/mgsm-ru/s651/eval",))
    res = v20.analyze(part)
    assert not any(F["complete"] for F in res["families"].values()) and "incomplete" in res["tests"]["P-fr"]["verdict"]
    other = _ctx(tmp_path / "d")
    _synthetic(other, skip=("rl/4b/mgsm-sw/s651/eval",))
    assert all(F["complete"] for F in v20.analyze(other)["families"].values())


def test_the_second_scoring_compares_the_tests_and_not_the_families(tmp_path):
    from opdgrid.rescore import compare_tests, tests_of
    ctx = _ctx(tmp_path)
    _synthetic(ctx)
    res = v20.analyze(ctx)
    assert set(tests_of(res)) == {("tests", k) for k in res["tests"]} and len(res["tests"]) == 10
    assert all(not x["flip"] and not x["waits"] for x in compare_tests(res, res))


def test_a_changed_earlier_run_is_an_error_and_units_do_not_overlap(tmp_path):
    ctx = _ctx(tmp_path)
    old = json.loads(json.dumps(grid.build_queue(_ctx(tmp_path, CONFIG))))
    next(t for t in old if t["id"] == "opd/1.7b/30b-a3b/T-def+rkl_sample/mgsm-th/s581")["params"]["lr"] = 1
    with pytest.raises(ValueError, match="exists with other parameters"):
        v20.experiment(ctx, old)
    cfg = json.loads(json.dumps(ctx.cfg))
    cfg["v20"]["measured_units"] = ["mgsm-ja"]
    with pytest.raises(ValueError, match="tested or measured"):
        v20.cells(cfg)


def test_worker_queue_trains_both_orders(grid_env, olmo_env, tmp_path, capsys):
    """Tiny Qwen models: every point of a tested and a measured cell runs, the records and the command work."""
    from opdgrid.cli import main
    from opdgrid.util import read_json
    from test_grid import _v9_overrides
    m = grid_env["models"]
    over = _v9_overrides(grid_env, olmo_env, tmp_path / "runs")
    over["v20"] = {"design": "configs/prereg-v20.json", "record": {"snapshot_every": 2, "max_gap_updates": 2},
                   "students": [m["Qwen3-1.7B"]], "teacher": m["Qwen3-30B-A3B"], "tested_units": ["mgsm-ru"],
                   "measured_units": ["mgsm-zh"], "seeds": [3],
                   "relay_variant": {"mgsm-ru": "+after-rkl_sample+n512"}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    by, need = {t["id"]: t for t in grid.build_queue(ctx)}, []

    def want(id):
        if id not in need:
            for d in by[id]["deps"]:
                want(d)
            need.append(id)
    for c in v20.cells(ctx.cfg):
        for id in c["evals"].values():
            want(id)
    for id in need:
        grid.execute(ctx, by[id])
        assert ctx.done(by[id]), id
    for c in v20.cells(ctx.cfg):
        x = {p: ctx.complete(id) for p, id in c["ids"].items()}
        assert x["rl"]["start_policy_hash"] == x["rkl"]["start_policy_hash"] == x["start"]["final_policy_hash"]
        assert x["rkl>rl"]["start_policy_hash"] == x["rkl"]["final_policy_hash"]
        assert x["rl>rkl"]["start_policy_hash"] == x["rl"]["final_policy_hash"]
    _, _, check = v20.records(ctx)
    assert check["ok"], check["problems"]
    assert check["runs"] == check["finished"] >= 4
    config = tmp_path / "c.json"
    config.write_text(json.dumps(over))
    capsys.readouterr()
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v20"])
    out = capsys.readouterr().out
    assert "family pooled (Holm 2; complete)" in out and "PROBLEM" not in out and "strict_joint" in out
    assert read_json(ctx.runs / "analysis" / "v20.json")["measured"]
