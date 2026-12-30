"""Design v19: queue, registration, tests on synthetic values, and the tiny-model path through the worker loop."""
import json
from pathlib import Path

import pytest

from opdgrid import grid, v19
from test_v16 import _noise, _write_eval

CONFIG = ",".join(f"configs/v{x}.json" for x in range(4, 18)) + ",configs/v17-order.json,configs/v18-grid.json"


def _ctx(tmp_path, config=CONFIG + ",configs/v19.json"):
    return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "r")}}), root=".")


def test_queue_adds_only_the_missing_runs_after_every_earlier_design(tmp_path):
    ctx = _ctx(tmp_path)
    old, tasks = grid.build_queue(_ctx(tmp_path, CONFIG)), grid.build_queue(ctx)
    assert tasks[:len(old)] == old
    new = tasks[len(old):]
    reg = json.load(open("configs/prereg-v19.json"))
    assert [t["id"] for t in new] == reg["tasks"] and len({t["id"] for t in tasks}) == len(tasks)
    kinds = {}
    for t in new:
        kinds[(t["block"], t["kind"])] = kinds.get((t["block"], t["kind"]), 0) + 1
    assert kinds == {("v19-languages", "train"): 96, ("v19-languages", "eval"): 96,
                     ("v19-olmo", "train"): 16, ("v19-olmo", "eval"): 16}
    before = {t["id"] for t in old}
    for t in new:
        assert set(t["deps"]) <= before
        before.add(t["id"])
    by = {t["id"]: t for t in tasks}
    for c in v19.cells(ctx.cfg):   # stage 1 of OPD is always a run of an earlier design; so is RLVR for OLMo
        assert not by[c["ids"]["rkl"]]["block"].startswith("v19") and by[c["ids"]["rkl"]]["params"]["seed"] == c["seed"]
        assert by[c["ids"]["rl"]]["block"].startswith("v19") == (c["group"] == "languages")
        assert by[c["ids"]["rkl>rl"]]["deps"] == [c["ids"]["rkl"]] and by[c["ids"]["rl>rkl"]]["deps"] == [c["ids"]["rl"]]
    # the same plans as the v16 confirmation except language
    a = by["rl+after-rkl_sample/1.7b/mgsm-zh/s581"]["params"]
    b = by["rl+after-rkl_sample/1.7b/mgsm-bn/s581"]["params"]
    assert {**a, "unit": 0, "start": 0} == {**b, "unit": 0, "start": 0}


def test_a_changed_earlier_run_is_an_error_not_a_silent_reuse(tmp_path):
    ctx = _ctx(tmp_path)
    old = json.loads(json.dumps(grid.build_queue(_ctx(tmp_path, CONFIG))))
    next(t for t in old if t["id"] == "opd/1.7b/30b-a3b/T-def+rkl_sample/mgsm-zh/s581")["params"]["lr"] = 1
    with pytest.raises(ValueError, match="exists with other parameters"):
        v19.experiment(ctx, old)
    with pytest.raises(ValueError, match="not in the queue"):
        v19.experiment(ctx, [])


def test_registration_hashes_and_default_script():
    from opdgrid.rescore import GRID_DESIGNS
    from opdgrid.status import BLOCK_LABEL
    from opdgrid.util import sha256_file
    reg = json.load(open("configs/prereg-v19.json"))
    for name, digest in reg["sha256"].items():
        assert sha256_file(name) == digest, name
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v19" in STUDIES and "opdgrid.report_all" in script
    for text in ("CONFIG=$CONFIG,configs/v19.json", "v19 --records", "analysis/v19.json"):
        assert text in script, text
    assert "v19" in GRID_DESIGNS and {"v19-languages", "v19-olmo"} <= set(BLOCK_LABEL)


def _synthetic(ctx, *, fall=20., after_opd=1., rise=25., olmo_loss=2., skip=()):
    for c in v19.cells(ctx.cfg):
        k = c["key"]
        n = [_noise(*k, x) for x in "abc"]
        olmo = c["group"] == "olmo"
        rl = (8. if olmo else 80. - fall) + n[0]
        v = {"start": 10. if olmo else 80., "rl": rl, "rkl": 85., "rl>rkl": rl + rise + n[2],
             "rkl>rl": 85. - (olmo_loss if olmo else after_opd) + n[1]}
        for p, r in v.items():
            if c["evals"][p] not in skip:
                _write_eval(ctx, c["evals"][p], 50., r=r)


def test_registered_tests_on_synthetic_records(tmp_path):
    ctx = _ctx(tmp_path)
    res = v19.analyze(ctx)
    assert not any(F["complete"] for F in res["families"].values()) and "0/32 pairs" in v19.report(res)
    _synthetic(ctx)
    res = v19.analyze(_ctx(tmp_path))
    T = res["tests"]
    assert {k: (t["pairs"], t["clusters"]) for k, t in T.items()} == \
        {"L1": (32, 16), "L2": (32, 16), "O1": (8, 8), "O2": (8, 8)}
    assert abs(T["L1"]["mean"] - 19) < 1 and abs(T["L2"]["mean"] - 25) < 1 and abs(T["O1"]["mean"] + 2) < 1
    assert [T[k]["verdict"] for k in ("L1", "L2", "O1", "O2")] == \
        ["supported", "supported", "kept within the margin", "supported"]
    assert set(T["L1"]["by_unit"]) == {"mgsm-zh", "mgsm-es"}
    m = res["measured"]["olmo-3-7b-instruct mgsm-bn"]
    assert m["protect_cells"] == 8 and m["levels"]["rkl"]["r"] == 85.
    assert "-> kept within the margin" in v19.report(res)
    other = _ctx(tmp_path / "b")
    _synthetic(other, fall=0., after_opd=20., rise=0., olmo_loss=15.)
    assert {t["verdict"] for t in v19.analyze(other)["tests"].values()} == {"not supported", "not shown to be kept"}
    part = _ctx(tmp_path / "c")
    _synthetic(part, skip=("rl+after-rkl_sample/4b/mgsm-es/s651/eval",))
    res = v19.analyze(part)
    assert not res["families"]["languages"]["complete"] and res["families"]["olmo"]["complete"]
    assert res["tests"]["L1"]["pairs"] == 31 and "incomplete" in res["tests"]["L2"]["verdict"]


def test_the_second_scoring_compares_the_four_tests_and_not_the_families(tmp_path):
    from opdgrid.rescore import compare_tests, tests_of
    ctx = _ctx(tmp_path)
    _synthetic(ctx)
    res = v19.analyze(ctx)
    assert set(tests_of(res)) == {("tests", k) for k in ("L1", "L2", "O1", "O2")}
    assert [(x["flip"], x["waits"]) for x in compare_tests(res, res)] == [(False, False)] * 4


def test_joint_success_reads_one_response_at_a_time(tmp_path):
    from opdgrid.records import write_rows
    ctx = _ctx(tmp_path)
    id = "start/1.7b/s581/mgsm-zh"
    _write_eval(ctx, id, 50., r=50.)
    base = {"id": "x", "unit": "mgsm-zh", "set": "mgsm", "tokens": 9, "text": "x", "format": 1, "c": 0}
    # accuracy 75 and match 50 leave the joint rate open; here only one response has both and it was cut
    rows = [(1, 1, 0.9, 1), (1, 1, 0.1, 0), (1, 1, None, 0), (0, 0, 0.5, 0)]
    write_rows(ctx.runs / grid.PAIR / id / "eval.rows.jsonl.gz",
               [{**base, "strict": s, "lenient": a, "r": r, "truncated": t} for s, a, r, t in rows])
    x = v19.record(ctx, id)
    assert (x["match"], x["joint"], x["strict_joint"], x["delivered"]) == (50, 25, 25, 0)


def test_worker_queue_trains_both_orders_for_both_families(grid_env, olmo_env, tmp_path, capsys):
    """Tiny Qwen and OLMo models: stage 1 comes from the earlier designs, both second stages start from it, and the
    command, the records and a second pass over the finished queue work."""
    from opdgrid.cli import main
    from opdgrid.util import read_json
    from test_grid import _v9_overrides
    m = grid_env["models"]
    over = _v9_overrides(grid_env, olmo_env, tmp_path / "runs")
    over["v19"] = {"design": "configs/prereg-v19.json", "margin_keep_pp": 10,
                   "record": {"snapshot_every": 2, "max_gap_updates": 2},
                   "groups": {"languages": {"students": [m["Qwen3-1.7B"]], "teacher": m["Qwen3-30B-A3B"],
                                            "units": ["mgsm-ru"], "seeds": [3]},
                              "olmo": {"students": [olmo_env["student"]], "teacher": olmo_env["teacher"],
                                       "units": ["mgsm-en"], "seeds": [1]}}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    tasks = grid.build_queue(ctx)
    # only what this design needs (the other designs have their own end-to-end tests)
    by, need = {t["id"]: t for t in tasks}, []

    def want(id):
        if id not in need:
            for d in by[id]["deps"]:
                want(d)
            need.append(id)
    for c in v19.cells(ctx.cfg):
        for id in c["evals"].values():
            want(id)
    for id in need:
        assert ctx.complete(id) is None
        grid.execute(ctx, by[id])
        assert ctx.done(by[id]), id
    for c in v19.cells(ctx.cfg):
        x = {p: ctx.complete(id) for p, id in c["ids"].items()}
        assert x["rl"]["start_policy_hash"] == x["rkl"]["start_policy_hash"] == x["start"]["final_policy_hash"]
        assert x["rkl>rl"]["start_policy_hash"] == x["rkl"]["final_policy_hash"]
        assert x["rl>rkl"]["start_policy_hash"] == x["rl"]["final_policy_hash"]
        plan = read_json(ctx.runs / grid.PAIR / c["ids"]["rl>rkl"] / "plan.json")
        assert plan["relay"]["stage1"] == c["ids"]["rl"] and plan["steps"][0]["cycle"] == 1
    _, rows, check = v19.records(ctx)
    assert check["ok"], check["problems"]
    assert check["runs"] == check["finished"] == len([i for i in need if by[i]["block"].startswith("v19")
                                                      and by[i]["kind"] == "train"]) >= 4
    config = tmp_path / "c.json"
    config.write_text(json.dumps(over))
    capsys.readouterr()
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v19"])
    out = capsys.readouterr().out
    assert "family olmo (Holm 2; complete)" in out and "PROBLEM" not in out and "strict_joint" in out
    assert read_json(ctx.runs / "analysis" / "v19.json")["measured"]
