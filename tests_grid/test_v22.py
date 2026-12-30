"""Design v22: queue, registration, the plans and the teacher routing, the tests on synthetic evaluations, and every kind
of task on tiny models."""
import json
from pathlib import Path

import pytest

from opdgrid import grid, v22
from opdgrid.util import read_json, read_jsonl, sha256_file, write_json
from test_v21 import OLD as BEFORE, _write

OLD = BEFORE + ",configs/v21.json"


def _ctx(tmp_path, config=OLD + ",configs/v22.json"):
    return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "r")}}), root=".")


def test_queue_budgets_and_routes(tmp_path):
    ctx = _ctx(tmp_path)
    old, tasks = grid.build_queue(_ctx(tmp_path, OLD)), grid.build_queue(ctx)
    assert tasks[:len(old)] == old
    new, reg = tasks[len(old):], json.load(open("configs/prereg-v22.json"))
    assert [t["id"] for t in new] == reg["tasks"] and len({t["id"] for t in tasks}) == len(tasks)
    assert (len(new), sum(t["kind"] == "train" for t in new)) == (reg["new_tasks"], reg["new_training_runs"])
    before = {t["id"] for t in old}
    for t in new:
        assert set(t["deps"]) <= before and t["block"].startswith("v22-"), t["id"]
        before.add(t["id"])
    V, by = ctx.cfg["v22"], {t["id"]: t for t in new}
    L = v22.languages(V)
    assert len(L) == 8 and all(L[k] not in g or L[k + 1] not in g for g in V["groups"].values() for k in range(7))
    # every arrangement gives the teachers the same number of responses, and the same number per language
    for a, teachers in v22.teacher_sets(V).items():
        ts = {n: by[v22.teacher_id(V, a, n, 581)]["params"] for n in teachers}
        assert sum(p["rollout_budget"] for p in ts.values()) == 8 * 512
        assert all(p["rollout_budget"] == 512 * len(p["units"]) == 4 * p["updates"] for p in ts.values())
        assert all(p.get("rollout_budget_per_unit") == (512 if len(p["units"]) > 1 else None) for p in ts.values())
        r = v22.routes(V, a, 581, L)
        assert set(r) == set(L) and all(u in by[r[u]]["params"]["units"] for u in L)
    # every student arm: 1,024 responses in a stage, the four routed adapters together too
    s = V["students"][0]
    p = lambda arm: by[v22.run_id(arm, s, 581)]["params"]  # noqa: E731
    for arm in ("rl", "rloo", "shared16+rl", *(f"opd-{a}{x}" for a in v22.ARRANGEMENTS for x in ("", "+rl"))):
        assert p(arm)["rollout_budget"] == 1024 and p(arm)["units"] == L
    assert sum(p(f"routed-{g}+rl")["rollout_budget"] for g in V["groups"]) == 1024
    assert {**p("rloo"), "advantage": 0} == {**p("rl"), "advantage": 0}
    drop = lambda q: {k: v for k, v in q.items() if k != "teacher_routes"}  # noqa: E731
    assert drop(p("opd-lang")) == drop(p("opd-group")) == drop(p("opd-mixed")) == drop(p("opd-joint")) == p("opd-base")
    assert set(p("routed-han")["teacher_routes"].items()) <= set(p("opd-lang")["teacher_routes"].items())
    for q in v22.points(V, s, 581).values():
        assert len(q) == 11 and all(i in by for i in q.values())


def test_routed_and_shared_runs_see_the_same_problems(tmp_path):
    ctx = _ctx(tmp_path)
    V = ctx.cfg["v22"]
    L = v22.languages(V)
    orders = {u: [f"{u}{k}" for k in range(5)] for u in L}
    steps = lambda units, n: v22.mixed_steps(ctx.cfg, {"units": units, "cycle_offset": 1}, orders, n, "rl")  # noqa: E731
    shared = steps(L, 64)
    for g in V["groups"].values():
        units = [u for u in L if u in g]
        assert steps(units, 16) == [x for x in shared if x["unit"] in g]
    assert [x["cycle"] for x in shared if x["unit"] == L[0]] == [1] * 5 + [2] * 3


def test_rloo_advantage_is_the_reward_minus_the_mean_of_the_others():
    from opdgrid.train import grpo_advantages, rloo_advantages
    a = rloo_advantages([1, 0, 0, 1]).tolist()
    assert a == pytest.approx([2 / 3, -2 / 3, -2 / 3, 2 / 3]) and rloo_advantages([1] * 4).tolist() == [0] * 4
    g = grpo_advantages([1, 0, 0, 1]).tolist()
    assert all(x * y > 0 for x, y in zip(a, g)) and sum(a) == pytest.approx(0, abs=1e-6)


def test_registration_hashes_and_default_script():
    from opdgrid.rescore import GRID_DESIGNS
    from opdgrid.status import BLOCK_LABEL
    for n, digest in json.load(open("configs/prereg-v22.json"))["sha256"].items():
        assert sha256_file(n) == digest, n
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v22" in STUDIES and "opdgrid.report_all" in script
    for text in ("CONFIG=$CONFIG,configs/v22.json", "v22 --records", "analysis/v22.json"):
        assert text in script, text
    assert "v22" in GRID_DESIGNS and all(f"v22-{b}" in BLOCK_LABEL for b in ("start", "teacher", "opd", "algorithm", "adapters"))


def test_registered_tests_on_synthetic_evaluations(tmp_path):
    ctx = _ctx(tmp_path)
    res = v22.analyze(ctx)
    assert {k: F["holm"] for k, F in res["families"].items()} == \
        {"teachers": 4, "method": 2, "algorithm": 2, "architecture": 2, "code": 1}
    assert not any(F["complete"] for F in res["families"].values()) and "0/8 pairs" in v22.report(res)
    V = ctx.cfg["v22"]
    level = {"opd-lang+rl": 60, "opd-group+rl": 55, "opd-mixed+rl": 50, "opd-joint+rl": 45, "opd-base+rl": 40}
    for k, seed in enumerate(V["seeds"]):
        for point, evals in v22.points(V, V["students"][0], seed).items():
            for u, id in evals.items():
                if not (ctx.dir({"pair": "grid", "id": id}) / "COMPLETE.json").exists():
                    _write(ctx, id, level.get(point, 50) + (k % 3 if point.startswith("opd-lang") else 0),
                           r=.6 if point == "rl" else .97)
    res = v22.analyze(_ctx(tmp_path))
    t = res["tests"]
    assert 14 < t["teachers/lang-joint"]["mean"] < 17 and t["teachers/lang-joint"]["verdict"] == "higher"
    assert t["teachers/group-mixed"]["mean"] == pytest.approx(5)
    assert t["method/protect"]["mean"] == pytest.approx(37) and t["method/protect"]["verdict"] == "higher"
    assert t["code/kept"]["verdict"] == "kept within the margin"
    assert all(F["complete"] for F in res["families"].values())
    assert res["teacher_contrasts_by_group"]["han"]["group-mixed"] == pytest.approx(5)


def test_every_kind_of_task_on_tiny_models(grid_env, grid_overrides, tmp_path, capsys):
    import torch
    from opdgrid.cli import main
    m = grid_env["models"]
    over = grid_overrides(grid_env, tmp_path / "runs")
    s, T = m["Qwen3-0.6B"], m["Qwen3-1.7B"]
    over["v22"] = {**json.load(open("configs/v22.json"))["v22"], "students": [s], "teacher": T, "seeds": [1],
                   "groups": {"germanic": ["mgsm-en"], "han": ["mgsm-ru", "mgsm-zh"]},
                   "mismatched": {"m1": ["mgsm-en", "mgsm-ru"], "m2": ["mgsm-zh"]},
                   "other_units": ["gsm8k", "mbpp"], "code_units": ["mbpp"],
                   "teacher_updates_per_language": 2, "student_updates_per_language": 2,
                   "eval": {"language_limit": 2, "other_limit": 1, "teacher_limit": 2},
                   "record": {"snapshot_every": 2, "max_gap_updates": 2}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    from opdgrid.train import Unit
    real = Unit.rollouts

    def rollouts(self, spec):   # tiny models never answer correctly: mixed rewards, right language
        problem, prompt, samples = real(self, spec)
        # one language of the teachers gets mixed rewards on the second problem only: twice the responses per update
        late = self.plan["student"] == T and spec["unit"] == "mgsm-ru" and spec["cycle"] < 1000
        for k, x in enumerate(samples):
            x["score"].update(strict=0 if late else k % 2, language_match=1)
        return problem, prompt, samples
    by, need = {t["id"]: t for t in grid.build_queue(ctx)}, []

    def want(id):
        if id not in need:
            for d in by[id]["deps"]:
                want(d)
            need.append(id)
    for t in by.values():
        if t["block"].startswith("v22-"):
            want(t["id"])
    Unit.rollouts = rollouts
    try:
        for id in need:
            grid.execute(ctx, by[id])
            assert ctx.done(by[id]), id
    finally:
        Unit.rollouts = real
    V, d = ctx.cfg["v22"], ctx.runs / "grid"
    run = lambda a: v22.run_id(a, s, 1)  # noqa: E731
    ups = read_jsonl(d / run("opd-lang") / "updates.jsonl")
    assert [r["unit"] for r in ups] == v22.languages(V) * 2
    for name in ("joint", "group"):     # the same responses per language however many problems an update tries
        for id in {i for i in v22.routes(V, name, 1, v22.languages(V)).values()}:
            got = {}
            for r in read_jsonl(d / id / "updates.jsonl"):
                got[r["unit"]] = got.get(r["unit"], 0) + r["responses"]
            p = by[id]["params"]
            assert got == dict.fromkeys(p["units"], p["rollout_budget"] // len(p["units"])), (id, got)
        assert name != "joint" or [r["unit"] for r in read_jsonl(d / id / "updates.jsonl")].count("mgsm-ru") == 1
    assert {r["unit"]: r["teacher_adapter"] for r in ups} == v22.routes(V, "lang", 1, v22.languages(V))
    hashes = {a: ctx.complete(run(a))["final_policy_hash"] for a in ("rl", "rloo", *(f"opd-{a}" for a in v22.ARRANGEMENTS))}
    assert len(set(hashes.values())) == len(hashes)          # every teacher and advantage gives another student
    assert ctx.complete(run("opd-lang+rl"))["start_policy_hash"] == hashes["opd-lang"]
    wide = torch.load(d / run("shared16+rl") / "adapter.pt", weights_only=False)["adapter"]
    assert {v.shape[0] for k, v in wide.items() if k.endswith("lora_A")} == {16}
    assert ctx.complete(run("shared16+rl"))["start_policy_hash"] == ctx.complete(run("shared16"))["final_policy_hash"]
    # the routed teacher gives exactly the distribution of a teacher that was loaded with that one adapter
    a, b = (v22.teacher_id(V, "lang", x, 1) for x in ("en", "zh"))
    ids = [5, 6, 7]
    single = {}
    for x in (a, b):
        rt = ctx.runtime(teacher=T, teacher_frozen=x)
        single[x] = rt.teacher_logprobs(ids, ids, unit="mgsm-en")[0].float().cpu().clone()
    rt = ctx.runtime(teacher=T, teacher_routes=[a, b])
    for x in (b, a, b):
        rt.route_teacher(x)
        assert torch.equal(rt.teacher_logprobs(ids, ids, unit="mgsm-en")[0].float().cpu(), single[x])
    assert not torch.equal(single[a], single[b])
    with pytest.raises(ValueError):
        rt.route_teacher("other")
    config = tmp_path / "c.json"
    config.write_text(json.dumps(over))
    capsys.readouterr()
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v22"])
    out = capsys.readouterr().out
    assert not [x for x in out.splitlines() if x.startswith("PROBLEM")], out
    res = read_json(ctx.runs / "analysis" / "v22.json")
    assert all(F["complete"] for F in res["families"].values())
    # a run whose record names another teacher is reported
    path = d / run("opd-lang") / "updates.jsonl"
    path.write_text(path.read_text().replace(a, b))
    assert any("another teacher" in x for x in v22.records(grid.Context(ctx.cfg, root=tmp_path))[2]["problems"])


def test_full_screen_of_the_default_queue_draws_every_task(tmp_path):
    """v18, v21 and v22 ids name the arm first: read as student and method they made 42,000 lines and lost ten tasks."""
    import re
    from opdgrid.grid import format_status, status
    names = re.findall(r"^CONFIG=\$CONFIG,(\S+)", Path("scripts/grid/run.sh").read_text(), re.M)
    cfg = grid.load_config("configs/grid.json,configs/grid-h100.json," + ",".join(names))
    cfg["paths"]["runs"] = str(tmp_path / "runs")
    ctx = grid.Context(cfg)
    screen = format_status(status(ctx), gpus=[], host="here", width=160, full=True)
    assert "screen counts disagree" not in screen and len(screen.splitlines()) < 2000
    assert "v22 language teachers" in screen and "v21 teachers evaluated on E_u" in screen
