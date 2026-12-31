"""Matched anchor follow-up. All generated data are test fixtures."""
import json

import pytest
from test_v36 import BEFORE as BASE
from opdgrid import global_mgsm, grid, v34, v37, v37_stats
from opdgrid.cli import main
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = BASE + ",configs/v36.json"


def test_tiny_run(grid_env, grid_overrides, tmp_path, capsys, monkeypatch):
    m = grid_env["models"]
    s, new, teacher = m["Qwen3-0.6B"], m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]
    monkeypatch.setattr(global_mgsm, "table", lambda lang: [
        [f"{lang}: Tom has {k} apples and buys 3 more. How many?", str(k + 3)] for k in range(250)])
    over = grid_overrides(grid_env, tmp_path / "runs")
    over["grid"]["seeds"] = [1]
    over["eval"].update(samples=4)
    over["v22"] = {**read_json("configs/v22.json")["v22"], "students": [s], "teacher": teacher, "seeds": [1],
                   "groups": {"a": ["mgsm-en"], "b": ["mgsm-ru"]}, "mismatched": {"m": ["mgsm-en", "mgsm-ru"]},
                   "other_route": "a", "other_units": ["gsm8k"], "code_units": ["mbpp"],
                   "teacher_updates_per_language": 1, "student_updates_per_language": 1,
                   "eval": {"language_limit": 2, "other_limit": 1, "teacher_limit": 2},
                   "record": {"snapshot_every": 2, "max_gap_updates": 2}}
    over["v33"] = {"students": [new], "curve_unit": "mgsm-ru",
                   "record": {"snapshot_every": 1, "max_gap_updates": 1, "curve_items": 2, "curve_samples": 2}}
    over["v34"] = {"groups": {"A": {"anchor": "en", "tested": ["de"]}, "B": {"anchor": "ur", "tested": ["bn"]}},
                   "models": {"small": {"student": s, "teacher": teacher, "start": "v22", "seeds": [1]},
                              "large": {"student": new, "teacher": teacher, "start": "v33", "seeds": [1]}},
                   "problems": 4, "test_problems": 2, "record": {"snapshot_every": 2, "max_gap_updates": 2}}
    over["v37"] = {**read_json("configs/v37.json")["v37"], "schedule": [2, 4]}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    for t in grid.build_queue(ctx):
        if (t["block"] in ("targets", "handoff") or t["id"].startswith("v37/") or
                t["kind"] == "train" and t["id"].startswith(("v22/rl/", "v33/rl/"))):
            grid.execute(ctx, t)
            assert ctx.done(t), t["id"]
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v37"]
    main([*args, "--records"])
    rows = read_jsonl(ctx.runs / "analysis" / "v37-records.jsonl")
    batches = [r for r in rows if r["series"] == "train_batch"]
    assert len(batches) == 48 and all(r["train_strict_reward"] is not None for r in batches)
    assert sum(bool(r["checkpoint"]) for r in batches) == 24
    held = [r for r in rows if r["series"] == "endpoint"]
    assert len(held) == 48 and all(r["status"] == "measured" for r in held)
    main(args)
    assert "ur->bn" in capsys.readouterr().out
    path = ctx.runs / grid.PAIR / "v37/ur/1.7b/s1/eval-u2/bn/eval.json"
    write_json(path, {**read_json(path), "policy_hash": "incorrect"})
    with pytest.raises(SystemExit):
        main([*args, "--records"])


def test_queue_preserves_history_and_matches_all_targets(tmp_path):
    def context(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path)}}))

    ctx = context(BEFORE + ",configs/v37.json")
    prev = grid.build_queue(context(BEFORE))
    queue = grid.build_queue(ctx)
    assert queue[:len(prev)] == prev
    new = queue[len(prev):]
    reg = read_json("configs/prereg-v37.json")
    assert sha256_json(new) == reg["queue_sha256"]
    assert sha256_json([t["id"] for t in new]) == reg["ids_sha256"]
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}
    assert len(new) == reg["new_tasks"] == 5540
    assert sum(t["kind"] == "train" for t in new) == reg["new_training_runs"] == 340
    ref = ctx.cfg["v34"]
    assert v34.tested(ref) == dict(de="en", fr="es", ca="es", cs="ru", sr="ru",
                                    bn="ur", gu="ur", ne="ur", ta="te", kn="te")
    by = {t["id"]: t["params"] for t in new}
    tasks, panels = v37.design(ctx)
    assert len(panels) == 20 and tasks == new
    for panel in panels:
        for u in v34.tested(ref):
            pts = panel["points"]
            start = by[pts["rl", 0, u]]["adapter"]
            items = set()
            for arm in [*v34.anchors(ref), "direct-" + u]:
                for k in (10, 20, 30):
                    p = by[pts[arm, k, u]]
                    assert (p["unit"], p["limit"], p["v27_update"] if k < 30 else 30) == ("gmgsm-" + u, 100, k)
                train = by[p["adapter"]]
                assert train["start"] == start and train["units"] == ["gmgsm-" + arm.removeprefix("direct-")]
                items.add(tuple(x["item"] for x in v34.fixed_steps(ctx, train)))
            assert len(items) == 1 and len(set(items.pop())) == 30
    with pytest.raises(ValueError, match="missing control"):
        v37.experiment(ctx, [])
    ctx.cfg["v37"]["schedule"] = [30]
    with pytest.raises(ValueError, match="schedule"):
        v37.design(ctx)


def test_rank_is_not_imposed_and_controls_are_not_competitors():
    cfg = {**read_json("configs/v34.json"), **read_json("configs/v37.json")}
    ref = cfg["v34"]
    rows = []
    for model, m in ref["models"].items():
        for u, own in v34.tested(ref).items():
            for seed in m["seeds"]:
                for a in ["rl", *v34.anchors(ref), "direct-" + u]:
                    value = 99 if a.startswith("direct-") else 90 if a == own else 60
                    if u in ("bn", "gu") and a == "es":
                        value = 95 if u == "bn" else 90
                    rows.append(dict(series="endpoint", scale="percent", status="measured", seed=seed,
                                     model=model, arm=a, unit=u, update=0 if a == "rl" else 30,
                                     r=value, acc=75, numeric_joint=55))
    result = v37_stats.summarize(cfg, rows)
    for model, part in result.items():
        assert (part["ranked"], part["first"], part["tied_first"]) == (10, 8, 1)
        items = part["steps"]["30"]
        assert items["bn"]["leader"] == ["es"] and items["bn"]["rank"]["ur"] == 2
        assert items["bn"]["contrasts"]["es"]["r"]["mean"] == -5
        assert items["bn"]["contrasts"]["direct-bn"]["r"]["mean"] == -9
        assert items["gu"]["rank"]["ur"] == 1 and not items["gu"]["superior"]
        assert items["ne"]["superior"] == (len(ref["models"][model]["seeds"]) == 8)
        assert items["de"]["leader"] == ["en"]
        assert not items["bn"]["superior"]
    with pytest.raises(ValueError, match="duplicate"):
        v37_stats.summarize(cfg, rows + [rows[0]])
    next(r for r in rows if r["unit"] == "bn" and r["arm"] == "es")["status"] = "missing"
    partial = v37_stats.summarize(cfg, rows)["qwen3-1.7b"]["steps"]["30"]["bn"]
    assert len(partial["seeds"]) == 7 and not partial["rank"] and partial["superior"] is None
    assert all(x["gain"]["r"]["pairs"] == 7 for x in partial["levels"].values())


@pytest.mark.parametrize("winner", ["en", "es", "ru", "ur", "te"])
def test_each_candidate_can_win_every_target(winner):
    cfg = {**read_json("configs/v34.json"), **read_json("configs/v37.json")}
    ref = cfg["v34"]
    rows = [dict(series="endpoint", status="measured", scale="percent", model=model, unit=u,
                 arm=a, seed=s, update=k, acc=71, numeric_joint=50,
                 r=50 if a == "rl" else 82 if a == winner else 60)
            for model, m in ref["models"].items() for s in m["seeds"] for u in v34.tested(ref)
            for a in ["rl", *v34.anchors(ref)]
            for k in ([0] if a == "rl" else [10, 20, 30])]
    result = v37_stats.summarize(cfg, rows)
    report = v37_stats.report({"measured": result})
    assert len(result) == 4
    for model, part in result.items():
        assert part["ranked"] == 10
        for u, own in v34.tested(ref).items():
            for k in ("10", "20", "30"):
                item = part["steps"][k][u]
                assert item["own"] == own
                assert item["levels"][own]["gain"]["r"]["mean"] == (32 if own == winner else 10)
                assert len(set(item["contrasts"]) & set(v34.anchors(ref))) == 4
                if k != "30":
                    assert not item["rank"]
            assert item["leader"] == [winner]
            assert item["rank"][own] == (1 if own == winner else 2)
            assert f"{model} {own}->{u} n=" in report


def test_figure_marks_every_pair_and_only_the_planned_group_matches():
    from xml.etree import ElementTree as ET

    ref = read_json("configs/v34.json")["v34"]
    names = dict(en="English", es="Spanish", ru="Russian", ur="Urdu", te="Telugu",
                 de="German", fr="French", ca="Catalan", cs="Czech", sr="Serbian", bn="Bengali",
                 gu="Gujarati", ne="Nepali", ta="Tamil", kn="Kannada")
    chart = ET.parse("docs/v37-figure-1c.svg")
    marks = chart.findall("{*}g")[2:]  # first two are the key
    expected = [(a, u, a == own) for a in v34.anchors(ref) for u, own in v34.tested(ref).items()]
    assert len(marks) == len(expected) == 50
    for marker, (a, u, same) in zip(marks, expected, strict=True):
        group = "same" if same else "different"
        assert marker.find("{*}title").text == f"{names[a]} to {names[u]} ({group} group)"
        assert (marker.find("{*}path") is not None) == same
        assert (marker.find("{*}circle") is not None) != same
