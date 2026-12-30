"""opd-v34: registered queue, groups, data access, own-anchor contrast and one tiny run. No downloads."""
from collections import Counter
import json
from pathlib import Path

import pytest
from test_v33 import BEFORE as BASE

from opdgrid import global_mgsm, grid, v34
from opdgrid.cli import main
from opdgrid.report_all import STUDIES
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.status import BLOCK_LABEL, SOLO_BLOCKS
from opdgrid.tasks.langid import ratio_of
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = BASE + ",configs/v33.json"


def test_registered_queue_is_only_added_to_and_needs_no_text(tmp_path, monkeypatch):
    def refuse(lang):
        raise AssertionError("the queue must build without the data")
    monkeypatch.setattr(global_mgsm, "table", refuse)

    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))
    prev, study = grid.build_queue(ctx(BEFORE)), ctx(BEFORE + ",configs/v34.json")
    tasks = grid.build_queue(study)
    assert tasks[:len(prev)] == prev
    new, reg, v = tasks[len(prev):], read_json("configs/prereg-v34.json"), study.cfg["v34"]
    assert len(new) == reg["new_tasks"] and sum(t["kind"] == "train" for t in new) == reg["new_training_runs"] == 140
    assert sha256_json(new) == reg["queue_sha256"] and sha256_json([t["id"] for t in new]) == reg["ids_sha256"]
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}
    assert all(t["block"] in BLOCK_LABEL for t in new) and "v34-start" in SOLO_BLOCKS
    assert len(v["groups"]) == 5 and len(v34.tested(v)) == 10 and set(v34.arms(v)["all"]) == set(
        read_json("configs/v34-data.json")["sha256"])
    by = {t["id"]: t["params"] for t in new}
    for s, seed in (("1.7b", 651), ("7b", 581)):
        name = next(k.split("/")[2] for k in by if k.startswith("v34/en/") and s in k.split("/")[2])
        steps = {a: v34.fixed_steps(study, by[f"v34/{a}/{name}/s{seed}"]) for a in v34.arms(v)}
        items = [x["item"] for x in steps["all"]]
        assert len(set(items)) == 30 and all([x["item"] for x in y] == items for y in steps.values())
        assert not set(items) & set(global_mgsm.TEST)
        assert set(Counter(x["unit"] for x in steps["anchors"]).values()) == {6}
        assert set(Counter(x["unit"] for x in steps["all"]).values()) == {2}
    order = grid.run_order(tasks)
    place = {t["id"]: k for k, t in enumerate(order)}
    blocks = [t["block"].split("-")[0] for t in order]
    assert max(k for k, b in enumerate(blocks) if b == "v30") < blocks.index("v34") < blocks.index("v32")
    for t in new:   # the v33 RLVR runs v34 starts from are not left behind the older designs
        if t["kind"] == "train":
            assert place[t["params"]["start"]] < blocks.index("v32")
    assert "v34" in STUDIES and "v34" in GRID_DESIGNS
    script = Path("scripts/grid/run.sh").read_text()
    assert all(x in script for x in ("CONFIG=$CONFIG,configs/v34.json", "v34 --records", "analysis/v34.json"))
    with pytest.raises(ValueError, match="missing control"):
        v34.experiment(study, [t for t in prev if t["id"] != "v22/rl/1.7b/s581"])


def test_language_shares_of_the_added_languages():
    class Lid:
        def predict(self, text):
            return "sr" if "ће" in text else "ru"
    assert ratio_of("جینیٹ کی بطخیں", "ur") == 1 and ratio_of("The ducks", "ur") == 0 and ratio_of("16", "ta") is None
    assert ratio_of("ஜானட்டின்", "ta") == 1 and ratio_of("జనెత్", "te") == 1 and ratio_of("జనెత్", "kn") == 0
    assert ratio_of("જેનેટની", "gu") == 1 and ratio_of("জেনেটের", "gu") == 0
    assert ratio_of("Она пойдет. Она ће ићи", "sr", Lid()) == pytest.approx(.5, abs=.1)


def test_a_changed_or_partial_file_is_never_used(tmp_path, monkeypatch):
    rows = [{"question": f" q{k} ", "answer": k} for k in range(250)]
    good = global_mgsm.pairs(rows)
    write_json(tmp_path / "index.json", {"sha256": {"en": sha256_json(good), "ur": sha256_json(good)}})
    monkeypatch.setattr(global_mgsm, "INDEX", tmp_path / "index.json")
    monkeypatch.setattr(global_mgsm, "cache_file", lambda lang: tmp_path / "cache" / f"{lang}.json")

    def offline(lang):
        raise OSError("no route")
    monkeypatch.setattr(global_mgsm, "_viewer", offline)
    monkeypatch.setattr(global_mgsm, "_parquet", lambda lang: rows[:-1])
    global_mgsm.table.cache_clear()
    with pytest.raises(RuntimeError, match="no route.*digest differs"):
        global_mgsm.table("en")
    monkeypatch.setattr(global_mgsm, "_parquet", lambda lang: rows)
    assert global_mgsm.table("en") == good
    monkeypatch.setattr(global_mgsm, "_parquet", offline)
    global_mgsm.table.cache_clear()
    assert global_mgsm.table("en") == good   # from the checked cache
    with pytest.raises(RuntimeError):
        global_mgsm.table("ur")
    global_mgsm.table.cache_clear()


def test_own_anchor_against_the_other_anchors_and_missing_is_never_zero():
    cfg = {"v34": read_json("configs/v34.json")["v34"]}
    v = cfg["v34"]
    v["models"] = {"m": {"seeds": [1, 2]}}
    points = ("sft", "rl", *v34.arms(v))
    panels = [{"model": "m", "seed": s, "points": {a: {u: f"{a}/{u}/{s}" for u in v34.tested(v)} for a in points}} for s in (1, 2)]
    values = {f"{a}/{u}/1": {"r": 60., "acc": 50., "numeric_joint": 40., "truncated": 0.} for a in points for u in v34.tested(v)}
    values["ur/bn/1"] = {**values["ur/bn/1"], "r": 90.}
    m = v34.summarize(cfg, panels, values)["m"]
    own = m["own_anchor_minus_others"]
    assert own["ur->bn"]["r"] == {"mean": 30, "pairs": 1, "ci95": None} and own["en->de"]["r"]["mean"] == 0
    assert own["all tested languages"]["r"]["mean"] == pytest.approx(3)
    text = v34.report({"measured": {"m": m}})
    assert "bn[1] 90.00/50.00/40.00" in text and "seeds 1/2" in text
    assert "no finished evaluation yet" in v34.report({"measured": v34.summarize(cfg, panels, {})})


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
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    for t in grid.build_queue(ctx):
        if t["block"] in ("targets", "handoff") or t["id"].startswith(("v22/rl/", "v33/rl/", "v34/")) and not (
                t["kind"] == "eval" and not t["id"].startswith("v34/")):
            grid.execute(ctx, t)
            assert ctx.done(t), t["id"]
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps(over))
    args = ["--config", str(config), "--root", str(tmp_path), "v34"]
    main(args)
    out = capsys.readouterr().out
    result = read_json(ctx.runs / "analysis" / "v34.json")
    check = result["records"]
    assert check["ok"], check["problems"]
    assert check["finished"] == 8 and not check["missing_evaluations"]
    assert result["measured"] == v34.analyze(ctx)["measured"] and "-- large" in out and "ur->bn" in out
    ups = read_jsonl(ctx.runs / grid.PAIR / "v34/anchors/1.7b/s1/updates.jsonl")
    assert [u["unit"] for u in ups] == ["gmgsm-en", "gmgsm-ur"] * 2
    assert ctx.complete("v34/ur/1.7b/s1")["start_policy_hash"] == ctx.complete("v33/rl/1.7b/s1")["final_policy_hash"]
    path = ctx.runs / grid.PAIR / "v34/ur/1.7b/s1/eval/bn/eval.json"
    write_json(path, {**read_json(path), "policy_hash": "incorrect"})
    with pytest.raises(SystemExit):
        main([*args, "--records"])
