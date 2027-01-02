"""opd-v39: unchanged earlier queue, v33 settings for new families, code tests for every shared student, tiny CPU run."""
from pathlib import Path

import pytest
from test_v38 import BEFORE as BASE

from opdgrid import grid, v39
from opdgrid.cli import main
from opdgrid.report_all import STUDIES
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.status import BLOCK_LABEL, SOLO_BLOCKS
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = BASE + ",configs/v38.json"


def test_queue(tmp_path):
    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))
    old = grid.build_queue(ctx(BEFORE))
    study = ctx(BEFORE + ",configs/v39.json")
    tasks = grid.build_queue(study)
    new = tasks[len(old):]
    assert tasks[:len(old)] == old and grid.run_order(tasks)[:len(old)] == grid.run_order(old)
    assert len(new) == 720 and len({t["id"] for t in tasks}) == len(tasks)
    assert all(t["block"] in BLOCK_LABEL and t["id"].startswith("v39/") for t in new)
    assert {"v39-start", "v39-code"} <= set(SOLO_BLOCKS) and "v39" in STUDIES and "v39" in GRID_DESIGNS
    script = Path("scripts/grid/run.sh").read_text()
    assert all(s in script for s in ("CONFIG=$CONFIG,configs/v39.json", "v39 --records", "analysis/v39.json", "v38 v39 v22"))
    by = {t["id"]: t for t in tasks}
    for t in new:
        p = t["params"]
        assert all(d in by for d in t["deps"])
        if t["kind"] == "train":
            same = by[f"v33/rl/4b/s{p['seed']}"]["params"]
            assert p == {**same, "student": p["student"], "start": t["deps"][0]}
            assert by[p["start"]]["params"]["student"] == p["student"]
        elif t["block"] == "v39-code":
            arm = t["id"].split("/")[2]
            reference = by[("v22/start/1.7b/s581/" if arm == "sft" else "v22/rl/1.7b/s581/eval/") + p["unit"]]["params"]
            assert {k: p[k] for k in p if k not in ("student", "adapter")} == \
                {k: reference[k] for k in reference if k not in ("student", "adapter")}
            assert by[p["adapter"]]["params"]["student"] == p["student"]
    assert sum(t["kind"] == "train" for t in new) == 24 and sum(t["block"] == "v39-code" for t in new) == 288
    with pytest.raises(ValueError, match="control"):
        v39.experiment(study, [t for t in old if t["id"] != "v22/start/1.7b/s581/mbpp"])
    reg = read_json("configs/prereg-v39.json")
    assert reg["queue_sha256"] == sha256_json(new) and reg["ids_sha256"] == sha256_json([t["id"] for t in new])
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}


def test_code_change_is_paired_and_needs_every_seed():
    cfg = {"v22": {"students": [], "seeds": [1, 2, 3], "code_units": ["mbpp", "kc"], "code_margin_pp": 2.0},
           "v33": {"students": []}, "v39": {"students": ["s"]}}
    rows = [dict(series="code_endpoint", status="measured", student="s", seed=k, unit=u, arm=a,
                 acc=50 + k + (10 if u == "kc" else 0) + (.1 * k if a == "rl" else 0))
            for k in (1, 2, 3) for u in ("mbpp", "kc") for a in ("sft", "rl")]
    c = v39.summarize_code(cfg, rows)["s"]
    assert c["mean"]["sft"] == pytest.approx(57) and c["mean"]["change"]["mean"] == pytest.approx(.2)
    assert c["mean"]["within_margin"] is True
    c = v39.summarize_code(cfg, rows[:-1])["s"]
    assert c["mean"]["pairs"] == c["kc"]["pairs"] == 2 and c["mbpp"]["pairs"] == 3
    assert c["mean"]["within_margin"] is None
    bad = [{**r, "acc": r["acc"] - (5 if r["arm"] == "rl" else 0)} for r in rows]
    assert v39.summarize_code(cfg, bad)["s"]["mean"]["within_margin"] is False


def test_tiny_cpu(grid_env, grid_overrides, tmp_path, capsys):
    from conftest import make_model
    m = grid_env["models"]
    over = grid_overrides(grid_env, tmp_path / "runs")
    s, old, teacher = (m[k] for k in ("Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-30B-A3B"))
    new = make_model(tmp_path / "Granite-4.1-3B", grid_env["tokenizer"], layers=2, seed=4)
    over["grid"]["seeds"] = [1]
    over["grid"]["students"].append(new)
    over["v22"] = {**read_json("configs/v22.json")["v22"], "students": [s], "teacher": teacher, "seeds": [1],
                   "groups": {"germanic": ["mgsm-en"], "han": ["mgsm-ru", "mgsm-zh"]},
                   "mismatched": {"m1": ["mgsm-en", "mgsm-ru"], "m2": ["mgsm-zh"]},
                   "other_units": ["gsm8k", "mbpp"], "code_units": ["mbpp"],
                   "teacher_updates_per_language": 2, "student_updates_per_language": 2,
                   "eval": {"language_limit": 2, "other_limit": 1, "teacher_limit": 2},
                   "record": {"snapshot_every": 2, "max_gap_updates": 2}}
    over["v33"] = {"students": [old], "curve_unit": "mgsm-ru",
                   "record": {"snapshot_every": 1, "max_gap_updates": 1, "curve_items": 2, "curve_samples": 2}}
    over["v39"] = {"students": [new]}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    for t in grid.build_queue(ctx):
        if (t["block"] in ("targets", "handoff", "v33-rl") and t["kind"] != "eval" or t["id"].startswith("v39/")
                or t["id"] == "v22/rl/0.6b/s1" or t["id"] in ("v22/start/0.6b/s1/mbpp", "v22/rl/0.6b/s1/eval/mbpp")):
            grid.execute(ctx, t)
            assert ctx.done(t)
    config = tmp_path / "tiny.json"
    write_json(config, over)
    args = ["--config", str(config), "--root", str(tmp_path), "v39"]
    main(args)
    text = capsys.readouterr().out
    assert "joint changes" in text and "Python test pass rate" in text
    result = read_json(ctx.runs / "analysis" / "v39.json")
    c = result["records"]
    assert c["ok"] and c["finished"] == c["curves"] == 1 and not c["missing_evaluations"]
    assert set(result["measured"]) == {new} and all(x["mbpp"]["pairs"] == 1 for x in result["code"].values())
    assert len(result["code"]) == 3
    assert {r["series"] for r in read_jsonl(c["file"])} == {"train_batch", "heldout_eval", "endpoint", "code_endpoint"}
    path = next((ctx.runs / grid.PAIR).glob("v39/code/rl/granite*/s1/mbpp/eval.json"))
    write_json(path, {**read_json(path), "policy_hash": "wrong"})
    with pytest.raises(SystemExit):
        main(args)
    assert not read_json(ctx.runs / "analysis" / "v39.json")["code"]
