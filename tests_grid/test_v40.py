"""opd-v40: unchanged earlier queue, data split, language rules, exact interpolation and one tiny CPU run."""
from pathlib import Path

import pytest
from test_v39 import BEFORE as BASE

from opdgrid import grid, v31, v40, v40_data
from opdgrid.cli import main
from opdgrid.report_all import STUDIES
from opdgrid.rescore import GRID_DESIGNS
from opdgrid.status import BLOCK_LABEL, SOLO_BLOCKS
from opdgrid.tasks.langid import ratio_of
from opdgrid.util import domain_of, read_json, read_jsonl, sha256_file, sha256_json, write_json

BEFORE = BASE + ",configs/v39.json"


def test_queue(tmp_path):
    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))
    old = grid.build_queue(ctx(BEFORE))
    study = ctx(BEFORE + ",configs/v40.json")
    tasks = grid.build_queue(study)
    new = tasks[len(old):]
    assert tasks[:len(old)] == old and grid.run_order(tasks)[:len(old)] == grid.run_order(old)
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert all(t["block"] in BLOCK_LABEL and t["id"].startswith("v40/") for t in new)
    assert {"v40-read", "v40-math", "v40-prompt"} <= set(SOLO_BLOCKS) and "v40" in STUDIES and "v40" in GRID_DESIGNS
    script = Path("scripts/grid/run.sh").read_text()
    assert all(s in script for s in ("CONFIG=$CONFIG,configs/v40.json", "v40 --records", "analysis/v40.json", "v39 v40"))
    by = {t["id"]: t for t in tasks}
    p, same = by["v40/rl/1.7b/s581"]["params"], by["v22/rl/1.7b/s581"]["params"]
    assert [u.split("-")[1] for u in p["units"]] == [u.split("-")[1] for u in same["units"]]
    assert [p[k] for k in ("updates", "rollout_budget", "start", "plan")] == [
        same[k] for k in ("updates", "rollout_budget", "start", "plan")]
    for arm in ("en", "all"):   # the same problems, languages and order as opd-v31
        mine = by[f"v40/before-{arm}/1.7b/s581"]["params"]
        want = v31.fixed_steps(study, by[f"v31/{arm}/1.7b/s581"]["params"])
        got = v40.fixed_steps(study, mine)
        assert [(x["item"], x["unit"]) for x in got] == [(x["item"], x["unit"]) for x in want] and len(got) == 32
        assert mine["teacher"] == mine["student"] and mine["teacher_adapter"] == "handoff/1.7b/s581"
    seen = set(study.splits(581, "belebele-bn")["U"])
    opd = {x["item"] for x in v40.fixed_steps(study, by["v40/all/1.7b/s581"]["params"])}
    assert len(seen) == 128 and len(opd) == 32 and not seen & opd and not (seen | opd) & set(v40_data.test_ids())
    assert study.splits(581, "belebele-en") == study.splits(581, "belebele-bn")
    with pytest.raises(ValueError, match="control"):
        v40.experiment(study, [t for t in old if t["id"] != "v31/en/1.7b/s581/eval/mgsm-bn"])
    reg = read_json("configs/prereg-v40.json")
    assert reg["queue_sha256"] == sha256_json(new) and reg["ids_sha256"] == sha256_json([t["id"] for t in new])
    assert reg["new_tasks"] == len(new) and reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}


def test_data_and_language_rules(monkeypatch):
    index = v40_data.index()
    assert len(index["test"]) == 100 and len(index["train"]) == 578 and not set(index["test"]) & set(index["train"])
    assert set(index["reading"]) == set(v40_data.CODES) and len(index["math"]) == 9
    line = ('{"link": "b", "question_number": 1, "flores_passage": "P ", "question": "Q?", "mc_answer1": "w", '
            '"mc_answer2": "x", "mc_answer3": "y", "mc_answer4": "z", "correct_answer_num": "3"}')
    rows = v40_data.ordered(v40_data.parse(line + "\n" + line.replace('"b"', '"a"')))
    assert [r[0] for r in rows] == ["a", "b"]
    monkeypatch.setattr(v40_data, "reading", lambda lang: rows)
    q = v40_data.problem("belebele:1", "belebele-ko")
    assert q["question"] == "P\n\nQ?\n1. w\n2. x\n3. y\n4. z" and q["gold"] == "3" and q["lang"] == "ko"
    assert q["user_message"].endswith("the number of the correct option.")
    assert domain_of("belebele-ko") == domain_of("gmath-ko") == "mgsm"
    for lang, text in {"ar": "مرحبا", "ko": "안녕하세요", "el": "Γειά σου", "am": "ሰላም", "km": "សួស្តី",
                       "my": "မင်္ဂလာပါ", "si": "ආයුබෝවන්"}.items():
        assert ratio_of(text, lang) == 1 and ratio_of("hello", lang) == 0
    with pytest.raises(ValueError):
        ratio_of("hello", "tr")


def test_changed_text_is_refused(tmp_path):
    path = tmp_path / "set" / "xx.json"
    with pytest.raises(RuntimeError, match="differs"):
        v40_data._cached(path, sha256_json([1]), lambda: [2])
    assert not path.exists()
    assert v40_data._cached(path, sha256_json([1]), lambda: [1]) == [1]
    path.write_text("{broken")
    assert v40_data._cached(path, sha256_json([1]), lambda: [1]) == [1] == read_json(path)


def test_interpolation_is_exact():
    import torch
    g = torch.Generator().manual_seed(0)
    a, b = ({"m.lora_A": torch.randn(4, 6, generator=g), "m.lora_B": torch.randn(5, 4, generator=g)} for _ in range(2))
    for w in (0, .25, 1):
        m = v40.mix(a, b, w)
        want = (1 - w) * a["m.lora_B"] @ a["m.lora_A"] + w * b["m.lora_B"] @ b["m.lora_A"]
        assert m["m.lora_A"].shape == (8, 6) and torch.allclose(m["m.lora_B"] @ m["m.lora_A"], want, atol=1e-5)
    lora = v40.mixed_lora({"runtime": {"lora": {"targets": ["q"], "rank": 4, "alpha": 8}}})
    assert lora["alpha"] / lora["rank"] == 2 and lora["rank"] == 8
    with pytest.raises(ValueError):
        v40.mix(a, {"other": a["m.lora_A"]}, .5)


def test_missing_is_never_zero():
    cfg = {"v22": read_json("configs/v22.json")["v22"], "v40": read_json("configs/v40.json")["v40"]}
    base = {"series": "endpoint", "study": "trained", "model": "m", "strict_acc": 1., "numeric_joint": 1., "joint": 1.,
            "truncated": 0., "acc": 50.}
    rows = [{**base, "seed": s, "arm": a, "unit": f"belebele-{x}", "r": 40. + 10 * (a == "en"), "status": "measured"}
            for s in (1, 2) for a in ("sft", "rl", "en", "all") for x in v40.langs(cfg)]
    rows[-1] = {**rows[-1], "status": "missing"}          # seed 2, all, the last language
    g = v40.summarize(cfg, rows)["trained"]["m"]["seven trained languages"]
    assert g["differences"]["en minus rl"]["r"]["mean"] == 10 and g["differences"]["en minus rl"]["r"]["pairs"] == 2
    assert g["differences"]["all minus rl"]["r"]["pairs"] == g["levels"]["all"]["seeds"] == 1
    text = v40.report({"records": {"ok": True}, "measured": v40.summarize(cfg, rows)})
    assert "en minus rl: r 10.00" in text and "all[1/2]" in text
    import runpy   # the short report keeps the tables of the newest designs: its rule must know this title
    assert runpy.run_path("scripts/short_report.py")["NEWEST"].search(text.splitlines()[0])
    assert "withheld" in v40.report({"records": {"ok": False}, "measured": {}})


def test_tiny_run(grid_env, grid_overrides, tmp_path, capsys, monkeypatch):
    m = grid_env["models"]
    s, teacher = m["Qwen3-0.6B"], m["Qwen3-30B-A3B"]
    monkeypatch.setattr(v40_data, "reading", lambda lang: [
        [f"p{k}", 1, f"{lang}: Tom has {k} apples.", "How many?", ["1", "2", "3", "4"], str(k % 4 + 1)] for k in range(30)])
    monkeypatch.setattr(v40_data, "math", lambda lang: [[f"{lang}: {k} + 3?", str(k + 3)] for k in range(250)])
    monkeypatch.setattr(v40_data, "index", lambda: {"test": [0, 1, 2], "train": list(range(3, 30)), "rl_questions": 6})
    from opdgrid import global_mgsm
    monkeypatch.setattr(global_mgsm, "table", lambda lang: [[f"{lang}: {k} + 3?", str(k + 3)] for k in range(250)])
    over = grid_overrides(grid_env, tmp_path / "runs")
    over["grid"]["seeds"] = [1]
    over["eval"].update(samples=4)
    over["v22"] = {**read_json("configs/v22.json")["v22"], "students": [s], "teacher": teacher, "seeds": [1],
                   "groups": {"a": ["mgsm-en"], "b": ["mgsm-ru"]}, "mismatched": {"m": ["mgsm-en", "mgsm-ru"]},
                   "other_route": "a", "other_units": ["gsm8k"], "code_units": ["mbpp"],
                   "teacher_updates_per_language": 1, "student_updates_per_language": 2,
                   "eval": {"language_limit": 2, "other_limit": 1, "teacher_limit": 2},
                   "record": {"snapshot_every": 2, "max_gap_updates": 2}}
    over["v31"] = {**read_json("configs/v31.json")["v31"], "student": s, "teacher": teacher, "seeds": [1],
                   "anchors": ["mgsm-en"], "targets": ["mgsm-ru"], "same_branch": {}, "budgets": [2],
                   "record": {"snapshot_every": 1, "max_gap_updates": 1}}
    over["v34"] = {"groups": {"A": {"anchor": "en", "tested": ["de"]}, "B": {"anchor": "ur", "tested": ["bn"]}},
                   "models": {"small": {"student": s, "teacher": teacher, "start": "v22", "seeds": [1]}},
                   "problems": 4, "test_problems": 2, "record": {"snapshot_every": 2, "max_gap_updates": 2}}
    over["v40"] = {**read_json("configs/v40.json")["v40"], "more_languages": ["ko", "vi"], "test_questions": 2,
                   "problems": 2, "curve_unit": "belebele-ru", "prompt": {"instructions": {"ru": "Сколько?"}},
                   "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                   "recover": {"solution_losses": ["ce", "fkl"], "interpolation": [0.5]}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    for t in grid.build_queue(ctx):
        if (t["block"] in ("targets", "handoff") or t["id"].startswith(("v22/start/", "v22/rl/", "v31/", "v40/"))
                or t["id"].startswith("v34/") and t["kind"] == "train"):
            grid.execute(ctx, t)
            assert ctx.done(t), t["id"]
    config = tmp_path / "tiny.json"
    write_json(config, over)
    args = ["--config", str(config), "--root", str(tmp_path), "v40"]
    main(args)
    out = capsys.readouterr().out
    result = read_json(ctx.runs / "analysis" / "v40.json")
    c = result["records"]
    assert c["ok"], c["problems"]
    assert c["finished"] == c["runs"] == 3 + 6 and c["curves"] == 1 and not c["missing_evaluations"] and not c["missing"]
    assert set(result["measured"]) == {"reading", "math", "trained", "recover", "prompt-default", "prompt-native",
                                       "prompt-question"}
    assert "opd-all minus mix-0.5" in out and "question alone" in out
    assert {r["series"] for r in read_jsonl(c["file"])} == {"train_batch", "heldout_eval", "train_solutions", "endpoint"}
    runs, end = ctx.runs / grid.PAIR, "0.6b/s1"
    plan = read_json(runs / f"v40/ce-all/{end}/plan.json")
    assert [x["unit"] for x in plan["steps"]] == ["mgsm-en", "mgsm-ru"] and plan["objective"] == "ce"
    assert ctx.complete(f"v40/before-en/{end}")["start_policy_hash"] == ctx.complete(f"v22/rl/{end}")["final_policy_hash"]
    native = read_json(runs / f"v40/prompt-native/rl/{end}/mgsm-ru/eval.json")
    assert native["v40_prompt"] == "native"
    path = runs / f"v40/mix-0.5/{end}/mgsm-ru/eval.json"
    write_json(path, {**read_json(path), "mix": None})
    with pytest.raises(SystemExit):
        main([*args, "--records"])
