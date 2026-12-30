"""Question language controls, paired inference and stored-row provenance. No training."""
from pathlib import Path

import pytest
from test_v28 import BEFORE

from opdgrid import grid, v29
from opdgrid.cli import main
from opdgrid.records import summarize_eval, write_rows
from opdgrid.status import BLOCK_LABEL, SOLO_BLOCKS
from opdgrid.util import read_json, read_jsonl, sha256_file, sha256_json, write_json
from opdgrid.v21 import line_text

PREVIOUS = BEFORE + ",configs/v28.json"


def test_registered_queue_preserves_every_existing_control(tmp_path):
    def ctx(config):
        return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "runs")}}))
    prev = grid.build_queue(ctx(PREVIOUS))
    study = ctx(PREVIOUS + ",configs/v29.json")
    tasks = grid.build_queue(study)
    assert tasks[:len(prev)] == prev
    new = tasks[len(prev):]
    reg = read_json("configs/prereg-v29.json")
    assert len(new) == reg["new_tasks"] == 32 and reg["new_training_runs"] == 0
    assert sha256_json(new) == reg["queue_sha256"]
    assert reg["ids_sha256"] == sha256_json([t["id"] for t in new])
    assert reg["sha256"] == {p: sha256_file(p) for p in reg["sha256"]}
    assert len(set(t["id"] for t in tasks)) == len(tasks)
    assert "v29-prompt" in BLOCK_LABEL and "v29-prompt" in SOLO_BLOCKS
    by = {t["id"]: t for t in prev}
    for t, c in zip(new, v29.cells(study.cfg), strict=True):
        assert t["kind"] == "eval" and t["deps"] == [c["handoff"]]
        assert t["params"] == dict(by[c["before"]]["params"], prompt_line="control_language")
        assert t["params"] == dict(by[c["prompt"]]["params"], adapter=c["handoff"])
    with pytest.raises(ValueError, match="control"):
        v29.experiment(study, [t for t in prev if t["id"] != "v27/prompt/4b/mgsm-bn/s581"])
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v29" in STUDIES and "opdgrid.report_all" in script
    for snippet in ("CONFIG=$CONFIG,configs/v29.json", "v29 --records", "analysis/v29.json"):
        assert snippet in script


def test_paired_language_contrast_uses_only_shared_complete_seeds():
    cfg = {"v29": {"languages": ["bn", "de"]},
           "v27": {"seeds": [1, 2, 3], "students": ["Qwen/Qwen3-4B"]}}
    rows = []
    for unit, seed, values in (("bn", 1, [95, 99, 61, 98]), ("bn", 2, [90, 99, 70, 98]),
                               ("de", 1, [96, 98, 94, 97]), ("de", 3, [95, 95, 95, 95])):
        for arm, value in zip(v29.ARMS, values):
            rows.append(dict(student="4b", arm=arm, seed=seed, unit=unit, status="measured", r=value))
    rows[-1]["status"] = "missing"
    metrics = v29.summarize(cfg, rows)["measured"]["4b"]
    assert metrics["r"]["bn"]["default_change"]["mean"] == -27
    assert metrics["r"]["bn"]["prompt_change"]["mean"] == -1
    assert metrics["r"]["bn"]["attenuation"]["mean"] == 26
    assert metrics["r"]["attenuation_difference"] == {"pairs": 1, "mean": 32, "ci95": None}
    assert metrics["joint"]["attenuation_difference"]["mean"] is None
    with pytest.raises(ValueError, match="duplicate"):
        v29.summarize(cfg, rows + [rows[0]])


def test_cli_and_integrity(tmp_path, capsys, monkeypatch):
    from conftest import StubIdentifier
    monkeypatch.setattr(grid.Context, "identifier", property(lambda self: StubIdentifier()))
    # Artificial rows exercise both languages, both prompts, both checkpoint IDs and all CLI paths.
    config = {"paths": {"runs": str(tmp_path / "runs")},
              "eval": {"samples": 4, "limit_per_set": 2},
              "v27": {"students": ["Qwen/Qwen3-4B"], "seeds": [581], "languages": ["mgsm-bn", "mgsm-de"]},
              "v29": read_json("configs/v29.json")["v29"]}
    path = tmp_path / "test.json"
    write_json(path, config)
    ctx = grid.Context(grid.load_config(str(path)))
    args = ["--config", str(path), "v29"]
    main(args)
    assert "pairs 0/1" in capsys.readouterr().out
    for c in v29.cells(ctx.cfg):
        unit = c["unit"]
        problems = ctx.dataset.eval_problems(unit, limit=2)
        for key, source, r in (("before", "handoff", .9), ("explicit", "handoff", 1.),
                               ("after", "rl", .4), ("prompt", "rl", .9)):
            folder = ctx.runs / "grid" / c[key]
            prompt = line_text("control_language", unit) if key in ("explicit", "prompt") else None
            rows = [dict(unit=unit, id=q["id"], set=q["set"], sample=i, text="Answer", tokens=6, strict=1,
                         lenient=1, language_match=int(r >= .5), r=r, truncated=int(i == 3))
                    for q in problems for i in range(4)]
            body = folder / "eval.rows.jsonl.gz"
            write_rows(body, rows)
            write_json(ctx.runs / "grid" / c[source] / "COMPLETE.json", {"final_policy_hash": source})
            write_json(folder / "COMPLETE.json", dict(rows_sha256=sha256_file(body), acc=1, strict_acc=1))
            write_json(folder / "eval.json", dict(task=c[key], unit=unit, adapter_task=c[source], policy_hash=source,
                       samples=4, eval_seed=ctx.cfg["eval"]["eval_seed"], prompt_line=prompt,
                       max_new_tokens=grid.max_new(ctx.cfg, "eval", unit), **summarize_eval(rows)))
    main(args + ["--records"])
    main(args)
    result = read_json(ctx.runs / "analysis" / "v29.json")
    records = read_jsonl(result["records"]["file"])
    assert len(records) == 8 and all(r["status"] == "measured" for r in records)
    assert result["records"]["finished"] == 2 and result["records"]["missing_controls"] == 0
    scores = result["measured"]["4b"]
    assert scores["r"]["mgsm-bn"]["attenuation"]["mean"] == pytest.approx(40)
    assert scores["joint"]["mgsm-de"]["attenuation"]["mean"] == 75
    assert scores["strict_acc"]["mgsm-de"]["attenuation"]["mean"] == 0
    assert v29.analyze(ctx)["measured"]["4b"]["r"] == scores["r"]
    meta = folder / "eval.json"
    write_json(meta, dict(read_json(meta), prompt_line=None))
    with pytest.raises(SystemExit):
        main(args + ["--records"])
    assert "wrong model" in capsys.readouterr().out
