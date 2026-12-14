"""mlopd export on the finished tiny-model run of test_queue_e2e: every section is filled from the run files."""
import json

from test_queue_e2e import finished  # noqa: F401  (module fixture: the whole grid on tiny models)

SECTIONS = ("S0-b", "NORM", "M2a", "M3d", "G-x", "PAIRS", "COLLAPSE", "COMPUTE", "REG", "LID")


def test_export_every_section(finished):  # noqa: F811
    from mlopd.export import export
    ctx, _ = finished
    result = json.loads(json.dumps(export(ctx, workers_per_gpu=2, log=lambda m: None), default=str))
    failed = {k: result[k]["error"] for k in SECTIONS if isinstance(result[k], dict) and "error" in result[k]}
    assert not failed, failed
    assert result["S0-b"]["advantage_pp"] and result["NORM"]["initial_student"]
    assert result["M2a"]["runs"] and all(abs(sum(r["token_share"].values()) - 1) < 1e-6 for r in result["M2a"]["runs"])
    assert result["M3d"]["per_language"] and "p~D_mean_pp" in result["M3d"]["spearman_two_sided"]
    assert result["G-x"]["runs"] and all(v is not None for v in result["G-x"]["runs"].values())
    m1b = result["PAIRS"]["M1b"]
    assert m1b["pairs"][0]["arm_a"]["strict"] is not None and "pass4" in m1b["pairs"][0]["arm_b"]
    assert result["PAIRS"]["M5_seeds"]["seeds"][0]["matched"] is not None
    assert result["COLLAPSE"] and {"truncation_rate", "collapse_count"} <= set(result["COLLAPSE"][0])
    assert result["COMPUTE"]["total"] > 0 and all(k.split(":")[1].startswith("gates/")
                                                    for k in result["COMPUTE"]["not_in_current_queue"])
    assert result["REG"]["registered_at"] and result["REG"]["blocks"]
    assert all(len(v) > 0 for v in result["LID"].values())
    assert result["tasks_done"] == result["tasks_listed"]


def test_export_cli_with_runs_folder(finished, tmp_path, capsys):  # noqa: F811
    """The grid report calls `mlopd --config configs/h100.json export --runs <study runs>` from another folder and
    reads the JSON from stdout."""
    from mlopd.cli import main
    ctx, _ = finished
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(ctx.cfg))
    main(["--config", str(cfg), "--root", str(tmp_path), "export", "--runs", str(ctx.runs)])
    out = json.loads(capsys.readouterr().out)
    assert out["runs"] == str(ctx.runs.resolve()) and out["tasks_done"] == out["tasks_listed"]
    assert not [k for k in SECTIONS if isinstance(out[k], dict) and "error" in out[k]]
