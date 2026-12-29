"""Exercise the real CPU Adam checkpoint path and read the same outputs as status."""
import pytest

from opdgrid import grid, ops_audit
from opdgrid.util import read_json, read_jsonl, write_json, write_jsonl, sha256_file, sha256_json
from test_node_recovery import train_run  # noqa: F401


@pytest.mark.parametrize("key", ["history", "step", "policy_hash"])
@pytest.mark.parametrize("both", [False, True])
def test_bad_manifest_selects_verified_candidate(train_run, tmp_path, key, both):
    folder = tmp_path / "shared"
    with pytest.raises(KeyboardInterrupt):
        train_run(folder, stop="signal", when=4, duration=3601.)
    for name in (["latest.json", "latest.next.json"] if both else ["latest.json"]):
        path = folder / name
        write_json(path, {**read_json(path), key: 3 if key == "step" else "wrong"})
    actual, visits = train_run(folder, duration=3601.)
    baseline, _ = train_run(tmp_path / "baseline", duration=3601.)
    assert visits == ([3, 4, 5] if both else [4, 5])
    assert baseline["final_policy_hash"] == actual["final_policy_hash"]
    assert read_jsonl(folder / "updates.jsonl") == read_jsonl(tmp_path / "baseline/updates.jsonl")


@pytest.mark.parametrize("damage", ["weights", "metadata", "history", "missing"])
def test_restore_previous_generation(train_run, tmp_path, damage):
    run = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        train_run(run, stop="signal", when=4, duration=3601.)
    assert read_json(run / "previous.json")["step"] == 3
    if damage == "weights":
        (run / "latest.pt").write_bytes(b"bad")
    elif damage == "metadata":
        (run / "latest.json").write_text("{")
        (run / "latest.next.json").write_text("{}")
    elif damage == "missing":
        (run / "latest.pt").unlink()
    else:
        (run / "updates.jsonl").write_text("[]")
    expected, _ = train_run(tmp_path / "baseline", duration=3601.)
    actual, steps = train_run(run, duration=3601.)
    assert steps == [3, 4, 5]
    assert actual["final_policy_hash"] == expected["final_policy_hash"]
    assert read_json(run / "recovery.json")["step"] == 3
    assert read_jsonl(run / "updates.jsonl") == read_jsonl(tmp_path / "baseline/updates.jsonl")
    assert not list(run.glob("previous.*"))


@pytest.mark.parametrize("damage", ["plan", "both", "lease", "history"])
def test_refuse_unverified_recovery(train_run, tmp_path, damage):
    from opdgrid.lease import LeaseLost
    with pytest.raises(KeyboardInterrupt):
        train_run(tmp_path, stop="signal", when=4, duration=3601.)
    if damage == "plan":
        path = tmp_path / "latest.json"
        write_json(path, {**read_json(path), "plan_hash": "changed"})
    else:
        (tmp_path / "latest.pt").unlink()
        if damage == "both":
            (tmp_path / "previous.pt").write_bytes(b"bad")
        elif damage == "history":
            path = tmp_path / "previous.json"
            write_json(path, {**read_json(path), "rows": []})
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(LeaseLost if damage == "lease" else ValueError):
        train_run(tmp_path, guard=lambda: damage == "lease")
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_no_imputation_between_curves(tmp_path):
    record = {"updates": 51, "points": {}}
    write_json(tmp_path / "plan.json", {"snapshot_every": 25})
    for k in (0, 25, 50, 51):
        path = tmp_path / f"curve-u{k}.rows.jsonl.gz"
        path.write_bytes(str(k).encode())
        record["points"][str(k)] = {"update": k, "strict_acc": 0., "rows_sha256": sha256_file(path)}
    rows = [{"method": "rl", "step": k, "rewards": [0]} for k in range(51)]
    write_jsonl(tmp_path / "updates.jsonl", rows)
    assert not ops_audit.check_curve(tmp_path, record, tmp_path)
    del rows[-1]["rewards"]
    write_jsonl(tmp_path / "updates.jsonl", rows)
    del record["points"]["25"]
    with pytest.raises(ValueError, match="train: missing measured reward at 51"):
        ops_audit.check_curve(tmp_path, record, tmp_path)
    rows[-1]["rewards"] = [0]
    write_jsonl(tmp_path / "updates.jsonl", rows)
    assert "heldout: gap 0..50" in ops_audit.check_curve(tmp_path, record, tmp_path)
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="digest"):
        ops_audit.check_curve(tmp_path, record, tmp_path)


def test_remaining_work_keeps_priority_and_uses_saved_fraction(tmp_path):
    ctx = grid.Context(grid.load_config(), root=tmp_path)
    tasks = [grid.task(name, block, "train", hours=h) for name, block, h in
             [("a", "main", 2), ("b", "main", 5), ("c", "later", 9)]]
    assert grid.next_task(ctx, tasks) == tasks[0]
    ctx.balance = True
    assert grid.next_task(ctx, tasks) == tasks[1]
    write_json(ctx.dir(tasks[1]) / "progress.json", {"done": 9, "total": 10})
    assert grid.next_task(ctx, tasks) == tasks[0]


@pytest.mark.parametrize("outcome", ["done", "stopped", "failed"])
def test_queue_emits_progress_and_exit_without_leaking_config(tmp_path, monkeypatch, outcome):
    monkeypatch.setenv("OPDGRID_OPS_WORK", str(tmp_path))
    cfg = grid.load_config(overrides={"paths": {"runs": "runs-grid"}})
    ctx = grid.Context(cfg, root=tmp_path)
    ctx.runs.mkdir()
    t = grid.task("fake", "main", "eval", hours=0.1, opaque="do-not-record")
    monkeypatch.setattr(grid, "build_queue", lambda _: [t])
    def execute(context, task):
        context.report(stage="sampling", done=1, total=5)
        if outcome == "failed":
            raise RuntimeError("CUDA out of memory")
        if outcome == "stopped":
            raise KeyboardInterrupt("signal 15")
        write_json(context.dir(task) / "COMPLETE.json", {"task": task["id"], "samples": 5})
    monkeypatch.setattr(grid, "execute", execute)
    if outcome == "done":
        assert grid.run_queue(ctx, max_tasks=1) == 1
    else:
        with pytest.raises(KeyboardInterrupt if outcome == "stopped" else RuntimeError):
            grid.run_queue(ctx, max_tasks=1)
    files = list((tmp_path / ".h100-ops/attempts").rglob("*.json"))
    assert len(files) == 1 and "do-not-record" not in files[0].read_text()
    row = read_json(files[0])
    assert row["state"] == outcome and row["step"] == 1 and row["total"] == 5
    assert row["cause"] == {"done": None, "failed": "out_of_memory", "stopped": "termination_signal"}[outcome]
    assert ctx.monitor is None


def test_deep_audit_detects_same_size_corruption(train_run, tmp_path):
    ctx = grid.Context(grid.load_config(), root=tmp_path)
    t = grid.task("demo", "main", "train", hours=1.)
    out = ctx.dir(t)
    train_run(out)
    records = [{"task": t, "state": "done", "id": t["id"]}]
    ops_audit.publish(tmp_path, ctx, records)
    snapshot = tmp_path / ".h100-ops/summary.json"
    assert read_json(snapshot)["complete"]
    with (out / "adapter.pt").open("r+b") as f:
        f.write(b"bad")
    ops_audit.publish(tmp_path, ctx, records)
    assert not read_json(snapshot)["complete"]
    assert read_json(snapshot)["issue_count"] == 1


def test_dense_curve_requires_every_planned_snapshot(tmp_path):
    write_json(tmp_path / "plan.json", {"snapshot_every": 1})
    write_jsonl(tmp_path / "updates.jsonl", [{"method": "rl", "step": k, "rewards": [1]} for k in range(4)])
    record = {"updates": 4, "points": {}}
    for k in (0, 4):
        path = tmp_path / f"curve-u{k}.rows.jsonl.gz"
        path.write_bytes(str(k).encode())
        record["points"][str(k)] = {"update": k, "strict_acc": 0., "rows_sha256": sha256_file(path)}
    assert ops_audit.check_curve(tmp_path, record, tmp_path) == ["heldout: wrong snapshot steps [1, 2, 3]"]


@pytest.mark.parametrize("damage", ["short", "missing_snapshot"])
def test_completion_requires_entire_plan(train_run, tmp_path, damage):
    ctx = grid.Context(grid.load_config(), root=tmp_path)
    task = grid.task("demo", "main", "train", hours=1.)
    folder = ctx.dir(task)
    record, _ = train_run(folder)
    if damage == "short":
        rows = read_jsonl(folder / "updates.jsonl")[:3]
        record.update(updates=3, history_sha256=sha256_json(rows))
        write_jsonl(folder / "updates.jsonl", rows)
    else:
        plan = read_json(folder / "plan.json")
        plan["snapshot_every"] = 2
        record["plan_hash"] = sha256_json(plan)
        write_json(folder / "plan.json", plan)
    write_json(folder / "COMPLETE.json", record)
    with pytest.raises(ValueError, match="scheduled"):
        ops_audit.audit(ctx, task)
