"""CPU reproductions for a stalled worker, a second owner and a delayed GPU result."""
import json
from types import SimpleNamespace

from opdgrid.lease import Leases, key_of

TASK = {"pair": "grid", "id": "rl/xx/s1"}
A = "a:gpu0:pid10"
B = "b:gpu1:pid42"
STALL = "a" * 32


def current(worker):
    return json.loads(worker.failure_path(TASK).read_text())


def test_late_gpu_probe_only_corrects_its_own_stall(tmp_path):
    a, b = (Leases(tmp_path, worker=w) for w in (A, B))
    a.record_failure(TASK, RuntimeError("hang"), event_id=STALL, stalled=True)
    charged = dict(TASK, stall_id=current(a).get("event_id"))
    b.record_failure(TASK, ValueError("new failure"))
    newer = current(b)
    a.blame_node(charged, "GPU ECC on a")
    rec = current(b)
    assert rec["node_fault"] is None, rec
    assert rec["worker"] == B and rec["error"] == newer["error"]
    assert rec["node_faults"][0]["worker"] == A
    assert rec["task_failures"] == rec["count"] == 1
    folder = tmp_path / ".incidents" / key_of(TASK)
    assert json.loads((folder / f"{STALL}.gpu.json").read_text())["worker"] == A
    assert not json.loads((folder / f"{STALL}.json").read_text())["gpu_fault_reported"]
    a.blame_node(charged, "GPU ECC on a")
    assert current(b) == rec


def test_wrong_worker_or_reset_cannot_erase_another_failure(tmp_path):
    a, b = (Leases(tmp_path, worker=w, max_failures=1) for w in (A, B))
    a.record_failure(TASK, RuntimeError("hung"), event_id=STALL, stalled=True)
    charged = dict(TASK, stall_id=STALL)
    initial = current(a)
    b.blame_node(charged, "wrong worker")
    a.blame_node(TASK, "unknown incident")
    assert current(a) == initial
    assert a.restart_failures()["retried"] == 1
    a.record_failure(TASK, ValueError("again"))
    newer = current(a)
    a.blame_node(charged, "too late")
    assert current(a) == newer and a.failed(TASK)
    correction = tmp_path / ".incidents" / key_of(TASK) / f"{STALL}.gpu.json"
    gpu = json.loads(correction.read_text())
    assert gpu["worker"] == A and not gpu["counter_corrected"]


def test_incident_retains_first_cause_and_checkpoint_after_retry(tmp_path):
    worker = Leases(tmp_path, worker=A, max_failures=1)
    worker.code = "v-test"
    monitor = SimpleNamespace(path=tmp_path / "attempt123.json",
                              row=dict(stage="rl", step=36, saved_stage="rl", saved_step=25,
                                       environment={"password": "secret"}))
    try:
        try:
            raise OSError(28, "No space left on device: secret")
        except OSError as cause:
            raise RuntimeError("wrapper " + "secret" * 1200) from cause
    except RuntimeError as exc:
        worker.record_failure(TASK, exc, monitor=monitor)
    event_id = current(worker)["event_id"]
    path = tmp_path / ".incidents" / key_of(TASK) / (event_id + ".json")
    assert worker.restart_failures()["retried"] == 1
    worker.record_failure(TASK, ValueError("other error"))
    assert current(worker)["event_id"] != event_id
    assert "secret" not in path.read_text()
    row = json.loads(path.read_text())
    cause, wrapper = row["exceptions"]
    assert cause["type"] == "OSError" and cause["errno"] == 28 and cause["hint"] == "disk_full"
    assert cause["frames"][-1]["file"] == "test_incident_evidence.py"
    assert wrapper["type"] == "RuntimeError"
    assert row["attempt"] == "attempt123" and row["code"] == "v-test"
    assert row["progress"] == dict(stage="rl", step=36, saved_stage="rl", saved_step=25)


def test_queue_correlates_failed_attempt_with_later_progress(tmp_path, monkeypatch):
    from opdgrid import grid
    monkeypatch.setenv("OPDGRID_OPS_WORK", str(tmp_path))
    cfg = grid.load_config(overrides={"paths": {"runs": "runs-grid"}, "runtime": {"device": "cpu"},
                                     "queue": {"min_free_gb": 0, "stall_minutes": 0}})
    ctx = grid.Context(cfg, root=tmp_path)
    leases = Leases(ctx.runs, worker=A)
    task = grid.task("fixture", "probe", "train", hours=.01)
    attempts, log = [], []
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [task])

    def execute(ctx, task):
        attempts.append(ctx.monitor.path)
        ctx.monitor.progress(25, 50, stage="train", saved=True)
        if len(attempts) == 1:
            ctx.monitor.progress(27, 50, stage="train")
            raise ValueError("sample must stay out of diagnostic JSON")
        ctx.monitor.progress(50, 50, stage="train", saved=True)
        grid.write_json(ctx.dir(task) / "COMPLETE.json", {"task": task["id"]})

    monkeypatch.setattr(grid, "execute", execute)
    assert grid.run_queue(ctx, leases=leases, poll=0, max_tasks=1, log=log.append) == 1
    previous, later = attempts
    rec = json.loads(leases.failure_path(task).read_text())
    event = rec["event_id"]
    incident = ctx.runs / ".incidents" / key_of(task) / (event + ".json")
    assert "sample must stay out" not in incident.read_text()
    row = json.loads(incident.read_text())
    assert previous.stem == row["attempt"] and previous.parent == later.parent
    assert tmp_path / row["attempt_path"] == previous
    assert any(event in s and previous.stem in s for s in log)
    assert row["progress"]["step"] == 27 and row["progress"]["saved_step"] == 25
    assert row["exceptions"][0]["frames"][-1]["function"] == "execute"
    assert json.loads(previous.read_text())["state"] == "failed"
    resumed = json.loads(later.read_text())
    assert resumed["state"] == "done" and resumed["saved_step"] == 50


def test_incident_write_failure_does_not_change_retry_budget(tmp_path, monkeypatch, capsys):
    from opdgrid import incidents
    monkeypatch.setattr(incidents.h100_ops, "_write", lambda *a: False)
    worker = Leases(tmp_path, worker=A)
    assert worker.record_failure(TASK, RuntimeError("fail")) == 1
    assert current(worker)["event_id"] in capsys.readouterr().out
    assert not worker.failed(TASK)


def test_concurrent_old_probe_and_new_owner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    a, b = (Leases(tmp_path, worker=w) for w in (A, B))
    a.record_failure(TASK, RuntimeError("stall"), event_id=STALL, stalled=True)
    ready = Barrier(2, timeout=5)

    def delayed_result():
        ready.wait()
        a.blame_node(dict(TASK, stall_id=STALL), "gpu A")

    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(delayed_result)
        ready.wait()
        b.record_failure(TASK, RuntimeError("failed independently"))
        result.result(timeout=12)
    rec = current(b)
    assert rec["count"] == rec["task_failures"] == 1
    assert rec["node_fault"] is None and rec["worker"] == B
    assert [fault["worker"] for fault in rec["node_faults"]] == [A]
