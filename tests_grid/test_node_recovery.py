"""Cut power before scoring or during an update and resume in the shared folder."""
import errno
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from opdgrid import grid, measure, resume, train
from opdgrid.lease import LeaseLost, Leases
from opdgrid.util import read_json, read_jsonl, write_json


def sampling_runtime():
    calls = []

    def sample(model, prompts, seeds, **kw):
        calls.extend(seeds)
        return [{"response_ids": [s], "truncated": False} for s in seeds]

    rt = SimpleNamespace(sample=sample, policy_hash=lambda: "a", student=object(),
                         student_prompt=lambda q: [1], decode=str)
    return rt, calls


def test_scoring_interrupted_after_last_batch(tmp_path, monkeypatch):
    rt, calls = sampling_runtime()
    path = tmp_path / "e.partial.jsonl"
    questions = [{"id": str(i), "unit": "mgsm-bn"} for i in range(7)]

    def run():
        return measure.generate(rt, questions, role="student", samples=1, max_new=5, batch_seqs=3,
                                seed_fn=lambda q, j: int(q["id"]), partial=path)[0]

    def stop(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(measure, "response_rows", stop)
    with pytest.raises(KeyboardInterrupt):
        run()
    assert calls == list(range(7))
    monkeypatch.setattr(measure, "response_rows", lambda texts, *a, **kw: texts)
    assert run() == [str([i]) for i in range(7)]
    assert calls == list(range(7))


@pytest.mark.parametrize("end", ["sampling", "decoding", "ownership"])
def test_reference_resume_never_regenerates_saved_answers(tmp_path, monkeypatch, end):
    from contextlib import nullcontext
    from opdgrid import v18_lid
    rows = [{"item": f"item-{i}", "unit": "mgsm-fr"} for i in range(6)]
    manifest = dict(steps=rows, seed=21, swap=False, settings={"train_cap": 8})
    data = SimpleNamespace(problem=lambda item, unit: int(item.split("-")[-1]))
    path = tmp_path / "references.json"
    calls = []
    stopping = True

    def sample(model, prompts, seeds, **kw):
        if stopping and end == "sampling" and len(calls) >= 2:
            raise KeyboardInterrupt
        calls.extend(p[0] for p in prompts)
        return [dict(response_ids=[p[0]], truncated=False) for p in prompts]

    def decode(tokens):
        if stopping and end == "decoding":
            raise KeyboardInterrupt
        return str(tokens[0])

    def guard():
        if stopping and end == "ownership":
            raise LeaseLost("taken")

    rt = SimpleNamespace(student_prompt=lambda item: [item], device=SimpleNamespace(type="cpu"),
                         sample=sample, decode=decode, teacher_ready=lambda: nullcontext(None), guard=guard)
    monkeypatch.setattr(v18_lid, "whole", lambda *args: ("fr", None))
    with pytest.raises(LeaseLost if end == "ownership" else KeyboardInterrupt):
        v18_lid.reference_panel(rt, data, manifest, None, path)
    assert not path.exists()
    if end == "ownership":
        assert not list(tmp_path.glob("*.partial.jsonl"))
        calls.clear()
    stopping = False
    result = v18_lid.reference_panel(rt, data, manifest, None, path)
    assert calls == list(range(6))
    assert bool(result.get("resumed")) == (end != "ownership")
    assert not list(tmp_path.glob("*.partial.jsonl"))
    assert v18_lid.reference_panel(rt, data, manifest, None, path) == result
    assert calls == list(range(6))
    direct = v18_lid.reference_panel(rt, data, manifest, None, tmp_path / "once.json")
    assert direct["references"] == result["references"]
    del result["references"]["item-1"]
    write_json(path, result)
    with pytest.raises(ValueError, match="reference"):
        v18_lid.reference_panel(rt, data, manifest, None, path)


def test_new_owner_does_not_receive_old_buffer(tmp_path):
    rt, calls = sampling_runtime()
    path = tmp_path / "sample.jsonl"

    def guard():
        raise LeaseLost("taken")

    rt.guard = guard
    with pytest.raises(LeaseLost):
        resume.saved_sample(rt, rt.student, [[1]], [9], path=path, role="student", batch_seqs=3)
    assert not path.exists()


def test_fresh_report_needs_no_model_download(monkeypatch):
    from opdgrid import v9
    monkeypatch.setattr(v9, "lid_eval_ids", lambda ctx: [])
    monkeypatch.setattr(v9, "glotlid_path", lambda *_: pytest.fail("nothing to score"))
    result = v9.lid(SimpleNamespace(cfg={}))
    assert result["status"] == "pending" and result["evaluations"] == 0


def test_empty_questions_keep_language_checks_pending(tmp_path, monkeypatch, capsys):
    from opdgrid import cli, v14, v21_report
    from opdgrid.data import Dataset
    ctx = SimpleNamespace(cfg={"v14": {}, "paths": {"mgsm_data": "not-written.json"}},
                          dataset=Dataset(), root=tmp_path, runs=tmp_path)
    gate = v14.identifier_gate(ctx, {"units": {"r": ["mgsm-th"], "two": ["mgsm-th"]}})
    assert gate["mgsm-th"]["passed"] is None
    assert all(v["status"] == "missing" for v in gate["mgsm-th"]["identifiers"].values())
    check = dict(runs=3, finished=0, missing=3, file="records", problems=[], ok=True)
    monkeypatch.setattr(v21_report, "records", lambda *a: (None, None, check))
    args = ["--config", "configs/v21.json", "--root", str(tmp_path), "v21"]
    cli.main(args)
    assert "v21 analysis pending" in capsys.readouterr().out
    check.update(finished=1, missing=2)
    with pytest.raises(SystemExit, match="processed MGSM"):
        cli.main(args)


def test_short_batch_cannot_be_accepted(tmp_path):
    rt, _ = sampling_runtime()
    rt.sample = lambda *a, **kw: []
    with pytest.raises(ValueError, match="batch"):
        resume.saved_sample(rt, rt.student, [[1]], [9], path=tmp_path / "p", role="student", batch_seqs=3)


@pytest.fixture
def train_run(monkeypatch):
    # Exercise the real optimizer, checkpoint, snapshots, lease and completion code with one CPU parameter.
    torch = train.torch
    monkeypatch.setattr(train.lora, "adapter_state", lambda x: x.detach().clone())
    monkeypatch.setattr(train.lora, "load_adapter_state", lambda x, v: x.detach().copy_(v))
    monkeypatch.setattr(resume, "save_seconds", lambda: 3600.)
    clock = [0.]
    monkeypatch.setattr(train, "time", SimpleNamespace(monotonic=lambda: clock[0], time=train.time.time,
                                                       strftime=train.time.strftime))

    def run(folder, *, stop=None, duration=1., when=3, guard=None):
        param = torch.nn.Parameter(torch.tensor([1.]))
        model = SimpleNamespace(student=param, eos=1, reset_adapter=lambda _: None,
                                policy_hash=lambda: str(param.item()), optimizer=lambda lr: torch.optim.Adam([param], lr))
        model.parameters = lambda: {"w": param}
        param.eval = lambda: None
        plan = dict(steps=[{} for _ in range(6)], kind="sft", checkpoint_every=16, lr=.02)
        visits = []

        class Small(train.Unit):
            def step(self, optimizer, index, spec, budget_left=None):
                visits.append(index)
                if index == when and stop:
                    if stop == "kill":
                        os.kill(os.getpid(), signal.SIGKILL)
                    if stop == "unsafe":
                        param.grad = torch.tensor([-1.])
                        self._finish(optimizer)
                    raise KeyboardInterrupt
                clock[0] += duration
                param.grad = torch.tensor([.1 * (index + 1)])
                self._finish(optimizer)
                return {"method": "sft", "seconds": duration, "tokens": 1, "sequences": 1, "loss": .1}

        return Small(model, None, plan, folder, guard=guard).run(), visits

    return run


@pytest.mark.parametrize("stop,duration,first", [("kill", 1901., 2), ("signal", 1., 3), ("unsafe", 1901., 2)])
def test_resume_from_safe_boundary(train_run, tmp_path, stop, duration, first):
    folder = tmp_path / "shared"
    if stop == "kill":
        import multiprocessing
        child = multiprocessing.get_context("fork").Process(target=train_run, args=(folder,),
                                                             kwargs=dict(stop=stop, duration=duration))
        child.start()
        child.join(15)
        if child.is_alive():
            child.kill()
            child.join(10)
            pytest.fail("child hung")
        assert child.exitcode == -signal.SIGKILL
    else:
        with pytest.raises(KeyboardInterrupt):
            train_run(folder, stop=stop, duration=duration)
    assert not (folder / "COMPLETE.json").exists()
    actual, visits = train_run(folder, duration=duration)
    assert visits == list(range(first, 6))
    expected, _ = train_run(tmp_path / "baseline", duration=duration)
    assert actual["final_policy_hash"] == expected["final_policy_hash"]
    assert actual["plan_hash"] == expected["plan_hash"]
    assert actual["updates"] == 6
    assert read_jsonl(folder / "updates.jsonl") == read_jsonl(tmp_path / "baseline" / "updates.jsonl")


def test_missing_history_is_not_a_completed_run(train_run, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        train_run(tmp_path, stop="signal", duration=1901.)
    (tmp_path / "updates.jsonl").write_text("")
    # Neither the live ledger nor the previous generation has a usable history.
    (tmp_path / "previous.json").write_text("{}")
    with pytest.raises(ValueError, match="history"):
        train_run(tmp_path)
    assert not (tmp_path / "COMPLETE.json").exists()


def test_three_power_cuts_during_checkpoint_publication(train_run, tmp_path):
    """Kill after replacing the weights, before publishing latest.json, on three different attempts."""
    import multiprocessing
    shared = tmp_path / "shared"

    def interrupt(step):
        original = train.write_json

        def publish(path, record):
            if path.name == "latest.json" and record["step"] == step:
                os.kill(os.getpid(), signal.SIGKILL)
            return original(path, record)

        train.write_json = publish
        train_run(shared, duration=3601.)

    for k in (1, 3, 5):
        child = multiprocessing.get_context("fork").Process(target=interrupt, args=(k,))
        child.start()
        child.join(15)
        if child.is_alive():
            child.kill()
            child.join(5)
            pytest.fail("checkpoint timeout")
        assert child.exitcode == -signal.SIGKILL
        assert read_json(shared / "latest.next.json")["step"] == k
        assert not (shared / "COMPLETE.json").exists()
    actual, visits = train_run(shared, duration=3601.)
    expected, _ = train_run(tmp_path / "baseline", duration=3601.)
    assert visits == [5] and actual["final_policy_hash"] == expected["final_policy_hash"]
    assert read_jsonl(shared / "updates.jsonl") == read_jsonl(tmp_path / "baseline/updates.jsonl")


@pytest.fixture
def gate(tmp_path):
    cfg = grid.load_config(overrides={"paths": {"runs": "runs"}, "queue": {"min_free_gb": 0, "stall_minutes": 0}})
    ctx = grid.Context(cfg, root=tmp_path)
    task = dict(pair="grid", id="gate/one", kind="gate", params={}, block="b", deps=[], gpus=1, hours=0.)
    ctx.dir(task).mkdir(parents=True)
    return ctx, task


@pytest.mark.parametrize("bad", [b"{", b"\xff", b"[]", b"{}", b"null", b'{"task":"other"}',
                                 b'{"rows":"eval.rows.jsonl.gz"}', b'{"adapter":"adapter.pt"}'])
def test_bad_marker_blocks_children_until_replaced(gate, monkeypatch, bad):
    ctx, t = gate
    out = ctx.dir(t)
    marker = out / "COMPLETE.json"
    marker.write_bytes(bad)
    child = dict(t, id="child", deps=[t["id"]])
    assert not ctx.done(t) and ctx.complete(t["id"]) is None
    assert grid.next_task(ctx, [child]) is None and marker.read_bytes() == bad
    monkeypatch.setattr(grid, "run_gate", lambda *args: {"passed": True})
    with Leases(ctx.runs).acquire(t) as ctx.lease:
        grid.execute(ctx, t)
    assert next(out.glob("COMPLETE.invalid.*.json")).read_bytes() == bad
    assert ctx.done(t) and ctx.complete(t["id"])["passed"] and grid.next_task(ctx, [child]) == child


def test_truncated_artifact_invalidates_status_and_dependents(gate, monkeypatch):
    ctx, t = gate
    out = ctx.dir(t)
    path = out / "eval.rows.jsonl.gz"
    path.write_bytes(b"1234")
    monkeypatch.setattr(grid, "run_gate", lambda *args: {"rows": str(path)})
    grid.execute(ctx, t)
    assert ctx.done(t) and ctx.complete(t["id"])["rows_bytes"] == 4
    path.write_bytes(b"123")
    assert not ctx.done(t) and ctx.complete(t["id"]) is None
    assert not list(out.glob("COMPLETE.invalid.*.json"))


@pytest.mark.parametrize("action", ["_write", "release"])
def test_read_failure_cannot_overwrite_another_lease(gate, monkeypatch, action):
    ctx, t = gate
    workers = Leases(ctx.runs, worker="same-pid", stale=5.)
    old = workers.acquire(t)
    owner = old.path / "owner.json"
    os.utime(owner, (1, 1))
    with workers.acquire(t) as successor:
        before = owner.read_bytes(), owner.stat().st_mtime_ns
        with monkeypatch.context() as patch:
            def fail(*args):
                raise OSError(errno.EIO, "shared volume disconnected")
            patch.setattr(Path, "read_text", fail)
            getattr(old, action)()
        assert old.lost
        old.release()
        assert not successor.check() and before == (owner.read_bytes(), owner.stat().st_mtime_ns)
        with pytest.raises(LeaseLost):
            ctx.lease = old
            grid.execute(ctx, t)


def test_claim_race_and_reuse_of_worker_name(gate):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    ctx, t = gate
    old = Leases(ctx.runs, worker="node", stale=5.).acquire(t)
    os.utime(old.path / "owner.json", (1, 1))
    start = Barrier(8)

    def compete(i):
        worker = Leases(ctx.runs, worker=f"node-{i}", stale=5.)
        start.wait(timeout=5)
        return worker.acquire(t)

    with ThreadPoolExecutor(max_workers=8) as pool:
        winner, = [lease for lease in pool.map(compete, range(8)) if lease]
    with winner:
        old.release()
        assert old.lost and not winner.check()
        stamp = winner.path / "owner.json"
        before = stamp.stat().st_mtime_ns
        winner._write()
        assert not winner.check() and stamp.stat().st_mtime_ns >= before


def test_io_error_does_not_quarantine_or_regenerate(gate, monkeypatch):
    ctx, t = gate
    marker = ctx.dir(t) / "COMPLETE.json"
    marker.write_bytes(b'{"passed":true}')
    with monkeypatch.context() as patch:
        def fail(*args):
            raise OSError(errno.EIO, "unreadable")
        patch.setattr(Path, "read_bytes", fail)
        with pytest.raises(OSError):
            grid.execute(ctx, t)
        with pytest.raises(OSError):
            resume.read_lines(marker)
    assert ctx.done(t) and not list(marker.parent.glob("COMPLETE.invalid.*"))


def test_disk_full_before_commit_preserves_rows_and_retry(gate, monkeypatch):
    ctx, t = gate
    out = ctx.dir(t)
    partial = out / "eval.partial.jsonl"
    partial.write_bytes(b'{"ok":1}\n{"cut":"\xe2')
    seen = []
    replace = os.replace

    def full_once(src, dst):
        if Path(dst).name == "COMPLETE.json" and len(seen) == 1:
            raise OSError(errno.ENOSPC, "disk full")
        replace(src, dst)

    def run(*args):
        assert not ctx.done(t)
        seen.append(resume.read_lines(partial))
        return {"passed": True}

    monkeypatch.setattr(os, "replace", full_once)
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [t])
    monkeypatch.setattr(grid, "run_gate", run)
    leases = Leases(ctx.runs)
    messages = []
    assert grid.run_queue(ctx, leases=leases, poll=0, max_tasks=1, log=messages.append) == 1
    assert any(f"errno={errno.ENOSPC}" in m and "attempt=" in m for m in messages)
    assert seen == [[{"ok": 1}], [{"ok": 1}]] and not leases.failed_list()
    assert ctx.done(t) and not partial.exists()


def test_volume_disconnect_after_claim_is_retryable(gate, monkeypatch):
    ctx, task = gate
    leases = Leases(ctx.runs)
    original = ctx.done
    calls = []

    def done(t):
        calls.append(t["id"])
        if len(calls) == 2:
            assert leases.live()
            raise OSError(errno.ESTALE, "stale file handle")
        return original(t)

    monkeypatch.setattr(ctx, "done", done)
    monkeypatch.setattr(grid, "build_queue", lambda ctx: [task])
    monkeypatch.setattr(grid, "run_gate", lambda *args: {"passed": True})
    messages = []
    assert grid.run_queue(ctx, leases=leases, wait=True, poll=0, log=messages.append) == 1
    assert any("storage unavailable" in s for s in messages)
    assert ctx.done(task) and not leases.live() and not leases.failed_list()


def test_takeover_while_writing_marker_cannot_publish_or_clean_up(gate, monkeypatch):
    ctx, task = gate
    out = ctx.dir(task)
    marker = out / "COMPLETE.json"
    partial = out / "eval.partial.jsonl"
    old = Leases(ctx.runs, worker="old", stale=5.).acquire(task)
    new = Leases(ctx.runs, worker="new", stale=5.)
    successor = []

    def switch(path, record):
        write_json(path, record)
        if path.name.startswith(".complete-"):
            os.utime(old.path / "owner.json", (1, 1))
            successor.append(new.acquire(task))
            write_json(marker, {"by": "new"})
            partial.write_bytes(b"new rows")

    monkeypatch.setattr(grid, "write_json", switch)
    monkeypatch.setattr(grid, "run_gate", lambda *args: {"by": "old"})
    with old as ctx.lease, pytest.raises(LeaseLost):
        grid.execute(ctx, task)
    with successor[0]:
        assert read_json(marker) == {"by": "new"} and partial.read_bytes() == b"new rows"
        assert not list(out.glob(".complete-*.tmp"))


def test_direct_train_recovers_corrupt_receipt(train_run, tmp_path):
    marker = tmp_path / "COMPLETE.json"
    marker.write_bytes(b"not-finished")
    result, steps = train_run(tmp_path)
    assert len(steps) == 6 and result["adapter_bytes"] > 0
    assert next(tmp_path.glob("COMPLETE.invalid.*.json")).read_bytes() == b"not-finished"
    assert train_run(tmp_path) == (result, [])


def test_killed_after_grading_before_complete(tmp_path, monkeypatch):
    rt, calls = sampling_runtime()
    rt.guard = lambda: None
    task = dict(id="e", kind="eval", params={})
    ctx = SimpleNamespace(cfg={"queue": {"min_free_gb": 0}}, dir=lambda t: tmp_path,
                          still_mine=rt.guard, report=lambda **kw: None)
    questions = [{"unit": "mgsm-bn", "set": "E", "id": "1"}]
    metadata = dict(policy_hash="a", update=3)

    def score(*args, **kw):
        return [dict(questions[0], sample=0, tokens=1, lenient=1, strict=0)]

    def grade(ctx, t, out):
        return measure.evaluate(rt, questions, role="student", eval_seed=5, samples=1, max_new=16,
                                out_dir=out, name="eval", meta=metadata)

    def stop(path, data):
        if path.name == "COMPLETE.json":
            raise KeyboardInterrupt
        write_json(path, data)

    monkeypatch.setattr(grid, "skipped_by", lambda c, t: None)
    monkeypatch.setattr(grid, "run_eval", grade)
    monkeypatch.setattr(measure, "response_rows", score)
    with monkeypatch.context() as patch:
        patch.setattr(grid, "write_json", stop)
        with pytest.raises(KeyboardInterrupt):
            grid.execute(ctx, task)
    assert not (tmp_path / "COMPLETE.json").exists()
    assert (tmp_path / "eval.partial.jsonl").exists()
    grid.execute(ctx, task)
    assert len(calls) == 1
    assert read_json(tmp_path / "COMPLETE.json")["resumed"]
    assert not (tmp_path / "eval.partial.jsonl").exists()
    point = lambda: grid.reusable_point(tmp_path, "eval", questions, 1, 5, 16, metadata)
    assert point()
    metadata["policy_hash"] = "other"
    assert not point()
    metadata["policy_hash"] = "a"
    info = read_json(tmp_path / "eval.json")
    del info["rows_sha256"]
    write_json(tmp_path / "eval.json", info)
    assert point()
    raw = tmp_path / "eval.rows.jsonl.gz"
    raw.write_bytes(b"torn")
    assert not point()
    raw.unlink()
    assert not point()


def test_wait_keeps_a_real_child_exit_127():
    script = (Path(__file__).resolve().parents[1] / "scripts/grid/run.sh").read_text()
    snippet = script[script.index("FOLLOWED=()"):script.index("# Second scoring of the saved responses")]
    command = snippet + '\n(exit 127) & pid=$!; wait_pid "$pid"'
    assert subprocess.run(["bash", "-eu", "-c", command], timeout=10).returncode == 127


@pytest.mark.parametrize("launcher", ["scripts/grid/run.sh", "scripts/h100/run.sh", "mathcode/scripts/h100/run.sh"])
@pytest.mark.parametrize("action,worker,left,expected", [
    ("workers", 137, "2", 137), ("workers", 0, "2", 3), ("workers", 0, "", 0),
    ("workers", 137, "", 137), ("smoke", 137, "", 137), ("smoke", 0, "2", 3),
    ("unreadable", 0, "", 17), ("unreadable", 137, "", 137),
])
def test_queue_exit_preserves_worker_status(tmp_path, launcher, action, worker, left, expected):
    # Exercise the real launcher's status/exit branch without contacting the cluster.
    source = Path(__file__).resolve().parents[1]
    target = tmp_path / launcher
    target.parent.mkdir(parents=True)
    text = (source / launcher).read_text()
    entry = target
    if launcher == "scripts/grid/run.sh":
        entry = tmp_path / "scripts/run.sh"
        entry.write_bytes((source / "scripts/run.sh").read_bytes())
    stubs = """
setup() { :; }
torch_ready() { :; }
gpu_check() { :; }
take_gpus() { :; }
data_guard() { :; }
rl_guard() { :; }
code_guard() { :; }
fetch_first() { :; }
queue_cmd() { :; }
rescore_start() { RESCORE=; }
run_workers() { return "$WORKER"; }
unfinished() { [ "$TEST_CASE" != unreadable ] || return 17; echo "$LEFT"; }
analyze() { :; }
corrected() { :; }
"""
    marker = 'case "$ACTION" in'
    assert text.count(marker) == 1
    target.write_text(text.replace(marker, stubs + marker))
    work = tmp_path / "work"
    work.mkdir()
    env = dict(PATH=os.environ["PATH"], OPD_ALLOW_ANY_WORK="1", OPD_WORK=str(work), OPD_PYTHON=sys.executable,
               OPD_USER="fixture", WORKER=str(worker), LEFT=left, TEST_CASE=action)
    args = ["bash", str(entry), "smoke" if action == "smoke" else "workers"]
    result = subprocess.run(args, env=env, cwd=tmp_path, text=True, capture_output=True, timeout=20)
    assert result.returncode == expected, result.stderr
    assert not (work / ".smoke.done").exists()
    assert ("INCOMPLETE" in result.stdout + result.stderr) == bool(left)


def test_checkpoint_power_cuts_on_opposite_sides_of_replace(train_run, tmp_path):
    """Lose the committed metadata, then the next weights. The last valid weights must still be usable."""
    import multiprocessing
    shared = tmp_path / "shared"

    def interrupt(step):
        original = train.write_json

        def publish(path, record):
            if step == 2 and path.name == "latest.json" and record["step"] == step:
                os.kill(os.getpid(), signal.SIGKILL)
            result = original(path, record)
            if step == 3 and path.name == "latest.next.json" and record["step"] == step:
                os.kill(os.getpid(), signal.SIGKILL)
            return result

        train.write_json = publish
        train_run(shared, duration=3601.)

    for step in (2, 3):
        child = multiprocessing.get_context("fork").Process(target=interrupt, args=(step,))
        child.start()
        child.join(20)
        if child.is_alive():
            child.kill()
            child.join(5)
            pytest.fail("checkpoint timeout")
        assert child.exitcode == -signal.SIGKILL
        assert read_json(shared / "latest.next.json")["step"] == step
        assert not (shared / "COMPLETE.json").exists()
        if step == 2:
            assert read_json(shared / "latest.json")["step"] == 1
            with pytest.raises(LeaseLost):
                train_run(shared, duration=3601., guard=lambda: True)
            assert read_json(shared / "latest.json")["step"] == 1

    actual, visits = train_run(shared, duration=3601.)
    assert visits == [2, 3, 4, 5]
    expected, _ = train_run(tmp_path / "baseline", duration=3601.)
    assert actual["final_policy_hash"] == expected["final_policy_hash"]
    assert read_jsonl(shared / "updates.jsonl") == read_jsonl(tmp_path / "baseline/updates.jsonl")


@pytest.mark.parametrize("damage", ["weights", "metadata", "missing"])
def test_unmatched_checkpoint_preserves_evidence(train_run, tmp_path, damage):
    with pytest.raises(KeyboardInterrupt):
        train_run(tmp_path, stop="signal", duration=3601., when=1)  # no earlier generation yet
    if damage == "weights":
        (tmp_path / "latest.pt").write_bytes(b"short")
    elif damage == "missing":
        (tmp_path / "latest.pt").unlink()
    else:
        (tmp_path / "latest.json").write_text("{")
        (tmp_path / "latest.next.json").write_text("[]")
    paths = [*tmp_path.glob("latest.*"), tmp_path / "updates.jsonl"]
    before = {path: path.read_bytes() for path in paths}
    with pytest.raises(ValueError, match="checkpoint"):
        train_run(tmp_path)
    assert not (tmp_path / "COMPLETE.json").exists()
    assert {path: path.read_bytes() for path in paths} == before
