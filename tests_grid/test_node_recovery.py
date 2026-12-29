"""Cut power before scoring or during an update and resume in the shared folder."""
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from opdgrid import grid, measure, resume, train
from opdgrid.lease import LeaseLost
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
    with pytest.raises(ValueError, match="history"):
        train_run(tmp_path)
    assert not (tmp_path / "COMPLETE.json").exists()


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
gpu_check() { :; }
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
