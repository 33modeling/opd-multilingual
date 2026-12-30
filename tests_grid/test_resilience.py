"""Check the real CPU optimizer and replay evidence without fetching a model."""
import errno
import multiprocessing
import os
from pathlib import Path
import random
import signal

import numpy as np
import pytest
import torch

from opdgrid import grid, h100_ops, h100_recovery, ops_audit, replay, runtime, train
from opdgrid.lease import Leases
from opdgrid.util import read_json, read_jsonl, write_json
from test_node_recovery import train_run  # noqa: F401


def seed(n):
    torch.manual_seed(n)
    random.seed(n)
    np.random.seed(n)


@pytest.mark.parametrize("interrupt", ["partial", "signal", "io"])
def test_checkpoint_preserves_random_streams(train_run, tmp_path, monkeypatch, interrupt):
    real_finish = train.Unit._finish

    def stochastic(self, optimizer):
        p = self.runtime.student
        p.grad *= (random.random() + np.random.random() + torch.rand(())) / 3
        return real_finish(self, optimizer)

    monkeypatch.setattr(train.Unit, "_finish", stochastic)
    seed(61)
    full, _ = train_run(tmp_path / "full", duration=3601.)
    digest = replay.signature(replay.capture())
    seed(61)
    work = tmp_path / "cut"
    if interrupt == "partial":
        def cut():
            seed(61)  # Python resets its random generator in a forked child.
            serialize = torch.save

            def save(state, path, *args, **kwargs):
                if isinstance(state, dict) and state.get("step") == 4 and "optimizer" in state:
                    with Path(path).open("wb") as f:
                        f.write(b"truncated")
                        f.flush()
                        os.fsync(f.fileno())
                        os.kill(os.getpid(), signal.SIGKILL)
                return serialize(state, path, *args, **kwargs)
            torch.save = save
            train_run(work, duration=3601.)

        child = multiprocessing.get_context("fork").Process(target=cut)
        child.start()
        child.join(20)
        if child.is_alive():
            child.kill()
            child.join(10)
            pytest.fail("save drill hung")
        assert child.exitcode == -signal.SIGKILL
        assert read_json(work / "latest.json")["step"] == 3
    elif interrupt == "signal":
        with pytest.raises(KeyboardInterrupt):
            train_run(work, stop="signal", duration=3601.)
    else:
        saved = train.Unit._checkpoint
        attempts = []

        def transient(self, optimizer, step):
            attempts.append(step)
            if step == 3 and attempts.count(step) == 1:
                raise OSError(errno.ESTALE, "transient")
            return saved(self, optimizer, step)
        monkeypatch.setattr(train.Unit, "_checkpoint", transient)
        monkeypatch.setattr(h100_recovery.time, "sleep", lambda _: None)
        with pytest.raises(KeyboardInterrupt):
            train_run(work, stop="signal", duration=3601.)
        assert attempts.count(3) == 2
    seed(731)
    resumed, visits = train_run(work, duration=3601.)
    assert visits == [3, 4, 5]
    assert full["final_policy_hash"] == resumed["final_policy_hash"]
    assert digest == replay.signature(replay.capture())
    assert read_jsonl(work / "updates.jsonl") == read_jsonl(tmp_path / "full/updates.jsonl")


def test_broken_rng_digest_falls_back(train_run, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        train_run(tmp_path, stop="signal", duration=3601.)
    for latest in (tmp_path / "latest.json", tmp_path / "latest.next.json"):
        write_json(latest, dict(read_json(latest), rng_sha256="broken"))
    assert train_run(tmp_path, duration=3601.)[1] == [2, 3, 4, 5]


def test_only_generation_is_split():
    sizes = []

    @runtime.reduce_inference_batch
    def sampler(self, network, prompts, seeds, batch_seqs):
        sizes.append(batch_seqs)
        if batch_seqs > 1 or not seeds:
            raise torch.cuda.OutOfMemoryError()
        return list(zip(prompts, seeds))

    assert sampler(None, None, [1, 2, 3, 4], range(4), batch_seqs=4) == [(1, 0), (2, 1), (3, 2), (4, 3)]
    assert sizes == [4, 2, 1]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        sampler(None, None, [1], [], batch_seqs=1)


def test_budget_and_data_identity(train_run, tmp_path):
    ctx = grid.Context(grid.load_config(), root=tmp_path)
    task = grid.task("sample", "main", "train", seed=1, hours=1.)
    folder = ctx.dir(task)
    train_run(folder)
    ops_audit.publish(tmp_path, ctx, [dict(task=task, id=task["id"], state="done", gpus=1)])
    path = tmp_path / ".h100-ops/reproduction.json"
    manifest = read_json(path)
    row = manifest["tasks"]["sample"]
    assert row["used"] == row["budget"] == 6 and not manifest["issues"]
    assert "train" not in row and "heldout" not in row
    plan = {"kind": "rl", "steps": [{"item": "expected", "unit": "bn", "candidates": ["expected", "other"]}]}
    actual = dict(step=0, item="other", method="rl", scheduled_item="expected", unit="bn")
    assert replay.matches([actual], plan)
    assert not replay.matches([dict(actual, scheduled_item="other")], plan)
    assert not replay.matches([dict(actual, unit="en")], plan)
    assert not replay.matches([dict(actual, item="unplanned")], plan)
    assert not replay.matches([dict(actual, tries=[{"item": "other"}])], plan)
    plan = dict(kind="sft", steps=[{"targets": [0, 1]}],
                targets=[dict(item="a", unit="fr"), dict(item="b", unit="bn")])
    actual = dict(step=0, method="sft", items=[["a", "fr"], ["b", "bn"]])
    assert replay.matches([actual], plan)
    assert not replay.matches([dict(actual, items=[["a", "fr"]] * 2)], plan)


@pytest.mark.parametrize("error,limit", [("plan mismatch", 1), ("out of memory", 2), ("transient", 3)])
def test_matching_retry_and_restart_decisions(tmp_path, error, limit):
    leases = Leases(tmp_path, max_failures=3)
    task = grid.task("train", "main", "train")
    for i in range(limit):
        assert not leases.failed(task)
        leases.record_failure(task, RuntimeError(error))
    assert leases.failed(task)
    assert len(list(leases._stopped())) == 1
    assert leases.failure_count(task) == limit


def test_deadline_beats_loaded_model_and_later_blocks(tmp_path, monkeypatch):
    ctx = grid.Context(grid.load_config(), root=tmp_path)
    ctx._runtime = {("warm", None, 1, None): None}
    tasks = [grid.task(name, block, "train", hours=h, student=name) for name, h, block in
             [("warm", 2, "first"), ("cold", 3, "first"), ("small", 1, "first"), ("later", 1, "next")]]
    monkeypatch.setattr(h100_ops, "remaining_seconds", lambda: 12000)
    assert grid.next_task(ctx, tasks) == tasks[0]
    monkeypatch.setattr(h100_ops, "remaining_seconds", lambda: 3700)
    assert grid.next_task(ctx, tasks) == tasks[2]


def test_v18_training_and_heldout_stay_separate(tmp_path, monkeypatch):
    from opdgrid import v18_grid
    ctx = grid.Context(grid.load_config(), root=tmp_path)
    task = grid.task("v18/toy", "main", "v18", student="fixture", seed=1)
    n = v18_grid.design()["updates"]
    result = dict(arm="toy", seed=1, digests={}, training_batches=[dict(update=i, strict_batch=.4)
                  for i in range(1, n + 1)], heldout_curve=[dict(update="0", strict=".2"),
                  dict(update=str(n), strict=".55", language_match=".7")])
    monkeypatch.setattr(ops_audit.receipt, "read_complete", lambda *_: result)
    data = ops_audit.evidence(ctx, task)
    assert data["train"][n] == .4 and data["heldout"][n] == .55
    assert data["budget"] == data["used"] == n
    assert "missing table value joint" in str(h100_recovery.audit(tmp_path, "demo", [data]))


def test_table_evidence_uses_real_eval_metrics(tmp_path):
    ctx = grid.Context(grid.load_config(), root=tmp_path)
    task = grid.task("toy", "main", "eval", student="fixture")
    folder = ctx.dir(task)
    write_json(folder / "COMPLETE.json", dict(combined={"strict_acc": .2, "acc": .5}))
    item = ops_audit.evidence(ctx, task)
    assert item["required"] == ["strict_acc", "acc"]
    assert not h100_recovery.audit(tmp_path, "demo", [item])
    assert "conflict" in str(h100_recovery.audit(
        tmp_path, "demo", [dict(item, metrics=dict(strict_acc=.3, acc=.5))]))


@pytest.mark.parametrize("issue", ["bad", "notes", "group", "missing"])
def test_worker_gate_precedes_claim(tmp_path, monkeypatch, issue):
    from opdgrid import orchestrate
    ctx = grid.Context(grid.load_config(), root=tmp_path)
    leases = Leases(ctx.runs)
    monkeypatch.setenv("OPDGRID_WORKER_PROBE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0" if issue == "missing" else "0,1")
    result = dict(good=["0", "1"], bad={}, notes={}, group=None)
    result[issue] = "failed"
    monkeypatch.setattr(orchestrate.probe(), "check", lambda ids, **kw: result)
    monkeypatch.setattr(leases, "beat_worker", lambda *a, **kw: pytest.fail("worker admitted before probe"))
    with pytest.raises(SystemExit) as raised:
        grid.run_queue(ctx, gpus=2, leases=leases)
    assert raised.value.code == 5
    assert not list(leases.root.iterdir()) and not list(leases.failures.iterdir())


def test_worker_gate_probes_only_the_allocated_pair(monkeypatch):
    from opdgrid import orchestrate
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6")
    seen = []

    def probe(ids, group, idle, log):
        seen.append((ids, group, idle))
        return dict(good=ids, bad={}, notes={}, group=None)

    monkeypatch.setattr(orchestrate.probe(), "check", probe)
    orchestrate.check_worker(2, print)
    assert seen == [(["4", "6"], "copy", True)]


def test_node_fault_does_not_exhaust_task_or_charge_next_owner(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from opdgrid import orchestrate
    task = grid.task("fixture", "test", "train")
    ctx = SimpleNamespace(runs=tmp_path, _runtime={}, _gc=lambda: None)
    leases = Leases(tmp_path)
    lease = SimpleNamespace(check=lambda: False)
    monkeypatch.setattr(orchestrate.probe(), "node_fault", lambda *_a, **_kw: "GPU fault")
    for host in ("a", "a", "b", "c"):
        monkeypatch.setattr(orchestrate.socket, "gethostname", lambda: host)
        with pytest.raises(SystemExit) as raised:
            orchestrate.check_failure(ctx, leases, lease, task, RuntimeError("lost"), print)
        assert raised.value.code == 5
        assert leases.failure_count(task) == int(host == "c")
    lease.check = lambda: True
    with pytest.raises(SystemExit):
        orchestrate.check_failure(ctx, leases, lease, task, RuntimeError("lost"), print)
    assert leases.failure_count(task) == 1


def test_fresh_report_never_skips_existing_runs(tmp_path):
    legacy = tmp_path / "legacy"
    runs = tmp_path / "runs"
    assert not ops_audit.fresh_queue(runs, legacy)
    (runs / ".leases").mkdir(parents=True)
    (runs / "progress").mkdir()
    assert ops_audit.fresh_queue(runs, legacy)
    legacy.mkdir()
    assert not ops_audit.fresh_queue(runs, legacy)
    legacy.rmdir()
    (runs / ".leases" / "live").touch()
    assert not ops_audit.fresh_queue(runs, legacy)
    (runs / ".leases" / "live").unlink()
    (runs / "grid").mkdir()
    assert not ops_audit.fresh_queue(runs, legacy)


@pytest.mark.parametrize("saved, visible", [(2, 1), (1, 2), (2, 2)])
def test_checkpoint_continues_on_another_number_of_gpus(monkeypatch, saved, visible):
    """v26/plain-2048/4b/mgsm-de/s661 stopped on 2026-12-30: saved by a pair worker, continued on one GPU."""
    devices = [torch.full((8,), 90 + i, dtype=torch.uint8) for i in range(visible)]
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [d.clone() for d in devices])
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: devices.__setitem__(device, state.clone()))
    streams = {**replay.capture(), "cuda": [torch.full((8,), i + 1, dtype=torch.uint8) for i in range(saved)]}
    replay.restore(streams)
    for i in range(min(saved, visible)):
        assert devices[i].tolist() == [i + 1] * 8
    assert all(devices[i].tolist() == [90 + i] * 8 for i in range(saved, visible))
    assert len(streams["cuda"]) == saved


def test_gpu_checkpoint_is_refused_without_a_gpu(monkeypatch):
    streams = {**replay.capture(), "cuda": [torch.zeros(8, dtype=torch.uint8)]}
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(ValueError, match="incompatible checkpoint"):
        replay.restore(streams)
