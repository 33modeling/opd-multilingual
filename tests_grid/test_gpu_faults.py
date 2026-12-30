"""Broken GPUs: the real run.sh scripts and the real worker command with injected faults. Only nvidia-smi and the torch
of the GPU check (fake_gpu/) are replaced; tasks are a stub that ends at once, fails or hangs."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from opdgrid import gpu_check, grid
from opdgrid.lease import Leases

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SITE = '''
import json, os, sys, threading, time
argv = " ".join(getattr(sys, "orig_argv", []))
if "queue worker" in argv:                       # the worker itself has the real torch, its GPU check the fake one
    sys.path[:] = [p for p in sys.path if not p.endswith("fake_gpu")]
    from pathlib import Path
    from opdgrid import grid, lease
    marks, me = Path(os.environ["MARKS"]), os.environ["CUDA_VISIBLE_DEVICES"]
    kind, gpu_after = json.loads(os.environ.get("FAULTS", "{}")).get(me, [None, None])
    if (marks / f"hung-{me}").exists() and kind == "hang-late":
        os.environ["FAKE_GPU"] = gpu_after       # the fault shows only once the hung task is gone
    lease.Leases.worker_beat = 1.
    real_load, real_queue = grid.load_config, grid.run_queue
    grid.load_config = lambda *a, **k: real_load(os.environ["TEST_CONFIG"])
    grid.run_queue = lambda *a, **k: real_queue(*a, **{**k, "poll": .2})
    def execute(ctx, t):
        first = not (marks / f"hung-{me}").exists()
        with open(marks / "ran", "a") as f:
            f.write(f"{me} {t['gpus']} {t['id']}\\n")
        crash = marks / "crash"                      # the first evaluation kills every worker that takes it
        if os.environ.get("CRASH") and (crash.exists() or t["id"].endswith("/eval")):
            if not crash.exists():
                crash.write_text(t["id"])
            if crash.read_text() == t["id"]:
                os.kill(os.getpid(), int(os.environ["CRASH"]))
                threading.Event().wait()             # SIGSTOP: a worker that nothing but KILL ends
        if kind and first:
            (marks / f"hung-{me}").touch()
            if gpu_after and kind != "hang-late":
                os.environ["FAKE_GPU"] = gpu_after
            if kind == "hang-c":                     # inside a C call: Python signal handlers do not run
                import ctypes
                lock = ctypes.create_string_buffer(64)
                [ctypes.CDLL(None).pthread_mutex_lock(lock) for _ in range(2)]
            if kind == "pause":                      # quiet for longer than the limit, then alive again
                for _ in range(2):
                    time.sleep(4.8)
                    ctx.sign = time.time()
            elif kind.startswith("hang"):
                threading.Event().wait()
            if kind not in ("slow", "pause"):
                raise KeyError(kind)
            if kind == "slow":
                time.sleep(6)
        elif os.environ.get("FAULTS"):
            time.sleep(.1)                       # work is left when the faulty worker gets its first task
        grid.write_json(ctx.dir(t) / "COMPLETE.json", {"task": t["id"]})
    grid.execute = execute
elif "queue ended" in argv:
    from opdgrid import grid
    real_load = grid.load_config
    grid.load_config = lambda *a, **k: real_load(os.environ["TEST_CONFIG"])
'''
PYTHON = '''#!/usr/bin/env bash
case "$*" in
  *gpu_check*|*"queue ended"*) exec {python} "$@" ;;
  *"queue worker"*) echo "$CUDA_VISIBLE_DEVICES" >> "$MARKS/workers"; [ -z "$STUB_WORKER" ] || exit 0; exec {python} "$@" ;;
  *"queue restart-failed"*) touch "$MARKS/restart-failed" ;;
esac
'''


@pytest.fixture
def node(tmp_path, grid_env, grid_overrides):
    """node(kinds, launcher=..., **env) starts run.sh on a node with one fake GPU per entry of kinds."""
    repo, bin_ = tmp_path / "repo", tmp_path / "bin"
    for sub in ("", "mathcode/"):
        shutil.copytree(ROOT / sub / "scripts", repo / sub / "scripts")
        for name in ("src", "configs", "data"):
            (repo / sub / name).symlink_to(ROOT / sub / name)
    for name in ("bin", "marks", "site"):
        (tmp_path / name).mkdir()
    (tmp_path / "work").mkdir()
    for stamp in (".setup.done", ".setup-v1.done"):
        (tmp_path / "work" / stamp).write_text("done")
    (tmp_path / "site" / "sitecustomize.py").write_text(SITE)
    over = grid_overrides(grid_env, tmp_path / "work" / "runs-grid")
    over["runtime"]["device"] = "auto"
    over["grid"].update(units=["mgsm-en", "mgsm-ru"], seeds=[1])
    over["queue"] = {"min_free_gb": 0, "stall_minutes": 0.05}
    (tmp_path / "config.json").write_text(json.dumps(over))
    (tmp_path / "python").write_text(PYTHON.format(python=sys.executable))
    (bin_ / "sleep").write_text("#!/bin/sh\nexec /bin/sleep 0.1\n")
    (tmp_path / "python").chmod(0o755)
    (bin_ / "sleep").chmod(0o755)
    started = []

    def start(kinds, launcher="scripts/run.sh", smi=None, **env):
        ids = "".join(f"{i}\\n" for i in range(len(kinds)))
        (bin_ / "nvidia-smi").write_text(f"#!/bin/sh\n{smi or f'''printf '{ids}' '''}\n")
        (bin_ / "nvidia-smi").chmod(0o755)
        full = {**{k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "GPUS", "MCOPD_CODE_PYTHONPATH")},
                "PATH": f"{bin_}:{os.environ['PATH']}", "OPD_WORK": str(tmp_path / "work"), "OPD_ALLOW_ANY_WORK": "1",
                "OPD_USER": "x", "GROUP_VOLUME": str(tmp_path), "OPD_PYTHON": str(tmp_path / "python"),
                "MARKS": str(tmp_path / "marks"), "TEST_CONFIG": str(tmp_path / "config.json"), "STUB_WORKER": "",
                "PYTHONPATH": f"{tmp_path / 'site'}:{HERE / 'fake_gpu'}", "FAKE_GPU_DIR": str(tmp_path), "SKIP_SMOKE": "1",
                "FAKE_GPU": ",".join(f"{i}:{k}" for i, k in enumerate(kinds)), "GPU_CHECK_SECONDS": "2",
                "GPU_CHECK_AGAIN": "0", **env}
        (tmp_path / "log").write_text("")
        with open(tmp_path / "log", "a") as log:      # two starts of one test write to it
            p = subprocess.Popen(["bash", str(repo / launcher)], env=full, start_new_session=True,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        started.append(p)
        return p

    def run(kinds, **kw):
        code = start(kinds, **kw).wait(300)
        return code, (tmp_path / "log").read_text()

    def lines(name):
        path = tmp_path / "marks" / name
        return path.read_text().split("\n")[:-1] if path.exists() else []

    def queue():
        ctx = grid.Context(grid.load_config(str(tmp_path / "config.json")), root=tmp_path)
        tasks = grid.build_queue(ctx)
        return Leases(ctx.runs), [t["id"] for t in tasks if not ctx.done(t)]

    def left_behind():
        """Processes of this node that still run (all of them carry MARKS in their environment)."""
        want, out = f"MARKS={tmp_path / 'marks'}".encode(), []
        for path in Path("/proc").glob("[0-9]*"):
            try:
                if want in (path / "environ").read_bytes().split(b"\0"):
                    out.append(int(path.name))
            except OSError:
                pass
        return out
    yield SimpleNamespace(start=start, run=run, lines=lines, queue=queue, left_behind=left_behind, path=tmp_path)
    for p in started:
        if p.poll() is None:
            p.kill()
            p.wait(10)
    for pid in left_behind():
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def gone(node, seconds=5):
    end = time.time() + seconds
    while node.left_behind() and time.time() < end:
        time.sleep(.1)
    return not node.left_behind()


def test_broken_gpus_are_left_out_before_pairs_are_made(node):
    code, text = node.run(["hang", "ok", "ecc", "ok", "ok"])
    leases, left = node.queue()
    assert code == 0 and not left, text
    assert sorted(node.lines("workers")) == ["1,3", "4"], text
    assert "BROKEN GPU 0" in text and "BROKEN GPU 2" in text
    assert {x.split()[0] for x in node.lines("ran")} <= {"1,3", "3", "4"}     # 3: the other GPU of the pair, one-GPU tasks
    assert leases.failed_list() == [] and gone(node)


@pytest.mark.parametrize("kinds,pairs,workers", [
    (["ok", "ok", "ok"], "2", ["0,1", "2"]),              # odd number left: the last one works alone
    (["ok", "lost"], "1", ["0"]),
    (["nocopy", "ok", "ok"], "1", ["0", "1,2"]),          # computes alone, but not in a pair
    (["noimport", "full"], "0", ["0"]),                   # not testable stays in use; memory held by others does not
])
def test_which_gpus_get_a_worker(node, kinds, pairs, workers):
    code, text = node.run(kinds, PAIRS=pairs, STUB_WORKER="1")
    assert sorted(node.lines("workers")) == workers, text


def test_a_node_without_a_good_gpu_takes_no_task(node):
    code, text = node.run(["lost", "hang"])
    assert code == gpu_check.NODE_FAULT_EXIT and "NODE BROKEN" in text, text
    assert not node.lines("workers") and not (node.path / "marks/restart-failed").exists()
    assert not (node.path / "work/runs-grid/.leases").exists() and gone(node)


def test_nvidia_smi_that_fails_or_lists_fewer_gpus(node):
    code, text = node.run(["ok", "ok"], smi="echo 0; echo 'Unable to determine the device handle' >&2",
                          STUB_WORKER="1")
    assert code == 0 and node.lines("workers") == ["0"], text
    code, text = node.run(["lost"], smi="exit 9")          # then the device files of this machine, if there are any
    assert code == 5 and "NODE BROKEN" in text, text


@pytest.mark.parametrize("kind", ["error", "hang", "hang-late"])
def test_a_gpu_that_breaks_during_a_task_is_not_the_fault_of_the_task(node, kind):
    code, text = node.run(["ok", "ok"], PAIRS="0", FAULTS=json.dumps({"0": [kind, "0:ecc"]}))
    leases, left = node.queue()
    ran = [x.split() for x in node.lines("ran")]
    broken = [x[2] for x in ran if x[0] == "0"]
    assert code == 5 and len(broken) == 1, text             # one task, then the worker of GPU 0 ended
    record, = leases.failed_list()
    assert record["task"] == broken[0] and record["count"] == 0 and "ECC" in record["node_fault"], record
    assert "NODE FAULT, stopping this worker" in text
    assert not any(leases.root.glob("grid__*")) and gone(node)
    assert broken[0] not in left                            # done on GPU 1
    assert ("before it takes a task" in text) == (kind == "hang-late")   # found by the test after the restart
    if kind == "hang-late":
        folder = leases.root.parent / ".incidents" / leases.failure_path({"pair": "grid", "id": broken[0]}).stem
        event_id = record["event_id"]
        before = json.loads((folder / f"{event_id}.json").read_text())
        after = json.loads((folder / f"{event_id}.gpu.json").read_text())
        assert before["worker"] == after["worker"] == record["worker"]
        assert before["stalled"] and not before["gpu_fault_reported"]
        assert after["event_id"] == event_id and after["counter_corrected"]


def test_a_broken_link_ends_the_pair_worker(node):
    """Only a task on both GPUs uses the link, and only its failure tests the link."""
    site = node.path / "site/sitecustomize.py"
    site.write_text(site.read_text().replace("    grid.execute = execute\n", """    grid.execute = execute
    real_build = grid.build_queue
    grid.build_queue = lambda ctx: [{**t, "gpus": 2} for t in real_build(ctx)]
"""))
    code, text = node.run(["ok", "ok", "ok"], FAULTS=json.dumps({"0,1": ["error", "0:ok,1:nocopy"]}))
    record, = node.queue()[0].failed_list()
    assert code == 5 and "do not work together" in record["node_fault"] and record["count"] == 0, text


def test_a_code_bug_is_counted_and_the_worker_goes_on(node):
    code, text = node.run(["ok"], FAULTS=json.dumps({"0": ["bug", None]}))
    record, = node.queue()[0].failed_list()
    assert record["count"] == 1 and record["node_fault"] is None and "NODE FAULT" not in text, text
    assert code == 0 and len(node.lines("ran")) > 2


def test_a_hang_on_a_good_gpu_is_counted_and_the_worker_goes_on(node):
    code, text = node.run(["ok"], FAULTS=json.dumps({"0": ["hang", None]}))
    record, = node.queue()[0].failed_list()
    assert record["count"] == 1 and "no sign of life" in record["error"], text
    assert code == 0 and len(node.lines("ran")) > 2 and gone(node)


def test_a_task_that_moves_again_during_the_check_goes_on(node):
    code, text = node.run(["ok"], FAULTS=json.dumps({"0": ["pause", "0:hang"]}))
    first = node.lines("ran")[0].split()[2]
    assert "moves again" in text and node.queue()[0].failed_list() == [], text
    assert code == 0 and [x.split()[2] for x in node.lines("ran")].count(first) == 1


@pytest.mark.parametrize("kind,after", [("error", "0:hang"), ("hang", "0:hang"), ("hang-c", "0:hang"), ("hang-c", None)])
def test_a_stop_during_a_hang_or_the_check_after_it_is_obeyed(node, kind, after):
    p = node.start(["ok"], PAIRS="0", FAULTS=json.dumps({"0": [kind, after]}), GPU_CHECK_SECONDS="5")
    word, end = "STALL" if kind == "hang" else "start ", time.time() + 40
    while time.time() < end and f"] {word}" not in (node.path / "log").read_text():
        time.sleep(.05)
    time.sleep(1.5)
    p.send_signal(signal.SIGTERM)
    assert p.wait(60) == 130
    leases, _ = node.queue()
    assert len(node.lines("ran")) == 1 and leases.failed_list() == [], (node.path / "log").read_text()
    assert not any(leases.root.glob("grid__*")) and gone(node)


def test_two_starts_at_once_give_each_gpu_one_worker(node):
    over = json.loads((node.path / "config.json").read_text())
    over["queue"]["stall_minutes"] = 5
    (node.path / "config.json").write_text(json.dumps(over))
    faults = json.dumps({"0": ["slow", None], "1": ["slow", None]})
    first = node.start(["ok", "ok"], PAIRS="0", FAULTS=faults, GPU_CHECK_SECONDS="8")
    end = time.time() + 30
    while "checking GPU" not in (node.path / "log").read_text() and time.time() < end:
        time.sleep(.05)
    time.sleep(1)
    second = node.start(["ok", "ok"], PAIRS="0", FAULTS=faults, GPU_CHECK_SECONDS="8")
    assert first.wait(60) == 0 and second.wait(60) == 0
    assert sorted(node.lines("workers")) == ["0", "1"]


def test_a_followed_worker_is_not_tested_and_keeps_its_gpu(node):
    over = json.loads((node.path / "config.json").read_text())
    over["queue"]["stall_minutes"] = 5
    (node.path / "config.json").write_text(json.dumps(over))
    faults = json.dumps({"0": ["slow", None]})
    first = node.start(["ok"], PAIRS="0", FAULTS=faults)
    end = time.time() + 40
    while not node.lines("ran") and time.time() < end:
        time.sleep(.1)
    os.killpg(first.pid, signal.SIGHUP)                     # the terminal is closed
    first.wait(20)
    code, text = node.run(["held", "ecc"], PAIRS="0", FAULTS=faults)   # GPU 0 is full of its worker, GPU 1 broke
    assert "following it" in text and "checking GPU 1\n" in text and "BROKEN GPU 1" in text, text
    assert code == 0 and node.lines("workers") == ["0"] and gone(node), text


@pytest.mark.parametrize("sign,group", [(signal.SIGHUP, True), (signal.SIGINT, True), (signal.SIGTERM, False)])
def test_stopping_run_sh_during_the_check_leaves_nothing_behind(node, sign, group):
    p = node.start(["hang", "stubborn"], GPU_CHECK_SECONDS="4")
    end = time.time() + 30
    while time.time() < end and "checking GPU" not in (node.path / "log").read_text():
        time.sleep(.05)
    time.sleep(1.5)                                         # the test programs of the check run now
    assert len(node.left_behind()) >= 3
    os.killpg(p.pid, sign) if group else p.send_signal(sign)
    p.wait(40)
    assert gone(node, 25) and not node.lines("workers")


@pytest.mark.parametrize("launcher", ["scripts/h100/run.sh", "mathcode/scripts/h100/run.sh"])
def test_the_older_queues_skip_only_the_broken_gpu(node, launcher):
    code, text = node.run(["ok", "hang", "ecc", "ok"], launcher=launcher, STUB_WORKER="1")
    assert code == 0 and sorted(node.lines("workers")) == ["0", "0", "3", "3"], text      # 2 workers per GPU
    assert "BROKEN GPU 1" in text and "BROKEN GPU 2" in text
    (node.path / "marks/workers").unlink()
    code, text = node.run(["ecc", "hang"], launcher=launcher, STUB_WORKER="1")
    assert code == 5 and "NODE BROKEN" in text and not node.lines("workers") and gone(node), text


def test_one_file_in_both_packages():
    assert (ROOT / "src/opdgrid/gpu_check.py").read_bytes() == (ROOT / "mathcode/src/mcopd/gpu_check.py").read_bytes()


T = {"id": "a", "pair": "grid", "kind": "eval", "block": "b", "gpus": 1, "params": {}}


@pytest.mark.parametrize("module", ["opdgrid.lease", "mlopd.lease"])
def test_node_faults_count_only_on_three_hosts(tmp_path, module):
    import importlib
    make = importlib.import_module(module).Leases
    at = lambda host: make(tmp_path, worker=f"{host}:gpu0:pid1")  # noqa: E731
    for host in ("a", "a", "a", "b"):
        assert at(host).record_failure(T, RuntimeError("x"), node_fault="GPU 0: no answer") == 0
    assert at("a").record_failure(T, KeyError("bug")) == 1
    assert at("c").record_failure(T, RuntimeError("x"), node_fault="GPU 0: no answer") == 6 and at("a").failed(T)


def test_a_record_of_older_code_is_read_and_a_restart_clears_node_faults(tmp_path):
    x = Leases(tmp_path, worker="a:gpu0:pid1")
    x.code = "unknown code"
    x.failure_path(T).write_text(json.dumps({"task": "a", "pair": "grid", "count": 1, "code": x.code}))
    assert x.record_failure(T, RuntimeError("x"), node_fault="hang") == 1
    assert x.record_failure(T, RuntimeError("x")) == 2 and x.failed(T)
    assert x.restart_failures()["retried"] == 1 and x.failure_count(T) == 0
    assert x.record_failure(T, RuntimeError("x")) == 1


def test_a_check_that_fails_itself_blames_nobody(monkeypatch):
    def fail(*a, **k):
        raise OSError("no space left")
    monkeypatch.setattr(gpu_check, "node_fault", fail)
    lines = []
    ctx = SimpleNamespace(cfg={"runtime": {"device": "auto"}})
    assert grid.gpu_fault(ctx, "KeyError", lines.append) is None and "check itself failed" in lines[0]


def test_worker_with_a_broken_gpu_ends_even_when_storage_fails(tmp_path, grid_env, grid_overrides, monkeypatch):
    import errno
    ctx = grid.Context(grid.load_config(overrides=grid_overrides(grid_env, tmp_path / "runs")), root=tmp_path)
    ctx.cfg["runtime"]["device"] = "auto"
    leases, ran = Leases(ctx.runs, worker="a:gpu0:pid1"), []

    def execute(ctx, t):
        ran.append(t["id"])
        raise RuntimeError("x")

    def record_failure(*a, **k):
        raise OSError(errno.EIO, "shared volume")
    monkeypatch.setattr(grid, "execute", execute)
    monkeypatch.setattr(leases, "record_failure", record_failure)
    monkeypatch.setattr(gpu_check, "node_fault", lambda *a, **k: "GPU 0: no answer")
    grid.run_queue(ctx, leases=leases, wait=True, poll=.01, log=lambda line: None)
    assert len(ran) == 1 and ctx.node_fault == "GPU 0: no answer" and not any(leases.root.glob("grid__*"))


@pytest.mark.parametrize("fault", [None, "GPU 0: no answer"])
def test_a_lease_lost_during_the_check_is_no_failure_of_the_task(tmp_path, grid_env, grid_overrides, monkeypatch, fault):
    ctx = grid.Context(grid.load_config(overrides=grid_overrides(grid_env, tmp_path / "runs")), root=tmp_path)
    ctx.cfg["runtime"]["device"] = "auto"
    leases = Leases(ctx.runs, worker="a:gpu0:pid1")
    owner = []

    def execute(ctx, t):
        if owner:                                           # another task, or the same one after its new owner is gone
            grid.write_json(ctx.dir(t) / "COMPLETE.json", {"task": t["id"]})
            return
        owner.append(leases.root / f"grid__{t['id'].replace('/', '~')}" / "owner.json")
        raise RuntimeError("x")

    def node_fault(*a, **k):
        owner[0].write_text(json.dumps({"worker": "b:gpu0:pid2", "token": "new"}))
        return fault
    monkeypatch.setattr(grid, "execute", execute)
    monkeypatch.setattr(gpu_check, "node_fault", node_fault)
    grid.run_queue(ctx, leases=leases, max_tasks=1, log=lambda line: None)
    assert leases.failed_list() == [] and owner[0].exists() and ctx.node_fault == fault


def test_models_held_by_the_traceback_are_dropped():
    import weakref

    class Model:
        pass

    def task():
        model = Model()
        alive.append(weakref.ref(model))
        try:
            raise ValueError("inner")
        except ValueError as e:
            raise RuntimeError("outer") from e
    alive = []
    ctx = SimpleNamespace(_runtime={}, _gc=grid.Context._gc)
    try:
        task()
    except RuntimeError as error:
        grid.free_models(ctx, error)
        assert alive[0]() is None


def test_status_does_not_wait_for_a_hanging_nvidia_smi(tmp_path, monkeypatch):
    from opdgrid import status
    (tmp_path / "nvidia-smi").write_text("#!/bin/sh\nexec /bin/sleep 60\n")
    (tmp_path / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    real = subprocess.Popen.communicate
    monkeypatch.setattr(subprocess.Popen, "communicate", lambda self, input=None, timeout=None: real(self, timeout=.5))
    began = time.monotonic()
    assert status.gpu_rows() is None and time.monotonic() - began < 10
