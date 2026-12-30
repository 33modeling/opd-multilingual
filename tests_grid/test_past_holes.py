"""Holes found on 2026-12-29 when the past incidents of the sister repositories were checked against this queue: dead
workers, two nodes with one host name, clocks, two starts at once, stops, setup, model copies and what status says."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import pytest

from opdgrid import grid, models, status
from opdgrid.lease import Leases, key_of
from test_gpu_faults import gone, node  # noqa: F401 - node is a fixture

ROOT = Path(__file__).resolve().parents[1]
RUN = (ROOT / "scripts/grid/run.sh").read_text()
TASK = grid.task("rl/x/s1", "rl", "train")


def until(check, seconds=40):
    end = time.time() + seconds
    while not check() and time.time() < end:
        time.sleep(.05)
    return check()


def functions(start, end):
    return RUN[RUN.index(start):RUN.index(end)]


def bash(code, **env):
    return subprocess.run(["bash", "-c", "set -euo pipefail\nlog() { echo \"$@\"; }\n" + code], text=True, timeout=60,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, **env})


def patient(node):  # noqa: F811
    """No stall limit of 3 s: on a busy machine it would add failures of its own."""
    over = json.loads((node.path / "config.json").read_text())
    over["queue"]["stall_minutes"] = 5
    (node.path / "config.json").write_text(json.dumps(over))
    return node


# ================================================================ workers that die, with the real run.sh
def test_a_task_that_kills_its_worker_is_stopped_and_the_rest_is_finished(node):  # noqa: F811
    code, text = patient(node).run(["ok"], PAIRS="0", CRASH=str(int(signal.SIGSEGV)))
    leases, left = node.queue()
    bad = (node.path / "marks/crash").read_text()
    record, = leases.failed_list()
    assert record["task"] == bad and record["count"] == 2 and "signal 11 (SIGSEGV)" in record["error"], record
    assert [x.split()[2] for x in node.lines("ran")].count(bad) == 2      # one GPU: each death was replaced
    assert "a new worker takes over (1 of at most 3)" in text and "was killed by signal 11" in text
    assert left == [bad] and code == 0, (left, text[-2000:])
    assert gone(node)


def test_neighbour_workers_count_the_deaths_too_and_one_death_counts_once(node):  # noqa: F811
    code, text = patient(node).run(["ok", "ok"], PAIRS="0", CRASH=str(int(signal.SIGABRT)))
    leases, left = node.queue()
    bad = (node.path / "marks/crash").read_text()
    ran = [x.split()[2] for x in node.lines("ran")].count(bad)
    record, = leases.failed_list()
    assert ran == 2 and record["count"] == 2, (ran, record, text[-3000:])
    assert left == [bad] and gone(node), left


def test_ctrl_c_ends_a_worker_that_does_not_answer_and_counts_nothing(node):  # noqa: F811
    p = patient(node).start(["ok"], PAIRS="0", CRASH=str(int(signal.SIGSTOP)), OPD_STOP_SECONDS="2")
    assert until((node.path / "marks/crash").exists, 90)
    time.sleep(.5)
    p.send_signal(signal.SIGINT)
    time.sleep(.5)
    p.send_signal(signal.SIGINT)                            # a second Ctrl-C must not leave the worker behind
    assert p.wait(40) == 130
    text, (leases, _) = (node.path / "log").read_text(), node.queue()
    assert "did not stop in 2 s; killing it" in text and gone(node), text
    assert leases.failed_list() == [] and not any(leases.root.glob("grid__*")), text


def test_a_gpu_another_start_is_about_to_use_gets_no_second_worker(node):  # noqa: F811
    """No pid file yet and a GPU that looks free: only the lock keeps the second start away."""
    work = subprocess.run(["cksum"], input=str(node.path / "work"), capture_output=True, text=True).stdout.split()[0]
    folder = Path(os.environ["OPD_LOCK_ROOT"]) / f"opd-grid-{os.getuid()}-{work}"
    folder.mkdir(parents=True)
    with open(folder / "gpu0.lock", "w") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        p = node.start(["ok"], PAIRS="0", STUB_WORKER="1")
        assert until(lambda: "another start on this node is testing them" in (node.path / "log").read_text(), 90)
        time.sleep(1)
        assert not node.lines("workers") and p.poll() is None
    assert p.wait(200) == 0 and node.lines("workers") == ["0"]               # the other start went without a worker


def test_ctrl_c_in_a_second_start_is_not_undone_by_the_first(node):  # noqa: F811
    """The second start kills the hung worker both follow; the first must not count that or start a new worker."""
    env = dict(PAIRS="0", CRASH=str(int(signal.SIGSTOP)), OPD_STOP_SECONDS="2")
    first = patient(node).start(["ok"], **env)
    assert until((node.path / "marks/crash").exists, 90)
    second = node.start(["ok"], **env)
    log = node.path / "log"
    assert until(lambda: "of an earlier start is still running; following it" in log.read_text(), 90), log.read_text()
    time.sleep(1)
    second.send_signal(signal.SIGINT)
    assert second.wait(60) == 130
    first.wait(200)
    leases, _ = node.queue()
    assert node.lines("workers") == ["0"] and leases.failed_list() == [] and gone(node), log.read_text()[-3000:]


def test_a_replaced_pair_worker_is_a_pair_again(node):  # noqa: F811
    """A second start after a pull, with the first still open: the first lets go of the GPU locks a moment later."""
    env = dict(CRASH=str(int(signal.SIGSTOP)), OPD_STOP_SECONDS="2")
    first = patient(node).start(["ok", "ok"], **env)
    assert until((node.path / "marks/crash").exists, 90)
    pid_file, = (node.path / "work/runtime").rglob("worker-gpu0-1.pid")
    pid = int(pid_file.read_text())
    (node.path / "new.json").write_text("{}")              # one more file in the config list = a new design was pulled
    second = node.start(["ok", "ok"], CRASH="", OPD_STOP_SECONDS="2", OPD_EXTRA_CONFIG=str(node.path / "new.json"))
    assert until(lambda: "replacing it" in (node.path / "log").read_text(), 90)
    os.kill(pid, signal.SIGCONT)
    assert second.wait(200) == 0 and first.wait(200) is not None
    assert node.lines("workers") == ["0,1", "0,1"], (node.path / "log").read_text()[-3000:]
    assert node.queue()[0].failed_list() == []


def test_one_waiting_limit_for_all_gpus_another_process_holds():
    done = bash("declare -A ON=()\nLOCK_DIR=x; LOCK_WAIT_SECONDS=100; BUSY=(0 1 2); SETS=(); TAKEN=c; GPU_BROKEN=5; HOST=h; WORK=w\n"
                "workers_here() { :; }\nlock_gpu() { return 1; }\nsleep() { SECONDS=$((SECONDS + 10)); }\n"
                + functions("CLAIM_END=0", "BUSY=()") + functions("claim() {", "# <ids> <config> <name>: its worker is gone")
                + functions("run_workers() {", "unfinished() {") + "run_workers c n || echo rc $? after $SECONDS\n")
    assert "rc 5" in done.stdout and int(done.stdout.split()[-1]) < 200, done.stdout


def test_a_followed_worker_that_nobody_reaps_is_gone():
    """The first process of a container may never reap: kill -0 finds such a dead worker forever."""
    parent = subprocess.Popen([sys.executable, "-c", "import subprocess, time; p = subprocess.Popen(['true']); "
                               "print(p.pid, flush=True); time.sleep(100)"], stdout=subprocess.PIPE, text=True)
    try:
        pid = parent.stdout.readline().strip()
        assert until(lambda: Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z")
        done = bash(functions("alive() {", "# Told to stop") + functions("FOLLOWED=()", "# Second scoring of the saved")
                    + f"FOLLOWED=({pid})\nkill -0 {pid}; alive {pid} || echo dead\nwait_pid {pid}; echo returned\n"
                    + "(exit 7) & p=$!; command sleep .5; wait_pid $p || echo child $?\n")
    finally:
        parent.kill()
        parent.wait()
    assert done.stdout.split("\n")[:3] == ["dead", "returned", "child 7"], done.stdout


def test_ctrl_c_while_torch_is_imported_ends_the_start(tmp_path):
    """In a terminal: `timeout` alone takes the import out of the reach of Ctrl-C and the start would go on."""
    import pty
    slow = tmp_path / "python"
    slow.write_text(f"#!/bin/sh\ntouch {tmp_path}/began\nexec sleep 6\n")
    slow.chmod(0o755)
    script = tmp_path / "s.sh"
    script.write_text("set -euo pipefail\nlog() { echo \"$@\"; }\npython_path() { echo %s; }\n" % slow
                      + functions("torch_ready() {", "gpus() {") + f"torch_ready\ntouch {tmp_path}/went-on\n")
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp("bash", ["bash", str(script)])
    assert until((tmp_path / "began").exists)
    time.sleep(.5)
    os.write(fd, b"\x03")
    _, code = os.waitpid(pid, 0)
    os.close(fd)
    assert code != 0 and not (tmp_path / "went-on").exists()


# ================================================================ leases
def dead_owner(leases, task=TASK, **change):
    """A lease of a worker of this node that is gone."""
    lease = leases.acquire(task)
    lease._stop.set()
    path = leases.root / key_of(task) / "owner.json"
    owner = json.loads(path.read_text())
    owner.update({"pid": 999999999, "start": 1, "worker": f"{socket.gethostname()}:gpu0:pid999999999", **change})
    path.write_text(json.dumps(owner))
    return path


def test_fresh_lease_of_another_container_with_the_same_host_name_is_kept(tmp_path):
    a, b = Leases(tmp_path, worker="a"), Leases(tmp_path, worker="b")
    path = dead_owner(a, node="another-boot/pid:[1]")
    assert b.held(TASK) and b.acquire(TASK) is None and b.failure_count(TASK) == 0
    owner = json.loads(path.read_text())                    # a lease of older code: no identity, only its age decides
    path.write_text(json.dumps({k: v for k, v in owner.items() if k not in ("node", "pid", "start")}))
    assert b.held(TASK) and b.acquire(TASK) is None
    os.utime(path, (time.time() - 1000,) * 2)
    assert b.acquire(TASK) is not None and b.failure_count(TASK) == 0        # a lost node counts nothing


def test_a_dead_worker_of_this_node_costs_one_failure_unless_it_was_asked_to_stop(tmp_path):
    a, b = Leases(tmp_path, worker="a"), Leases(tmp_path, worker="b")
    dead_owner(a)
    lease = b.acquire(TASK)
    assert lease is not None and b.failure_count(TASK) == 1
    assert b.worker_ended(999999999, 11) and b.failure_count(TASK) == 1      # the same death, now with its signal
    assert "SIGSEGV" in b.failed_list()[0]["error"]
    lease.release()
    path = dead_owner(a, start=2)
    (path.parent / "stopping").touch()
    assert not a.worker_ended(999999999, 9) and b.failure_count(TASK) == 1 and not path.exists()
    dead_owner(a, start=3)
    assert b.acquire(TASK) is None and b.failed(TASK)                        # the second death: STOPPED


def test_a_worker_told_to_stop_writes_it_into_its_lease(tmp_path):
    a = Leases(tmp_path, worker="a")
    lease = a.acquire(TASK)
    a.stop_asked()
    assert (a.root / key_of(TASK) / "stopping").exists()
    lease.release()
    assert not (a.root / key_of(TASK)).exists()


@pytest.mark.parametrize("ahead", [1000, -1000])
def test_lease_age_does_not_depend_on_the_clock_of_the_node(tmp_path, monkeypatch, ahead):
    a = Leases(tmp_path, worker="a")
    lease = a.acquire(TASK)
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + ahead)
    b = Leases(tmp_path, worker="b")
    assert b.held(TASK) and b.acquire(TASK) is None
    lease._stop.set()
    owner = a.root / key_of(TASK) / "owner.json"
    os.utime(owner, (real() - 950,) * 2)
    assert not b.held(TASK) and b.acquire(TASK) is not None


# ================================================================ status
def small(tmp_path):
    ctx = grid.Context(grid.load_config(overrides={"paths": {"runs": str(tmp_path / "runs")}}), root=tmp_path)
    return ctx, Leases(ctx.runs, worker="n01:gpu0:pid1"), grid.build_queue(ctx)


def test_a_task_that_starts_again_and_again_is_named(tmp_path):
    ctx, leases, tasks = small(tmp_path)
    t = next(t for t in tasks if not t["deps"])
    for k in range(4):
        leases.note_start(t, grid.saved_amount(ctx.dir(t)))
        items = status.attention_items(status.task_model(ctx, leases))
        assert any(i[0] == t["id"] and f"{k + 1} starts" in i[2] for i in items) == (k >= 2), (k, items)
    ctx.dir(t).mkdir(parents=True)
    (ctx.dir(t) / "latest.json").write_text('{"step": 25}')                  # it saves now: no longer named
    assert not status.attention_items(status.task_model(ctx, leases))


def test_time_left_of_a_resumed_task_uses_the_rate_of_this_attempt():
    r = {"elapsed": 180., "frac": 251 / 275, "dur_low": 3600.,
         "progress": {"done": 251, "total": 275, "time": 1180., "from": {"done": 250, "total": 275, "time": 1000.}}}
    assert status.left_seconds(r) == pytest.approx(24 * 180)
    r["progress"]["done"] = 250
    assert status.left_seconds(r) is None                                    # unknown until it has moved
    r["progress"].pop("from")
    assert status.left_seconds(r) > 0                                        # progress.json of older code


def test_a_worker_on_a_task_of_other_code_is_working(tmp_path):
    ctx, leases, _ = small(tmp_path)
    lease = leases.acquire(grid.task("renamed/task", "rl", "train"))
    leases.beat_worker("running", gpus=1, task="renamed/task")
    text = status.compact(status.task_model(ctx, leases), root=tmp_path, width=160)
    leases.beat_worker("stopped")
    lease.release()
    assert "no node is working" not in text and "1 node" in text.splitlines()[-1], text
    assert "other code version: 1 task running that this checkout does not list (renamed/task on n01)" in text


def model_of(tmp_path, records, workers=()):
    return {"now": time.time(), "runs": tmp_path, "measured": [], "eta": {}, "workers": list(workers),
            "records": [{"block": "rl", "kind": "train", "host": None, "why": None, "gpus": 1, "deps": [], **r}
                        for r in records]}


def test_tasks_of_a_silent_node_are_not_running(tmp_path):
    text = status.compact(model_of(tmp_path, [{"id": f"rl/a/s{i}", "state": "retrying"} for i in range(3)]),
                          root=tmp_path, width=140)
    assert "RUNNING 0" in text and "WAITING 3" in text and "no node is working · start: bash scripts/run.sh" in text, text


def test_unfinished_preparation_is_not_all_done(tmp_path):
    text = status.compact(model_of(tmp_path, [{"id": "rl/a/s1", "state": "done"},
                                              {"id": "targets/a", "kind": "teacher_targets", "state": "person"}]),
                          root=tmp_path, width=140)
    assert "ALL DONE" not in text and "NOT FINISHED: every experiment is done, preparation 0 of 1" in text, text


def test_one_scan_looks_up_a_missing_dependency_once(tmp_path, monkeypatch):
    ctx, leases, _ = small(tmp_path)
    tasks = [grid.task(f"rl/x/s{i}", "rl", "train", deps=["start"]) for i in range(500)]
    looked = []
    monkeypatch.setattr(ctx, "complete", lambda d: looked.append(d))
    monkeypatch.setattr(leases, "failed", lambda t: looked.append(t))
    monkeypatch.setattr(leases, "held", lambda t: looked.append(t))
    monkeypatch.setattr(ctx, "done", lambda t: False)
    assert grid.next_task(ctx, tasks, leases) is None and looked == ["start"]


# ================================================================ models
COMMIT = "a" * 40


@pytest.fixture
def shared(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("OPDGRID_FETCH", "1")
    monkeypatch.setenv("OPDGRID_LOCAL_MODELS", str(tmp_path / "models"))
    copy = tmp_path / "models" / "Big-7B"
    notes = copy / ".cache/huggingface/download"
    notes.mkdir(parents=True)
    (copy / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"}}))
    for name in ("config.json", "m-1.safetensors", "m-2.safetensors"):
        (copy / name).write_text("{}")
        (notes / f"{name}.metadata").write_text(f"{COMMIT}\netag\n1.0\n")
    return copy


class NoDownload(subprocess.Popen):
    def __init__(self, args, *a, **kw):
        if args[0] == sys.executable:
            raise AssertionError("a download was started")
        super().__init__(args, *a, **kw)


def test_a_complete_shared_copy_is_used_instead_of_a_download(shared, monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "Popen", NoDownload)
    assert models.ensure("org/Big-7B", COMMIT) == COMMIT and models.ready("org/Big-7B") == COMMIT
    snap = tmp_path / "hub/models--org--Big-7B/snapshots" / COMMIT
    assert (snap / "m-2.safetensors").resolve() == (shared / "m-2.safetensors").resolve()
    shutil.rmtree(shared)
    assert models.ready("org/Big-7B") is None               # the copy was removed: fetched again, not a broken load


def test_a_shared_folder_with_only_the_short_name_needs_a_pin(shared):
    """models/Big-7B can be the Big-7B of any organisation; only an equal commit proves which."""
    assert models.shared_copy("org/Big-7B", None, log=print) is None
    (shared.parent / "org").mkdir()
    shared.rename(shared.parent / "org/Big-7B")
    assert models.shared_copy("org/Big-7B", None, log=print) == COMMIT


@pytest.mark.parametrize("fault,why", [("missing", "missing or empty"), ("empty", "missing or empty"),
                                       ("unknown", "not recorded"), ("other", "pinned is")])
def test_an_unfit_shared_copy_is_not_used_and_that_is_said_once(shared, monkeypatch, fault, why):
    if fault == "missing":
        (shared / "m-2.safetensors").unlink()
    elif fault == "empty":
        (shared / "m-2.safetensors").write_text("")
    elif fault == "unknown":
        shutil.rmtree(shared / ".cache")
    monkeypatch.setattr(subprocess, "Popen", NoDownload)
    lines = []
    for _ in range(2):
        with pytest.raises(AssertionError, match="a download was started"):
            models.download("org/Big-7B", "b" * 40 if fault == "other" else COMMIT, log=lines.append)
    assert sum("is not used" in x and why in x for x in lines) == 1, lines


def test_prefetch_uses_the_pinned_commit(tmp_path):
    cfg = grid.load_config("configs/grid.json,configs/grid-h100.json")
    pins = cfg["model_revisions"]
    named = dict(x.partition("=")[::2] for x in models.wanted(cfg))
    assert pins and all(named[r] == pins[r] for r in pins if r in named) and any(named.values())
    stub = tmp_path / "huggingface_hub.py"                  # the real prefetch command down to the download call
    stub.write_text("import sys\nclass HfApi:\n    def __init__(self, *a, **k): pass\n"
                    "    def model_info(self, repo, revision=None, **k):\n"
                    "        print('ASKED', repo, revision, file=sys.stderr); sys.exit('RepositoryNotFoundError: 404')\n"
                    "def snapshot_download(*a, **k): pass\n")
    env = {**os.environ, "HF_HUB_CACHE": str(tmp_path / "hub"), "PYTHONPATH": f"{tmp_path}:{ROOT / 'src'}"}
    done = subprocess.run([sys.executable, "-m", "opdgrid.models", f"org/Big-7B={COMMIT}"], env=env, timeout=60,
                          capture_output=True, text=True)
    seen = done.stdout + done.stderr + "".join(p.read_text() for p in (tmp_path / "hub").rglob("*.log"))
    assert f"ASKED org/Big-7B {COMMIT}" in seen, seen
    for name in ("prefetch() {", "fetch_first() {"):        # both callers in run.sh pass the pins
        part = RUN[RUN.index(name):]
        part = part[:part.index("\n}\n")]
        assert "wanted" in part or "pins[r]" in part, name


# ================================================================ run.sh: setup and start
def test_an_old_setup_stamp_runs_the_python_setup_again(tmp_path):
    """The stamp says setup is done, but the packages the tasks import have changed since."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "constraints").mkdir()
    (tmp_path / "constraints/h100-cu126.txt").write_text("transformers==1\n")
    py = tmp_path / "fake-python"
    py.write_text(f'#!/bin/bash\necho "$*" >> {tmp_path}/calls\n[[ $1 != - ]] || cat > /dev/null\n')
    py.chmod(0o755)
    (tmp_path / ".setup.done").write_text("2026-12-01 node /x/python")
    code = ('cd "$WORK"; HOST=h\nMCOPD_CODE_PYTHONPATH=\n' + functions("python_path() {", "gpus() {")
            + 'fetch_lid() { echo LID; }\ncheck_data() { echo DATA; }\nsetup\n')
    env = dict(WORK=str(tmp_path), OPD_PYTHON=str(py), BASE_PYTHON="/bin/false", GROUP_VOLUME=str(tmp_path), GV=str(tmp_path))
    first = bash(code, **env)
    assert first.returncode == 0 and "gemma4" in (tmp_path / "calls").read_text(), first.stdout
    assert "LID" not in first.stdout and "DATA" not in first.stdout          # nothing but the packages again
    (tmp_path / "calls").unlink()
    again = bash(code, **env)
    assert again.returncode == 0 and "setup already done" in again.stdout and not (tmp_path / "calls").exists()
    (tmp_path / "constraints/h100-cu126.txt").write_text("transformers==2\n")
    assert bash(code, **env).returncode == 0 and (tmp_path / "calls").exists()


@pytest.mark.parametrize("owner,taken", [("same {node} 1 999999999", True), ("same other-boot/pid:[1] 1 999999999", False),
                                         ("same 999999999", False)])
def test_setup_lock_of_a_container_with_the_same_host_name_is_kept(tmp_path, owner, taken):
    lock = tmp_path / ".setup.lock"
    lock.mkdir()
    node_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip() + "/" + os.readlink("/proc/self/ns/pid")
    first, _, rest = owner.format(node=node_id).partition(" ")
    (lock / "owner").write_text(f"{first} some-uuid {rest}")
    done = bash("HOST=same\nMCOPD_CODE_PYTHONPATH=\n" + functions("python_path() {", "gpus() {") + "reap_setup_lock || true\n",
                WORK=str(tmp_path))
    assert done.returncode == 0 and lock.exists() != taken, done.stdout


def test_language_identifier_is_fetched_without_curl(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("sha256sum", "mv", "rm", "mkdir", "cat", "cut", "dirname", "cp", "ls", "readlink", "sed", "cksum"):
        (tools / name).symlink_to(shutil.which(name))
    source, target = tmp_path / "source.bin", tmp_path / "work/assets/lid.bin"
    source.write_bytes(b"model")
    target.parent.mkdir(parents=True)
    sha = subprocess.run(["sha256sum", source], capture_output=True, text=True).stdout.split()[0]
    body = functions("python_path() {", "gpus() {").replace("https://dl.fbaipublicfiles.com", f"file://{source}#")
    done = subprocess.run([shutil.which("bash"), "-c", "set -euo pipefail\nlog() { echo \"$@\"; }\n"
                           "HOST=h\nMCOPD_CODE_PYTHONPATH=\n" + body + "fetch_lid\n"], text=True, timeout=60,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          env={"PATH": str(tools), "WORK": str(tmp_path / "work"), "OPD_PYTHON": sys.executable, "OLD_WORK": "/x",
                               "SETUP_PYTHON": sys.executable, "OPDGRID_LID_MODEL": str(target), "LID_SHA": sha,
                               "MLOPD_LID_MODEL": str(target), "HF_ENDPOINT": "file:///nowhere"})
    assert done.returncode == 0 and target.read_bytes() == b"model", done.stdout


@pytest.mark.parametrize("fault", ["missing", "cpu"])
def test_an_environment_without_a_usable_torch_stops_before_any_task(node, fault):  # noqa: F811
    real = node.path / "python"
    text = real.read_text().replace('case "$*" in\n', 'case "$*" in\n  *torch.version.cuda*) ' + (
        'echo "No module named torch"; exit 1 ;;\n' if fault == "missing" else
        f'FAKE_TORCH=1 PYTHONPATH={node.path}/cpu exec {sys.executable} "$@" ;;\n'), 1)
    real.write_text(text)
    for name, body in (("torch", "__version__ = '2.0+cpu'\nclass version:\n    cuda = None\n"), ("transformers", "")):
        (node.path / "cpu").mkdir(exist_ok=True)
        (node.path / f"cpu/{name}.py").write_text(body)
    code, text = node.run(["ok"])
    assert code == 2 and "cannot run the tasks" in text and "no task was started" in text, text
    assert not node.lines("workers") and node.queue()[0].failed_list() == []


def checkout(tmp_path):
    for name in ("scripts", "configs"):
        shutil.copytree(ROOT / name, tmp_path / "repo" / name)
    for name in ("src", "data"):
        (tmp_path / "repo" / name).symlink_to(ROOT / name)
    (tmp_path / "work/runs-grid").mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if k not in ("MCOPD_CODE_PYTHONPATH", "PYTHONPATH")}
    return tmp_path / "repo/scripts/run.sh", {**env, "OPD_WORK": str(tmp_path / "work"), "OPD_ALLOW_ANY_WORK": "1",
                                              "OPD_USER": "x", "GROUP_VOLUME": str(tmp_path), "OPD_PYTHON": sys.executable}


def test_sh_starts_the_script_too(tmp_path):
    script, env = checkout(tmp_path)
    done = subprocess.run(["dash" if shutil.which("dash") else "sh", str(script), "status"], env=env, text=True, timeout=100,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert done.returncode == 0 and "┃ LEFT" in done.stdout, done.stdout[-2000:]


def test_status_of_a_work_folder_that_may_only_be_read(tmp_path):
    script, env = checkout(tmp_path)
    work = tmp_path / "work"
    for d in (work / "runs-grid", work):
        d.chmod(0o555)
    try:
        assert not os.access(work, os.W_OK)
        done = subprocess.run(["bash", str(script), "status"], env=env, text=True, timeout=100,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    finally:
        for d in (work, work / "runs-grid"):
            d.chmod(0o755)
    assert done.returncode == 0 and "┃ LEFT" in done.stdout, done.stdout[-2000:]
    assert [p.name for p in work.iterdir()] == ["runs-grid"]
