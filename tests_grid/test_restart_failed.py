"""Every start of run.sh tries STOPPED tasks again by itself: after a code change always, under the same code twice."""
import json
from pathlib import Path
import os
import subprocess

from opdgrid.lease import Leases

T = {"id": "v18/1.7b/4b/s87/rl", "pair": "grid"}


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def repo(root):
    git(root, "init", "-q")
    out = []
    for k in range(2):
        git(root, "commit", "-q", "--allow-empty", "-m", str(k))
        out.append(git(root, "rev-parse", "--short", "HEAD"))
    return out


def leases(tmp, code):
    x = Leases(tmp / "runs", worker=f"n:gpu0:pid{code}")
    x.code, x.repo = code, tmp
    return x


def stop(x):
    for _ in range(2):
        x.record_failure(T, RuntimeError("boom"))
    assert x.failed(T)


def test_new_code_and_records_without_code(tmp_path):
    old, new = repo(tmp_path)
    a, b = leases(tmp_path, old), leases(tmp_path, new)
    stop(a)
    assert b.restart_failures() == {"new_code": 1, "retried": 0, "kept": 0} and not b.failed(T)
    stop(a)   # an old worker stops it again after the new node started: the new worker's poll clears it
    assert b.drop_older_failures() == 1 and not b.failed(T)
    stop(b)   # a failure of newer code is not cleared by an old worker
    assert a.drop_older_failures() == 0 and a.failed(T)
    path = b.failure_path(T)   # record from before this rule
    rec = json.loads(path.read_text())
    del rec["code"], rec["resets"]
    path.write_text(json.dumps(rec))
    assert b.restart_failures()["new_code"] == 1 and not b.failed(T)


def test_same_code_twice_then_stays(tmp_path):
    _, new = repo(tmp_path)
    x = leases(tmp_path, new)
    for _ in range(2):
        stop(x)
        assert x.drop_older_failures() == 0
        assert x.restart_failures()["retried"] == 1 and not x.failed(T)
    stop(x)
    assert x.restart_failures()["kept"] == 1 and x.failed(T)


def test_unknown_code_does_not_loop(tmp_path):
    x = leases(tmp_path, "unknown code")
    stop(x)
    assert x.drop_older_failures() == 0 and x.failed(T)


def test_start_of_run_sh_restarts(tmp_path):
    text = (Path(__file__).resolve().parents[1] / "scripts/grid/run.sh").read_text()
    assert text.index('queue_cmd "$CONFIG" restart-failed') < text.index('run_workers "$CONFIG" queue ||')


def test_two_checkouts_that_do_not_know_each_other_stop(tmp_path):
    a_root, b_root = tmp_path / "a", tmp_path / "b"
    a_root.mkdir()
    old, _ = repo(a_root)
    subprocess.run(["git", "clone", "-q", str(a_root), str(b_root)], check=True)
    git(b_root, "commit", "-q", "--allow-empty", "-m", "new")
    a, b = leases(tmp_path, git(a_root, "rev-parse", "--short", "HEAD")), \
        leases(tmp_path, git(b_root, "rev-parse", "--short", "HEAD"))
    a.repo, b.repo = a_root, b_root
    stop(b)
    assert a.drop_older_failures(start=False) == 0          # a cannot place b's commit: a poll leaves the record alone
    assert a.restart_failures()["new_code"] == 1            # a start of run.sh may try it


def test_a_poll_clears_a_task_at_most_twice(tmp_path):
    _, new = repo(tmp_path)
    x, legacy = leases(tmp_path, new), leases(tmp_path, None)     # a worker from before 2026-12-29 writes no code
    dropped = []
    for _ in range(4):
        x.failure_path(T).unlink(missing_ok=True)
        stop(legacy)
        dropped.append(x.drop_older_failures(start=False))
    assert dropped == [1, 1, 0, 0]
    assert x.restart_failures()["new_code"] == 1


def test_new_code_starts_with_its_own_restarts(tmp_path):
    old, new = repo(tmp_path)
    a, b = leases(tmp_path, old), leases(tmp_path, new)
    for _ in range(2):
        stop(a)
        assert a.restart_failures()["retried"] == 1
    a.record_failure(T, RuntimeError("once"))
    assert b.record_failure(T, RuntimeError("boom")) == 1
    b.record_failure(T, RuntimeError("boom"))
    assert b.failed(T) and b.restart_failures() == {"new_code": 0, "retried": 1, "kept": 0}


def test_run_sh_replaces_a_worker_of_older_code(tmp_path):
    """stop_older of scripts/grid/run.sh with a stand-in process: same list and code are kept, other code is replaced."""
    text = (Path(__file__).parents[1] / "scripts/grid/run.sh").read_text()
    part = text[text.index("code_of_checkout()"):]
    part = part[:part.index("\n}\n") + 3]
    code = tmp_path / "w.code"
    script = f"""REPO={Path(__file__).parents[1]}; log() {{ :; }}
{part}
setsid bash -c 'exec -a "x --config LIST queue" sleep 60' & pid=$!; sleep 0.5
code_of_checkout > {code}; stop_older $pid LIST w {code} && echo replaced || echo kept
echo other > {code}; stop_older $pid LIST w {code} && echo replaced || echo kept
kill -0 $pid 2>/dev/null && echo alive || echo gone
"""
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                         env={**os.environ, "OPD_ALLOW_ANY_WORK": "1"}).stdout.split()
    assert out == ["kept", "replaced", "gone"]


def test_a_start_on_some_gpus_leaves_older_workers_on_the_others_alone(tmp_path):
    """run_workers of scripts/grid/run.sh with stand-in workers on GPUs 0-1 and 2 and a start on GPU 2 only."""
    text = (Path(__file__).parents[1] / "scripts/grid/run.sh").read_text()
    cut = lambda name: text[text.index(name):][:text[text.index(name):].index("\n}\n") + 3]  # noqa: E731
    script = f"""set -euo pipefail; REPO={Path(__file__).parents[1]}; RT={tmp_path}; WORK={tmp_path}; HOST=h; mkdir -p $WORK/logs
log() {{ echo "$*"; }}; log_start() {{ :; }}; follow() {{ :; }}; wait_pid() {{ :; }}; stop_workers() {{ :; }}
python_path() {{ echo true; }}; gpus() {{ echo 2; }}; running_pid() {{ kill -0 "$(cat "$1")" 2>/dev/null && cat "$1"; }}
{cut("code_of_checkout()")}{cut("good_gpus()")}{cut("worker_on()")}{text[text.index("GPU_BROKEN=5"):text.index("unfinished() {")]}
for g in 0-1 2; do setsid bash -c 'exec -a "x --config OLD queue" sleep 60' > /dev/null 2>&1 & echo $! > $RT/worker-gpu$g.pid; done
a=$(cat $RT/worker-gpu0-1.pid); b=$(cat $RT/worker-gpu2.pid); sleep 0.5
GPUS=2 PAIRS=0 run_workers NEW t
kill -0 $a && echo first-alive; kill -0 $b 2>/dev/null || echo second-gone; test -s $RT/worker-gpu2.code && echo code; kill $a
"""
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60,
                       env={**os.environ, "OPD_ALLOW_ANY_WORK": "1"})
    assert "first-alive\nsecond-gone\ncode" in r.stdout and "GPU 0-1" not in r.stdout, r.stdout + r.stderr
