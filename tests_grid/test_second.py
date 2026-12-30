"""The other GPU of a 2-GPU worker runs one-GPU tasks (opdgrid.second), with the real run.sh and worker command."""
import json
import os
import signal
import sys
import time
from types import SimpleNamespace

import pytest

from opdgrid import grid, status
from opdgrid.lease import Leases
from opdgrid.second import SecondWorker
from test_gpu_faults import SITE, gone, node  # noqa: F401 - node is a fixture

# every task takes a moment and notes when it ran; with TWO set, the training runs need both GPUs
TIMED = SITE.replace('''        first = not (marks''', '''        with open(marks / "times", "a") as f:
            f.write(f"{me} {t['gpus']} {time.time()} ")
        time.sleep(float(os.environ.get("TASK_SECONDS", ".5")))
        with open(marks / "times", "a") as f:
            f.write(f"{t['id']} {time.time()}\\n")
        first = not (marks''').replace('''    grid.execute = execute
''', '''    grid.execute = execute
    if os.environ.get("TWO"):
        real_build = grid.build_queue
        grid.build_queue = lambda ctx: [{**t, "gpus": 2 if t["kind"] == "train" else 1} for t in real_build(ctx)]
''').replace('''f.write(f"{me} {t['gpus']} {time.time()} ")''', '''f.write("")
        began = time.time()''').replace('''f.write(f"{t['id']} {time.time()}\\n")''',
                                        '''f.write(f"{me} {t['gpus']} {began} {time.time()} {t['id']}\\n")''')


def times(node):  # noqa: F811
    return [(x[0], int(x[1]), float(x[2]), float(x[3]), x[4]) for x in map(str.split, node.lines("times"))]


def prepared(node):  # noqa: F811
    (node.path / "site/sitecustomize.py").write_text(TIMED)
    over = json.loads((node.path / "config.json").read_text())
    over["queue"]["stall_minutes"] = 5
    (node.path / "config.json").write_text(json.dumps(over))
    return node


def overlap(a, b):
    return min(a[3], b[3]) - max(a[2], b[2]) > 0


def until(check, seconds=60):
    end = time.time() + seconds
    while not check() and time.time() < end:
        time.sleep(.05)
    return check()


def test_both_gpus_of_a_pair_run_one_gpu_tasks_at_the_same_time(node):  # noqa: F811
    code, text = prepared(node).run(["ok", "ok"], PAIRS="1")
    leases, left = node.queue()
    ran = times(node)
    assert code == 0 and not left and not leases.failed_list(), text[-3000:]
    assert node.lines("workers")[0] == "0,1" and {x[0] for x in ran} == {"0,1", "1"}, text[-3000:]
    assert any(overlap(a, b) for a in ran for b in ran if a[0] == "1" and b[0] == "0,1")
    assert len({x[4] for x in ran}) == len(ran) and gone(node)          # nothing ran twice


def test_a_two_gpu_task_has_both_gpus_for_itself(node):  # noqa: F811
    code, text = prepared(node).run(["ok", "ok"], PAIRS="1", TWO="1")
    leases, left = node.queue()
    ran = times(node)
    big = [x for x in ran if x[1] == 2]
    assert code == 0 and not left and big and not leases.failed_list(), text[-3000:]
    assert all(x[0] == "0,1" for x in big) and any(x[0] == "1" for x in ran)
    assert not [(a, b) for a in big for b in ran if a is not b and overlap(a, b)]
    assert len({x[4] for x in ran}) == len(ran) and gone(node)


@pytest.mark.parametrize("how", ["stop", "kill"])
def test_the_second_worker_ends_with_the_first_and_gives_its_task_back(node, how):  # noqa: F811
    p = prepared(node).start(["ok", "ok"], PAIRS="1", TASK_SECONDS="60")
    assert until(lambda: len(node.lines("workers")) == 1 and (node.path / "log").read_text().count("start ") >= 2)
    leases, before = node.queue()
    first = next(w for w in leases.workers() if w["visible"] == "0,1")
    assert (first["gpus"], first["max_gpus"]) == (1, 2)
    assert grid.live_max_gpus(leases, 1) == 2
    if how == "stop":
        p.send_signal(signal.SIGINT)
        assert p.wait(60) == 130
        assert gone(node, 20)
        assert not [x for x in leases.root.iterdir() if x.name.startswith("grid__")] and not leases.failed_list()
    else:
        second = next(w for w in leases.workers() if w["visible"] == "1")
        os.kill(first["pid"], signal.SIGKILL)
        assert until(lambda: not os.path.exists(f"/proc/{second['pid']}"), 20)


def test_a_broken_second_gpu_leaves_the_first_one_working(node):  # noqa: F811
    code, text = prepared(node).run(["ok", "ok"], PAIRS="1", FAULTS=json.dumps({"1": ["error", "1:ecc"]}))
    leases, left = node.queue()
    assert not left and "GPU 1 is broken: no second worker" in text, text[-3000:]
    record, = leases.failed_list()
    assert record["count"] == 0 and "ECC" in record["node_fault"], record
    assert [x[0] for x in times(node)].count("1") == 1 and gone(node)


def test_a_second_worker_that_keeps_ending_is_not_started_for_ever(tmp_path):
    leases = SimpleNamespace(split=False, worker_ended=lambda *a, **k: None)
    s = SecondWorker(leases, log=lambda m: None, argv=[sys.executable, "-c", "raise SystemExit(7)"], visible="4,6")
    assert (s.first, s.gpu) == ("4", "6")
    for _ in range(5):
        s.start()
        if s.process:
            s.process.wait()
        s.alive()
    assert s.failures == 3 and s.process is None and not leases.split
    one = SecondWorker(leases, log=lambda m: None, argv=["x"], visible="4")
    one.start()
    assert one.process is None


def test_an_earlier_design_goes_before_a_two_gpu_task(tmp_path):
    def task(block, gpus):
        return {**grid.task(f"{block}/{gpus}", block, "train", gpus=gpus), "params": {}}
    ctx = SimpleNamespace(done=lambda t: False, complete=lambda i: {}, runs=tmp_path)
    late, early, same = task("v23-x", 2), task("v31-opd", 1), task("v31-opd", 2)
    assert grid.next_task(ctx, [late, early], gpus=2)["block"] == "v31-opd"
    assert grid.next_task(ctx, [late, early, same], gpus=2)["gpus"] == 2
    assert grid.next_task(ctx, [late], gpus=2)["block"] == "v23-x"
    assert grid.next_task(ctx, [late, early], gpus=1)["block"] == "v31-opd"


def test_time_left_uses_both_gpus_of_a_pair():
    def model(n, gpus):
        rec = [{"id": str(i), "state": "ready", "gpus": gpus, "dur_low": 10., "dur_high": 10., "deps": [], "frac": 0,
                "left_s": None} for i in range(n)]
        return {"records": rec, "index": {r["id"]: r for r in rec}, "dependents": {}}
    assert status.schedule(model(4, 1), [2], "low") == 20
    assert status.schedule(model(2, 2), [1, 1], "low", pairs=1) == 20
    assert status.schedule(model(2, 2), [1, 1], "low") == float("inf")
