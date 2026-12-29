"""The seven faults confirmed on 2026-12-25: scoring (tasks/*_v2.py next to the registered scorers, opdgrid.rescore), the
lease of a worker that was frozen, and workers that died with the terminal of run.sh. Each scoring test also holds the
registered result, which must not change. CPU only; nothing is downloaded."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
WRONG_THEN_EXIT = ("def add(a, b):\n    return 0\n\nif __name__ == '__main__':\n    import sys\n    sys.exit()\n")
RIGHT_THEN_INPUT = "def add(a, b):\n    return a + b\n\nif __name__ == '__main__':\n    print(add(int(input()), 2))\n"


# ================================================================ scorers
def test_math_answer_inside_the_last_formula():
    from opdgrid.tasks import mc_scoring as v1, mc_scoring_v2 as v2
    text = r"Thus the answer is $\frac{1}{8}$."
    pair = lambda t, gold, unit="algebra": (v1.score_math(t, gold, unit)["lenient"],    # noqa: E731
                                            v2.score_math(t, gold, unit)["lenient"])
    assert pair(text, r"\frac{1}{8}") == (0, 1) and pair(text, "8") == (1, 0)
    assert pair(r"so $x = 5\sqrt{2}$.", r"5\sqrt{2}") == (0, 1)
    assert pair(r"The interval is $x \in (-3,\infty)$.", r"(-3,\infty)") == (0, 1)
    # what version 1 read rightly stays right: results of a computation, units, a number after the formula, gsm8k
    for t, gold in ((r"$3 \cdot 6 = 18$", "18"), (r"about $\frac{7}{3} \approx 2.33.$", "2.33"),
                    (r"It is $5\ \text{cm}$.", "5"), (r"so $x$ is 7", "7"), (r"\[ 9-2 = 7, \] as before", "7"),
                    (r"$= .175$", ".175")):
        assert pair(t, gold) == (1, 1), t
    assert pair(r"$3 \times 6$ gives $18 in total", "18", "gsm8k") == (1, 1)
    assert pair(r"$3 + 15 = 18$", "18", "gsm8k") == (1, 1)


def test_math_answer_line_in_bold():
    from opdgrid.tasks import mc_scoring as v1, mc_scoring_v2 as v2
    for line in ("#### **5**", "**#### $5$**", "#### **Answer:** 5", "#### __5__.", r"#### **\boxed{5}**"):
        got = v2.score_math("So \\boxed{5}.\n" + line, "5", "algebra")
        assert (got["strict"], got["lenient"]) == (1, 1), line
    old = v1.score_math("So \\boxed{5}.\n#### **5**", "5", "algebra")
    assert (old["strict"], old["lenient"]) == (0, 0)
    assert v2.score_math("#### **6**", "5", "algebra")["lenient"] == 0
    assert v2.score_math("#### **5**", "5", "gsm8k")["strict"] == v1.score_math("#### **5**", "5", "gsm8k")["strict"] == 0


def _mgsm(text, gold):
    from opdgrid.tasks import mgsm_scoring as v1, mgsm_scoring_v2 as v2
    return tuple((s["strict"], s["lenient_norm"]) for s in (m.score(text, gold) for m in (v1, v2)))


def test_mgsm_indian_digit_grouping():
    assert _mgsm("#### 1,14,200", "114200") == _mgsm("#### ১,১৪,২০০", "114200") == ((0, 0), (1, 1))
    assert _mgsm("মোট 5 জন, 12,34,567", "1234567") == ((0, 0), (0, 1))
    for text, gold in (("#### 1,000", "1000"), ("#### 1.000,5", "1000.5"), ("#### 3,5", "3.5")):
        assert _mgsm(text, gold) == ((1, 1), (1, 1)), text
    assert _mgsm("7 of 10,20,30", "7") == ((0, 1), (0, 1))      # a list is not a number


def test_mgsm_unit_exponents_and_latex_separators():
    assert _mgsm("#### 50 m²", "50") == ((1, 0), (1, 1))
    assert _mgsm("Total: 1{,}000", "1000") == ((0, 0), (0, 1))
    for text, gold in (("面積は50㎡", "50"), (r"Area $50\text{ m}^2$", "50"), ("50 m^{2}", "50"), (r"$1\,000$", "1000")):
        assert _mgsm(text, gold)[1] == (0, 1), text
    assert _mgsm("2^3 = 8", "8")[1] == (0, 1) and _mgsm("#### 50 m²", "2") == ((0, 1), (0, 0))


@pytest.mark.parametrize("runner", ["runner", "pytest"])
def test_code_passes_only_after_its_last_test(runner):
    from opdgrid.tasks import codeexec as v1, codeexec_v2 as v2
    tests = {"kind": "assert", "asserts": ["assert add(1, 2) == 3"]}
    human = {"kind": "humaneval", "test": "def check(f):\n    assert f(1, 2) == 3", "entry_point": "add"}
    kod = {"kind": "pytest", "test": "from solution import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"}
    settings = {"runner": runner, "timeout": 20.0, "workers": 4}
    old, new = v1.Executor(settings), v2.Executor(settings)
    run = lambda code, t: (old.run(code, t)["passed"], new.run(code, t)["passed"])    # noqa: E731
    for t in (tests, human):
        assert run(WRONG_THEN_EXIT, t) == (1, 0) and run(RIGHT_THEN_INPUT, t) == (0, 1)
    hard = "import os\n\ndef add(a, b):\n    return 0\n\nos._exit(0)\n"
    right = "from dataclasses import dataclass\n\n@dataclass\nclass P:\n    x: int = 1\n\ndef add(a, b):\n    return a + b\n"
    for t in (tests, human, kod):
        assert run(hard, t) == (1, 0) and run(right, t) == (1, 1)
        assert run("def add(a, b):\n    return 0\n", t) == (0, 0)
    assert v2.may_differ(WRONG_THEN_EXIT) and v2.may_differ(hard) and not v2.may_differ(right)
    assert not v2.may_differ("def add(")


def test_math_code_study_has_the_same_registered_scorers():
    """mathcode/src/mcopd and src/mlopd keep their registered copies; the corrected scorers here serve all three."""
    code = lambda p: (ROOT / p).read_text().replace("from .util", "from ..util")    # noqa: E731
    assert code("mathcode/src/mcopd/scoring.py") == code("src/opdgrid/tasks/mc_scoring.py")
    assert code("mathcode/src/mcopd/codeexec.py") == code("src/opdgrid/tasks/codeexec.py")
    assert code("src/mlopd/scoring.py") == code("src/opdgrid/tasks/mgsm_scoring.py")


# ================================================================ second scoring
def _fake_grid(root):
    """A finished v4 comparison (1.7B, 4 seeds, 3 units) on the first items of the real evaluation sets. The reverse-KL
    arm answers rightly in the forms version 1 misreads; RL answers plainly and misses one item of four."""
    from opdgrid.grid import Context, build_queue, load_config
    from opdgrid.records import response_rows, summarize_eval, write_rows
    from opdgrid.util import sha256_file, write_json
    s, t = "Qwen/Qwen3-1.7B", "Qwen/Qwen3-30B-A3B"
    over = {"paths": {"runs": str(root / "runs")},
            "grid": {"students": [s], "teachers": [t], "units": ["mgsm-bn", "algebra", "mbpp"], "t_en": None},
            "code": {"workers": 8},
            "v4": {"cells": [[s, t]], "objective": {"arms": ["rkl_sample", "rkl_full"]}}}
    config = root / "config.json"
    config.write_text(json.dumps(over))
    ctx = Context(load_config(str(config)), root=str(ROOT))
    group = lambda n: f"{n}" if n < 1000 else f"{n:,}"    # noqa: E731

    def answer(p, arm, k):
        right = arm.startswith("opd") or k % 4
        if p["unit"] == "mgsm-bn":
            gold = str(p["gold"])
            return f"উত্তর {gold} m²" if arm.startswith("opd") else f"উত্তর\n#### {gold if right else 10 ** 7}"
        if p["unit"] == "algebra":
            return f"#### **{p['gold']}**" if arm.startswith("opd") else f"#### {p['gold'] if right else 'none'}"
        code = p["solution"] + ("\n\nif __name__ == '__main__':\n    n = int(input())\n" if arm.startswith("opd") else "")
        return f"```python\n{code if right else 'x = 1'}\n```"
    n = 0
    for task in build_queue(ctx):
        out = ctx.dir(task)
        if task["kind"] == "train":
            write_json(out / "COMPLETE.json", {"adapter": "a", "records": {}, "updates": 1, "train_seconds": 1.})
        if task["kind"] != "eval":
            continue
        problems = ctx.dataset.eval_problems(task["params"]["unit"], limit=8)[:4]
        texts = [answer(p, task["id"], k + n) for k, p in enumerate(problems)]
        n += 1
        rows = response_rows(texts, problems, response_ids=[[0]] * 4, truncated=[False] * 4, executor=ctx.executor,
                             extras=[{"sample": 0}] * 4)
        write_rows(out / "eval.rows.jsonl.gz", rows)
        c = summarize_eval(rows)
        write_json(out / "COMPLETE.json", {"acc": c["combined"]["acc"], "strict_acc": c["combined"]["strict_acc"], **c,
                                           "samples": 1, "rows_sha256": sha256_file(out / "eval.rows.jsonl.gz")})
    return config, ctx


def _hashes(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*"))
            if p.is_file() and "rescore-v2" not in str(p)}


def test_second_scoring_of_saved_responses(tmp_path, capsys):
    from opdgrid import cli, rescore
    from opdgrid.analysis import write_analysis
    from opdgrid.v4 import write_v4
    config, ctx = _fake_grid(tmp_path)
    write_analysis(ctx)
    _, registered = write_v4(ctx)
    before = _hashes(tmp_path / "runs")
    study = rescore.Study("grid", str(config), str(ROOT))
    # nothing scored again yet: every test waits, none is a changed verdict
    first = rescore.compare(study)
    assert first["scored"] == 0 and first["tests"] == {}
    # a run cut by its time limit continues with the files that are missing
    left = rescore.run(study, workers=2, minutes=0, log=lambda m: None)
    files = [p for _, paths in study.evaluations() for p in paths]
    assert 0 < left < len(files)
    part = rescore.compare(rescore.Study("grid", str(config), str(ROOT)))
    assert not any(t["flip"] for rows in part["tests"].values() for t in rows)
    done = {p: p.stat().st_mtime_ns for p in study.store.rglob("eval.json")}
    assert rescore.run(study, workers=4, log=lambda m: None) == 0
    assert all(p.stat().st_mtime_ns == t for p, t in done.items())
    rescore.main(["--config", str(config), "--root", str(ROOT), "compare"])
    text = capsys.readouterr().out
    result = json.loads((ctx.runs / "analysis" / "rescore-v2.json").read_text())
    assert result["scored"] == result["files"] == len(files) and not result["not_reproduced"], result["errors"]
    tests = {t["test"]: t for t in result["tests"]["v4"]}
    r2 = tests["acc/primary/R2"]
    old = registered["acc"]["primary"]["R2"]
    assert r2["registered_verdict"] == old["verdict"] and r2["registered_estimate"] == old["estimate"]
    assert old["verdict"] == "not supported" and r2["corrected_verdict"] == "supported" and r2["flip"], r2
    assert "FLIP v4 acc/primary/R2" in text and "opd/T-def+rkl_sample" in text
    table = {(r["method"], r["unit"]): r for r in result["accuracy"]}
    for unit in ("mgsm-bn", "algebra", "mbpp"):
        r = table[("opd/T-def+rkl_sample", unit)]
        assert r["acc_registered"] < 50 and r["acc_corrected"] == 100, (unit, r)
        assert table[("rl", unit)]["acc_registered"] == table[("rl", unit)]["acc_corrected"] == 75
    assert _hashes(tmp_path / "runs") == before          # nothing registered was written
    # the status screen counts it, below the title and above the box
    cli.main(["--config", str(config), "--root", str(ROOT), "queue", "status"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert f"{len(files)} of {len(files)} evaluation files" in lines[1] and lines[-1].startswith("┃")


@pytest.mark.parametrize("name, root", [("mlopd", ROOT), ("mcopd", ROOT / "mathcode")])
def test_second_scoring_of_the_two_earlier_studies(name, root, tmp_path, monkeypatch):
    import importlib
    from opdgrid import rescore
    from opdgrid.util import write_json
    monkeypatch.syspath_prepend(str(root / "src"))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"paths": {"runs": str(tmp_path / "runs")}, "code": {"workers": 2}}))
    study = rescore.Study(name, str(config), str(root))
    # evaluations as the queue names them, on two items; one task per unit or language
    experiment, records = study.module, study.records
    units = ["bn", "de"] if name == "mlopd" else ["algebra", "mbpp"]
    tasks = [{"pair": "main", "id": f"g/{m}-{u}-s1/eval-{u}", "kind": "eval", "params": {"set": u, "lang": u}}
             for u in units for m in ("opd", "rl")]
    monkeypatch.setattr(experiment, "build_queue", lambda ctx: tasks)
    for t in tasks:
        u = t["params"]["set"]
        problems, forms, opd = study.ctx.dataset.eval_problems(u)[:2], [], "opd" in t["id"]
        for p in problems:
            if name == "mlopd":
                forms.append(f"{p['gold']} m²" if opd else str(p["gold"]))
            elif u == "algebra":
                forms.append(f"#### **{p['gold']}**" if opd else f"#### {p['gold']}")
            else:
                forms.append(f"```python\n{p['solution']}\n" + ("if __name__ == '__main__':\n    input()\n" if opd else "")
                             + "```")
        if name == "mlopd":
            class Any:
                def predict(self, text):
                    return "de"
            rows = [records.response_row(x, p, response_ids=[0], truncated=False, identifier=Any(), extra={"sample": 0})
                    for x, p in zip(forms, problems)]
        else:
            rows = records.response_rows(forms, problems, response_ids=[[0]] * 2, truncated=[False] * 2,
                                         executor=study.ctx.executor)
        out = study.ctx.dir(t)
        records.write_rows(out / "eval.rows.jsonl.gz", rows)
        c = records.summarize_eval(rows)
        assert c["combined"]["acc"] == (0 if opd else 1), t["id"]
        write_json(out / "COMPLETE.json", {"acc": c["combined"]["acc"], **c, "rows": str(out / "eval.rows.jsonl.gz")})
    write_json(study.runs / "analysis" / "verdicts.json", {"status": "stage 0 not finished"})
    for path in [p for _, paths in study.evaluations() for p in paths]:
        rescore.rescore_file(study, path, rescore_executor())
    result = rescore.compare(study)
    assert result["scored"] == 4 and not result["errors"] and not result["not_reproduced"]
    assert {r["acc_corrected"] for r in result["accuracy"]} == {100.}
    view, _ = rescore.corrected_view(study)
    assert view.complete("main", tasks[0]["id"])["combined"]["acc"] == 1
    with rescore.corrected_rows(study):
        read = importlib.import_module(f"{name}.analysis").read_rows
        assert all(r["lenient_norm" if name == "mlopd" else "lenient"] == 1
                   for r in read(study.ctx.complete("main", tasks[0]["id"])["rows"]))


def rescore_executor():
    from opdgrid.tasks.codeexec_v2 import Executor
    return Executor({"workers": 2})


# ================================================================ lease of a frozen worker
def test_frozen_worker_does_not_write_over_a_finished_task(tmp_path):
    """A is silent for longer than `stale`; B takes the task, finishes it and gives the lease back; A comes back."""
    from opdgrid import grid
    from opdgrid.lease import LeaseLost, Leases
    t = {"pair": "grid", "id": "gate/x", "kind": "gate", "block": "b", "deps": [], "gpus": 1, "hours": 0., "params": {}}
    a, b = (Leases(tmp_path, worker=f"n{k}:gpu0:pid1", beat=60., stale=5.) for k in (1, 2))
    mine = a.acquire(t)
    os.utime(mine.path / "owner.json", (1, 1))
    other = b.acquire(t)
    assert other is not None and not other.lost
    ctx = grid.Context(grid.load_config(overrides={"paths": {"runs": "."}, "queue": {"min_free_gb": 0}}), root=tmp_path)
    (ctx.dir(t)).mkdir(parents=True)
    (ctx.dir(t) / "COMPLETE.json").write_text('{"by": "B"}')
    other.release()
    mine._write()                                   # the first heartbeat after the pause
    assert mine.lost
    ctx.lease = mine
    real, grid.run_gate = grid.run_gate, lambda ctx, t, out: {"by": "A"}
    try:
        with pytest.raises(LeaseLost):
            grid.execute(ctx, t)
        # the pause ends between two heartbeats: the check before the write finds it
        ctx.lease = a.acquire(t)
        with pytest.raises(LeaseLost):
            grid.execute(ctx, t)
    finally:
        grid.run_gate = real
    assert json.loads((ctx.dir(t) / "COMPLETE.json").read_text()) == {"by": "B"}
    ctx.lease.release()
    # a lease another worker has just taken over is not removed by the old owner
    c = a.acquire(t)
    os.utime(c.path / "owner.json", (1, 1))
    d = b.acquire(t)
    c.release()
    assert d.path.exists() and not d.check()
    d.release()


def test_lost_lease_is_not_a_failure_and_the_worker_goes_on(tmp_path, monkeypatch):
    from opdgrid import grid
    from opdgrid.lease import LeaseLost, Leases
    tasks = [{"pair": "grid", "id": f"gate/{k}", "kind": "gate", "block": "b", "deps": [], "gpus": 1, "hours": 0.,
              "params": {}} for k in (1, 2)]
    ctx = grid.Context(grid.load_config(overrides={"paths": {"runs": "runs"}}), root=tmp_path)
    monkeypatch.setattr(grid, "build_queue", lambda ctx: tasks)

    def execute(ctx, t):
        ctx.dir(t).mkdir(parents=True, exist_ok=True)
        (ctx.dir(t) / "COMPLETE.json").write_text('{"passed": true}')
        if t is tasks[0]:
            raise LeaseLost("taken over")
    monkeypatch.setattr(grid, "execute", execute)
    leases, lines = Leases(ctx.runs, worker="n:gpu0:pid1"), []
    assert grid.run_queue(ctx, leases=leases, log=lines.append) == 1
    assert not leases.failed_list() and any(x.startswith("LOST") for x in lines)


# ================================================================ run.sh and the terminal
WORKER = '''import os, sys, time
marks = os.environ["MARKS"]
open(f"{marks}/started-{os.getpid()}", "w").close()
for k in range(12):
    print("step", k, flush=True)
    time.sleep(0.5)
print("done  task", flush=True)
open(f"{marks}/finished-{os.getpid()}", "w").close()
'''
PYTHON = '''#!/usr/bin/env bash
case "$*" in
  *"queue worker"*) exec {python} {here}/worker.py "$@" ;;
  *) exit 0 ;;
esac
'''


def _start_run_sh(tmp_path, log):
    env = {**os.environ, "OPD_WORK": str(tmp_path / "work"), "OPD_ALLOW_ANY_WORK": "1", "GPUS": "0", "OPD_USER": "x",
           "GROUP_VOLUME": str(tmp_path), "OPD_PYTHON": str(tmp_path / "python"), "MARKS": str(tmp_path / "marks")}
    for name in ("MCOPD_CODE_PYTHONPATH", "PYTHONPATH"):
        env.pop(name, None)
    # its own process group and an output pipe that is closed with it, as a terminal does
    return subprocess.Popen(["bash", str(tmp_path / "repo" / "scripts" / "run.sh")], env=env, start_new_session=True,
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def _until(check, seconds=40):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(0.1)
    return False


def test_worker_outlives_the_terminal_and_is_followed_by_the_next_start(tmp_path):
    for name in ("scripts", "configs"):
        shutil.copytree(ROOT / name, tmp_path / "repo" / name)
    (tmp_path / "worker.py").write_text(WORKER)
    (tmp_path / "python").write_text(PYTHON.format(python=sys.executable, here=tmp_path))
    (tmp_path / "python").chmod(0o755)
    (tmp_path / "marks").mkdir()
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / ".setup.done").write_text("done")
    marks = lambda kind: sorted(p.name.split("-")[1] for p in (tmp_path / "marks").glob(f"{kind}-*"))    # noqa: E731
    with open(tmp_path / "one.log", "w") as log:
        run = _start_run_sh(tmp_path, log)
        assert _until(lambda: marks("started")), (tmp_path / "one.log").read_text()
        assert _until(lambda: "step 1" in (tmp_path / "one.log").read_text())        # the screen follows the worker
        os.killpg(run.pid, signal.SIGHUP)                                              # the terminal is closed
        run.wait(20)
    assert not marks("finished")
    with open(tmp_path / "two.log", "w") as log:
        again = _start_run_sh(tmp_path, log)
        assert again.wait(60) is not None
    text = (tmp_path / "two.log").read_text()
    assert marks("finished") == marks("started") and len(marks("started")) == 1, text      # one worker, to its end
    assert "is still running; following it" in text and "done  task" in text
    assert "done  task" in next((tmp_path / "work" / "logs").glob("queue-*-gpu0.log")).read_text()


def test_worker_of_an_older_queue_is_replaced_after_git_pull(tmp_path):
    """The terminal was closed, then `git pull` added a design and run.sh is started again: a worker that was started
    with the old config list does not know the new tasks, so it is stopped and the GPU gets a new worker."""
    for name in ("scripts", "configs"):
        shutil.copytree(ROOT / name, tmp_path / "repo" / name)
    script = tmp_path / "repo" / "scripts" / "grid" / "run.sh"
    new = script.read_text()
    old = "".join(x for x in new.splitlines(True) if not x.startswith("CONFIG=$CONFIG,configs/v19.json"))
    assert old != new
    script.write_text(old)
    (tmp_path / "worker.py").write_text(WORKER.replace("range(12)", "range(400 if 'v19' not in ' '.join(sys.argv) else 2)"))
    (tmp_path / "python").write_text(PYTHON.format(python=sys.executable, here=tmp_path))
    (tmp_path / "python").chmod(0o755)
    (tmp_path / "marks").mkdir()
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / ".setup.done").write_text("done")
    marks = lambda kind: {p.name.split("-")[1] for p in (tmp_path / "marks").glob(f"{kind}-*")}    # noqa: E731
    first = set()
    try:
        with open(tmp_path / "one.log", "w") as log:
            run = _start_run_sh(tmp_path, log)
            assert _until(lambda: marks("started")), (tmp_path / "one.log").read_text()
            first = marks("started")
            time.sleep(1)
            os.killpg(run.pid, signal.SIGHUP)
            run.wait(20)
        script.write_text(new)
        with open(tmp_path / "two.log", "w") as log:
            again = _start_run_sh(tmp_path, log)
            try:
                again.wait(30)
            except subprocess.TimeoutExpired:
                again.send_signal(signal.SIGTERM)
                again.wait(20)
                raise AssertionError((tmp_path / "two.log").read_text())
        text = (tmp_path / "two.log").read_text()
        assert marks("finished") == marks("started") - first and len(marks("finished")) == 1, text
        assert "older queue" in text and not Path(f"/proc/{min(first)}").exists()
    finally:
        for pid in first:
            if Path(f"/proc/{pid}").exists():
                os.kill(int(pid), signal.SIGKILL)


def test_ctrl_c_still_stops_the_workers(tmp_path):
    for name in ("scripts", "configs"):
        shutil.copytree(ROOT / name, tmp_path / "repo" / name)
    (tmp_path / "worker.py").write_text(WORKER.replace("range(12)", "range(200)"))
    (tmp_path / "python").write_text(PYTHON.format(python=sys.executable, here=tmp_path))
    (tmp_path / "python").chmod(0o755)
    (tmp_path / "marks").mkdir()
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / ".setup.done").write_text("done")
    with open(tmp_path / "one.log", "w") as log:
        run = _start_run_sh(tmp_path, log)
        assert _until(lambda: list((tmp_path / "marks").glob("started-*")))
        time.sleep(4)
        run.send_signal(signal.SIGTERM)
        assert run.wait(20) == 130
    pid = next((tmp_path / "marks").glob("started-*")).name.split("-")[1]
    assert _until(lambda: not Path(f"/proc/{pid}").exists(), 10)
