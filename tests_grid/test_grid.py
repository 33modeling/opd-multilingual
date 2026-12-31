from __future__ import annotations

import math
import random

import pytest


def test_units_domains_and_sizes():
    from opdgrid.util import domain_of, length_group, model_size
    assert domain_of("mgsm-de") == "mgsm" and domain_of("algebra") == "math" and domain_of("kc-algorithm") == "code"
    assert length_group("gsm8k") == "gsm8k" and length_group("mgsm-ja") == "mgsm"
    assert [model_size(x) for x in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-14B", "Qwen/Qwen3-30B-A3B")] == [0.6, 14., 30.]


def test_default_grid_cells_and_gpus():
    from opdgrid.grid import gpus_for, load_config, opd_cells, tag
    cfg = load_config()
    cells = opd_cells(cfg)
    t_def = [(tag(s), tag(t)) for s, t, c, _ in cells if c == "T-def"]
    assert len(t_def) == 15 and all(float(t.split("b")[0]) > float(s.split("b")[0]) for s, t in t_def)
    assert sum(c == "T-en" for _, _, c, _ in cells) == 5
    assert gpus_for(cfg, "Qwen/Qwen3-1.7B", "Qwen/Qwen3-30B-A3B") == 1
    assert gpus_for(cfg, "Qwen/Qwen3-14B", "Qwen/Qwen3-30B-A3B") == 2
    assert gpus_for(cfg, "Qwen/Qwen3-8B", "Qwen/Qwen3-14B") == 1
    assert gpus_for(cfg, "Qwen/Qwen3-14B") == 1


def test_prompts_t_def_is_student_prompt_and_t_en_is_mgsm_only():
    from opdgrid.tasks import student_messages, teacher_messages
    mgsm = {"unit": "mgsm-de", "question": "Frage?"}
    math_problem = {"unit": "gsm8k", "question": "Q?", "set": None}
    assert teacher_messages(mgsm, "T-def") == student_messages(mgsm)
    assert teacher_messages(math_problem, "T-def") == student_messages(math_problem)
    assert teacher_messages(mgsm, "T-en")[0]["role"] == "system"
    with pytest.raises(ValueError):
        teacher_messages(math_problem, "T-en")


def test_scoring_dispatch(grid_env):
    from opdgrid.tasks import LazyIdentifier, score_responses
    problems = [{"id": "a", "unit": "mgsm-ru", "gold": "7", "question": "?"},
                {"id": "b", "unit": "gsm8k", "gold": "7", "question": "?", "set": None},
                {"id": "c", "unit": "mbpp", "set": None, "tests": {"kind": "assert", "setup": "",
                                                                   "asserts": ["assert f() == 1"]}}]
    texts = ["Итак 3 + 4 = 7\n#### 7", "3 + 4 = 7\n#### 7", "```python\ndef f():\n    return 1\n```"]
    scores = score_responses(texts, problems, identifier=LazyIdentifier({"backend": "stub"}))
    assert [s["strict"] for s in scores] == [1, 1, 1] and [s["lenient"] for s in scores] == [1, 1, 1]
    assert scores[0]["c"] == 0  # Russian reasoning for a Russian question
    english = score_responses(["So 3 + 4 = 7\n#### 7"], problems[:1], identifier=LazyIdentifier({"backend": "stub"}))
    assert english[0]["c"] == 1 and english[0]["lenient"] == 1


def test_next_task_respects_gpu_count(tmp_path):
    from opdgrid.grid import Context, load_config, next_task, task
    ctx = Context(load_config(overrides={"paths": {"runs": str(tmp_path)}}))
    tasks = [task("a", "x", "eval", gpus=1), task("b", "x", "train", gpus=2)]
    assert next_task(ctx, tasks, gpus=1)["id"] == "a"
    assert next_task(ctx, tasks, gpus=2)["id"] == "b"
    assert next_task(ctx, tasks[1:], gpus=1) is None


def test_mixed_model_recovers_slopes():
    from opdgrid.stats import mixed_model
    rng = random.Random(0)
    y, x1, x2, a, b = [], [], [], [], []
    unit_effect = {u: rng.gauss(0, 2) for u in range(6)}
    seed_effect = {s: rng.gauss(0, 1) for s in range(4)}
    for u in range(6):
        for s in range(4):
            for k in range(5):
                v1, v2 = math.log(0.6 * (k + 1)), rng.random()
                y.append(1.5 * v1 - 2.0 * v2 + unit_effect[u] + seed_effect[s] + rng.gauss(0, 0.3))
                x1.append(v1), x2.append(v2), a.append(u), b.append(s)
    fit = mixed_model(y, {"x1": x1, "x2": x2}, a, b)
    assert abs(fit["effects"]["x1"]["beta"] - 1.5) < 0.15 and abs(fit["effects"]["x2"]["beta"] + 2.0) < 0.3
    assert fit["effects"]["x1"]["p_two_sided_normal"] < 1e-6


def test_queue_end_to_end_equal_budget_and_analysis(grid_env, grid_overrides, tmp_path):
    from opdgrid.analysis import write_analysis
    from opdgrid.grid import Context, build_queue, load_config, run_queue
    from opdgrid.util import read_json
    cfg = load_config(overrides=grid_overrides(grid_env, tmp_path / "runs"))
    ctx = Context(cfg, root=tmp_path)
    tasks = build_queue(ctx)
    kinds = {t["kind"] for t in tasks}
    assert kinds == {"teacher_targets", "train", "eval"}
    finished = run_queue(ctx, log=lambda m: None)
    assert finished == len(tasks)
    assert all(ctx.done(t) for t in tasks)
    from opdgrid import gpu_time
    spent = gpu_time.read(ctx.runs / "queue-logs")
    assert len(spent) == len(tasks) and all(abs(sum(r["parts"].values()) - r["hours"] * 3600) < 1 for r in spent if r.get("parts"))
    made = {part for r in spent if r["kind"] == "train" for part in r.get("parts", {})}
    assert {"load", "train", "generate"} <= made and any(r.get("tokens") for r in spent), made
    assert any(" train " in line and "generate" in line for line in gpu_time.table(spent))
    assert run_queue(Context(cfg, root=tmp_path), log=lambda m: None) == 0  # resumable: nothing left
    for t in tasks:
        if t["kind"] != "train" or t["block"] == "handoff":
            continue
        c = ctx.complete(t["id"])
        if t["params"]["plan"] == "opd":
            assert c["responses"] == 8 and c["updates"] == 4
        else:
            assert c["responses"] <= 8 and 1 <= c["updates"] <= 4
    handoff = ctx.complete("handoff/0.6b/s1")
    plan = read_json(ctx.runs / "grid" / "handoff/0.6b/s1" / "plan.json")
    assert handoff["updates"] == 2 and set(plan["composition"]) == {"mgsm-en", "mgsm-ru", "gsm8k", "mbpp"}
    passk = ctx.complete("rl/0.6b/gsm8k/s1/passk")
    assert passk["samples"] == 4 and "lenient_pass@4" in passk["combined"]
    _, result = write_analysis(ctx)
    assert len(result["cells"]) == 5 and all(c["pairs"] == 8 or c["condition"] == "T-en" for c in result["cells"])
    for key in ("Q1", "Q2", "Q3"):
        assert result[key]["status"] in ("fitted", "insufficient"), (key, result[key])
    assert result["Q1"]["status"] == "fitted" and result["Q3"]["status"] == "fitted"
    assert set(result["records"]) >= {"opd/0.6b", "rl/0.6b", "opd/1.7b", "rl/1.7b"}
    from opdgrid.diagnose import report, write_diagnosis
    path, diag = write_diagnosis(ctx, workers=2)
    assert path.exists() and diag["runs"] > 0
    assert any(k.startswith("OPD T-def | ") for k in diag["method_student"]) and "RL | 0.6b" in diag["method_student"]
    assert any(k.startswith("OPD T-def | ") for k in diag["by_unit"]) and diag["train_opd_by_unit"]
    text = report(diag)
    print(text)
    assert "1. method x student" in text and "5. across" in text
    assert any(v["rollout_trunc"] is not None for v in diag["train_opd_by_unit"].values())
    assert any(v["kl_share"] for v in diag["train_opd_by_unit"].values())


def test_status_screen_v8_layout(grid_env, grid_overrides, tmp_path):
    import json, os, shutil, time
    from opdgrid.grid import Context, build_queue, format_status, load_config, run_queue, status
    from opdgrid.lease import Leases
    cfg = load_config(overrides=grid_overrides(grid_env, tmp_path / "runs"))
    ctx = Context(cfg, root=tmp_path)
    leases = Leases(ctx.runs)
    tasks = {t["id"]: t for t in build_queue(ctx)}
    short = format_status(status(ctx, leases), gpus=[], host="here", width=140)
    screen = format_status(status(ctx, leases), gpus=[], host="here", width=140, full=True)
    assert "no worker has started yet" in screen and "not finished %d of %d" % (len(tasks), len(tasks)) in screen
    n = f"{len(tasks):,}"
    for text in (screen,):   # --full: title first, summary box as the last two lines
        lines = text.splitlines()
        assert lines[0].startswith("opd-multilingual-acl2027/grid status · code ") and lines[0].endswith("KST")
        assert lines[-2] == f"┃ LEFT {n} of {n}   RUNNING 0   DONE 0   FAILED 0   WAITING {n}", lines[-2]
        assert lines[-1] == "┃ no node is working · start: bash scripts/run.sh", lines[-1]
        above = [x for x in lines[:-2] if not x.startswith("┃ ANSWER ")]
        assert above[-1].startswith(" total ") and "┃ ANSWER nodes 0 allocated (no node is on)" in lines
    assert "no worker has started yet" not in short and len(short.splitlines()) <= 30
    assert short.splitlines()[1] == "counts: one = one experiment run" and short.splitlines()[0].startswith("opd-multilingual status · code ")
    assert "screen counts disagree" not in screen
    run_queue(ctx, log=lambda m: None, leases=leases, max_tasks=12)
    # node-b: a 2-GPU worker running a task with progress; node-c: a lease silent for an hour; one STOPPED task
    ready = [t for t in tasks.values() if not ctx.done(t) and all(ctx.complete(d) for d in t["deps"])]
    other = Leases(ctx.runs, worker="node-b:gpu0,1:pid7")
    other.beat_worker("running", gpus=2)
    lease = other.acquire(ready[0])
    ctx.dir(ready[0]).mkdir(parents=True, exist_ok=True)
    (ctx.dir(ready[0]) / "progress.json").write_text(json.dumps({"stage": "train", "done": 3, "total": 4,
                                                                 "responses": 24, "budget": 32, "time": time.time()}))
    dead = Leases(ctx.runs, worker="node-c:gpu3:pid9").acquire(ready[1])
    dead._stop.set()
    old = time.time() - 3600
    os.utime(dead.path / "owner.json", (old, old))
    for _ in range(2):
        leases.record_failure(ready[2], RuntimeError("CUDA out of memory"))
    leases.beat_worker("idle", gpus=1, reason="waiting for work: 3 wait for an earlier step")
    model = status(ctx, leases)
    screen = format_status(model, gpus=[("0", 0, 0)], host="here", width=160, full=True)
    short = format_status(model, gpus=[("0", 0, 0)], host="here", width=160)
    lease.release()
    other.beat_worker("stopped")
    leases.beat_worker("stopped")
    states = {r["id"]: r["state"] for r in model["records"]}
    assert states[ready[0]["id"]] == "running" and states[ready[1]["id"]] == "retrying"
    # summary box: FAILED = STOPPED + restarting (1 + 1), WAITING = can start + waiting; total row = box
    from opdgrid import statusbox as sb
    from opdgrid.status import box_counts, stage_rows
    done = sum(v == "done" for v in states.values())
    box = screen.splitlines()[-2]
    assert len(short.splitlines()) <= 30
    assert "STOPPED · RuntimeError: CUDA out of memory" in short and "preparation (shared tasks" in short
    assert "update 3 of 4" not in short and " health" not in short
    assert box == (f"┃ LEFT {len(tasks) - done:,} of {len(tasks):,}   RUNNING 1   DONE {done:,}   FAILED 2   "
                   f"WAITING {len(tasks) - done - 3:,}"), box
    c = box_counts(model)
    assert c["left"] == c["running"] + c["failed"] + c["waiting"] and sb.check(c, stage_rows(model)) == []
    total = next(l for l in screen.splitlines() if l.startswith(" total "))
    assert total.split()[1:5] == [f"{done:,}/{len(tasks):,}", "1", f"{len(tasks) - done:,}", "2"], total
    assert "nodes, " in screen.splitlines()[-1] or "node, " in screen.splitlines()[-1]
    assert states[ready[2]["id"]] == "person"
    assert "update 3 of 4, responses 24 of 32" in screen and "CUDA out of memory" in screen
    assert "STOPPED — needs you (1)" in screen and "will restart by itself" in screen
    assert "nodes: 2 live" in screen and "node-b" in screen and "done around" in screen and "KST" in screen
    assert "waiting for an earlier step" in screen and "by student, seed and method" in screen
    assert "screen counts disagree" not in screen, screen
    assert " health" in screen and "disk free" in screen and "failed at least once" in screen
    assert "left" in [l for l in screen.splitlines() if "OPD T-def" in l and "done" in l][0]
    assert model["eta"] is not None and 0 < model["eta"]["low"] <= model["eta"]["high"]
    leases.clear_failures()
    shutil.rmtree(dead.path)
    run_queue(ctx, log=lambda m: None, leases=leases)
    model = status(ctx, leases)
    screen = format_status(model, gpus=[], host="here", width=140, full=True)
    assert all(r["state"] == "done" for r in model["records"])
    assert "not finished 0 of" in screen and "finished" in screen and "screen counts disagree" not in screen
    assert "recently finished" in screen and "interim accuracy" not in screen and "results: bash scripts/run.sh report" in screen
    assert screen.splitlines()[-1].startswith(f"┃ ALL DONE {len(tasks):,} of {len(tasks):,} · last task finished ")
    os.environ["OPDGRID_STATUS_RESULTS"] = "1"   # what run.sh report sets: the interim accuracies stay in the report
    try:
        screen = format_status(model, gpus=[], host="here", width=140, full=True)
    finally:
        del os.environ["OPDGRID_STATUS_RESULTS"]
    assert "interim accuracy" in screen and "0.6b" in screen


def test_primary_tests_full_grid_holm_and_clusters():
    """All three tests fitted on the full default grid (synthetic values): Holm runs, log S uses t with df 3."""
    import math, random
    from opdgrid.analysis import primary_tests
    from opdgrid.grid import Context, load_config, opd_cells
    from opdgrid.util import model_size
    ctx = Context(load_config())
    g = ctx.cfg["grid"]
    rng = random.Random(1)
    values = {}
    for s in g["students"]:
        for u in g["units"]:
            for seed in g["seeds"]:
                values[("rl", s, None, None, u, seed)] = 40 + 5 * math.log(model_size(s)) + rng.gauss(0, 2)
    for s, t, cond, units in opd_cells(ctx.cfg):
        for u in units:
            for seed in g["seeds"]:
                base = values[("rl", s, None, None, u, seed)] - 3 + 2 * math.log(model_size(s))
                values[("opd", s, t, cond, u, seed)] = base + 1.5 * math.log(model_size(t)) - (2 if cond == "T-en" else 0) \
                    + rng.gauss(0, 2)
    out = primary_tests(ctx, values)
    assert all(out[k]["status"] == "fitted" and out[k]["p"] is not None for k in ("Q1", "Q2", "Q3")), out
    assert all("p_holm" in out[k] and out[k]["p_holm"] >= out[k]["p"] for k in ("Q1", "Q2", "Q3"))
    assert out["Q1"]["students"] == 5 and out["Q1"]["p"] >= out["Q1"]["p_normal"]
    assert out["Q1"]["estimate"] > 0 and out["Q2"]["estimate"] > 0


def test_gsm8k_splits_do_not_repeat_mgsm_items(grid_env, grid_overrides, tmp_path):
    from opdgrid.grid import Context, load_config
    ctx = Context(load_config(overrides=grid_overrides(grid_env, tmp_path / "runs")), root=tmp_path)
    d = ctx.dataset
    norm = lambda x: " ".join(str(x).lower().split())  # noqa: E731
    for seed in ctx.cfg["grid"]["seeds"]:
        m, g = d.splits(seed, "mgsm-en"), d.splits(seed, "gsm8k")
        mg = {norm(d.mgsm["items"][x]["english_question"]) for x in m["F"] + m["U"]}
        assert not mg & {norm(d.mc["items"][x]["question"]) for x in g["F"] + g["U"]}


def test_every_module_compiles_and_cli_commands_run(tmp_path, capsys):
    """The CLI is what run.sh calls; the other tests import modules directly and would miss a broken cli.py."""
    import json, py_compile
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "src" / "opdgrid").rglob("*.py")) + sorted((root / "scripts" / "grid").glob("*.py")):
        py_compile.compile(str(path), doraise=True)
    from opdgrid.cli import main
    config = tmp_path / "c.json"
    config.write_text(json.dumps({"paths": {"runs": str(tmp_path / "runs")}}))
    configs = f"{root / 'configs' / 'grid.json'},{config}"
    for argv in (["queue", "status"], ["queue", "status", "--all-nodes"], ["queue", "dry-run"],
                 ["queue", "retry-failed"], ["prompts"]):
        main(["--config", configs, "--root", str(root), *argv])
    out = capsys.readouterr().out
    assert "opd-multilingual-acl2027/grid status" in out and "┃ LEFT 2,576 of 2,576" in out and "2576 tasks" in out and "cleared 0 failure record(s)" in out


def test_waiting_worker_does_not_hang_on_stopped_tasks(grid_env, grid_overrides, tmp_path):
    """A STOPPED task (and everything behind it) must not keep a --wait worker waiting forever."""
    import threading
    from opdgrid.grid import Context, build_queue, load_config, run_queue
    from opdgrid.lease import Leases
    ctx = Context(load_config(overrides=grid_overrides(grid_env, tmp_path / "runs")), root=tmp_path)
    leases = Leases(ctx.runs)
    first = build_queue(ctx)[0]   # a teacher-targets task: its handoff and everything after depend on it
    for _ in range(leases.max_failures):
        leases.record_failure(first, RuntimeError("boom"))
    done = []
    worker = threading.Thread(target=lambda: done.append(run_queue(ctx, log=lambda m: None, leases=leases, wait=True,
                                                                 poll=0.2)), daemon=True)
    worker.start()
    worker.join(timeout=240)
    assert not worker.is_alive(), "worker kept waiting on a STOPPED task"
    assert done and done[0] > 0


def test_one_failing_cell_does_not_stop_the_worker(grid_env, grid_overrides, tmp_path):
    """A teacher that cannot load fails its own tasks only; the worker keeps running everything else."""
    from opdgrid.grid import Context, build_queue, load_config, run_queue
    from opdgrid.lease import Leases
    over = grid_overrides(grid_env, tmp_path / "runs")
    over["grid"]["teachers"] = over["grid"]["teachers"] + [str(tmp_path / "missing" / "Qwen3-4B")]
    ctx = Context(load_config(overrides=over), root=tmp_path)
    leases = Leases(ctx.runs)
    run_queue(ctx, log=lambda m: None, leases=leases, wait=True, poll=0.2)
    tasks = build_queue(ctx)
    left = [t for t in tasks if not ctx.done(t)]
    assert left and all("/4b/" in t["id"] for t in left), [t["id"] for t in left if "/4b/" not in t["id"]][:5]


def test_lease_of_dead_local_process_is_free_at_once(tmp_path):
    import json, socket
    from opdgrid.grid import task
    from opdgrid.lease import Leases, key_of, node_id
    t = task("a", "x", "eval")
    path = tmp_path / ".leases" / key_of(t)
    path.mkdir(parents=True)
    (path / "owner.json").write_text(json.dumps({"worker": f"{socket.gethostname()}:gpu0:pid999999", "task": "a", "pid": 999999,
                                                  "node": node_id(), "start": 1, "asked": True}))
    leases = Leases(tmp_path)
    assert not leases.held(t)
    lease = leases.acquire(t)
    assert lease is not None
    lease.release()
    (path).mkdir()
    (path / "owner.json").write_text(json.dumps({"worker": "other-node:gpu0:pid1", "task": "a"}))
    assert leases.held(t) and leases.acquire(t) is None   # another node's fresh lease is respected


def test_single_gpu_worker_does_not_wait_for_two_gpu_work_nobody_can_run(tmp_path):
    import threading
    from opdgrid.grid import Context, load_config, run_queue, task
    import opdgrid.grid as grid
    ctx = Context(load_config(overrides={"paths": {"runs": str(tmp_path / "runs")}}), root=tmp_path)
    from opdgrid.lease import Leases
    leases = Leases(ctx.runs)
    tasks = [task("big", "opd", "train", gpus=2), task("big/eval", "opd", "eval", deps=["big"])]
    original = grid.build_queue
    grid.build_queue = lambda c: tasks
    try:
        done = []
        worker = threading.Thread(target=lambda: done.append(run_queue(ctx, log=lambda m: None, leases=leases,
                                                                     wait=True, poll=0.2, gpus=1)), daemon=True)
        worker.start()
        worker.join(timeout=30)
        assert not worker.is_alive(), "1-GPU worker waited for 2-GPU work with no 2-GPU worker alive"
    finally:
        grid.build_queue = original


def test_model_download_on_demand_lock_and_stall_restart(tmp_path, monkeypatch):
    """Missing models are downloaded by the task under a shared lock; a held lock is a wait, not a failure; a
    download whose bytes stop growing is killed and started again."""
    import os
    from opdgrid import models
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("OPDGRID_FETCH", "1")
    lock = models.state_dir() / "Qwen--Qwen3-8B.lock"
    lock.mkdir()
    (lock / "owner").write_text("othernode 1\n")
    with pytest.raises(models.ModelWait):
        models.ensure("Qwen/Qwen3-8B")
    (lock / "owner").write_text(f"{models.HOST} 999999999\n")     # no node identity (older code): only its age decides
    with pytest.raises(models.ModelWait):
        models.ensure("Qwen/Qwen3-8B")
    (lock / "owner").write_text(f"{models.HOST} 999999999 {models.node_id()} 1\n")   # dead process here: taken at once
    blob = tmp_path / "hub" / "models--Qwen--Qwen3-8B"
    first = tmp_path / "first"
    stalls = ("import os, sys, time\n"
              f"blob, first = {str(blob)!r}, {str(first)!r}\n"
              "os.makedirs(blob, exist_ok=True)\n"
              "if not os.path.exists(first):\n"
              "    open(first, 'w').close(); time.sleep(60)\n"      # first try: stuck, never grows
              "open(os.path.join(blob, 'w.safetensors'), 'wb').write(b'x' * 100000)\n"
              "print('{\"revision\": \"abc123\"}')\n")
    lines = []
    rev = models.download("Qwen/Qwen3-8B", log=lines.append, stall=0.5, tick=0.2, child_code=stalls)
    assert rev == "abc123" and models.ready("Qwen/Qwen3-8B") == "abc123" and not lock.exists()
    assert any("stuck" in x for x in lines), lines
    assert models.ensure("Qwen/Qwen3-8B") == "abc123"
    with pytest.raises(RuntimeError):
        models.ensure("Qwen/Qwen3-8B", "different")
    assert models.ensure(str(tmp_path / "local" / "Qwen3-4B"), "r0") == "r0"   # local paths are never fetched
    missing = "import sys; print('huggingface_hub.errors.RepositoryNotFoundError: 404'); sys.exit(1)\n"
    with pytest.raises(models.ModelMissing):
        models.download("Qwen/Nope-1B", log=lines.append, tick=0.2, child_code=missing)
    monkeypatch.delenv("OPDGRID_FETCH")
    assert models.ensure("Qwen/Qwen3-14B", "r1") == "r1"                # off outside run.sh


def test_model_being_downloaded_is_a_wait_not_a_failure(grid_env, grid_overrides, tmp_path, monkeypatch):
    """A task whose model is still downloading (on another node) is skipped without a failure record; the worker
    runs every other task meanwhile."""
    from opdgrid import models
    from opdgrid.grid import Context, build_queue, load_config, run_queue
    from opdgrid.lease import Leases
    over = grid_overrides(grid_env, tmp_path / "runs")
    slow = str(tmp_path / "downloading" / "Qwen3-4B")
    over["grid"]["teachers"] = over["grid"]["teachers"] + [slow]
    real = models.ensure

    def ensure(repo, revision=None, **kw):
        if repo == slow:
            raise models.ModelWait(f"{repo} is being downloaded on othernode")
        return real(repo, revision, **kw)
    monkeypatch.setattr(models, "ensure", ensure)
    ctx = Context(load_config(overrides=over), root=tmp_path)
    leases = Leases(ctx.runs)
    lines = []
    run_queue(ctx, log=lines.append, leases=leases, wait=False, poll=0.2)
    left = [t for t in build_queue(ctx) if not ctx.done(t)]
    assert left and all("/4b/" in t["id"] for t in left), [t["id"] for t in left if "/4b/" not in t["id"]][:5]
    assert not any(leases.failed(t) for t in left) and any("WAIT" in x for x in lines)


# ================================================================ design v4
def test_v4_reverse_kl_objectives_match_their_definitions():
    """rkl_full is sum_v p (log p - log q); the expected gradient of the sampled-token loss (x ~ p) equals the
    gradient of rkl_full at that position (Thinking Machines on-policy distillation is an unbiased estimate)."""
    import torch
    from opdgrid.runtime import _logp_kl_chunk, _logp_rkl_chunk
    torch.manual_seed(0)
    V, H = 7, 5
    h = torch.randn(1, H)
    weight = torch.randn(V, H, requires_grad=True)
    logq = torch.randn(1, V).log_softmax(-1)
    _, rkl = _logp_rkl_chunk(h, weight, None, torch.tensor([0]), logq)
    p = (h @ weight.t()).log_softmax(-1)
    manual = (p.exp() * (p - logq)).sum()
    assert torch.allclose(rkl.sum(), manual, atol=1e-6)
    _, fkl = _logp_kl_chunk(h, weight, None, torch.tensor([0]), logq)
    assert torch.allclose(fkl.sum(), (logq.exp() * (logq - p)).sum(), atol=1e-6)
    full_grad, = torch.autograd.grad(rkl.sum(), weight)
    expected = torch.zeros_like(weight)
    for x in range(V):   # exact expectation over the sampled token
        logp = (h @ weight.t()).log_softmax(-1)[0, x]
        estimate = logp.detach() - logq[0, x]
        g, = torch.autograd.grad(estimate * logp, weight)
        expected += logp.detach().exp() * g
    assert torch.allclose(expected, full_grad, atol=1e-5)


def test_v4_frozen_handoff_adapter_under_a_new_adapter_keeps_the_start_policy(grid_env):
    """A rank-32-style adapter on every linear layer over the frozen handoff adapter starts at exactly the handoff
    policy (B = 0) and trains only the new adapter."""
    import torch
    from opdgrid import lora
    from opdgrid.runtime import Runtime
    m = grid_env["models"]["Qwen3-1.7B"]
    settings = {"device": "cpu", "dtype": "float32", "lora": {"targets": ["q_proj", "v_proj"], "rank": 4, "alpha": 8},
                "vocab_chunk": 7, "max_context": 512}
    a = Runtime({"student": m, "teacher": None}, settings, adapter_seed=1, load_teacher=False)
    with torch.no_grad():
        for n, p in lora.adapter_parameters(a.student).items():
            p.add_(torch.randn_like(p) * 0.05)   # a trained handoff adapter
    state = lora.adapter_state(a.student)
    ids = list(range(3, 15))
    ref = a.sequence_logprob(a.student, ids[:6], ids[6:])
    big = dict(settings, lora={"targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                               "rank": 8, "alpha": 8})
    b = Runtime({"student": m, "teacher": None}, big, adapter_seed=2, load_teacher=False,
                frozen={"state": state, "rank": 4, "alpha": 8})
    assert torch.allclose(b.sequence_logprob(b.student, ids[:6], ids[6:]), ref, atol=1e-5)
    names = set(lora.adapter_parameters(b.student))
    assert any(".k_proj.lora_A" in n for n in names) and any(".down_proj.lora_B" in n for n in names)
    assert all(not p.requires_grad for n, p in b.student.named_parameters() if "lora_" not in n)
    assert sum(1 for n, _ in b.student.named_buffers() if n.endswith("frozen_A")) == len(state) // 2


def _v4_overrides(env, runs):
    m = env["models"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[m["Qwen3-1.7B"]], teachers=[m["Qwen3-30B-A3B"]], units=["mgsm-en", "gsm8k"],
                       t_en=None)
    cfg["eval"]["passk"] = None
    cfg["v4"] = {"design": "docs/DESIGN-v4-reverse-kl-2026-11-30.md",
                 "cells": [[m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]]],
                 "objective": {"arms": ["rkl_sample", "rkl_full"]},
                 "capacity": {"arms": ["rkl_sample", "fkl", "rl"], "variant": "+r32",
                              "lora": {"targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                   "down_proj"], "rank": 4, "alpha": 4},
                              "snapshot_responses": [4]},
                 "lr": {"arms": ["rkl_sample", "fkl", "rl"], "values": [3e-4], "students": [m["Qwen3-1.7B"]],
                        "units": ["gsm8k"], "seeds": [1]}}
    return cfg


def _grid_overrides_v4_base(env, runs):
    from conftest import _grid_overrides
    import copy
    return copy.deepcopy(_grid_overrides(env, runs))


def test_v4_queue_end_to_end_controls_arms_curve_and_analysis(grid_env, tmp_path):
    from opdgrid.analysis import collect as v3_collect
    from opdgrid.grid import Context, build_plan, build_queue, format_status, load_config, run_queue, status
    from opdgrid.util import read_json, read_jsonl
    from opdgrid.v4 import report, write_v4
    cfg = load_config(overrides=_v4_overrides(grid_env, tmp_path / "runs"))
    ctx = Context(cfg, root=tmp_path)
    tasks = build_queue(ctx)
    ids = {t["id"] for t in tasks}
    assert "opd/1.7b/30b-a3b/T-def/gsm8k/s1" in ids and "rl/1.7b/gsm8k/s1" in ids   # v3 controls
    assert "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s1" in ids and "opd/1.7b/30b-a3b/T-def+rkl_full/mgsm-en/s2" in ids
    assert "rl+r32/1.7b/gsm8k/s2/eval@4" in ids and "opd/1.7b/30b-a3b/T-def+fkl+r32/mgsm-en/s1/eval@4" in ids
    assert "rl+lr0.0003/1.7b/gsm8k/s1" in ids and "opd/1.7b/30b-a3b/T-def+rkl_sample+lr0.0003/gsm8k/s1" in ids
    assert not any("+lr" in i and "s2" in i for i in ids)
    assert len(ids) == len(tasks)
    assert run_queue(ctx, log=lambda m: None) == len(tasks)
    by = {t["id"]: t for t in tasks}
    v3 = read_json(ctx.runs / "grid" / "opd/1.7b/30b-a3b/T-def/gsm8k/s1" / "plan.json")
    assert "objective" not in v3 and "frozen" not in v3 and v3["lr"] == cfg["train"]["lr"]   # v3 plan unchanged
    rk = read_json(ctx.runs / "grid" / "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s1" / "plan.json")
    assert rk["objective"] == "rkl_sample" and rk["start"] == v3["start"] and rk["steps"] == v3["steps"]
    rows = read_jsonl(ctx.runs / "grid" / "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s1" / "updates.jsonl")
    assert rows[0]["objective"] == "rkl_sample"
    v3rows = read_jsonl(ctx.runs / "grid" / "opd/1.7b/30b-a3b/T-def/gsm8k/s1" / "updates.jsonl")
    assert rows[0]["response_tokens"] == v3rows[0]["response_tokens"]   # same first samples as the v3 control
    cap = ctx.complete("opd/1.7b/30b-a3b/T-def+fkl+r32/mgsm-en/s1")
    plan = read_json(ctx.runs / "grid" / "opd/1.7b/30b-a3b/T-def+fkl+r32/mgsm-en/s1" / "plan.json")
    assert "start" not in plan and plan["frozen"]["task"] == "handoff/1.7b/s1" and plan["lora"]["rank"] == 4
    assert cap["snapshots"]["4"]["responses"] >= 4 and cap["train_seconds"] > 0
    rl = ctx.complete("rl+r32/1.7b/gsm8k/s2")
    assert "4" in rl["snapshots"]
    lr = read_json(ctx.runs / "grid" / "rl+lr0.0003/1.7b/gsm8k/s1" / "plan.json")
    assert lr["lr"] == 3e-4 and "objective" not in lr
    assert build_plan(ctx, by["opd/1.7b/30b-a3b/T-def/gsm8k/s1"]) == v3
    values = v3_collect(ctx)   # v3 analysis ignores the v4 arms (no key collision with the v3 T-def runs)
    assert values[("opd", cfg["grid"]["students"][0], cfg["grid"]["teachers"][0], "T-def", "gsm8k", 1)] == \
        100 * ctx.complete("opd/1.7b/30b-a3b/T-def/gsm8k/s1/eval")["acc"]
    path, result = write_v4(ctx)
    acc = result["acc"]
    assert path.exists() and acc["pairs_expected"] == 4
    for k in ("R1", "R2"):
        assert acc["primary"][k]["n"] == 4 and acc["primary"][k]["complete"], acc["primary"][k]
    assert set(acc["secondary"]) == {"R3", "R4", "R5"} and all(r["n"] == 4 for r in acc["secondary"].values())
    assert set(acc["table"]["1.7b"]) >= {"start", "fkl", "rl", "rkl_sample", "rkl_full", "rkl_sample+r32", "fkl+r32",
                                         "rl+r32", "rkl_sample+r32@4", "rl+r32@4", "rl+lr0.0003"}
    assert acc["lr"]["rl"]["by_lr"]["0.0003"] is not None and acc["curve"]["rl+r32"]["4"] is not None
    assert acc["table"]["1.7b"]["rkl_sample"]["gpu_hours_per_run"] is not None
    text = report(acc)
    print(text)
    assert "R1" in text and "learning curve" in text and "learning-rate" in text
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v4 reverse KL" in screen and "v4 LoRA r32" in screen
    assert "RL+r32" in screen and "RL+lr0.0003" in screen   # v4 RL arms have their own grid columns
    assert "screen counts disagree" not in screen, screen


def _v5_overrides(env, runs):
    m = env["models"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[m["Qwen3-0.6B"], m["Qwen3-1.7B"]], teachers=[m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]],
                       units=["mgsm-en", "gsm8k"], t_en=None)
    cfg["eval"]["passk"] = None
    cfg["v4"] = {"design": "docs/DESIGN-v4-reverse-kl-2026-11-30.md", "cells": [[m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]]],
                 "objective": {"arms": ["rkl_sample"]}}
    cfg["v5"] = {"design": "docs/DESIGN-v5-reverse-kl-all-cells-2026-12-01.md", "arms": ["rkl_sample"], "margin_pp": 1.0,
                 "cells": [[m["Qwen3-0.6B"], m["Qwen3-1.7B"]], [m["Qwen3-0.6B"], m["Qwen3-30B-A3B"]]]}
    return cfg


def test_v5_reverse_kl_in_every_cell_queue_analysis_and_status(grid_env, tmp_path):
    import pytest
    from opdgrid.analysis import collect as v3_collect
    from opdgrid.grid import Context, build_plan, build_queue, format_status, load_config, run_queue, status
    from opdgrid.util import read_json
    from opdgrid.v4 import write_v4
    from opdgrid.v5 import report, write_v5
    cfg = load_config(overrides=_v5_overrides(grid_env, tmp_path / "runs"))
    ctx = Context(cfg, root=tmp_path)
    tasks = build_queue(ctx)
    ids = {t["id"] for t in tasks}
    assert "opd/0.6b/1.7b/T-def+rkl_sample/gsm8k/s1" in ids and "opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-en/s2" in ids
    assert "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s1" in ids and len(ids) == len(tasks)
    assert {t["block"] for t in tasks if "rkl_sample" in t["id"] and t["id"].startswith("opd/0.6b")} == {"v5-objective"}
    assert run_queue(ctx, log=lambda m: None) == len(tasks)
    by = {t["id"]: t for t in tasks}
    v3 = read_json(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def/gsm8k/s1" / "plan.json")
    rk = read_json(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def+rkl_sample/gsm8k/s1" / "plan.json")
    assert rk["objective"] == "rkl_sample" and rk["start"] == v3["start"] and rk["steps"] == v3["steps"]
    assert build_plan(ctx, by["opd/0.6b/1.7b/T-def/gsm8k/s1"]) == v3 and "objective" not in v3
    values = v3_collect(ctx)   # the v3 analysis ignores the v5 arms
    assert values[("opd", cfg["grid"]["students"][0], cfg["grid"]["teachers"][0], "T-def", "gsm8k", 1)] == \
        100 * ctx.complete("opd/0.6b/1.7b/T-def/gsm8k/s1/eval")["acc"]
    _, v4r = write_v4(ctx)   # v4 still sees only its own cell
    assert v4r["acc"]["pairs_expected"] == 4 and v4r["acc"]["primary"]["R1"]["n"] == 4
    path, result = write_v5(ctx)
    acc = result["acc"]
    assert path.exists() and acc["complete"] and acc["pairs"] == acc["pairs_expected"] == 3 * 2 * 2
    assert [(r["student"], r["teacher"], r["new"]) for r in acc["cells"]] == \
        [("0.6b", "1.7b", True), ("0.6b", "30b-a3b", True), ("1.7b", "30b-a3b", False)]
    e1 = acc["tests"]["E1"]
    assert e1["n"] == 8 and e1["p"] == max(e1["p_lower"], e1["p_upper"]) and e1["signflip"]["clusters"] == 4
    assert acc["tests"]["E2"]["status"] == "fitted" and acc["tests"]["E3"]["status"] == "fitted"
    assert all(r["verdict"] for r in acc["tests"].values())
    # D_r of one cell equals rkl_sample - rl from the completion records
    r0 = acc["cells"][0]
    d = [100 * (ctx.complete(f"opd/0.6b/1.7b/T-def+rkl_sample/{u}/s{s}/eval")["acc"] -
                ctx.complete(f"rl/0.6b/{u}/s{s}/eval")["acc"]) for u in ("mgsm-en", "gsm8k") for s in (1, 2)]
    assert r0["D_r"]["mean"] == pytest.approx(sum(d) / 4)
    text = report(acc)
    print(text)
    assert "E1" in text and "0.6b x 1.7b" in text
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v5 rKL cells" in screen and "screen counts disagree" not in screen, screen


def test_v5_tost_and_signflip():
    from opdgrid.v5 import signflip, tost
    t = tost([0.1, -0.2, 0.05, 0.0, 0.15, -0.1, 0.2, -0.05], 1.0)
    assert t["p"] < 0.001 and t["p"] == max(t["p_lower"], t["p_upper"])
    t = tost([2.1, 1.8, 2.3, 1.9, 2.2, 2.0], 1.0)
    assert t["p"] > 0.5                     # clearly outside the margin
    s = signflip([1.0, 1.0, 1.0, 1.0])
    assert s["p"] == 2 / 16 and s["clusters"] == 4


def _v6_overrides(env, runs):
    m = env["models"]
    cfg = _v5_overrides(env, runs)
    cfg["v6"] = {"design": "docs/DESIGN-v6-budget-replication-2026-12-03.md", "margin_pp": 1.0,
                 "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                 "updates": {"arm": "rl", "variant": "+u128", "updates": 4, "rollout_budget": None,
                             "students": [m["Qwen3-0.6B"], m["Qwen3-1.7B"]], "seeds": [1, 2],
                             "plan_responses_factor": 3.2},
                 "replicate": {"seeds": [3], "students": [m["Qwen3-1.7B"]], "arms": ["rkl_sample", "rl"]},
                 "long": {"cells": [[m["Qwen3-0.6B"], m["Qwen3-30B-A3B"]]], "arms": ["rkl_sample", "rl"],
                          "variant": "+b16", "rollout_budget": 16, "updates": 8, "seeds": [1]}}
    return cfg


def test_v6_arms_records_curves_analysis_and_isolation(grid_env, tmp_path):
    import pytest
    from opdgrid.analysis import collect as v3_collect
    from opdgrid.grid import Context, build_plan, build_queue, format_status, load_config, run_queue, status
    from opdgrid.util import read_json, read_jsonl
    from opdgrid.v4 import write_v4
    from opdgrid.v5 import write_v5
    from opdgrid.v6 import check_records, export_records, report, write_v6
    cfg = load_config(overrides=_v6_overrides(grid_env, tmp_path / "runs"))
    ctx = Context(cfg, root=tmp_path)
    tasks = build_queue(ctx)
    ids = {t["id"] for t in tasks}
    by = {t["id"]: t for t in tasks}
    assert len(ids) == len(tasks)
    for i in ("rl+u128/0.6b/gsm8k/s1", "rl+u128/1.7b/mgsm-en/s2/curve", "targets/30b-a3b/gsm8k/s3", "handoff/1.7b/s3",
              "start/1.7b/s3/mgsm-en", "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s3", "rl/1.7b/gsm8k/s3/curve",
              "opd/0.6b/30b-a3b/T-def+rkl_sample+b16/gsm8k/s1/curve", "rl+b16/0.6b/mgsm-en/s1/eval"):
        assert i in ids, i
    assert not any(i.startswith(("handoff/0.6b/s3", "rl/0.6b/gsm8k/s3")) for i in ids)   # replication: >= 1.7B only
    assert all(by[i]["params"].get("snapshot_every") == 2 for i in ids if by[i]["block"].startswith("v6")
               and by[i]["kind"] == "train" and not i.startswith("handoff/"))
    # part of the queue first: unfinished runs are exported as missing, never with values
    run_queue(ctx, max_tasks=40, log=lambda m: None)
    path, rows = export_records(ctx)
    check = check_records(ctx, path)
    assert check["ok"], check["problems"]
    assert check["missing"] > 0 and all(r.get("acc") is None for r in rows if r["status"] == "missing")
    assert run_queue(ctx, log=lambda m: None) == len(tasks) - 40
    # plans: v3 plans unchanged; v6 RL keeps the v3 start, items, order and candidates, only its length changes
    v3 = read_json(ctx.runs / "grid" / "rl/0.6b/gsm8k/s1" / "plan.json")
    u = read_json(ctx.runs / "grid" / "rl+u128/0.6b/gsm8k/s1" / "plan.json")
    assert build_plan(ctx, by["rl/0.6b/gsm8k/s1"]) == v3 and "snapshot_every" not in v3
    assert v3["rollout_budget"] == 8 and u["rollout_budget"] is None and u["snapshot_every"] == 2
    assert u["steps"] == v3["steps"] and u["start"] == v3["start"]
    first_v3 = read_jsonl(ctx.runs / "grid" / "rl/0.6b/gsm8k/s1" / "updates.jsonl")[0]
    first_u = read_jsonl(ctx.runs / "grid" / "rl+u128/0.6b/gsm8k/s1" / "updates.jsonl")[0]
    assert first_u["tries"][0]["response_tokens"] == first_v3["tries"][0]["response_tokens"]   # same first samples
    cu = ctx.complete("rl+u128/0.6b/gsm8k/s1")
    assert cu["updates"] == 4 and cu["rollout_budget"] is None and sorted(cu["update_snapshots"]) == ["2", "4"]
    lo = ctx.complete("opd/0.6b/30b-a3b/T-def+rkl_sample+b16/gsm8k/s1")
    assert lo["updates"] == 8 and lo["responses"] == 16
    rlong = ctx.complete("rl+b16/0.6b/gsm8k/s1")
    assert rlong["responses"] <= 16 and rlong["rollout_budget"] == 16
    rep = read_json(ctx.runs / "grid" / "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s3" / "plan.json")
    assert rep["start"]["task"] == "handoff/1.7b/s3" and rep["objective"] == "rkl_sample"
    curve = ctx.complete("opd/0.6b/30b-a3b/T-def+rkl_sample+b16/gsm8k/s1/curve")
    assert sorted(int(k) for k in curve["points"]) == [0, 2, 4, 6, 8] and "acc" not in curve
    # update 0 = the same start adapter, same evaluation seeds (the rows, not the files: gzip stores the write time)
    from opdgrid.records import read_rows
    c0, r0 = (read_rows(ctx.runs / "grid" / run / "s3" / "curve" / "curve-u0.rows.jsonl.gz")
              for run in ("opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k", "rl/1.7b/gsm8k"))
    assert c0 and c0 == r0
    # records: export and verify; a removed kept adapter is found
    path, rows = export_records(ctx)
    check = check_records(ctx, path)
    assert check["ok"], check["problems"]
    assert check["missing"] == 0 and check["finished"] == check["runs"] == check["curves"]
    tb = [r for r in rows if r["run"] == "rl+u128/0.6b/gsm8k/s1" and r["series"] == "train_batch"]
    he = [r for r in rows if r["run"] == "rl+u128/0.6b/gsm8k/s1" and r["series"] == "heldout_eval"]
    assert [r["update"] for r in tb] == [1, 2, 3, 4] and [r["update"] for r in he] == [0, 2, 4]
    assert all(r["train_first_try_strict_reward"] is not None for r in tb)
    snap = ctx.runs / "grid" / "rl+u128/0.6b/gsm8k/s1" / "adapter@u2.pt"
    moved = snap.with_name("moved.pt")
    snap.rename(moved)
    bad = check_records(ctx, path)
    assert not bad["ok"] and any("adapter at update 2" in p for p in bad["problems"])
    moved.rename(snap)
    # v3, v4 and v5 analyses do not read v6 tasks
    values = v3_collect(ctx)
    assert all(k[5] in (1, 2) for k in values)
    assert values[("rl", cfg["grid"]["students"][0], None, None, "gsm8k", 1)] == \
        100 * ctx.complete("rl/0.6b/gsm8k/s1/eval")["acc"]
    _, v4r = write_v4(ctx)
    assert v4r["acc"]["pairs_expected"] == 4 and not any("u128" in a or "b16" in a for a in v4r["acc"]["table"]["1.7b"])
    _, v5r = write_v5(ctx)
    assert v5r["acc"]["pairs"] == v5r["acc"]["pairs_expected"] == 12
    # v6 analysis
    path, result = write_v6(ctx)
    acc = result["acc"]
    assert path.exists() and acc["complete"] and result["records"]["ok"]
    t = acc["tests"]
    assert (t["H1"]["pairs_expected"], t["H2"]["pairs_expected"], t["H3"]["pairs_expected"],
            t["H4"]["pairs_expected"]) == (2, 2, 12, 8)
    assert t["H1"]["metric"] == "acc" and t["H2"]["metric"] == "strict_acc"
    assert all(r["p_holm"] is not None or r["p"] is None for r in t.values())
    d = [100 * (ctx.complete(f"rl+u128/{s}/{u}/s{e}/eval")["acc"] - ctx.complete(f"rl/{s}/{u}/s{e}/eval")["acc"])
         for s in ("0.6b", "1.7b") for u in ("mgsm-en", "gsm8k") for e in (1, 2)]
    assert t["H4"]["mean"] == pytest.approx(sum(d) / 8)
    assert acc["secondary"]["L1"]["pairs"] == 2 and acc["secondary"]["L1"]["cell"] == ["0.6b", "30b-a3b"]
    assert {r["block"] for r in result["matched"]} == {"v6-replicate", "v6-long"}
    assert result["matched"][0]["equal_updates"]["0"][0] == result["matched"][0]["equal_updates"]["0"][1]
    text = report(acc)
    print(text)
    assert "H1" in text and "H4" in text and "L1" in text and "held-out curve" in text
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v6 RL 128 updates" in screen and "v6 new seeds" in screen and "screen counts disagree" not in screen, screen


def test_v6_series_signflip_and_planning_without_runs(tmp_path):
    from opdgrid.grid import Context, build_queue, load_config, v6_arms
    from opdgrid.v6 import signflip, train_series
    rows = [{"method": "opd", "responses": 4, "strict_rewards": [1, 0, 0, 1], "lenient": [1, 1, 0, 1], "seconds": 2.},
            {"method": "rl", "responses": 8, "rewards": [1, 0, 0, 0], "lenient": [1, 0, 0, 0],
             "tries": [{"rewards": [0, 0, 0, 0]}, {"rewards": [1, 0, 0, 0]}], "zero_advantage": 0, "seconds": 3.}]
    s = train_series(rows)
    assert [r["update"] for r in s] == [1, 2] and [r["responses_cum"] for r in s] == [4, 12]
    assert s[0]["train_strict_reward"] == 0.5 and s[1]["train_strict_reward"] == 0.25
    assert s[1]["train_first_try_strict_reward"] == 0. and s[0]["train_first_try_strict_reward"] is None
    f = signflip([(("a", "u", 1), 1.), (("a", "u", 2), 1.), (("b", "u", 1), 1.), (("b", "u", 2), 1.)], "greater")
    assert f["clusters"] == 4 and f["p"] == 1 / 16
    # the registered configuration: task counts of each v6 block (no model or data needed)
    cfg = load_config("configs/v4.json,configs/v5.json,configs/v6.json", {"paths": {"runs": str(tmp_path / "r")}})
    arms = v6_arms(cfg)
    count = lambda b: sum(a["block"] == b for a in arms)  # noqa: E731
    assert count("v6-updates") == 5 * 9 * 4 and count("v6-long") == (2 + 2) * 9 * 2
    assert count("v6-replicate") == (10 + 4) * 9 * 4      # 10 rkl_sample cells + RL of 4 students
    assert cfg["v6"]["record"]["snapshot_every"] <= cfg["v6"]["record"]["max_gap_updates"] <= 25
    tasks = build_queue(Context(cfg, root="."))
    assert len({t["id"] for t in tasks}) == len(tasks)
    v6 = [t for t in tasks if t["block"].startswith("v6")]
    assert len(v6) == 196 + 3 * (180 + 504 + 72)
    assert all(t["params"]["snapshot_every"] == 25 for t in v6 if t["kind"] == "train" and t["block"] != "v6-setup")


def test_v6_teacher_averaged_differences_and_registered_tests_on_synthetic_values():
    import pytest
    from opdgrid.stats import noninferiority
    from opdgrid.v5 import tost
    from opdgrid.v6 import plain_diffs, teacher_mean_diffs
    S, T1, T2 = "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"
    cfg = {"grid": {"teachers": ["Qwen/Qwen3-1.7B", T1, T2], "units": ["a", "b"]}}
    values = {}
    for k, (u, seed) in enumerate([("a", 1), ("a", 2), ("b", 1), ("b", 2)]):
        values[("rl", S, None, u, seed)] = 50. + k
        values[("rkl_sample", S, T1, u, seed)] = 50. + k + 0.2 * (k % 2)
        values[("rkl_sample", S, T2, u, seed)] = 50. + k - 0.4 + 0.1 * k
        values[("rl+u128", S, None, u, seed)] = 51. + k + 0.3 * (k % 2)
    diffs, found, expected = teacher_mean_diffs(values, cfg, [S], [1, 2], "rkl_sample", "rl")
    assert (found, expected) == (8, 8) and len(diffs) == 4          # teachers averaged per student, unit and seed
    assert dict(diffs)[(S, "a", 2)] == pytest.approx((0.2 + (-0.4 + 0.1)) / 2)
    t = tost([d for _, d in diffs], 1.0)
    assert t["p"] < 0.01 and abs(t["mean"]) < 1                       # all differences far inside +-1 pp
    del values[("rkl_sample", S, T2, "b", 2)]
    _, found, expected = teacher_mean_diffs(values, cfg, [S], [1, 2], "rkl_sample", "rl")
    assert (found, expected) == (7, 8)                                # a missing run is counted, never filled
    up = plain_diffs(values, cfg, [S], [1, 2], "rl+u128", "rl")
    assert [d for _, d in up] == pytest.approx([1., 1.3, 1., 1.3])
    h3 = teacher_mean_diffs(values, cfg, [S], [1, 2], "rkl_sample", "rl+u128")[0]
    assert noninferiority([d for _, d in h3], 1.0)["mean"] < -1       # OPD more than 1 pp below RL at 128 updates


# ================================================================ design v7
def test_v7_reward_objective_equals_reverse_kl_plus_rl_loss(grid_env):
    """rkl_sample_rew with A_hat = 0 is rkl_sample exactly; with w = 1 its loss and gradient are the rkl_sample loss
    plus the rl_step loss (-A_hat mean log p) of the same response."""
    import torch
    from opdgrid import lora
    from opdgrid.runtime import Runtime
    from opdgrid.train import grpo_advantages
    m = grid_env["models"]
    settings = {"device": "cpu", "dtype": "float32", "lora": {"targets": ["q_proj", "v_proj"], "rank": 4, "alpha": 8},
                "vocab_chunk": 7, "max_context": 512}
    rt = Runtime({"student": m["Qwen3-0.6B"], "teacher": m["Qwen3-1.7B"]}, settings, adapter_seed=1)
    with torch.no_grad():
        for p in lora.adapter_parameters(rt.student).values():
            p.add_(torch.randn_like(p) * 0.05)
    prompt, resp = list(range(3, 9)), list(range(9, 17))
    logq, _ = rt.teacher_logprobs(prompt, resp)
    params = list(lora.adapter_parameters(rt.student).values())

    def loss_and_grad(objective, **kw):
        loss, record = rt.student_objective(prompt, resp, logq, objective, **kw)
        total = loss.mean()
        grads = torch.autograd.grad(total, params)
        return total.detach(), grads, record

    base, gb, rb = loss_and_grad("rkl_sample")
    zero, gz, rz = loss_and_grad("rkl_sample_rew", advantage=0.0, weight=1.0)
    assert torch.allclose(base, zero) and all(torch.allclose(a, b) for a, b in zip(gb, gz)) and torch.equal(rb, rz)
    adv = grpo_advantages([1, 0, 0, 1])
    a = float(adv[0])
    assert a > 0 and float(grpo_advantages([1, 1, 1, 1]).abs().max()) == 0.
    rew, gr, _ = loss_and_grad("rkl_sample_rew", advantage=a, weight=1.0)
    logp, _ = rt.student_logprob_and_kl(prompt, resp)
    rl = -a * logp.mean()
    grl = torch.autograd.grad(rl, params)
    assert torch.allclose(rew, base + rl.detach(), atol=1e-6)
    assert all(torch.allclose(x, y + z, atol=1e-6) for x, y, z in zip(gr, gb, grl))
    import pytest
    with pytest.raises(ValueError):
        rt.student_objective(prompt, resp, logq, "rkl_sample_rew")


def test_v7_select_rule_ties_and_missing():
    from opdgrid.grid import select_lr
    assert select_lr({3e-5: 50., 1e-4: 52., 3e-4: 51.}) == 1e-4
    assert select_lr({3e-5: 50., 1e-4: 49., 3e-4: 51.}) == 3e-4
    assert select_lr({3e-5: 51., 1e-4: 51., 3e-4: 51.}) == 1e-4          # tie: 1e-4 first
    assert select_lr({3e-5: 51., 1e-4: 49., 3e-4: 51.}) == 3e-5          # then the lower lr
    assert select_lr({3e-5: 51., 1e-4: None, 3e-4: 51.}) is None         # no choice without every candidate


def test_v7_registered_queue_counts_ids_and_isolation(tmp_path):
    """The registered configs: 1,664 v7 tasks (F1 216, F2 324, F4 1,124), v3-v6 tasks unchanged (ids, params, order),
    grid.seeds unchanged, F1 rollout caps = evaluation caps, seed-B runs wait on their selection."""
    import json
    from collections import Counter
    from opdgrid.grid import Context, build_queue, load_config, max_new, v7_arms
    over = {"paths": {"runs": str(tmp_path / "r")}}
    before = load_config("configs/v4.json,configs/v5.json,configs/v6.json", over)
    cfg = load_config("configs/v4.json,configs/v5.json,configs/v6.json,configs/v7.json", over)
    old = build_queue(Context(before, root=tmp_path))
    tasks = build_queue(Context(cfg, root=tmp_path))
    assert json.dumps(tasks[:len(old)], sort_keys=True) == json.dumps(old, sort_keys=True)
    assert len({t["id"] for t in tasks}) == len(tasks)
    assert cfg["grid"]["seeds"] == before["grid"]["seeds"] == [87, 97, 117, 127]
    v7 = tasks[len(old):]
    assert all(t["block"].startswith("v7") for t in v7)
    fam = Counter("F1" if "length" in t["block"] else "F2" if "repair" in t["block"] else "F4" for t in v7)
    assert fam == {"F1": 216, "F2": 324, "F4": 1124} and len(v7) == 1664
    kinds = Counter(t["kind"] for t in v7)
    assert kinds == {"train": 468 + 4, "eval": 468 + 468 + 216 + 36, "select": 4}
    by = {t["id"]: t for t in tasks}
    for t in v7:
        if t["kind"] == "train" and t["params"].get("rollout_max_new"):
            u = t["params"]["unit"]
            assert t["params"]["rollout_max_new"] == max_new(cfg, "eval", u) == (768 if u == "mgsm-bn" else 1024)
        if t["kind"] == "train" and t["block"] != "v7-setup":
            assert t["params"]["snapshot_every"] == 25
        for d in t["deps"]:
            assert d in by, (t["id"], d)
    seeds_b = [t for t in v7 if t["block"] == "v7-lr-b" and t["kind"] == "train"]
    assert len(seeds_b) == 144 and all(t["deps"][1].startswith("v7/select/") for t in seeds_b)
    assert all(t["params"].get("lr") is None and t["params"]["lr_select"] == t["deps"][1] for t in seeds_b)
    setup = [t["id"] for t in v7 if t["block"] == "v7-setup"]
    assert sorted({i.split("/")[1] for i in setup}) == ["0.6b"] and len(setup) == 40
    assert "handoff/8b/s501" in by and by["handoff/8b/s501"]["block"] == "v6-setup"
    sel = by["v7/select/rkl_sample/0.6b/8b"]
    assert len(sel["deps"]) == 3 * 9 * 2 and "opd/0.6b/8b/T-def+rkl_sample/gsm8k/s87/dev" in sel["deps"]
    assert by["opd/0.6b/8b/T-def+rkl_sample/gsm8k/s87"]["block"] == "v5-objective"      # existing 1e-4 control
    assert by["opd/8b/30b-a3b/T-def+rkl_sample/gsm8k/s97"]["block"] == "v4-objective"
    assert by["rl/8b/gsm8k/s87/dev"]["params"]["split"] == "dev"
    for i in ("opd/4b/8b/T-def+rkl_sample+lenE/number_theory/s501", "rl+lenE/0.6b/algebra/s127/curve",
              "opd/14b/30b-a3b/T-def+rkl_sample_rew/kc-algorithm/s127", "rl+lr0.0003/8b/mbpp/s97",
              "opd/0.6b/8b/T-def+rkl_sample+lr3e-05/mgsm-ja/s87/dev", "rl+lrsel/0.6b/mgsm-bn/s531/eval",
              "opd/8b/30b-a3b/T-def+rkl_sample+lrsel/algebra/s511/curve"):
        assert i in by, i
    assert by["opd/14b/30b-a3b/T-def+rkl_sample_rew/mbpp/s87"]["gpus"] == 2
    assert by["opd/4b/8b/T-def+rkl_sample+lenE/algebra/s87"]["gpus"] == 1
    # queue order: v7-repair, v7-length (grid seeds before new seeds), lr-a, dev, select, setup, lr-b
    order = [t["block"].replace("-curve", "") for t in v7]
    firsts = [order.index(b) for b in ("v7-repair", "v7-length", "v7-lr-a", "v7-lr-dev", "v7-lr-select", "v7-setup",
                                       "v7-lr-b")]
    assert firsts == sorted(firsts)
    length = [t["params"]["seed"] for t in v7 if t["block"] == "v7-length" and t["kind"] == "train"]
    assert max(i for i, s in enumerate(length) if s < 500) < min(i for i, s in enumerate(length) if s > 500)
    assert sum(a["block"] == "v7-lr-a" for a in v7_arms(cfg)) == 144


def _v7_overrides(env, runs):
    m = env["models"]
    cfg = _v5_overrides(env, runs)
    cfg["lengths"]["eval"] = {"mgsm": 7, "gsm8k": 8, "math": 8, "code": 8}   # rollout cap 6 -> evaluation cap
    cfg["v6"] = {"design": "docs/DESIGN-v6-budget-replication-2026-12-03.md", "margin_pp": 1.0,
                 "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                 "replicate": {"seeds": [3], "students": [m["Qwen3-1.7B"]], "arms": ["rkl_sample", "rl"]}}
    cfg["v7"] = {"design": "docs/DESIGN-v7-followup-2026-12-03.md", "alpha": 0.05,
                 "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                 "length": {"variant": "+lenE", "arms": ["rkl_sample", "rl"], "rollout_max_new": "eval",
                            "units": ["mgsm-en", "gsm8k"], "test_cell": [m["Qwen3-0.6B"], m["Qwen3-1.7B"]],
                            "test_seeds": [1, 2], "measured_cells": [], "measured_seeds": []},
                 "repair": {"objective": "rkl_sample_rew", "reward_weight": 1.0,
                            "cells": [[m["Qwen3-0.6B"], m["Qwen3-1.7B"]]], "seeds": [1, 2]},
                 "lr": {"candidates": [1e-4, 1e-3], "existing": 1e-4,
                        "arm_cells": [["rkl_sample", m["Qwen3-0.6B"], m["Qwen3-1.7B"]], ["rl", m["Qwen3-0.6B"], None]],
                        "pairs": [[["rkl_sample", m["Qwen3-0.6B"], m["Qwen3-1.7B"]], ["rl", m["Qwen3-0.6B"], None]]],
                        "seeds_a": [1, 2], "seeds_b": [3], "select_metric": "strict_acc",
                        "dev": {"split": "S0", "exclude_seeds": [1, 2], "samples": 2}, "variant_selected": "+lrsel"}}
    return cfg


def test_v7_queue_end_to_end_plans_selection_analysis_records_status(grid_env, tmp_path, capsys):
    import json
    import pytest
    from opdgrid.analysis import collect as v3_collect
    from opdgrid.cli import main
    from opdgrid.grid import (Context, build_plan, build_queue, format_status, load_config, next_task, run_queue,
                              select_lr, status, v7_dev_problems)
    from opdgrid.util import read_json, read_jsonl
    from opdgrid.v5 import write_v5
    from opdgrid.v6 import write_v6
    from opdgrid.v7 import records, report, write_v7
    over = _v7_overrides(grid_env, tmp_path / "runs")
    cfg = load_config(overrides=over)
    ctx = Context(cfg, root=tmp_path)
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    without = load_config(overrides={k: v for k, v in over.items() if k != "v7"})
    assert [t["id"] for t in build_queue(Context(without, root=tmp_path))] == [t["id"] for t in tasks
                                                                              if not t["block"].startswith("v7")]
    v7 = [t for t in tasks if t["block"].startswith("v7")]
    assert len(v7) == 12 + 24 + 24 + 16 + 2 + 3 + 12
    assert [t["id"] for t in v7 if t["block"] == "v7-setup"] == ["handoff/0.6b/s3", "start/0.6b/s3/mgsm-en",
                                                                 "start/0.6b/s3/gsm8k"]
    # dev items: S0 only, never in F/U (any unit, seeds A) by id or English question, never E_u
    ds = ctx.dataset
    for u in cfg["grid"]["units"]:
        dev = v7_dev_problems(ctx, u)
        assert dev and {p["id"] for p in dev} <= set(ds.splits(1, u)["S0"])
        taken = {ds.english_text(ds.problem(x, v)) for v in cfg["grid"]["units"] for seed in (1, 2)
                 for x in ds.splits(seed, v)["F"] + ds.splits(seed, v)["U"]}
        assert not {ds.english_text(p) for p in dev} & taken
        assert not {p["id"] for p in dev} & {p["id"] for p in ds.eval_problems(u)}
    assert len(v7_dev_problems(ctx, "gsm8k")) < len(ds.splits(1, "gsm8k")["S0"])   # translated MGSM F/U removed
    # seed-B runs wait for their selection
    lrsel = by["opd/0.6b/1.7b/T-def+rkl_sample+lrsel/gsm8k/s3"]
    assert "v7/select/rkl_sample/0.6b/1.7b" in lrsel["deps"]
    assert run_queue(ctx, max_tasks=60, log=lambda m: None) == 60
    if ctx.complete("v7/select/rkl_sample/0.6b/1.7b") is None:
        with pytest.raises(RuntimeError):
            build_plan(ctx, lrsel)
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert all(r.get("acc") is None for r in rows if r["status"] == "missing")
    assert run_queue(ctx, log=lambda m: None) == len(tasks) - 60
    assert next_task(ctx, build_queue(ctx)) is None
    # plans: same start, items and order as the controls; only the stated parameter changes
    v5 = read_json(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def+rkl_sample/gsm8k/s1" / "plan.json")
    rew = read_json(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def+rkl_sample_rew/gsm8k/s1" / "plan.json")
    assert rew["objective"] == "rkl_sample_rew" and rew["reward_weight"] == 1.0
    assert rew["steps"] == v5["steps"] and rew["start"] == v5["start"] and "reward_weight" not in v5
    assert build_plan(ctx, by["opd/0.6b/1.7b/T-def+rkl_sample/gsm8k/s1"]) == v5
    ln = read_json(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def+rkl_sample+lenE/gsm8k/s1" / "plan.json")
    lm = read_json(ctx.runs / "grid" / "rl+lenE/0.6b/mgsm-en/s2" / "plan.json")
    assert ln["rollout"]["max_new"] == 8 and lm["rollout"]["max_new"] == 7 and v5["rollout"]["max_new"] == 6
    assert ln["steps"] == v5["steps"] and ln["objective"] == "rkl_sample"
    rows = read_jsonl(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def+rkl_sample_rew/gsm8k/s1" / "updates.jsonl")
    assert all(r["objective"] == "rkl_sample_rew" and len(r["advantages"]) == 2 and r["mixed_rewards"] in (0, 1)
               for r in rows)
    assert all(r["reward_advantage_abs_mean"] == 0 for r in rows if not r["mixed_rewards"])
    v5rows = read_jsonl(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def+rkl_sample/gsm8k/s1" / "updates.jsonl")
    assert rows[0]["response_tokens"] == v5rows[0]["response_tokens"] and "advantages" not in v5rows[0]
    assert read_json(ctx.runs / "grid" / "rl+lr0.001/0.6b/gsm8k/s2" / "plan.json")["lr"] == 1e-3
    # selection: recorded value = the rule on the S0 values; the seed-B plan uses it
    sel = ctx.complete("v7/select/rkl_sample/0.6b/1.7b")
    assert sel["lr"] == select_lr({float(k): v for k, v in sel["by_lr"].items()}) and sel["n"] == {"0.0001": 4,
                                                                                                 "0.001": 4}
    dev = ctx.complete("opd/0.6b/1.7b/T-def+rkl_sample/gsm8k/s1/dev")
    assert dev["split"] == "dev" and dev["item_ids"] == [p["id"] for p in v7_dev_problems(ctx, "gsm8k")]
    assert read_json(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def+rkl_sample+lrsel/gsm8k/s3" / "plan.json")["lr"] == sel["lr"]
    assert read_json(ctx.runs / "grid" / "opd/0.6b/1.7b/T-def+rkl_sample+lrsel/gsm8k/s3" / "plan.json")["start"]["task"] \
        == "handoff/0.6b/s3"
    # v3, v5 and v6 analyses do not read v7 tasks (0.6B seed-3 starts, S0 evaluations, v7 arms)
    assert all(k[5] in (1, 2) for k in v3_collect(ctx))
    _, v5r = write_v5(ctx)
    assert v5r["acc"]["pairs"] == v5r["acc"]["pairs_expected"] == 12
    _, v6r = write_v6(ctx)
    assert not any(r["arm"].endswith(("lenE", "_rew", "lrsel")) or "+lr" in r["arm"] for r in v6r["acc"]["table"])
    assert not any(r["student"] == "0.6b" and r["seeds"] == "new seeds" for r in v6r["acc"]["table"])
    # v7 analysis
    path, result = write_v7(ctx)
    t = result["tests"]
    assert path.exists() and result["records"]["ok"], result["records"]["problems"]
    assert set(t) == {"K1", "K2", "K3", "K4", "K5", "K6", "K7"}
    assert [t[k]["pairs_expected"] for k in ("K1", "K2", "K3")] == [4, 4, 2]
    assert result["families"]["primary"]["complete"] and result["families"]["secondary"]["complete"]
    assert t["K1"]["metric"] == t["K2"]["metric"] == t["K3"]["metric"] == "strict_acc" and t["K4"]["metric"] == "acc"
    e = lambda id, m="strict_acc": 100 * ctx.complete(id + "/eval")[m]  # noqa: E731
    d = [e(f"opd/0.6b/1.7b/T-def+rkl_sample_rew/{u}/s{s}") - e(f"rl/0.6b/{u}/s{s}") for u in ("mgsm-en", "gsm8k")
         for s in (1, 2)]
    assert t["K2"]["mean"] == pytest.approx(sum(d) / 4)
    dd = [(e(f"opd/0.6b/1.7b/T-def+rkl_sample+lenE/{u}/s{s}") - e(f"rl+lenE/0.6b/{u}/s{s}"))
          - (e(f"opd/0.6b/1.7b/T-def+rkl_sample/{u}/s{s}") - e(f"rl/0.6b/{u}/s{s}")) for u in ("mgsm-en", "gsm8k")
          for s in (1, 2)]
    assert t["K1"]["mean"] == pytest.approx(sum(dd) / 4)
    lr = result["lr"]["v7/select/rkl_sample/0.6b/1.7b"]
    assert lr["consistent"] and lr["lr_recorded"] == lr["lr_recomputed"] == sel["lr"]
    text = report(result)
    print(text)
    assert "K1" in text and "K7" in text and "F4 learning rate" in text
    # CLI (what run.sh analyze / records call) and the status screen
    conf = tmp_path / "v7.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v7"])
    main(["--config", str(conf), "--root", str(tmp_path), "v7", "--records"])
    out = capsys.readouterr().out
    assert "design v7" in out and "v7 records:" in out and "PROBLEM" not in out
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v7 rKL + reward" in screen and "v7 lr choice" in screen and "v7 S0 dev eval" in screen
    assert "learning-rate choice on S0" in screen and "screen counts disagree" not in screen, screen


def test_v7_registered_tests_holm_and_selection_on_synthetic_records(tmp_path):
    """Synthetic COMPLETE records for the registered configs (no model): K1-K7 pair counts, Holm over each family,
    no verdicts while a family is incomplete, and the S0 choice recomputed from the S0 records equals run_select."""
    import random
    import pytest
    from opdgrid.grid import Context, build_queue, load_config, run_select
    from opdgrid.stats import holm
    from opdgrid.util import write_json
    from opdgrid.v7 import analyze
    cfg = load_config("configs/v4.json,configs/v5.json,configs/v6.json,configs/v7.json",
                      {"paths": {"runs": str(tmp_path / "r")}})
    ctx = Context(cfg, root=tmp_path)
    tasks = build_queue(ctx)
    write_synthetic_v7(ctx, tasks, random.Random(0), skip=("s531",))
    r = analyze(ctx)
    assert not r["families"]["primary"]["complete"] and "partial" in r["tests"]["K1"]["verdict"]
    assert r["tests"]["K1"]["pairs"] == 9 and r["tests"]["K2"]["pairs"] == 108     # K1: seeds 501-531 only
    assert all(x["p_holm"] is None for x in r["tests"].values())
    ctx = Context(cfg, root=tmp_path)
    write_synthetic_v7(ctx, tasks, random.Random(0))
    r = analyze(ctx)
    t = r["tests"]
    assert [t[k]["pairs"] for k in ("K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8")] == \
        [12, 108, 72, 12, 108, 108, 72, 108]
    assert t["K1"]["seeds"] == [501, 511, 521, 531] and t["K8"]["estimand"] == "rkl_sample_rew - rl+u128"
    assert t["K8"]["alternative"] == "two-sided" and t["K8"]["metric"] == "strict_acc"
    assert r["families"]["primary"]["complete"] and r["families"]["secondary"]["complete"]
    assert r["families"]["secondary"]["tests"] == ["K4", "K5", "K6", "K7", "K8"]
    for fam in (("K1", "K2", "K3"), ("K4", "K5", "K6", "K7", "K8")):
        adj = holm({k: t[k]["p"] for k in fam})
        assert all(t[k]["p_holm"] == pytest.approx(adj[k]) for k in adj)
    m = r["measured"]   # 8-seed dD (24 pairs) and seeds 87-127 alone: measured only, never in a family
    assert m["dD all seeds (strict_acc)"]["pairs"] == 24 and m["dD seeds the cell was chosen on (acc)"]["pairs"] == 12
    assert t["K2"]["verdict"] == "supported" and t["K2"]["mean"] == pytest.approx(3.0, abs=0.6)   # built in: +3
    assert t["K1"]["signflip"]["clusters"] == 4 and t["K2"]["signflip"]["clusters"] == 12
    assert t["K3"]["signflip"]["clusters"] == 8
    for sel, row in r["lr"].items():
        assert row["consistent"] and row["lr_recorded"] == row["lr_recomputed"]
        again = run_select(ctx, next(x for x in tasks if x["id"] == sel), tmp_path / "again")
        assert again["lr"] == row["lr_recorded"]
    assert r["lr"]["v7/select/rl/8b"]["lr_recomputed"] == 3e-4    # built in: 3e-4 best on S0 for RL


def write_synthetic_v7(ctx, tasks, rng, skip=()):
    """COMPLETE.json for every final E_u and S0 evaluation the v7 tests read, then the selection tasks (run_select)."""
    from opdgrid.grid import PAIR, run_select
    from opdgrid.util import write_json
    for t in tasks:
        id = t["id"]
        if t["kind"] != "eval" or t["params"].get("curve") or t["params"].get("snapshot") or id.endswith("/passk"):
            continue
        if any(f"/{s}/" in id + "/" for s in skip):
            continue
        a = t["params"].get("adapter", "")
        base = 50 + rng.gauss(0, 3)
        if "rkl_sample_rew" in a:
            base += 3
        if "+lrsel" in a and a.startswith("opd/"):
            base += 1
        if t["params"].get("split") == "dev" and a.startswith("rl+lr0.0003/8b"):
            base += 10
        out = ctx.runs / PAIR / id
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "COMPLETE.json", {"acc": base / 100, "strict_acc": (base - 5) / 100, "task": id,
                                           "combined": {"truncated": 0.1, "mean_tokens": 300}})
    for t in tasks:
        if t["kind"] == "select" and all(ctx.complete(d) is not None for d in t["deps"]):
            out = ctx.runs / PAIR / t["id"]
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "COMPLETE.json", {**run_select(ctx, t, out), "task": t["id"]})


# ================================================================ registration fingerprint (designs v3-v6)
def _round4(x):
    """Floats to 4 decimals (-0.0 as 0.0), so the analysis digests do not depend on BLAS/numpy bits or the REML optimizer tolerance (seen at 1e-6)."""
    if isinstance(x, float):
        return round(x, 4) + 0.0
    if isinstance(x, dict):
        return {k: _round4(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round4(v) for v in x]
    return x


def registration_fingerprint(configs, runs, root=".", exclude=("v7",), later=()):
    """sha256 of the v3-v6 queue (ids, params, deps, order), of every v3-v6 training plan (handoff excluded; start
    adapters faked) and of the v3-v6 registered analyses (acc and strict, floats to 4 decimals) on synthetic E_u records written for every
    evaluation task of the queue (v7 ones included, so the v7 records are shown not to enter v3-v6). The same function
    run on `git archive prereg-v6` gave the digests stored in configs/prereg-v7.json (see "v6_unchanged").
    exclude: block prefixes left out of the hashed queue and plans; later: extra registered analyses hashed by name
    (design v8: exclude ("v8",), later ("v7",) gives configs/prereg-v8.json "v7_unchanged").
    Design v11: the v10 rl+gpu plans are hashed too. Their number of updates is read from measured seconds when the
    run starts (grid.v10_match), which no synthetic record has, so here they are built with updates = max_updates;
    every exclude before v11 leaves the v10 tasks out, so the earlier digests do not depend on this."""
    import hashlib
    import json
    from opdgrid import analysis, grid, v4, v5, v6
    from opdgrid.grid import PAIR, Context, build_plan, build_queue, load_config
    from opdgrid.util import write_json
    cfg = load_config(configs, {"paths": {"runs": str(runs)}})
    ctx = Context(cfg, root=root)
    tasks = build_queue(ctx)
    old = [t for t in tasks if not t["block"].startswith(tuple(exclude))]
    h = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()  # noqa: E731
    out = {"tasks": len(old), "queue": h(old)}
    real = ctx.complete
    ctx.complete = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64, "lr": 1e-4}   # lr: v7 selection
    real_match = grid.v10_match
    grid.v10_match = lambda ctx, m: {**m, "updates": int(m["max_updates"]), "stub": True}
    # design v13: the v12 relay plans are hashed too; they ask that the stage-1 adapter is on disk, and the faked
    # adapters live under /a/, so those paths count as present here (every exclude before v13 leaves v12 out)
    from pathlib import Path as _Path
    real_exists = _Path.exists
    _Path.exists = lambda self, *a, **k: True if str(self).startswith("/a/") else real_exists(self, *a, **k)
    try:
        plans = {t["id"]: build_plan(ctx, t) for t in old if t["kind"] == "train" and t["params"]["plan"] != "handoff"}
    finally:
        grid.v10_match = real_match
        _Path.exists = real_exists
    ctx.complete = real
    out["plans"], out["n_plans"] = h(plans), len(plans)
    for t in tasks:
        if t["kind"] != "eval":
            continue
        d = hashlib.sha256(t["id"].encode()).digest()
        a, s = 0.3 + d[0] / 400, 0.25 + d[1] / 400
        p = ctx.runs / PAIR / t["id"]
        p.mkdir(parents=True, exist_ok=True)
        rec = {"acc": a, "strict_acc": s, "task": t["id"],
               "combined": {"acc": a, "strict_acc": s, "truncated": 0.1, "mean_tokens": 300}}
        if t["params"].get("probe"):   # design v14: the v13 decoding probes get both passes (read by the v13 hash)
            rec["passes"] = {name: {"acc": a + k / 100, "strict_acc": s, "entropy": 0.2 + d[2 + k] / 1000,
                                    "truncated": 0.1, "mean_tokens": 300} for k, name in enumerate(("greedy", "sampled"))}
        write_json(p / "COMPLETE.json", rec)
    ctx = Context(cfg, root=root)
    res = {}
    for name, f in (("v3", lambda: analysis.analyze(ctx)), ("v4", lambda: v4.analyze(ctx, "acc")),
                    ("v4s", lambda: v4.analyze(ctx, "strict_acc")), ("v5", lambda: v5.analyze(ctx, "acc")),
                    ("v5s", lambda: v5.analyze(ctx, "strict_acc")), ("v6", lambda: v6.analyze(ctx, "acc")),
                    ("v6s", lambda: v6.analyze(ctx, "strict_acc"))) + tuple(_later(ctx, later)):
        res[name] = h(_round4(json.loads(json.dumps(f(), default=str).replace(str(runs), "RUNS"))))
    out["analyses"] = res
    return out


def _later(ctx, names):
    if "v7" in names:
        from opdgrid import v7
        yield "v7", lambda: v7.analyze(ctx)
    if "v8" in names:   # design v9: the v8 registered analysis is hashed too (configs/prereg-v9.json "v8_unchanged")
        from opdgrid import v8
        yield "v8", lambda: v8.analyze(ctx)
    if "v9" in names:   # design v10: the v9 registered analysis is hashed too (configs/prereg-v10.json "v9_unchanged")
        from opdgrid import v9
        yield "v9", lambda: v9.analyze(ctx, with_lid=False)
    if "v10" in names:   # design v11: the v10 registered analysis is hashed too (configs/prereg-v11.json "v10_unchanged")
        from opdgrid import v10
        yield "v10", lambda: v10.analyze(ctx)
    if "v11" in names:   # design v12: the v11 registered analysis is hashed too (configs/prereg-v12.json "v11_unchanged")
        from opdgrid import v11
        yield "v11", lambda: v11.analyze(ctx)
    if "v12" in names:   # design v13: the v12 registered analysis is hashed too (configs/prereg-v13.json "v12_unchanged")
        from opdgrid import v12

        def relay():   # the synthetic curve records carry no points; the curve table is measured-only
            real = v12.curves
            v12.curves = lambda ctx, L: {}
            try:
                return v12.analyze(ctx)
            finally:
                v12.curves = real
        yield "v12", relay
    if "v13" in names:   # design v14: the v13 registered analysis is hashed too (configs/prereg-v14.json "v13_unchanged")
        from opdgrid import v13

        def causes():   # the stored-response analyses need the lid.176 model and rows files; synthetic records have
            real = v13.stored_responses   # neither, so that measured part is left out
            v13.stored_responses = lambda ctx, tasks, glot="auto": ({}, None)
            try:
                return v13.analyze(ctx, glot=None)
            finally:
                v13.stored_responses = real
        yield "v13", causes


def test_prereg_fingerprint_designs_3_to_6_unchanged(tmp_path):
    """The code changed for design v7 (grid, train, runtime, data, analysis, v4-v6, run.sh: their sha256 differ from
    configs/prereg-v6.json) still builds the same v3-v6 queue and plans and gives the same v3-v6 analyses as the
    prereg-v6 code, with the v7 tasks and records present."""
    import json
    reg = json.load(open("configs/prereg-v7.json"))["v6_unchanged"]["fingerprint"]
    got = registration_fingerprint("configs/v4.json,configs/v5.json,configs/v6.json,configs/v7.json", tmp_path / "r")
    assert got == reg


def test_prereg_fingerprint_designs_3_to_7_unchanged_with_v8(tmp_path):
    """The code changed for design v8 still builds the same v3-v7 queue and plans and gives the same v3-v7 analyses
    as the code before v8 (origin/main 4d92cca, configs v4-v7), with the v8 tasks and their records present; and the
    v3-v6 digests of configs/prereg-v7.json still hold with v8 present."""
    import json
    reg = json.load(open("configs/prereg-v8.json"))["v7_unchanged"]["fingerprint"]
    got = registration_fingerprint(V8_CONFIGS, tmp_path / "a", exclude=("v8",), later=("v7",))
    assert got == reg
    v6 = json.load(open("configs/prereg-v7.json"))["v6_unchanged"]["fingerprint"]
    assert registration_fingerprint(V8_CONFIGS, tmp_path / "b", exclude=("v7", "v8")) == v6



def test_default_screen_short_with_50_nodes_and_400_running_tasks(tmp_path, capsys):
    """50 nodes x 8 GPUs, 400 running tasks, 60 STOPPED/restarting, 3 idle and 1 silent node, every block of the
    queue: the default screen (compact) keeps one line per node for at most status_box.NODES_MAX nodes and the rest
    within 30 lines, ends with the summary box, and its table total equals the box."""
    import time
    from opdgrid import status as st
    now = time.time()
    blocks = [b for b, _, _ in st.BLOCKS]
    records = []
    for i in range(2400):
        b = blocks[i % len(blocks)]
        state = ("running" if i < 400 else "person" if i < 440 else "retrying" if i < 460 else
                 "done" if i < 1600 else "ready" if i < 2000 else "waiting")
        host = f"n{(i % 50):02d}" if state != "done" else None
        why = ("failed 2 times, no more automatic retries · last error: torch.OutOfMemoryError: CUDA out of memory"
               if state == "person" else "failed 1 of 2 so far · last error: OSError: disk quota" if state == "retrying"
               else None)
        records.append({"id": f"{b}/t{i}", "block": b, "state": state, "host": host, "why": why,
                        "quiet": 3600 if i == 0 else 60})
    workers = [{"host": f"n{h:02d}", "state": "running", "age": 5, "gpus": 1} for h in range(50) for _ in range(8)]
    workers += [{"host": f"n{h}", "state": "idle", "age": 5, "gpus": 1} for h in (61, 62, 63)]
    workers += [{"host": "n70", "state": "gone", "age": 2400, "gpus": 1}]
    model = {"now": now, "runs": tmp_path, "records": records, "workers": workers, "measured": [{"t": now - 60}],
             "overall": (1., 1.2, 10), "speed": {}, "eta": {"low": 3600., "high": 7200., "slots": 403, "gpus": 403,
             "low_ends": {r["id"]: 3600. for r in records}, "high_ends": {r["id"]: 7200. for r in records}}}
    from opdgrid.status_box import NODES_MAX
    text = st.render(model, root=tmp_path)            # the default screen
    assert text == st.compact(model, root=tmp_path)
    lines = text.splitlines()
    print(text)
    assert len(lines) <= 30 + NODES_MAX + 1, len(lines)
    exps, prep = st.experiments(records)
    n = {s: sum(x["state"] == s for x in exps) for s in ("done", "running", "failed")}
    left = len(exps) - n["done"]
    prun = sum(r["state"] == "running" for r in prep)
    assert lines[-2] == (f"┃ LEFT {left} of {len(exps)}   RUNNING {n['running']} + {prun} preparation tasks   "
                         f"DONE {n['done']}   FAILED {n['failed']}   WAITING {left - n['running'] - n['failed']}"), lines[-2]
    assert "· 50 nodes, 400 GPUs working" in lines[-1]
    total = next(l for l in lines if l.startswith(" total"))
    assert total.split()[:5] == ["total", f"{n['done']}/{len(exps)}", str(n["running"]), str(left), str(n["failed"])]
    assert " nodes 50 working · 3 idle (n61, n62, n63) · 1 silent >30 min (n70)" in lines
    assert sum("8 tasks running: " in l for l in lines) == NODES_MAX and "   +30 more nodes (status --full)" in lines
    assert any(l.startswith("   40 tasks STOPPED · torch.OutOfMemoryError: CUDA out of memory") for l in lines)
    assert any(l.startswith("   20 tasks restarting · OSError: disk quota") for l in lines)
    assert any("hung? no progress record" in l for l in lines) and "self-check" not in text and "×" not in text


# ================================================================ design v8 (docs/DESIGN-v8-stage-order-language-2026-12-05.md)
V8_CONFIGS = "configs/v4.json,configs/v5.json,configs/v6.json,configs/v7.json,configs/v8.json"


def test_v8_registered_queue_counts_ids_and_isolation(tmp_path):
    """The registered configs: 400 v8 tasks after the v7 ones, v3-v7 tasks unchanged (ids, params, order); every
    control the registered tests read is in the queue, and v8 adds only the 0.6B RL runs at seeds 501-531."""
    import json
    from collections import Counter
    from opdgrid.grid import Context, build_queue, load_config, v8_control_ids
    over = {"paths": {"runs": str(tmp_path / "r")}}
    before = load_config("configs/v4.json,configs/v5.json,configs/v6.json,configs/v7.json", over)
    cfg = load_config(V8_CONFIGS, over)
    old = build_queue(Context(before, root=tmp_path))
    tasks = build_queue(Context(cfg, root=tmp_path))
    assert json.dumps(tasks[:len(old)], sort_keys=True) == json.dumps(old, sort_keys=True)
    assert len({t["id"] for t in tasks}) == len(tasks) and cfg["grid"]["seeds"] == [87, 97, 117, 127]
    v8 = tasks[len(old):]
    assert all(t["block"].startswith("v8") for t in v8) and len(v8) == 400
    assert Counter(t["block"] for t in v8) == {"v8-setup": 76, "v8-cross": 96, "v8-cross-curve": 48, "v8-ten": 96,
                                               "v8-ten-curve": 48, "v8-control": 24, "v8-control-curve": 12}
    assert Counter(t["kind"] for t in v8) == {"teacher_targets": 12, "train": 16 + 108, "eval": 48 + 108 + 108}
    by = {t["id"]: t for t in tasks}
    for t in v8:
        for d in t["deps"]:
            assert d in by, (t["id"], d)
        if t["kind"] == "train" and t["params"]["plan"] != "handoff":
            assert t["params"]["snapshot_every"] == 25 and f"{t['id']}/curve" in by
            assert by[f"{t['id']}/eval"]["params"]["language"] and by[f"{t['id']}/curve"]["params"]["language"]
    control = sorted({t["id"] for t in v8 if t["block"] == "v8-control" and t["kind"] == "train"})
    assert len(control) == 12 and all(i.startswith("rl/0.6b/") and i.split("/")[-1] in ("s501", "s511", "s521", "s531")
                                      for i in control)
    for role, ids in v8_control_ids(cfg).items():
        for id, a in ids:
            assert id in by and f"{id}/eval" in by, (role, id)
    assert by["opd/8b/30b-a3b/T-en/mgsm-bn/s87"]["block"] == "t-en"                       # v3 forward KL, T-en
    assert by["opd/8b/30b-a3b/T-def+rkl_sample/mgsm-bn/s87"]["block"] == "v4-objective"
    assert by["opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-de/s87"]["block"] == "v5-objective"
    assert by["rl/4b/mgsm-ja/s511"]["block"] == "v6-replicate" and by["start/0.6b/s501/mgsm-ja"]["block"] == "v7-setup"
    cross = by["opd/4b/30b-a3b/T-en+rkl_sample/mgsm-ja/s97"]
    assert cross["params"]["condition"] == "T-en" and cross["params"]["objective"] == "rkl_sample" and cross["gpus"] == 2
    assert cross["params"]["start"] == "handoff/4b/s97"
    h = by["handoff+ten/1.7b/s117"]
    assert h["params"]["target_tasks"] == {u: f"targets/30b-a3b/{u}/s117/T-en" for u in ("mgsm-de", "mgsm-ja", "mgsm-bn")}
    assert "targets/30b-a3b/gsm8k/s117" in h["deps"] and by["targets/30b-a3b/mgsm-de/s117/T-en"]["params"]["condition"] == "T-en"
    assert by["rl+ten/1.7b/mgsm-de/s117"]["params"]["start"] == "handoff+ten/1.7b/s117"


def test_v8_rows_language_per_set_mean(tmp_path):
    from opdgrid.grid import rows_language
    from opdgrid.records import write_rows
    rows = [{"set": "mgsm", "r": 1.0, "language_match": 1}, {"set": "mgsm", "r": 0.0, "language_match": 0},
            {"set": "msvamp", "r": 0.25, "language_match": 0}, {"set": "msvamp", "r": None, "language_match": None}]
    write_rows(tmp_path / "x.rows.jsonl.gz", rows)
    lang = rows_language(tmp_path / "x.rows.jsonl.gz")
    assert lang["r"] == (0.5 + 0.25) / 2 and lang["language_match"] == 0.25 and lang["r_missing"] == 1


def _v8_overrides(env, runs):
    m = env["models"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[m["Qwen3-0.6B"]], teachers=[m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]],
                       units=["mgsm-en", "mgsm-ru", "gsm8k"], t_en={"teacher": m["Qwen3-30B-A3B"], "units": ["mgsm-ru"]})
    cfg["eval"]["passk"] = None
    cfg["v8"] = {"design": "docs/DESIGN-v8-stage-order-language-2026-12-05.md", "alpha": 0.05,
                 "teacher": m["Qwen3-30B-A3B"], "students": [m["Qwen3-0.6B"]], "units": ["mgsm-ru", "mgsm-en"],
                 "low_resource_units": ["mgsm-ru"], "margin_pp": 10.0, "manipulation_min_pp": 30.0,
                 "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                 "cross": {"seeds": [1, 2], "condition": "T-en", "objective": "rkl_sample"},
                 "ten": {"seeds": [1, 2], "variant": "+ten"}, "keep": {"seeds": [3]}}
    return cfg


def test_v8_queue_end_to_end_plans_records_analysis_existing_status(grid_env, tmp_path, capsys):
    """Tiny models: the v8 queue runs (controls no other design provides are added), plans differ from their
    controls only where registered, records carry r at every measured point, the analysis pairs are complete,
    v3 analysis and diagnose do not read v8 tasks, the existing-run record reads grid and multilingual runs."""
    import json
    from opdgrid.analysis import collect as v3_collect
    from opdgrid.cli import main
    from opdgrid.grid import Context, build_plan, build_queue, format_status, load_config, next_task, run_queue, status
    from opdgrid.util import read_json, read_jsonl, write_json
    from opdgrid.v8 import analyze, records, report, write_v8
    over = _v8_overrides(grid_env, tmp_path / "runs")
    cfg = load_config(overrides=over)
    ctx = Context(cfg, root=tmp_path)
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    without = load_config(overrides={k: v for k, v in over.items() if k != "v8"})
    assert [t["id"] for t in build_queue(Context(without, root=tmp_path))] == [t["id"] for t in tasks
                                                                              if not t["block"].startswith("v8")]
    ctrl = sorted(t["id"] for t in tasks if t["block"] == "v8-control" and t["kind"] == "train")
    assert ctrl == sorted(["opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-ru/s1", "opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-ru/s2",
                           "opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-en/s1", "opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-en/s2",
                           "opd/0.6b/30b-a3b/T-en/mgsm-en/s1", "opd/0.6b/30b-a3b/T-en/mgsm-en/s2",
                           "rl/0.6b/mgsm-ru/s3", "rl/0.6b/mgsm-en/s3"])
    half = 40
    assert run_queue(ctx, max_tasks=half, log=lambda m: None) == half
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert all(r.get("r") is None and r.get("train_r") is None for r in rows if r["status"] == "missing")
    assert run_queue(ctx, log=lambda m: None) == len(tasks) - half
    assert next_task(ctx, build_queue(ctx)) is None
    # plans: the T-en reverse-KL run = its T-def control except the teacher prompt; RL after the T-en SFT = the
    # grid RL plan except the start adapter; the T-en SFT = the grid SFT except the targets of the v8 units
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    a, b = g("opd/0.6b/30b-a3b/T-en+rkl_sample/mgsm-ru/s1"), g("opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-ru/s1")
    assert a["objective"] == b["objective"] == "rkl_sample" and a["start"] == b["start"]
    assert {s["condition"] for s in a["steps"]} == {"T-en"} and [dict(s, condition="T-en") for s in b["steps"]] == a["steps"]
    drop = lambda p: {k: v for k, v in p.items() if k not in ("steps", "condition", "snapshot_every")}  # noqa: E731
    assert drop(a) == drop(b), {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    r1, r0 = g("rl+ten/0.6b/mgsm-ru/s2"), g("rl/0.6b/mgsm-ru/s2")
    assert r1["start"]["task"] == "handoff+ten/0.6b/s2" and r0["start"]["task"] == "handoff/0.6b/s2"
    assert {k: v for k, v in r1.items() if k not in ("start", "snapshot_every")} == \
        {k: v for k, v in r0.items() if k not in ("start", "snapshot_every")}
    h1, h0 = g("handoff+ten/0.6b/s1"), g("handoff/0.6b/s1")
    assert [(x["item"], x["unit"]) for x in h1["targets"]] == [(x["item"], x["unit"]) for x in h0["targets"]] or \
        h1["composition"].keys() == h0["composition"].keys()
    assert build_plan(ctx, by["handoff+ten/0.6b/s1"]) == h1
    t_en = read_json(ctx.runs / "grid" / "targets/30b-a3b/mgsm-ru/s1/T-en" / "task.json")
    assert t_en["params"]["condition"] == "T-en"
    ups = read_jsonl(ctx.runs / "grid" / "rl+ten/0.6b/mgsm-ru/s1" / "updates.jsonl")
    assert all("r" in u and len(u["r"]) == len(u["c"]) for u in ups)
    ev = ctx.complete("opd/0.6b/30b-a3b/T-en+rkl_sample/mgsm-ru/s1/eval")
    assert ev["language"]["r"] is not None and ev["language"]["responses"] > 0
    cv = ctx.complete("rl+ten/0.6b/mgsm-ru/s1/curve")
    assert all(p["language"]["r"] is not None for p in cv["points"].values())
    # records
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert check["runs"] == 4 + 4 + 8 and check["finished"] == check["runs"] == check["curves"]
    tb = [r for r in rows if r["series"] == "train_batch"]
    assert tb and all(r["train_r"] is not None and r["train_language_match"] is not None for r in tb)
    he = [r for r in rows if r["series"] == "heldout_eval"]
    assert he and all(r["status"] == "measured" and r["r"] is not None for r in he)
    assert {r["arm"] for r in rows} == {"T-en+rkl_sample", "rl+ten", "T-def+rkl_sample", "T-en", "rl"}
    # analysis: every pair present, values equal the evaluations
    res = analyze(ctx)
    t = res["tests"]
    assert [t[k]["pairs_expected"] for k in ("V1", "V2", "V3", "V4", "V5", "V6")] == [4, 2, 4, 4, 1, 4]
    assert all(t[k]["pairs"] == t[k]["pairs_expected"] for k in t)
    assert res["families"]["primary"]["complete"]
    rr = lambda id: 100 * ctx.complete(id)["language"]["r"] if "language" in ctx.complete(id) else None  # noqa: E731
    from opdgrid.v8 import eval_values
    e = lambda id: eval_values(ctx, id)["r"]  # noqa: E731
    d3 = [e(f"rl+ten/0.6b/{u}/s{s}/eval") - e(f"start+ten/0.6b/s{s}/{u}") for u in ("mgsm-ru", "mgsm-en") for s in (1, 2)]
    assert abs(t["V3"]["mean"] - sum(d3) / 4) < 1e-9
    assert rr("rl+ten/0.6b/mgsm-ru/s1/eval") == e("rl+ten/0.6b/mgsm-ru/s1/eval")
    # v3 analysis and the v6-v7 style collectors do not read v8 tasks
    assert all(k[5] in (1, 2) for k in v3_collect(ctx))
    assert not any("+ten" in str(k) or "T-en+rkl" in str(k) for k in v3_collect(ctx))
    # existing-run record: grid runs at the grid seeds and a fake multilingual runs/ tree
    ml = tmp_path / "ml" / "runs" / "main"
    for id, r in (("start/s87-u32/ru", 0.9), ("g/rl-ru-s87/eval-ru", 0.7), ("g/opd-ru-s87/eval-ru", 0.85),
                  ("i/opd-ten-ru-s87/eval-ru", 0.2), ("start/s97-u32/ru", 0.8), ("g/rl-ru-s97/eval-ru", 0.8),
                  ("w/sft-W-s301/eval-a-zh", 0.6), ("w/rl-W-s301/eval-zh", 0.4),
                  ("w/sft-W-s311/eval-a-zh", 0.5), ("w/rl-W-s311/eval-zh", 0.45)):
        write_json(ml / id / "COMPLETE.json", {"combined": {"r_acc": r, "acc": 0.5}})
    path, result = write_v8(ctx, mlopd_runs=tmp_path / "ml" / "runs")
    ex = result["existing"]
    assert ex["mlopd"]["handoff_stage2"]["arms_pooled"]["rl"]["n"] == 2
    assert abs(ex["mlopd"]["handoff_stage2"]["arms_pooled"]["rl"]["d_r_mean"] - (-10.0)) < 1e-9
    assert abs(ex["mlopd"]["washout_english_rl"]["by_arm_non_english"]["W"]["d_r_mean"] - (-12.5)) < 1e-9
    assert "rl" in ex["grid"]["arms_pooled"] and "T-en @30b-a3b" in ex["grid"]["arms_pooled"]
    assert not any("+ten" in k for k in ex["grid"]["cells"])          # v8 arms are not "existing"
    text = report(result)
    assert "V1" in text and "V6" in text and "transfer ratio" in text and "manipulation check" in text
    conf = tmp_path / "v8.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v8", "--mlopd-runs", str(tmp_path / "ml" / "runs")])
    main(["--config", str(conf), "--root", str(tmp_path), "v8", "--records"])
    main(["--config", str(conf), "--root", str(tmp_path), "v8", "--existing", "--mlopd-runs", str(tmp_path / "nothing")])
    out = capsys.readouterr().out
    assert "design v8" in out and "v8 records:" in out and "PROBLEM" not in out and "existing runs" in out
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v8 rKL T-en" in screen and "v8 RL after T-en SFT" in screen and "screen counts disagree" not in screen, screen
    assert "SFT+ten" in screen and "T-en+rkl_sample" in screen


def test_v8_registered_tests_holm_manipulation_on_synthetic_records(tmp_path):
    """Synthetic E_u records (r stored as the v8 evaluations store it) for the registered configs: pair counts
    (48 per primary test), Holm within each family, no verdicts while a family is incomplete, built-in effects
    recovered (forward KL moves r 60 pp, reverse KL 5 pp, RL within +-2 pp), the manipulation check."""
    import random
    import pytest
    from opdgrid.grid import PAIR, Context, build_queue, load_config
    from opdgrid.stats import holm
    from opdgrid.util import write_json
    from opdgrid.v8 import analyze, arm_ids, report
    cfg = load_config(V8_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}})
    ctx = Context(cfg, root=tmp_path)
    queue = {t["id"] for t in build_queue(ctx)}
    rng = random.Random(0)
    shift = {"start": 90, "start+ten": 20, "rl": 89, "rl+ten": 21, "fkl_tdef": 88, "fkl_ten": 28, "rkl_tdef": 89,
             "rkl_ten": 84}

    def write(skip=()):
        for (lab, s, u, seed), id in arm_ids(cfg).items():
            assert id in queue, id
            if seed in skip:
                continue
            r = shift[lab] + rng.gauss(0, 3)
            out = ctx.runs / PAIR / id
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "COMPLETE.json", {"acc": 0.6 + rng.gauss(0, 0.02), "strict_acc": 0.5, "task": id,
                                               "language": {"r": r / 100, "language_match": r / 100}})
    res = analyze(ctx)          # nothing finished: every test reports 0 pairs and no verdict, no crash
    assert all(r["pairs"] == 0 and r["verdict"].startswith("partial") and r["p_holm"] is None
               for r in res["tests"].values())
    assert res["manipulation"]["ok"] is None and "V1" in report(res)
    ctx = Context(cfg, root=tmp_path)
    write(skip=(531,))
    res = analyze(ctx)
    assert not res["families"]["primary"]["complete"] and "partial" in res["tests"]["V2"]["verdict"]
    assert res["tests"]["V2"]["pairs"] == 36 and res["tests"]["V1"]["pairs"] == 48
    ctx = Context(cfg, root=tmp_path)
    write()
    res = analyze(ctx)
    t = res["tests"]
    assert [t[k]["pairs"] for k in ("V1", "V2", "V3", "V4", "V5", "V6")] == [48, 48, 48, 48, 16, 48]
    for fam in (("V1", "V2", "V3"), ("V4", "V5", "V6")):
        adj = holm({k: t[k]["p"] for k in fam})
        assert all(t[k]["p_holm"] == pytest.approx(adj[k]) for k in fam)
    assert t["V1"]["mean"] == pytest.approx(55, abs=2) and t["V1"]["verdict"] == "supported"
    assert t["V2"]["verdict"].startswith("equivalent") and t["V3"]["verdict"].startswith("equivalent")
    assert t["V4"]["verdict"].startswith("equivalent") and t["V2"]["p_negative"] is not None
    assert res["manipulation"]["ok"] and res["manipulation"]["mean_pp"] == pytest.approx(70, abs=2)
    m = res["measured"]
    assert m["transfer_ratio_fkl"] == pytest.approx(60 / 70, abs=0.05) and m["transfer_ratio_rkl"] == pytest.approx(5 / 70, abs=0.05)
    assert t["V1"]["signflip"]["clusters"] == 16 and t["V5"]["signflip"]["clusters"] == 16
    assert {t[k]["alternative"] for k in t} == {"greater", "equivalence", "two-sided"}
    assert all(not t[k]["verdict"].startswith(("partial", "no test")) and t[k]["p_holm"] is not None for k in t)
    assert "Holm" in report(res)


def test_v8_t_en_targets_sample_the_teacher_with_the_t_en_prompt(grid_env, tmp_path, monkeypatch):
    """The real target path (source "teacher", not the test-only reference text): the v8 T-en target task samples
    the handoff teacher with the T-en system message, the T-def task of the same seed without it."""
    from opdgrid import measure
    from opdgrid.grid import Context, build_queue, execute, load_config
    over = _v8_overrides(grid_env, tmp_path / "runs")
    over["teacher_targets"] = {"samples": 2, "source": "teacher", "label": "opdgrid-teacher-target"}
    ctx = Context(load_config(overrides=over), root=tmp_path)
    by = {t["id"]: t for t in build_queue(ctx)}
    seen = []
    real = measure.generate

    def spy(runtime, problems, **kw):
        seen.append(kw["condition"])
        return real(runtime, problems, **kw)
    monkeypatch.setattr(measure, "generate", spy)
    from opdgrid.tasks.mgsm_prompts import TEACHER_EN_SYSTEM, teacher_messages
    for id, cond in (("targets/30b-a3b/mgsm-ru/s1/T-en", "T-en"), ("targets/30b-a3b/mgsm-ru/s1", "T-def")):
        seen.clear()
        execute(ctx, by[id])
        assert seen == [cond] and ctx.complete(id)["source"] == "teacher"
    assert teacher_messages("q", "T-en")[0]["content"] == TEACHER_EN_SYSTEM



# ================================================================ design v9 (docs/DESIGN-v9-replication-family-2026-12-08.md)
V9_CONFIGS = V8_CONFIGS + ",configs/v9.json"


def test_prereg_fingerprint_designs_3_to_8_unchanged_with_v9(tmp_path):
    """The code changed for design v9 still builds the same v3-v8 queue and plans and gives the same v3-v8 analyses
    as the code before v9 (origin/main 69d2fa6, configs v4-v8), with the v9 tasks and their records present; and
    the digests of configs/prereg-v8.json (v3-v7 with v8 present) still hold with v9 present."""
    import json
    reg = json.load(open("configs/prereg-v9.json"))["v8_unchanged"]["fingerprint"]
    got = registration_fingerprint(V9_CONFIGS, tmp_path / "a", exclude=("v9",), later=("v7", "v8"))
    assert got == reg
    v7 = json.load(open("configs/prereg-v8.json"))["v7_unchanged"]["fingerprint"]
    assert registration_fingerprint(V9_CONFIGS, tmp_path / "b", exclude=("v8", "v9"), later=("v7",)) == v7


def test_v9_registered_queue_counts_ids_and_isolation(tmp_path):
    """The registered configs: v9 tasks after the v8 ones, v3-v8 tasks unchanged; block counts; every dependency is
    in the queue; OLMo cells on 2 GPUs with their own targets and SFT; the lr arms read the v7 selection; the
    English-only SFT runs wait on the gate; th/sw start from the existing grid handoff."""
    import json
    from collections import Counter
    from opdgrid.grid import Context, build_queue, load_config
    over = {"paths": {"runs": str(tmp_path / "r")}}
    old = build_queue(Context(load_config(V8_CONFIGS, over), root=tmp_path))
    tasks = build_queue(Context(load_config(V9_CONFIGS, over), root=tmp_path))
    assert json.dumps(tasks[:len(old)], sort_keys=True) == json.dumps(old, sort_keys=True)
    assert len({t["id"] for t in tasks}) == len(tasks)
    v9 = tasks[len(old):]
    assert all(t["block"].startswith("v9") for t in v9)
    assert Counter(t["block"] for t in v9) == {
        "v9-olmo-setup": 152, "v9-olmo": 552, "v9-olmo-curve": 276, "v9-lowres-setup": 32, "v9-lowres": 64,
        "v9-lowres-curve": 32, "v9-strong-setup": 76, "v9-strong-gate": 1, "v9-strong": 96, "v9-strong-curve": 48,
        "v9-lr-setup": 116, "v9-lr": 288, "v9-lr-curve": 144, "v9-size": 120, "v9-size-curve": 60}
    by = {t["id"]: t for t in tasks}
    for t in v9:
        for d in t["deps"]:
            assert d in by, (t["id"], d)
        if t["kind"] == "train" and t["params"]["plan"] != "handoff":
            assert t["params"]["snapshot_every"] == 25 and f"{t['id']}/curve" in by and f"{t['id']}/eval" in by
    S, T = "olmo-3-7b-instruct", "olmo-3.1-32b-instruct"
    o = by[f"opd/{S}/{T}/T-def+rkl_sample/gsm8k/s511"]
    assert o["gpus"] == 2 and o["params"]["teacher"] == "allenai/Olmo-3.1-32B-Instruct" and o["params"]["start"] == f"handoff/{S}/s511"
    h = by[f"handoff/{S}/s511"]
    assert h["params"]["target_tasks"]["mbpp"] == f"targets/{T}/mbpp/s511" and len(h["params"]["target_tasks"]) == 9
    assert by[f"targets/{T}/mgsm-bn/s87"]["params"]["teacher"] == "allenai/Olmo-3.1-32B-Instruct"
    assert by[f"rl+u128/{S}/algebra/s87"]["params"]["updates"] == 128 and by[f"rl+u128/{S}/algebra/s87"]["params"]["rollout_budget"] is None
    assert f"opd/{S}/{T}/T-def+fkl/gsm8k/s87" in by and f"opd/{S}/{T}/T-def+fkl/gsm8k/s501" not in by
    assert by[f"opd/{S}/{T}/T-en+rkl_sample/mgsm-ja/s531"]["params"]["condition"] == "T-en"
    lr = by["opd/8b/30b-a3b/T-def+rkl_sample+lrsel/number_theory/s561"]
    assert lr["params"]["lr_select"] == "v7/select/rkl_sample/8b/30b-a3b" and "v7/select/rkl_sample/8b/30b-a3b" in lr["deps"]
    assert by["rl+lrsel/8b/mbpp/s541"]["params"]["lr_select"] == "v7/select/rl/8b"
    assert by["handoff/0.6b/s571"]["block"] == "v9-lr-setup" and by["targets/30b-a3b/kc-algorithm/s541"]["block"] == "v9-lr-setup"
    g = by["v9/gate/tenstrong"]
    assert len(g["params"]["pairs"]) == 48 and g["params"]["threshold_pp"] == 30.0
    st = by["rl+tenstrong/4b/mgsm-ja/s97"]
    assert st["params"]["gate"] == "v9/gate/tenstrong" and "v9/gate/tenstrong" in st["deps"]
    assert st["params"]["start"] == "handoff+tenstrong/4b/s97"
    tg = by["targets/30b-a3b/mgsm-de/s97/T-en-strong"]["params"]
    assert tg["condition"] == "T-en" and tg["samples"] == 16 and tg["target_r_max"] == 0.2
    assert by["handoff+tenstrong/4b/s97"]["params"]["target_tasks"]["mgsm-de"] == "targets/30b-a3b/mgsm-de/s97/T-en-strong"
    assert by["rl/1.7b/mgsm-th/s511"]["params"]["start"] == "handoff/1.7b/s511" and by["start/8b/s531/mgsm-sw"]["params"]["language"]
    assert by["opd/14b/30b-a3b/T-en+rkl_sample/mgsm-bn/s127"]["block"] == "v9-size"
    assert by["opd/14b/30b-a3b/T-def+rkl_sample/mgsm-bn/s127"]["block"] == "v5-objective"      # control exists
    assert by["opd/4b/30b-a3b/T-def+rkl_sample/mgsm-de/s521"]["block"] == "v6-replicate"
    assert by["opd/1.7b/30b-a3b/T-en+rkl_sample/mgsm-de/s501"]["block"] == "v9-size"


def _v9_overrides(env, olmo, runs):
    m = env["models"]
    cfg = _v7_overrides(env, runs)
    cfg["v6"]["updates"] = {"arm": "rl", "variant": "+u128", "updates": 4, "rollout_budget": None,
                            "students": [m["Qwen3-0.6B"], m["Qwen3-1.7B"]], "seeds": [1, 2], "plan_responses_factor": 3.2}
    rec = {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2}
    cfg["model_settings"] = {olmo["student"]: {"stop_tokens": ["<|im_end|>"]},
                             olmo["teacher"]: {"template_from": olmo["student"], "stop_tokens": ["<|im_end|>"]}}
    cfg["v9"] = {"design": "docs/DESIGN-v9-replication-family-2026-12-08.md", "alpha": 0.05, "record": rec,
                 "olmo": {"student": olmo["student"], "teacher": olmo["teacher"], "seeds": [1, 5], "fkl_seeds": [1],
                          "ten_units": ["mgsm-en"], "margin_pp": 1.0, "language_margin_pp": 10.0,
                          "u128": {"variant": "+u128", "updates": 4, "rollout_budget": None, "plan_responses_factor": 3.2}},
                 "lowres": {"units": ["mgsm-ru", "mgsm-zh"], "students": [m["Qwen3-1.7B"]], "seeds": [3],
                            "low": ["mgsm-ru", "mgsm-zh"], "high": ["mgsm-en"]},
                 "tenstrong": {"students": [m["Qwen3-0.6B"]], "units": ["mgsm-en"], "seeds": [1], "variant": "+tenstrong",
                               "target_samples": 3, "target_r_max": 0.2, "manipulation_min_pp": 1e9, "margin_pp": 10.0},
                 "lrseed": {"seeds": [4]},
                 "sizelang": {"teacher": m["Qwen3-30B-A3B"], "students": [m["Qwen3-1.7B"]], "seeds": [1, 2],
                              "new_seed_students": [m["Qwen3-1.7B"]], "new_seeds": [3], "units": ["mgsm-en"],
                              "all_students": [m["Qwen3-0.6B"], m["Qwen3-1.7B"]]},
                 "matched": {"teacher": m["Qwen3-30B-A3B"], "students": [m["Qwen3-0.6B"], m["Qwen3-1.7B"]],
                             "seeds": [1, 2], "margin_pp": 1.0},
                 "lid": {"repo": "none", "revision": "none", "file": "none", "sha256": "none"}}
    return cfg


def test_v9_queue_end_to_end_olmo_gate_records_analysis_status(grid_env, olmo_env, tmp_path, capsys):
    """Tiny models (Qwen and OLMo 3 architectures): the v9 queue runs; OLMo prompts use one chat template and stop
    at <|im_end|>; a failed gate makes the English-only SFT runs record skipped (and the queue ends), a passed gate
    lets them train; v9 plans equal their controls except where registered; records carry training-batch and
    held-out series (and r) for every finished run; the analysis, matched GPU-hours, the GlotLID check (stub
    identifier), the CLI and the status screen work; v3-v8 analyses do not read v9 tasks."""
    import json
    import shutil
    from opdgrid.analysis import collect as v3_collect
    from opdgrid.cli import main
    from opdgrid.grid import Context, build_plan, build_queue, format_status, load_config, next_task, run_queue, status
    from opdgrid.util import read_json, read_jsonl
    from opdgrid.v9 import analyze, records, report, write_v9
    import conftest
    over = _v9_overrides(grid_env, olmo_env, tmp_path / "runs")
    cfg = load_config(overrides=over)
    ctx = Context(cfg, root=tmp_path)
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    without = load_config(overrides={k: v for k, v in over.items() if k not in ("v9", "model_settings")})
    assert [t["id"] for t in build_queue(Context(without, root=tmp_path))] == [t["id"] for t in tasks
                                                                              if not t["block"].startswith("v9")]
    # OLMo runtime: the teacher-only runtime renders with the student's template and stops at <|im_end|>
    rt = ctx.runtime(teacher=olmo_env["teacher"])
    text = rt.tokenizer.decode(rt.render([{"role": "user", "content": "hi"}]))
    assert "SYSTEM-SEVEN" in text and "SYSTEM-32" not in text
    assert rt.tokenizer.convert_tokens_to_ids("<|im_end|>") in rt.eos and rt.tokenizer.eos_token_id in rt.eos
    assert run_queue(ctx, log=lambda m: None, gpus=2) == len(tasks)    # OLMo 7B + 32B cells need 2 GPUs
    assert next_task(ctx, build_queue(ctx), gpus=2) is None
    gate = ctx.complete("v9/gate/tenstrong")
    assert gate["passed"] is False and "manipulation failed" in gate["reason"]
    for id in ("rl+tenstrong/0.6b/mgsm-en/s1", "rl+tenstrong/0.6b/mgsm-en/s1/eval", "rl+tenstrong/0.6b/mgsm-en/s1/curve"):
        assert "manipulation failed" in ctx.complete(id)["skipped"]
    assert not (ctx.runs / "grid" / "rl+tenstrong/0.6b/mgsm-en/s1" / "plan.json").exists()
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    # plans: OLMo rkl and fkl differ only by the objective; the T-en arm only by the teacher prompt
    S, T = "olmo-3-7b-instruct", "olmo-3.1-32b-instruct"
    a, b = g(f"opd/{S}/{T}/T-def+rkl_sample/gsm8k/s1"), g(f"opd/{S}/{T}/T-def+fkl/gsm8k/s1")
    assert {k: v for k, v in a.items() if k != "objective"} == {k: v for k, v in b.items() if k != "objective"}
    c = g(f"opd/{S}/{T}/T-en+rkl_sample/mgsm-en/s5")
    assert {s["condition"] for s in c["steps"]} == {"T-en"} and c["start"]["task"] == f"handoff/{S}/s5"
    h = g(f"handoff/{S}/s1")
    assert set(h["composition"]) == {"mgsm-en", "gsm8k"}
    assert read_json(ctx.runs / "grid" / f"handoff/{S}/s1" / "task.json")["params"]["target_tasks"]["gsm8k"] == f"targets/{T}/gsm8k/s1"
    # lr arms: the v7 selection's lr, like the v7 seed-B runs
    sel = ctx.complete("v7/select/rkl_sample/0.6b/1.7b")["lr"]
    assert g("opd/0.6b/1.7b/T-def+rkl_sample+lrsel/gsm8k/s4")["lr"] == sel
    x, y = g("opd/0.6b/1.7b/T-def+rkl_sample+lrsel/gsm8k/s4"), g("opd/0.6b/1.7b/T-def+rkl_sample+lrsel/gsm8k/s3")
    assert {k for k in x if x[k] != y[k]} <= {"seed", "steps", "start", "adapter_seed"}
    # size and th/zh runs record r
    ev = ctx.complete("opd/1.7b/30b-a3b/T-en+rkl_sample/mgsm-en/s3/eval")
    assert ev["language"]["r"] is not None
    assert ctx.complete("rl/1.7b/mgsm-zh/s3/curve")["points"]["0"]["language"] is not None
    # records
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert check["skipped"] == 1 and check["finished"] == check["runs"] == check["curves"]
    assert {r["series"] for r in rows} == {"train_batch", "heldout_eval", "heldout_eval_full"}
    lang_runs = {r["run"] for r in rows if r["unit"].startswith("mgsm-") and "+lrsel" not in r["run"]}   # v7-like arms: no r
    assert all(r.get("r") is not None for r in rows if r["run"] in lang_runs and r["series"] != "train_batch")
    assert all(r.get("train_strict_reward") is not None for r in rows if r["series"] == "train_batch")
    # analysis (GlotLID replaced by the stub identifier) and CLI
    res = analyze(ctx, lid_identifier=conftest.StubIdentifier())
    t = res["tests"]
    assert t["O1"]["pairs"] == t["O1"]["pairs_expected"] == 4 and t["O2"]["pairs"] == 2 and t["O5"]["pairs"] == 2
    assert t["L1"]["pairs"] == t["L1"]["pairs_expected"] == 2
    assert t["T1"]["verdict"].startswith("not run: v9/gate/tenstrong") or t["T1"]["verdict"].startswith("not run")
    assert t["W1"]["pairs"] == 1 and t["S2"]["pairs_expected"] == 1
    assert t["M1"]["pairs"] == t["M1"]["pairs_expected"] == 8
    rows_m = res["measured"]["matched"]["rows"]
    assert all(r["rkl_gpu_hours"] > 0 and r["acc"]["rl_at_equal_gpu"] is not None for r in rows_m)
    assert res["lid"]["status"] == "ok" and res["lid"]["languages"]
    assert res["families"]["olmo primary"]["complete"]
    text = report(dict(res, records=check))
    assert "O1" in text and "matched" in text and "lid" in text and "skipped by the gate" in text
    assert not any("olmo" in str(k) for k in v3_collect(ctx))
    # gate passes: the skipped runs are cleared and train
    for id in ("v9/gate/tenstrong", "rl+tenstrong/0.6b/mgsm-en/s1", "rl+tenstrong/0.6b/mgsm-en/s1/eval",
               "rl+tenstrong/0.6b/mgsm-en/s1/curve"):
        shutil.rmtree(ctx.runs / "grid" / id, ignore_errors=True)   # eval and curve live inside the run directory
    over["v9"]["tenstrong"]["manipulation_min_pp"] = -1e9
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert run_queue(ctx, log=lambda m: None, gpus=2) == 4
    assert ctx.complete("v9/gate/tenstrong")["passed"] is True
    assert ctx.complete("rl+tenstrong/0.6b/mgsm-en/s1")["updates"] >= 1 and not ctx.complete("rl+tenstrong/0.6b/mgsm-en/s1").get("skipped")
    assert g("rl+tenstrong/0.6b/mgsm-en/s1")["start"]["task"] == "handoff+tenstrong/0.6b/s1"
    path, rows, check = records(ctx)
    assert check["ok"] and check["skipped"] == 0, check["problems"]
    conf = tmp_path / "v9.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v9", "--records"])
    main(["--config", str(conf), "--root", str(tmp_path), "v9"])          # GlotLID missing: reported, no crash
    out = capsys.readouterr().out
    assert "v9 records:" in out and "PROBLEM" not in out and "design v9" in out and "DIAGNOSIS" in out
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v9 OLMo arms" in screen and "v9 SFT check" in screen and "screen counts disagree" not in screen, screen


def test_v9_english_only_targets_keep_only_english_correct_samples(grid_env, tmp_path, monkeypatch):
    """The real target path (source teacher): the tenstrong target task samples the T-en teacher target_samples
    times and keeps only a correct sample whose target-language r <= target_r_max."""
    from opdgrid import measure
    from opdgrid.grid import Context, build_queue, execute, load_config
    m = grid_env["models"]
    over = _v8_overrides(grid_env, tmp_path / "runs")
    over["teacher_targets"] = {"samples": 2, "source": "teacher", "label": "opdgrid-teacher-target"}
    over["v9"] = {"design": "x", "alpha": 0.05,
                  "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                  "tenstrong": {"students": [m["Qwen3-0.6B"]], "units": ["mgsm-ru"], "seeds": [1],
                                "variant": "+tenstrong", "target_samples": 3, "target_r_max": 0.2,
                                "manipulation_min_pp": 30.0, "margin_pp": 10.0}}
    ctx = Context(load_config(overrides=over), root=tmp_path)
    by = {t["id"]: t for t in build_queue(ctx)}
    seen = []

    def fake(runtime, problems, *, samples, condition, **kw):
        from opdgrid.records import response_rows
        seen.append((condition, samples))
        texts, probs, ids, extras = [], [], [], []
        for p in problems:
            for j in range(samples):   # sample 0: Russian and correct, 1: English and wrong, 2: English and correct
                text = {0: f"Ответ.\n#### {p['gold']}", 1: "The answer.\n#### 0", 2: f"The answer.\n#### {p['gold']}"}[j]
                i = runtime.tokenizer.encode(text, add_special_tokens=False) + [runtime.eos[0]]
                texts.append(text), probs.append(p), ids.append(i), extras.append({"sample": j, "response_ids": i})
        rows = response_rows(texts, probs, response_ids=ids, truncated=[False] * len(texts), identifier=kw.get("identifier"),
                             extras=extras)
        assert [r["r"] for r in rows[:3]] == [1.0, 0.0, 0.0]
        return rows, {}
    monkeypatch.setattr(measure, "generate", lambda runtime, problems, **kw: fake(runtime, problems, **kw))
    execute(ctx, by["targets/30b-a3b/mgsm-ru/s1/T-en-strong"])
    assert seen == [("T-en", 3)]
    c = ctx.complete("targets/30b-a3b/mgsm-ru/s1/T-en-strong")
    assert c["target_r_max"] == 0.2 and c["samples"] == 3 and c["verified"] == c["items"] > 0
    import json
    targets = json.load(open(ctx.runs / "grid" / "targets/30b-a3b/mgsm-ru/s1/T-en-strong" / "targets.json"))
    dec = [ctx.runtime(teacher=m["Qwen3-30B-A3B"]).decode(v["response_ids"]) for v in targets.values() if v]
    assert dec and all("The answer" in x for x in dec), (dec, targets)
    assert {v["teacher_sample"] for v in targets.values() if v} == {2}


def test_v9_registered_tests_holm_and_gate_on_synthetic_records(tmp_path):
    """Synthetic E_u records for the registered configs: pair counts of every registered test, Holm within each
    family, no verdicts while a family is incomplete, built-in effects recovered (OLMo rkl = rl within 1 pp, rkl >
    fkl by 5 pp, size slope positive, low-resource drift), and T1 not run when the gate failed."""
    import random
    import pytest
    from opdgrid.grid import PAIR, Context, build_queue, load_config
    from opdgrid.stats import holm
    from opdgrid.util import model_size, write_json
    from opdgrid.v9 import analyze
    cfg = load_config(V9_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}})
    ctx = Context(cfg, root=tmp_path)
    res = analyze(ctx, with_lid=False)
    assert all(r["pairs"] == 0 and (r["verdict"].startswith("partial") or r["verdict"] == "no test")
               for r in res["tests"].values())
    rng = random.Random(0)
    for t in build_queue(ctx):
        if t["kind"] != "eval" or t["params"].get("curve") or t["params"].get("split"):
            continue
        id, p = t["id"], t["params"]
        acc, r = 60 + rng.gauss(0, 1), 90 + rng.gauss(0, 1)
        if "T-def+fkl" in id:
            acc -= 5
        if "T-en+rkl_sample" in id:
            size = model_size(p["student"]) if "olmo" not in id else 0.6
            r -= 3 * math.log2(size / 0.3)
        if id.startswith("rl/") and p["unit"] in ("mgsm-bn", "mgsm-th", "mgsm-sw"):
            r -= 10
        out = ctx.runs / PAIR / id
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "COMPLETE.json", {"acc": acc / 100, "strict_acc": (acc - 2) / 100, "task": id,
                                           "language": {"r": r / 100, "language_match": 1.0}})
    write_json(ctx.runs / PAIR / "v9/gate/tenstrong" / "COMPLETE.json",
               {"passed": False, "reason": "manipulation failed: mean r difference 3.00 pp < 30 pp over 48 pairs"})
    ctx = Context(cfg, root=tmp_path)
    res = analyze(ctx, with_lid=False)
    t = res["tests"]
    assert {k: t[k]["pairs"] for k in ("O1", "O2", "O3", "O4", "O5", "O6", "L1", "L2", "S1", "S2", "W1")} == \
        {"O1": 72, "O2": 36, "O3": 72, "O4": 72, "O5": 24, "O6": 72, "L1": 72, "L2": 72, "S1": 12, "S2": 12, "W1": 16}
    assert t["T1"]["verdict"].startswith("not run: manipulation failed")
    for fam in (("O1", "O2", "O3"), ("O4", "O5", "O6"), ("L1", "L2")):
        adj = holm({k: t[k]["p"] for k in fam})
        assert all(t[k]["p_holm"] == pytest.approx(adj[k]) for k in fam)
    assert t["O1"]["verdict"].startswith("equivalent") and t["O2"]["verdict"] == "supported"
    assert t["S1"]["verdict"] == "supported" and t["S1"]["mean"] == pytest.approx(3, abs=0.5)
    assert t["W1"]["verdict"] == "differs, negative" and t["W1"]["mean"] == pytest.approx(-10, abs=1)
    assert t["L1"]["signflip"]["clusters"] == 8 and t["O1"]["signflip"]["clusters"] == 8
    assert res["measured"]["lrseed"]["pooled_with_v7_seed_b"]["acc"]["signflip"]["clusters"] == 16
    assert t["M1"]["pairs"] == 0 and not res["families"]["matched"]["complete"]   # no curves or rows here


def test_compact_status_live_nodes_and_open_blocks(tmp_path):
    """Default status counts experiments (a training run with its evaluations), not tasks; live nodes only; open
    groups with the step they are at; finished versions on one line; preparation separate; ASCII only."""
    import time
    from opdgrid import status as st
    now = time.time()

    def rec(tid, block, kind, state, host=None, why=None):
        return {"id": tid, "block": block, "kind": kind, "state": state, "host": host, "why": why, "gpus": 1}
    records = []
    for i in range(5):
        records += [rec(f"rl/0.6b/mgsm-de/s{i}", "rl", "train", "done"), rec(f"rl/0.6b/mgsm-de/s{i}/eval", "rl", "eval", "done"),
                    rec(f"rl/0.6b/mgsm-de/s{i}/passk", "rl-passk", "eval", "done")]
    records += [rec("targets/olmo/mgsm-en/s87", "v9-olmo-setup", "teacher_targets", "running", "n01")]
    for i in range(4):
        tid = f"rl/olmo-3-7b/mgsm-en/s{i}"
        records += [rec(tid, "v9-olmo", "train", ["done", "running", "waiting", "waiting"][i], "n01" if i == 1 else None),
                    rec(tid + "/eval", "v9-olmo", "eval", "running" if i == 0 else "waiting", "n01" if i == 0 else None),
                    rec(tid + "/curve", "v9-olmo-curve", "eval", "waiting")]
    records += [rec("rl/olmo-3-32b/mgsm-en/s0", "v9-size", "train", "person", "n02",
                    "failed 2 times, no more automatic retries · last error: CUDA out of memory")]
    workers = [{"host": "n01", "state": "running", "age": 5, "gpus": 4},
               {"host": "n02", "state": "idle", "age": 5, "gpus": 4},
               {"host": "dead9", "state": "gone", "age": 4000, "gpus": 4}]
    model = {"now": now, "runs": tmp_path, "records": records, "workers": workers, "measured": [],
             "eta": {"low": 3600., "high": 7200.}}
    model["overall"] = 1
    text = st.compact(model, root=tmp_path, width=120)
    print(text)
    lines = text.splitlines()
    assert lines[0].startswith("opd-multilingual status · code ")
    assert lines[1] == "counts: one = one experiment run"
    assert lines[2] == "preparation (shared tasks, not experiments): 0 of 1 done, 1 running"
    assert lines[-2] == "┃ LEFT 5 of 10   RUNNING 2 + 1 preparation tasks   DONE 5   FAILED 1   WAITING 2"
    assert lines[-1].endswith("· 1 node, 4 GPUs working")
    assert "   n01   3 tasks running: 2 v9 OLMo arms (evaluation, training), 1 preparation (v9 OLMo setup)" in lines
    assert "   rl/olmo-3-32b/mgsm-en/s0 · n02 · STOPPED · CUDA out of memory" in lines
    head = next(i for i, l in enumerate(lines) if l.startswith(" experiments "))
    assert lines[head + 2].split()[:7] == ["v9", "OLMo", "arms", "0/4", "2", "4", "0"]
    assert lines[head + 4].split()[:5] == ["total", "5/10", "2", "5", "1"]


def test_compact_status_shows_running_preparation_next_to_running(tmp_path):
    """12-15: nodes ran only shared preparation. RUNNING counts experiments with their own task on a GPU; the
    preparation tasks running stand next to it, never folded into the experiment count."""
    import time
    from opdgrid import status as st

    def rec(tid, block, kind, state, deps=(), host=None):
        return {"id": tid, "block": block, "kind": kind, "state": state, "host": host, "why": None, "gpus": 1,
                "deps": list(deps)}
    records = [rec("targets/a", "v9-olmo-setup", "teacher_targets", "running", host="n01"),
               rec("handoff/a", "handoff", "train", "waiting", ["targets/a"]),
               rec("targets/b", "v9-olmo-setup", "teacher_targets", "waiting")]
    for i in range(3):
        dep = ["handoff/a"] if i < 2 else ["targets/b"]
        records += [rec(f"rl/x/s{i}", "v9-olmo", "train", "waiting", dep),
                    rec(f"rl/x/s{i}/eval", "v9-olmo", "eval", "waiting", [f"rl/x/s{i}"])]
    records += [rec("rl/x/s9", "v9-olmo", "train", "done", ["targets/a"])]
    model = {"now": time.time(), "runs": tmp_path, "records": records, "measured": [], "eta": {},
             "workers": [{"host": "n01", "state": "running", "age": 5, "gpus": 4}]}
    lines = st.compact(model, root=tmp_path, width=120).splitlines()
    assert lines[2] == "preparation (shared tasks, not experiments): 0 of 3 done, 1 running"
    assert lines[-2] == "┃ LEFT 3 of 4   RUNNING 0 + 1 preparation tasks   DONE 1   FAILED 0   WAITING 3", lines[-2]


# ================================================================ design v10 (docs/DESIGN-v10-equal-gpu-time-2026-12-14.md)
V10_CONFIGS = V9_CONFIGS + ",configs/v10.json"


def test_prereg_fingerprint_designs_3_to_9_unchanged_with_v10(tmp_path):
    """The code changed for design v10 still builds the same v3-v9 queue and plans and gives the same v3-v9 analyses
    as the code before v10 (origin/main f87094d, configs v4-v9), with the v10 tasks and their records present."""
    import json
    reg = json.load(open("configs/prereg-v10.json"))["v9_unchanged"]["fingerprint"]
    got = registration_fingerprint(V10_CONFIGS, tmp_path / "a", exclude=("v10",), later=("v7", "v8", "v9"))
    assert got == reg


def test_v10_registered_queue_counts_ids_and_isolation(tmp_path):
    """The registered configs: 180 rl+gpu runs after the v9 tasks, each with its full evaluation and held-out curve;
    v3-v9 tasks unchanged; each run waits for its start, its reverse-KL run and its rl+u128 run (all in the queue)."""
    import json
    from collections import Counter
    from opdgrid.grid import Context, build_queue, load_config
    over = {"paths": {"runs": str(tmp_path / "r")}}
    old = build_queue(Context(load_config(V9_CONFIGS, over), root=tmp_path))
    tasks = build_queue(Context(load_config(V10_CONFIGS, over), root=tmp_path))
    assert json.dumps(tasks[:len(old)], sort_keys=True) == json.dumps(old, sort_keys=True)
    v10 = tasks[len(old):]
    assert Counter(t["block"] for t in v10) == {"v10-gpu": 360, "v10-gpu-curve": 180}
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    trains = [t for t in v10 if t["kind"] == "train"]
    assert len(trains) == 180 and {t["params"]["student"] for t in trains} == {
        "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B"}
    for t in trains:
        m = t["params"]["match_gpu"]
        assert all(d in by for d in t["deps"]) and set(t["deps"]) == {t["params"]["start"], m["opd"], m["rl"]}
        assert m["opd"].split("/")[2] == "30b-a3b" and "T-def+rkl_sample" in m["opd"]
        assert m["opd_gpus"] == by[m["opd"]]["gpus"] and m["rl_gpus"] == by[m["rl"]]["gpus"] == t["gpus"]
        assert t["params"]["rollout_budget"] is None and "updates" not in t["params"]
        src = by[m["rl"]]["params"]
        assert {k: v for k, v in src.items() if k != "updates"} == \
            {k: v for k, v in t["params"].items() if k != "match_gpu"}


def test_v10_match_updates_within_extended_and_capped(tmp_path):
    """v10_match: the first update where the rl+u128 cumulative GPU-seconds reach the reverse-KL run's; past the
    last update at the mean rate; at most max_updates."""
    import pytest
    from opdgrid.grid import PAIR, Context, load_config, v10_match
    from opdgrid.util import write_json
    ctx = Context(load_config(V10_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}}), root=tmp_path)

    def run(id, seconds):
        d = ctx.runs / PAIR / id
        d.mkdir(parents=True, exist_ok=True)
        (d / "updates.jsonl").write_text("".join(f'{{"seconds": {s}}}\n' for s in seconds))
        write_json(d / "COMPLETE.json", {"updates": len(seconds)})
    run("o", [10.] * 4)        # 40 s x 2 GPUs = 80 GPU-s
    run("r", [5., 15., 20., 30.])
    m = {"opd": "o", "rl": "r", "opd_gpus": 2, "rl_gpus": 2, "max_updates": 9}
    got = v10_match(ctx, m)
    assert got["target_gpu_seconds"] == 80 and got["updates"] == 3 and not got["extended"] and not got["capped"]
    run("o2", [50.] * 2)       # 200 GPU-s; rl total 140, mean 35 per update -> 4 + ceil(60 / 35) = 6
    got = v10_match(ctx, dict(m, opd="o2"))
    assert got["updates"] == 6 and got["extended"] and not got["capped"]
    got = v10_match(ctx, dict(m, opd="o2", max_updates=5))
    assert got["updates"] == 5 and got["capped"]
    with pytest.raises(RuntimeError):
        v10_match(ctx, dict(m, opd="missing"))


def _v10_overrides(env, runs):
    m = env["models"]
    cfg = _v6_overrides(env, runs)
    cfg["v10"] = {"design": "docs/DESIGN-v10-equal-gpu-time-2026-12-14.md", "alpha": 0.05,
                  "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                  "gpu": {"teacher": m["Qwen3-30B-A3B"], "students": [m["Qwen3-0.6B"], m["Qwen3-1.7B"]],
                          "seeds": [1, 2], "variant": "+gpu", "source_variant": "+u128", "max_updates": 7,
                          "margin_pp": 1.0, "plan_responses_factor": 3.2}}
    return cfg


def test_v10_queue_end_to_end_plans_records_analysis_status(grid_env, tmp_path, capsys):
    """Tiny models: the queue with v10 runs to the end; an rl+gpu plan equals its rl+u128 plan except for the number
    of updates (its steps continue the same order) and records how the number was set; records carry training-batch
    and held-out series for every run; the analysis, report, CLI and status screen work; v3-v6 analyses do not read
    v10 tasks."""
    import json
    import pytest
    from opdgrid.analysis import collect as v3_collect
    from opdgrid.cli import main
    from opdgrid.grid import Context, build_queue, format_status, load_config, next_task, run_queue, status
    from opdgrid.util import read_json, read_jsonl
    from opdgrid.v10 import analyze, records, report
    over = _v10_overrides(grid_env, tmp_path / "runs")
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    without = load_config(overrides={k: v for k, v in over.items() if k != "v10"})
    assert [t["id"] for t in build_queue(Context(without, root=tmp_path))] == [t["id"] for t in tasks
                                                                              if not t["block"].startswith("v10")]
    n = 2 * len(ctx.cfg["grid"]["units"]) * 2
    assert n >= 8 and sum(t["block"] == "v10-gpu" and t["kind"] == "train" for t in tasks) == n
    assert run_queue(ctx, log=lambda m: None, gpus=2) == len(tasks)
    assert next_task(ctx, build_queue(ctx), gpus=2) is None
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    seen = set()
    for t in tasks:
        if t["block"] != "v10-gpu" or t["kind"] != "train":
            continue
        a, b = g(t["id"]), g(t["params"]["match_gpu"]["rl"])
        mg = a["match_gpu"]
        assert 1 <= mg["updates"] <= 7 and len(a["steps"]) == mg["updates"] == ctx.complete(t["id"])["updates"]
        assert {k: v for k, v in a.items() if k not in ("steps", "match_gpu")} == \
            {k: v for k, v in b.items() if k != "steps"}
        k = min(len(a["steps"]), len(b["steps"]))
        assert a["steps"][:k] == b["steps"][:k]
        ups = read_jsonl(ctx.runs / "grid" / mg["rl"] / "updates.jsonl")
        opd = read_jsonl(ctx.runs / "grid" / mg["opd"] / "updates.jsonl")
        target = sum(r["seconds"] for r in opd) * mg["opd_gpus"]
        assert abs(mg["target_gpu_seconds"] - target) < 1e-2
        if not mg["extended"]:
            assert sum(r["seconds"] for r in ups[:mg["updates"]]) * mg["rl_gpus"] >= target - 1e-2
        seen.add(mg["extended"])
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert check["finished"] == check["runs"] == check["curves"] == n
    assert {r["series"] for r in rows} == {"train_batch", "heldout_eval", "heldout_eval_full"}
    res = analyze(ctx)
    t = res["tests"]
    assert all(t[k]["pairs"] == t[k]["pairs_expected"] == n for k in ("G1", "G2", "G3", "G4"))
    assert res["families"]["gpu primary"]["complete"] and t["G1"]["p_holm"] is not None
    per = res["measured"]["gpu"]["per_student"]
    assert set(per) == {"0.6b", "1.7b"} and all(e["n"] == n // 2 and e["median_spent_over_target"] for e in per.values())
    text = report(dict(res, records=check))
    assert "G1" in text and "equal training GPU-seconds" in text and f"v10 records: {n} runs" in text
    # v3-v6 analyses read no v10 evaluation: with distinctive v10 values (tiny models score alike) they equal the
    # analyses of the queue without v10 on the same run files
    for t in tasks:
        if t["block"] == "v10-gpu" and t["kind"] == "eval":
            f = ctx.runs / "grid" / t["id"] / "COMPLETE.json"
            c = read_json(f)
            c.update(acc=0.987, strict_acc=0.876)
            c.setdefault("combined", {}).update(acc=0.987, strict_acc=0.876)
            f.write_text(json.dumps(c))
    from opdgrid import analysis, v4, v6
    norm = lambda x: json.loads(json.dumps(x, default=str))  # noqa: E731
    for metric in ("acc", "strict_acc"):
        new, base = Context(load_config(overrides=over), root=tmp_path), Context(without, root=tmp_path)
        assert v3_collect(new, metric) == v3_collect(base, metric)
        assert norm(v4.analyze(new, metric)) == norm(v4.analyze(base, metric))
        assert norm(v6.analyze(new, metric)) == norm(v6.analyze(base, metric))
    new, base = Context(load_config(overrides=over), root=tmp_path), Context(without, root=tmp_path)
    assert norm(analysis.analyze(new)) == norm(analysis.analyze(base))
    assert analyze(new)["measured"]["gpu"]["rows"][0]["acc"]["rl_gpu"] == pytest.approx(98.7)
    conf = tmp_path / "v10.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v10", "--records"])
    main(["--config", str(conf), "--root", str(tmp_path), "v10"])
    out = capsys.readouterr().out
    assert "v10 records:" in out and "PROBLEM" not in out and "design v10" in out
    assert read_json(ctx.runs / "analysis" / "v10.json")["records"]["ok"]
    # the report path (one read of the queue and the records, forked analyses) prints the same text as the commands
    import subprocess
    import sys
    folder = tmp_path / "all"
    subprocess.run([sys.executable, "-m", "opdgrid.report_all", "--config", str(conf), "--root", str(tmp_path), "--dir",
                    str(folder), "--records", "--jobs", "4"], check=False, timeout=50, capture_output=True)
    assert (folder / "analysis.done").exists() and (folder / "v10-records.txt").stat().st_size
    for study in ("analyze", "v4", "v6", "v9", "v10"):
        if study in ("analyze", *over):
            capsys.readouterr()
            main(["--config", str(conf), "--root", str(tmp_path), study])
            assert capsys.readouterr().out == (folder / f"{study}.txt").read_text(), study
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v10 RL equal GPU-h" in screen and "screen counts disagree" not in screen, screen


def test_v10_registered_tests_on_synthetic_records(tmp_path):
    """Synthetic final evaluations for the registered configs: 180 pairs per test, Holm within each family, no
    verdict while a pair is missing, and a built-in effect recovered (reverse KL = RLVR at equal GPU time under
    last-number scoring, 3 pp below it under answer-line scoring)."""
    import random
    import pytest
    from opdgrid.grid import PAIR, Context, build_queue, load_config
    from opdgrid.stats import holm
    from opdgrid.util import write_json
    from opdgrid.v10 import analyze
    cfg = load_config(V10_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}})
    ctx = Context(cfg, root=tmp_path)
    res = analyze(ctx)
    assert all(r["pairs"] == 0 and r["verdict"].startswith("partial") for r in res["tests"].values())
    rng = random.Random(0)
    evals = [t for t in build_queue(ctx) if t["kind"] == "eval" and not t["params"].get("curve")
             and not t["params"].get("split") and (t["id"].startswith(("rl+gpu/", "rl+u128/"))
                                                   or "/30b-a3b/T-def+rkl_sample/" in t["id"])]
    for t in evals:
        acc = 60 + rng.gauss(0, 1)
        strict = acc - (5 if "rkl_sample" in t["id"] else 2)
        out = ctx.runs / PAIR / t["id"]
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "COMPLETE.json", {"acc": acc / 100, "strict_acc": strict / 100, "task": t["id"]})
    missing = ctx.runs / PAIR / "rl+gpu/14b/mbpp/s127/eval" / "COMPLETE.json"
    kept = missing.read_text()
    missing.unlink()
    res = analyze(Context(cfg, root=tmp_path))
    assert res["tests"]["G1"]["pairs"] == 179 and res["tests"]["G1"]["verdict"].startswith("partial")
    missing.write_text(kept)
    res = analyze(Context(cfg, root=tmp_path))
    t = res["tests"]
    assert all(t[k]["pairs"] == t[k]["pairs_expected"] == 180 for k in ("G1", "G2", "G3", "G4"))
    for fam in (("G1", "G2"), ("G3", "G4")):
        adj = holm({k: t[k]["p"] for k in fam})
        assert all(t[k]["p_holm"] == pytest.approx(adj[k]) for k in fam)
    assert t["G1"]["verdict"] == "non-inferior" and t["G2"]["verdict"] == "non-inferiority not shown"
    assert t["G2"]["mean"] == pytest.approx(-3, abs=0.5) and t["G4"]["verdict"] == "differs, negative"
    assert t["G1"]["signflip"]["clusters"] == 20


def test_v9_glotlid_goes_through_the_model_downloader(tmp_path, monkeypatch):
    """GlotLID: read from the cache when it is there; otherwise downloaded by opdgrid.models.download (retries,
    both endpoints), then verified against the pinned sha256."""
    import hashlib
    import pytest
    import huggingface_hub
    from opdgrid import models, v9
    blob = tmp_path / "model.bin"
    blob.write_bytes(b"glot")
    cfg = {"v9": {"lid": {"repo": "cis-lmu/glotlid", "revision": "abc", "file": "model.bin",
                          "sha256": hashlib.sha256(b"glot").hexdigest()}}}
    state = {"cached": False, "downloads": []}

    def fake_hub(repo, file, revision=None, local_files_only=False):
        assert local_files_only and (repo, file, revision) == ("cis-lmu/glotlid", "model.bin", "abc")
        if not state["cached"]:
            raise huggingface_hub.errors.LocalEntryNotFoundError("not cached")
        return str(blob)

    def fake_download(repo, revision, *, child_code, log):
        assert "hf_hub_download(repo, 'model.bin', revision=revision)" in child_code
        state["downloads"].append((repo, revision))
        state["cached"] = True
        return revision
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hub)
    monkeypatch.setattr(models, "download", fake_download)
    assert v9.glotlid_path(cfg) == blob and state["downloads"] == [("cis-lmu/glotlid", "abc")]
    assert v9.glotlid_path(cfg) == blob and len(state["downloads"]) == 1
    cfg["v9"]["lid"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        v9.glotlid_path(cfg)


# ================================================================ design v11 (docs/DESIGN-v11-reinforcement-2026-12-15.md)
V11_CONFIGS = V10_CONFIGS + ",configs/v11.json"


def test_prereg_fingerprint_designs_3_to_10_unchanged_with_v11(tmp_path):
    """The code changed for design v11 still builds the same v3-v10 queue and plans and gives the same v3-v10
    analyses as the code before v11 (origin/main 0a9f384, configs v4-v10), with the v11 tasks and their synthetic
    records present."""
    import json
    reg = json.load(open("configs/prereg-v11.json"))["v10_unchanged"]["fingerprint"]
    got = registration_fingerprint(V11_CONFIGS, tmp_path / "a", exclude=("v11",), later=("v7", "v8", "v9", "v10"))
    assert got == reg


def test_v11_leaves_the_v3_to_v10_queue_unchanged(tmp_path):
    """Adding configs/v11.json changes no v3-v10 task: ids, params, deps, hours, GPUs and order are the same, the
    v11 tasks come after them, and no older task carries the new task params (thinking, max_new)."""
    import json
    from opdgrid.grid import Context, build_queue, load_config
    over = {"paths": {"runs": str(tmp_path / "r")}}
    old = build_queue(Context(load_config(V10_CONFIGS, over), root=tmp_path))
    tasks = build_queue(Context(load_config(V11_CONFIGS, over), root=tmp_path))
    assert [t["id"] for t in tasks[:len(old)]] == [t["id"] for t in old]
    for a, b in zip(old, tasks):
        assert a["params"] == b["params"] and a["deps"] == b["deps"], a["id"]
    assert json.dumps(tasks[:len(old)], sort_keys=True) == json.dumps(old, sort_keys=True)
    assert all(t["block"].startswith("v11") for t in tasks[len(old):])
    assert not any(t["block"].startswith("v11") for t in old)
    assert not any("thinking" in t["params"] or "max_new" in t["params"] for t in old)
    without = build_queue(Context(load_config(V11_CONFIGS, {**over, "v11": None}), root=tmp_path))
    assert json.dumps(without, sort_keys=True) == json.dumps(old, sort_keys=True)


def test_v11_registered_queue_counts_ids_and_reuse(tmp_path):
    """The registered configs: block counts; ids as registered; every dependency is in the queue; no id twice; the
    think tasks carry thinking and the long caps; the small block reuses the plain RL runs earlier designs added;
    the family block has its own targets, handoff SFT and starts at the pinned Qwen2.5 commits."""
    from collections import Counter
    from opdgrid.grid import Context, build_queue, load_config, v11_run_id, v11_runs
    from opdgrid.util import model_size
    cfg = load_config(V11_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}})
    tasks = build_queue(Context(cfg, root=tmp_path))
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    v11 = [t for t in tasks if t["block"].startswith("v11")]
    assert Counter(t["block"] for t in v11) == {
        "v11-think-setup": 60, "v11-think": 216, "v11-think-curve": 108, "v11-small": 408, "v11-small-curve": 204,
        "v11-family-setup": 116, "v11-family": 432, "v11-family-curve": 216}
    for t in v11:
        assert all(d in by for d in t["deps"]), t["id"]
        if t["kind"] == "train" and t["params"]["plan"] != "handoff":
            assert t["params"]["snapshot_every"] == 25 and t["deps"] == [t["params"]["start"]]
            assert by[f"{t['id']}/eval"]["params"]["samples"] == 4 and "limit" not in by[f"{t['id']}/eval"]["params"]
            assert by[f"{t['id']}/curve"]["params"]["curve"] and by[f"{t['id']}/curve"]["params"]["limit"] == 64
    runs = v11_runs(cfg)
    assert Counter(a["block"] for a in runs) == {"v11-think": 108, "v11-small": 216, "v11-family": 216}
    assert len({v11_run_id(a) for a in runs}) == len(runs) and all(v11_run_id(a) in by for a in runs)
    # think
    think = [t for t in v11 if t["block"].startswith("v11-think")]
    assert all(t["params"].get("thinking") is True for t in think)
    assert not any("thinking" in t["params"] or "max_new" in t["params"] for t in tasks
                   if not t["block"].startswith("v11-think"))
    for s in ("0.6b", "4b", "8b"):
        for u in ("gsm8k", "algebra", "number_theory"):
            for seed in (87, 97, 117, 127):
                rl, rkl = by[f"rl+think/{s}/{u}/s{seed}"], by[f"opd/{s}/30b-a3b/T-def+rkl_sample+think/{u}/s{seed}"]
                fkl = by[f"opd/{s}/30b-a3b/T-def+fkl+think/{u}/s{seed}"]
                for t in (rl, rkl, fkl):
                    assert t["block"] == "v11-think" and t["params"]["start"] == f"handoff+think/{s}/s{seed}"
                    assert t["params"]["rollout_max_new"] == 2048 and "max_new" not in t["params"]
                    assert by[f"{t['id']}/eval"]["params"]["max_new"] == 3072
                    assert by[f"{t['id']}/curve"]["params"]["max_new"] == 3072
                assert rkl["params"]["objective"] == "rkl_sample" and fkl["params"]["objective"] == "fkl"
                assert rkl["params"]["teacher"] == "Qwen/Qwen3-30B-A3B" and rl["params"]["teacher"] is None
                assert rkl["gpus"] == (1 if s == "0.6b" else 2) and rl["gpus"] == 1
                st = by[f"start+think/{s}/s{seed}/{u}"]
                assert st["params"]["adapter"] == f"handoff+think/{s}/s{seed}" and st["params"]["max_new"] == 3072
                # the non-thinking controls of K5 / K6 are older runs
                assert by[f"opd/{s}/30b-a3b/T-def+rkl_sample/{u}/s{seed}"]["block"] in ("v4-objective", "v5-objective")
                assert by[f"rl/{s}/{u}/s{seed}"]["block"] == "rl"
    h = by["handoff+think/4b/s97"]
    assert h["params"]["units"] == ["gsm8k", "algebra", "number_theory"] and h["params"]["thinking"] is True
    assert h["params"]["target_tasks"] == {u: f"targets/30b-a3b/{u}/s97/think" for u in h["params"]["units"]}
    assert h["deps"] == list(h["params"]["target_tasks"].values())
    tg = by["targets/30b-a3b/algebra/s97/think"]
    assert tg["params"] == {"teacher": "Qwen/Qwen3-30B-A3B", "unit": "algebra", "seed": 97, "thinking": True,
                            "max_new": 3072}
    # cost estimates scale with the token caps
    plain, long = by["rl/4b/gsm8k/s87"], by["rl+think/4b/gsm8k/s87"]
    assert long["hours"] == pytest_approx(plain["hours"] * 2048 / 512)
    assert by["rl+think/4b/gsm8k/s87/eval"]["hours"] == pytest_approx(by["rl/4b/gsm8k/s87/eval"]["hours"] * 3072 / 768)
    assert by["rl+think/4b/algebra/s87/eval"]["hours"] == pytest_approx(by["rl/4b/algebra/s87/eval"]["hours"] * 3)
    assert tg["hours"] == pytest_approx(by["targets/30b-a3b/algebra/s97"]["hours"] * 3)
    # small: 180 reverse-KL runs and 24 new RL runs; 12 RL runs come from v8-control; no new start or handoff
    small = [a for a in runs if a["block"] == "v11-small"]
    assert Counter(by[v11_run_id(a)]["block"] for a in small) == {"v11-small": 204, "v8-control": 12}
    assert {v11_run_id(a) for a in small if by[v11_run_id(a)]["block"] == "v8-control"} == {
        f"rl/0.6b/{u}/s{seed}" for u in ("mgsm-de", "mgsm-ja", "mgsm-bn") for seed in (501, 511, 521, 531)}
    for te in ("1.7b", "4b", "8b", "14b", "30b-a3b"):
        t = by[f"opd/0.6b/{te}/T-def+rkl_sample/kc-algorithm/s531"]
        assert t["block"] == "v11-small" and t["params"]["start"] == "handoff/0.6b/s531" and t["gpus"] == 1
        assert "rollout_max_new" not in t["params"] and t["params"]["objective"] == "rkl_sample"
    assert by["rl/0.6b/gsm8k/s501"]["block"] == "v11-small" and by["handoff/0.6b/s501"]["block"] == "v7-setup"
    assert by["start/0.6b/s501/gsm8k"]["block"] == "v7-setup" and "v11-small-setup" not in {t["block"] for t in v11}
    # family
    assert [model_size(m) for m in cfg["v11"]["family"]["students"] + [cfg["v11"]["family"]["teacher"]]] == [.5, 1.5, 7.]
    assert all(len(cfg["model_revisions"][m]) == 40 for m in ("Qwen/Qwen2.5-0.5B-Instruct",
                                                             "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"))
    assert cfg["model_revisions"]["Qwen/Qwen2.5-7B-Instruct"] == "a09a35458c702b33eeacc393d103063234e8bc28"
    for S in ("0.5b-instruct", "1.5b-instruct"):
        h = by[f"handoff/{S}/s117"]
        assert h["block"] == "v11-family-setup" and len(h["params"]["target_tasks"]) == 9
        assert h["params"]["target_tasks"]["mbpp"] == "targets/7b-instruct/mbpp/s117"
        assert by[f"start/{S}/s117/mgsm-bn"]["params"]["language"] and "language" not in by[f"start/{S}/s117/mbpp"]["params"]
        for id in (f"rl/{S}/mgsm-ja/s117", f"opd/{S}/7b-instruct/T-def+rkl_sample/mgsm-ja/s117",
                   f"opd/{S}/7b-instruct/T-def+fkl/mgsm-ja/s117"):
            assert by[id]["block"] == "v11-family" and by[id]["gpus"] == 1 and by[id]["params"]["start"] == f"handoff/{S}/s117"
            assert by[f"{id}/eval"]["params"]["language"] and by[f"{id}/curve"]["params"]["language"]
    assert by["targets/7b-instruct/gsm8k/s87"]["params"] == {"teacher": "Qwen/Qwen2.5-7B-Instruct", "unit": "gsm8k",
                                                              "seed": 87}
    assert by["opd/0.5b-instruct/7b-instruct/T-def+fkl/gsm8k/s87"]["params"]["teacher"] == "Qwen/Qwen2.5-7B-Instruct"


def pytest_approx(x):
    import pytest
    return pytest.approx(x)


def test_v11_answer_part_and_thinking_split(grid_env):
    """answer_part: the text after the last </think>; no </think> = no answer (wrong under both scorers).
    split_thinking: thinking ids (with </think> and the whitespace after it) + answer ids; verified_target in
    thinking mode verifies and rewrites the answer part and keeps the thinking block in the target."""
    from opdgrid.tasks import LazyIdentifier, answer_part, score_responses, split_thinking, think_closed, verified_target
    stub = LazyIdentifier({"backend": "stub"})
    assert answer_part("<think>\na\n</think>\n\n#### 7") == "\n\n#### 7"
    assert answer_part("<think>a</think>x</think>y") == "y"
    assert answer_part("<think>\n#### 7") == "" and answer_part("#### 7") == "" and answer_part("") == ""
    assert answer_part("<think>a</think>") == ""
    assert think_closed("<think>a</think>b") == 1 and think_closed("<think>a") == 0
    problem = {"id": "b", "unit": "gsm8k", "gold": "7", "question": "?", "set": None}
    ru = {"id": "a", "unit": "mgsm-en", "gold": "7", "question": "?"}
    for p in (problem, ru):
        cut = score_responses([answer_part("<think>\n3 + 4 = 7\n#### 7")], [p], identifier=stub)[0]
        assert cut["strict"] == 0 and cut["lenient"] == 0
        full = score_responses([answer_part("<think>\n#### 0\n</think>\n\n3 + 4 = 7\n#### 7")], [p], identifier=stub)[0]
        assert full["strict"] == 1 and full["lenient"] == 1
        wrong = score_responses([answer_part("<think>\n#### 7\n</think>\n\nno idea")], [p], identifier=stub)[0]
        assert wrong["strict"] == 0 and wrong["lenient"] == 0
    code = {"id": "c", "unit": "mbpp", "set": None, "tests": {"kind": "assert", "setup": "", "asserts": ["assert f() == 1"]}}
    assert score_responses([answer_part("<think>\n```python\ndef f():\n    return 1\n```")], [code])[0]["lenient"] == 0
    tok = grid_env["tokenizer"]
    eos = tok.eos_token_id
    enc = lambda x: tok.encode(x, add_special_tokens=False)  # noqa: E731
    dec = lambda x: tok.decode(x, skip_special_tokens=True)  # noqa: E731
    ids = enc("<think>\nfirst 3\n</think>\n\nSo 3 + 4 = 7.\n#### 7") + [eos]
    think, answer = split_thinking(tok, ids)
    assert dec(think) == "<think>\nfirst 3\n</think>\n\n" and dec(answer) == "So 3 + 4 = 7.\n#### 7"
    assert think + answer == ids and answer[-1] == eos
    assert split_thinking(tok, enc("<think>\nfirst 3 #### 7")) is None
    assert split_thinking(tok, enc("<think>a</think>")) == (enc("<think>a</think>"), [])
    sample = lambda i, truncated=False: {"response_ids": i, "truncated": truncated, "text": dec(i)}  # noqa: E731
    samples = [sample(enc("<think>\n#### 7")),                                     # thinking cut off
               sample(enc("<think>\n#### 7\n</think>\n\n#### 0") + [eos]),          # wrong answer part
               sample(enc("<think>\n#### 0\n</think>\n\nThe answer is 7.") + [eos]),  # lenient-correct: rewritten
               sample(ids)]
    for p in (problem, ru):
        t = verified_target(tok, samples, p, [eos], thinking=True)
        assert t["sample_index"] == 2 and t["status"] == "appended_marker"
        assert dec(t["response_ids"]) == "<think>\n#### 0\n</think>\n\nThe answer is 7.\n\n#### 7"
        assert t["think_tokens"] == len(enc("<think>\n#### 0\n</think>\n\n")) and t["response_ids"][-1] == eos
        assert verified_target(tok, samples[:2], p, [eos], thinking=True) is None
        assert verified_target(tok, [samples[3]], p, [eos], thinking=True)["response_ids"] == ids
        # without the flag the same samples are scored as before (full text)
        assert verified_target(tok, [samples[3]], p, [eos])["response_ids"] == ids
    block = "<think>\nplan\n</think>\n\nHere:\n```python\ndef f():\n    return 1\n```"
    t = verified_target(tok, [sample(enc(block) + [eos])], code, [eos], thinking=True)
    assert dec(t["response_ids"]) == "<think>\nplan\n</think>\n\n```python\ndef f():\n    return 1\n```"


def _v11_think_overrides(env, runs):
    m = env["models"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[m["Qwen3-0.6B"]], teachers=[m["Qwen3-30B-A3B"]], units=["gsm8k"], seeds=[1],
                       t_en=None)
    cfg["eval"]["passk"] = None
    cfg["v4"] = {"design": "docs/DESIGN-v4-reverse-kl-2026-11-30.md", "cells": [[m["Qwen3-0.6B"], m["Qwen3-30B-A3B"]]],
                 "objective": {"arms": ["rkl_sample"]}}
    cfg["v11"] = {"design": "docs/DESIGN-v11-reinforcement-2026-12-15.md", "alpha": 0.05,
                  "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                  "think": {"teacher": m["Qwen3-30B-A3B"], "students": [m["Qwen3-0.6B"]], "units": ["gsm8k"],
                            "seeds": [1], "variant": "+think", "rollout_max_new": 40, "max_new": 56,
                            "arms": ["rkl_sample", "fkl", "rl"]}}
    return cfg


def _fake_thinking_sampler(monkeypatch, log):
    """Runtime.render records (task, thinking flag, prompt ends with the empty think block of thinking-off
    prompts). Runtime.sample: unchanged with thinking off; with thinking on it writes four kinds of responses, by
    position in the call, whose correct answer is read from the question in the prompt:
      0  wrong number in the thinking, right answer line after </think>           strict 1, lenient 1
      1  right answer line in the thinking, cut off before </think> (truncated)    no answer part: 0, 0
      2  right answer line in the thinking, no number after </think>               0, 0
      3  right number after </think> without an answer line                        strict 0, lenient 1"""
    import re
    from opdgrid.runtime import Runtime
    real_render, real_sample = Runtime.render, Runtime.sample

    def render(self, messages):
        ids = real_render(self, messages)
        log["renders"].append((log["current"], bool(self.thinking),
                               self.tokenizer.decode(ids).endswith("<think>\n\n</think>\n\n")))
        return ids

    def sample(self, network, prompts, seeds, *, max_new, greedy=False, batch_seqs=32):
        if not self.thinking:
            return real_sample(self, network, prompts, seeds, max_new=max_new, greedy=greedy, batch_seqs=batch_seqs)
        out = []
        for i, prompt in enumerate(prompts):
            a, b = map(int, re.search(r"has (\d+) apples and buys (\d+)", self.tokenizer.decode(prompt)).groups())
            g = a + b
            text = [f"<think>\n#### 0\n</think>\n\n#### {g}", f"<think>\nSo it is\n#### {g}",
                    f"<think>\n#### {g}\n</think>\n\nI am not sure.", f"<think>\nhm\n</think>\n\nThe answer is {g}."][i % 4]
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            assert len(ids) < max_new
            out.append({"response_ids": ids + ([] if i % 4 == 1 else [self.eos[0]]), "truncated": i % 4 == 1})
            log["samples"].append((log["current"], max_new))
        return out
    monkeypatch.setattr(Runtime, "render", render)
    monkeypatch.setattr(Runtime, "sample", sample)


def test_v11_thinking_tasks_end_to_end(grid_env, tmp_path, monkeypatch, capsys):
    """Tiny models, responses with thinking markers: think targets, handoff+think, start+think, rl+think, the two
    OPD arms, their evaluations and curves run; prompts are rendered with thinking on for exactly these tasks;
    the answer part is what is scored (evaluation rows, training rewards, target verification) and a response
    without </think> is wrong under both scorers; stored rows keep the full text; a non-thinking task right after a
    thinking task on the same cached runtime renders with thinking off; records, analysis, CLI and status work."""
    import json
    import pytest
    from opdgrid.cli import main
    from opdgrid.grid import Context, build_queue, execute, format_status, load_config, status
    from opdgrid.records import read_rows
    from opdgrid.tasks import answer_part, score_responses
    from opdgrid.util import read_json, read_jsonl
    from opdgrid.v11 import analyze, records, report
    log = {"current": None, "renders": [], "samples": []}
    _fake_thinking_sampler(monkeypatch, log)
    over = _v11_think_overrides(grid_env, tmp_path / "runs")
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    without = load_config(overrides={k: v for k, v in over.items() if k != "v11"})
    assert [t for t in build_queue(Context(without, root=tmp_path))] == [t for t in tasks
                                                                         if not t["block"].startswith("v11")]
    runs = ["rl+think/0.6b/gsm8k/s1", "opd/0.6b/30b-a3b/T-def+rkl_sample+think/gsm8k/s1",
            "opd/0.6b/30b-a3b/T-def+fkl+think/gsm8k/s1"]
    think = {"targets/30b-a3b/gsm8k/s1/think", "handoff+think/0.6b/s1", "start+think/0.6b/s1/gsm8k"} \
        | {x for r in runs for x in (r, f"{r}/eval", f"{r}/curve")}
    assert {t["id"] for t in tasks if t["params"].get("thinking")} == think
    assert {t["id"] for t in tasks if t["block"].startswith("v11")} == think
    for t in tasks:                       # queue order: every dependency is finished when its task starts
        log["current"] = t["id"]
        execute(ctx, t)
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    # prompts: thinking on for the think tasks only
    seen = {}
    for id, flag, empty_block in log["renders"]:
        assert flag == (id in think) and empty_block == (id not in think), (id, flag, empty_block)
        seen[id] = seen.get(id, 0) + 1
    assert think - {"targets/30b-a3b/gsm8k/s1/think"} <= set(seen)     # reference targets render no prompt
    assert {"start/0.6b/s1/gsm8k", "rl/0.6b/gsm8k/s1", "opd/0.6b/30b-a3b/T-def+rkl_sample/gsm8k/s1/eval"} <= set(seen)
    # token caps: rollouts rollout_max_new, start / evaluation / curve max_new
    caps = {}
    for id, cap in log["samples"]:
        caps.setdefault(id, set()).add(cap)
    assert all(caps[r] == {40} for r in runs)
    assert all(caps[x] == {56} for r in runs for x in (f"{r}/eval", f"{r}/curve")) and caps["start+think/0.6b/s1/gsm8k"] == {56}
    # targets (reference mode): thinking block + verified answer; the handoff trains on the whole response
    tg = read_json(ctx.runs / "grid" / "targets/30b-a3b/gsm8k/s1/think" / "targets.json")
    tok = grid_env["tokenizer"]
    assert ctx.complete("targets/30b-a3b/gsm8k/s1/think")["verified"] == len(tg) > 0
    for v in tg.values():
        text = tok.decode(v["response_ids"], skip_special_tokens=True)
        assert text.startswith("<think>\nreference\n</think>\n\n") and v["think_tokens"] == len("<think>\nreference\n</think>\n\n")
    h = g("handoff+think/0.6b/s1")
    assert h["thinking"] is True and set(h["composition"]) == {"gsm8k"}
    assert all(tok.decode(x["response_ids"]).startswith("<think>") for x in h["targets"])
    assert "thinking" not in g("handoff/0.6b/s1") and "thinking" not in g("rl/0.6b/gsm8k/s1")
    for id in ("handoff/0.6b/s1", "rl/0.6b/gsm8k/s1", "rl/0.6b/gsm8k/s1/eval", "targets/30b-a3b/gsm8k/s1"):
        p = read_json(ctx.runs / "grid" / id / "task.json")["params"]
        assert "thinking" not in p and "max_new" not in p
    # plans: a think run = the grid run of the same arm except the start, the rollout cap and the flag
    a, b = g("rl+think/0.6b/gsm8k/s1"), g("rl/0.6b/gsm8k/s1")
    assert a["thinking"] is True and a["rollout"]["max_new"] == 40 and a["start"]["task"] == "handoff+think/0.6b/s1"
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"thinking", "rollout", "start", "snapshot_every"}
    a, b = g("opd/0.6b/30b-a3b/T-def+rkl_sample+think/gsm8k/s1"), g("opd/0.6b/30b-a3b/T-def+rkl_sample/gsm8k/s1")
    assert {k for k in set(a) | set(b) if a.get(k) != b.get(k)} == {"thinking", "rollout", "start", "snapshot_every"}
    assert g("opd/0.6b/30b-a3b/T-def+fkl+think/gsm8k/s1")["objective"] == "fkl"
    # evaluation rows: full text kept, answer part scored, cut-off thinking wrong under both scorers
    problems = {x["id"]: x for x in ctx.dataset.eval_problems("gsm8k")}
    for id in [f"{r}/eval" for r in runs] + ["start+think/0.6b/s1/gsm8k"]:
        rows = read_rows(ctx.runs / "grid" / id / "eval.rows.jsonl.gz")
        assert len(rows) == 8 and all(r["thinking"] == 1 and r["text"].startswith("<think>") for r in rows)
        kinds = {"right": 0, "cut": 0, "none": 0, "lenient": 0}
        for r in rows:
            gold = problems[r["id"]]["gold"]
            again = score_responses([answer_part(r["text"])], [problems[r["id"]]])[0]
            assert (r["strict"], r["lenient"]) == (again["strict"], again["lenient"])
            if not r["think_closed"]:
                assert "</think>" not in r["text"] and f"#### {gold}" in r["text"] and r["truncated"] == 1
                assert (r["strict"], r["lenient"]) == (0, 0)
                assert score_responses([r["text"]], [problems[r["id"]]])[0]["lenient"] == 1   # the full text would pass
                kinds["cut"] += 1
            elif r["text"].endswith(f"#### {gold}"):
                assert (r["strict"], r["lenient"]) == (1, 1) and "#### 0" in r["text"]
                kinds["right"] += 1
            elif r["text"].endswith("I am not sure."):
                assert (r["strict"], r["lenient"]) == (0, 0) and f"#### {gold}" in r["text"]
                kinds["none"] += 1
            else:
                assert (r["strict"], r["lenient"]) == (0, 1)
                kinds["lenient"] += 1
        assert kinds == {"right": 2, "cut": 2, "none": 2, "lenient": 2}
        c = ctx.complete(id)
        assert c["acc"] == 0.5 and c["strict_acc"] == 0.25 and c["think_closed"] == 0.75 and c["thinking"] is True
        assert c["max_new_tokens"] == 56 and c["combined"]["truncated"] == 0.25
    plain = read_rows(ctx.runs / "grid" / "rl/0.6b/gsm8k/s1/eval" / "eval.rows.jsonl.gz")
    assert not any("thinking" in r or "think_closed" in r for r in plain)
    assert "think_closed" not in ctx.complete("rl/0.6b/gsm8k/s1/eval")["combined"]
    # training: rewards and records from the answer part (sample 0 right, sample 1 cut off)
    ups = read_jsonl(ctx.runs / "grid" / "rl+think/0.6b/gsm8k/s1" / "updates.jsonl")
    assert ups and all(r["rewards"] == [1, 0] and r["think_closed"] == [1, 0] and r["lenient"] == [1, 0]
                       and r["zero_advantage"] == 0 for r in ups)
    assert ctx.complete("rl+think/0.6b/gsm8k/s1")["records"]["rollout_think_closed_rate"] == 0.5
    ups = read_jsonl(ctx.runs / "grid" / "opd/0.6b/30b-a3b/T-def+rkl_sample+think/gsm8k/s1" / "updates.jsonl")
    assert len(ups) == 4 and all(r["strict_rewards"] == [1, 0] and r["think_closed"] == [1, 0] for r in ups)
    assert "think_closed" not in read_jsonl(ctx.runs / "grid" / "rl/0.6b/gsm8k/s1" / "updates.jsonl")[0]
    cv = ctx.complete("rl+think/0.6b/gsm8k/s1/curve")
    assert all(p["think_closed"] == 0.75 and p["acc"] == 0.5 for p in cv["points"].values()) and len(cv["points"]) >= 2
    # a non-thinking task right after a thinking task on the same cached runtime
    log["renders"].clear()
    log["current"] = "again-think"
    execute(ctx, by["start+think/0.6b/s1/gsm8k"])
    runtime = next(iter(ctx._runtime.values()))
    assert runtime.thinking is True
    log["current"] = "again-plain"
    execute(ctx, by["start/0.6b/s1/gsm8k"])
    assert next(iter(ctx._runtime.values())) is runtime and runtime.thinking is False
    assert {(i, f, e) for i, f, e in log["renders"]} == {("again-think", True, False), ("again-plain", False, True)}
    assert ctx.runtime(student=by["start/0.6b/s1/gsm8k"]["params"]["student"]) is runtime
    # records, analysis, report, CLI, status
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert check["finished"] == check["runs"] == check["curves"] == 3
    assert {r["series"] for r in rows} == {"train_batch", "heldout_eval", "heldout_eval_full"}
    res = analyze(Context(load_config(overrides=over), root=tmp_path))
    t = res["tests"]
    assert set(t) == {"K1", "K2", "K3", "K4", "K5", "K6"}
    assert all(t[k]["pairs"] == t[k]["pairs_expected"] == 1 for k in t)
    assert t["K1"]["metric"] == "acc" and t["K2"]["metric"] == "strict_acc" and t["K1"]["alternative"] == "greater"
    e = res["measured"]["think"]["per_student"]["0.6b"]
    assert e["start"]["acc"]["thinking_on"] == pytest.approx(50) and e["start"]["acc"]["thinking_off"] is not None
    assert e["start"]["strict_acc"]["thinking_on"] == pytest.approx(25)
    for k in ("start+think", "rkl_sample+think", "fkl+think", "rl+think"):
        assert e["responses"][k]["think_cut_off"] == pytest.approx(0.25) and e["responses"][k]["n"] == 1
        assert e["responses"][k]["truncated"] == pytest.approx(0.25) and e["responses"][k]["mean_tokens"] > 0
    assert e["responses"]["start (thinking off)"]["think_cut_off"] is None
    text = report(dict(res, records=check))
    assert "K1" in text and "thinking cut off 25.0%" in text and "v11 records: 3 runs" in text
    conf = tmp_path / "v11.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v11", "--records"])
    main(["--config", str(conf), "--root", str(tmp_path), "v11"])
    out = capsys.readouterr().out
    assert "v11 records:" in out and "PROBLEM" not in out and "design v11" in out
    assert read_json(ctx.runs / "analysis" / "v11.json")["records"]["ok"]
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v11 thinking arms" in screen and "screen counts disagree" not in screen, screen


def test_v11_thinking_targets_verify_the_answer_part_of_teacher_samples(grid_env, tmp_path, monkeypatch):
    """The real target path (source teacher) with thinking on: the teacher prompt has thinking on, the samples use
    the long cap, and a target is the first sample whose answer part is correct; its thinking block is kept."""
    from opdgrid.grid import Context, build_queue, execute, load_config
    from opdgrid.records import read_rows
    from opdgrid.util import read_json
    log = {"current": "targets", "renders": [], "samples": []}
    _fake_thinking_sampler(monkeypatch, log)
    over = _v11_think_overrides(grid_env, tmp_path / "runs")
    over["teacher_targets"] = {"samples": 2, "source": "teacher", "label": "opdgrid-teacher-target"}
    over["runtime"] = {**over.get("runtime", {}), "teacher_sample_batch": 64}   # the fake answers by position in a call
    ctx = Context(load_config(overrides=over), root=tmp_path)
    by = {t["id"]: t for t in build_queue(ctx)}
    execute(ctx, by["targets/30b-a3b/gsm8k/s1/think"])
    assert log["renders"] and all(flag and not empty for _, flag, empty in log["renders"])
    assert {cap for _, cap in log["samples"]} == {56}
    out = ctx.runs / "grid" / "targets/30b-a3b/gsm8k/s1/think"
    rows = read_rows(out / "teacher.rows.jsonl.gz")
    assert all(r["thinking"] == 1 and r["text"].startswith("<think>") and r["response_ids"] for r in rows)
    assert sorted({(r["think_closed"], r["strict"], r["lenient"]) for r in rows}) == [(0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)]
    targets = read_json(out / "targets.json")
    tok = grid_env["tokenizer"]
    problems = ctx.dataset.problems(ctx.splits(1, "gsm8k")["F"], "gsm8k")
    assert len(targets) == len(problems) == 6
    for k, p in enumerate(problems):   # items alternate: samples (0 right, 1 cut off), then (2 no answer, 3 lenient)
        t = targets[p["id"]]
        text = tok.decode(t["response_ids"], skip_special_tokens=True)
        if k % 2 == 0:
            assert (t["sample_index"], t["status"]) == (0, "already_canonical")
            assert text == f"<think>\n#### 0\n</think>\n\n#### {p['gold']}"
        else:
            assert (t["sample_index"], t["status"]) == (1, "appended_marker")
            assert text == f"<think>\nhm\n</think>\n\nThe answer is {p['gold']}.\n\n#### {p['gold']}"
        assert t["think_tokens"] == len(text.split("</think>")[0]) + len("</think>\n\n")
    c = ctx.complete("targets/30b-a3b/gsm8k/s1/think")
    assert c["verified"] == 6 and c["thinking"] is True and c["max_new_tokens"] == 56
    assert c["summary"]["think_closed"] == 0.75
    # the plain targets task of the same teacher right after: thinking off again
    log["renders"].clear()
    execute(ctx, by["targets/30b-a3b/gsm8k/s1"])
    assert log["renders"] and all(not flag and empty for _, flag, empty in log["renders"])
    assert not any("thinking" in r for r in read_rows(ctx.runs / "grid" / "targets/30b-a3b/gsm8k/s1" / "teacher.rows.jsonl.gz"))


def _v11_family_overrides(env, runs, family):
    m = env["models"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[m["Qwen3-0.6B"]], teachers=[m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]],
                       units=["mgsm-en", "gsm8k"], seeds=[1], t_en=None)
    cfg["eval"]["passk"] = None
    cfg["v11"] = {"design": "docs/DESIGN-v11-reinforcement-2026-12-15.md", "alpha": 0.05,
                  "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                  "small": {"student": m["Qwen3-0.6B"], "teachers": [m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]],
                            "seeds": [1], "arms": ["rkl_sample", "rl"]},
                  "family": {"students": [family["Qwen2.5-0.5B-Instruct"], family["Qwen2.5-1.5B-Instruct"]],
                             "teacher": family["Qwen2.5-7B-Instruct"], "seeds": [1],
                             "arms": ["rkl_sample", "fkl", "rl"]}}
    return cfg


def test_v11_family_and_small_blocks_end_to_end(grid_env, tmp_path, capsys):
    """Tiny models under the Qwen2.5 names: the family teacher writes the targets, each family student gets its
    handoff SFT and start evaluations, and its rl, rkl_sample and fkl runs finish with evaluation and curve; the
    small block adds the reverse-KL runs and reuses the RL runs already in the queue; no prompt has thinking on;
    records, analysis, CLI and status work; the v3 analysis does not read v11 tasks."""
    import json
    import conftest
    from opdgrid import analysis
    from opdgrid.cli import main
    from opdgrid.grid import Context, build_queue, format_status, load_config, next_task, run_queue, status, tag
    from opdgrid.records import read_rows
    from opdgrid.util import model_size, read_json
    from opdgrid.v11 import analyze, records, report
    family = {name: conftest.make_model(tmp_path / "models" / name, grid_env["tokenizer"], layers=layers, seed=seed)
              for name, layers, seed in (("Qwen2.5-0.5B-Instruct", 1, 5), ("Qwen2.5-1.5B-Instruct", 1, 6),
                                         ("Qwen2.5-7B-Instruct", 2, 7))}
    assert [tag(m) for m in family.values()] == ["0.5b-instruct", "1.5b-instruct", "7b-instruct"]
    assert [model_size(m) for m in family.values()] == [0.5, 1.5, 7.0]
    over = _v11_family_overrides(grid_env, tmp_path / "runs", family)
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    without = load_config(overrides={k: v for k, v in over.items() if k != "v11"})
    assert [t for t in build_queue(Context(without, root=tmp_path))] == [t for t in tasks
                                                                         if not t["block"].startswith("v11")]
    assert not any("thinking" in t["params"] or "max_new" in t["params"] for t in tasks)
    assert by["rl/0.6b/gsm8k/s1"]["block"] == "rl"                         # reused, not added again
    assert by["opd/0.6b/1.7b/T-def+rkl_sample/gsm8k/s1"]["block"] == "v11-small"
    assert run_queue(ctx, log=lambda m: None, gpus=2) == len(tasks)
    assert next_task(ctx, build_queue(ctx), gpus=2) is None
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    T = "7b-instruct"
    for u in ("mgsm-en", "gsm8k"):
        task = read_json(ctx.runs / "grid" / f"targets/{T}/{u}/s1" / "task.json")
        assert task["params"]["teacher"] == family["Qwen2.5-7B-Instruct"] and task["block"] == "v11-family-setup"
        assert ctx.complete(f"targets/{T}/{u}/s1")["verified"] > 0
    for S in ("0.5b-instruct", "1.5b-instruct"):
        h = g(f"handoff/{S}/s1")
        assert set(h["composition"]) == {"mgsm-en", "gsm8k"} and h["student"] == family[f"Qwen2.5-{S[:-9].upper()}-Instruct"]
        assert read_json(ctx.runs / "grid" / f"handoff/{S}/s1" / "task.json")["params"]["target_tasks"] == {
            u: f"targets/{T}/{u}/s1" for u in ("mgsm-en", "gsm8k")}
        assert ctx.complete(f"start/{S}/s1/mgsm-en")["language"]["r"] is not None
        assert ctx.complete(f"start/{S}/s1/gsm8k")["acc"] is not None
        rl, rkl, fkl = f"rl/{S}/gsm8k/s1", f"opd/{S}/{T}/T-def+rkl_sample/gsm8k/s1", f"opd/{S}/{T}/T-def+fkl/gsm8k/s1"
        for id in (rl, rkl, fkl):
            c = ctx.complete(id)
            assert c["updates"] >= 1 and g(id)["start"]["task"] == f"handoff/{S}/s1" and "thinking" not in g(id)
            assert ctx.complete(f"{id}/eval")["acc"] is not None and len(ctx.complete(f"{id}/curve")["points"]) >= 2
        a, b = g(rkl), g(fkl)
        assert a["objective"] == "rkl_sample" and b["objective"] == "fkl" and a["teacher"] == family["Qwen2.5-7B-Instruct"]
        assert {k: v for k, v in a.items() if k != "objective"} == {k: v for k, v in b.items() if k != "objective"}
        rows = read_rows(ctx.runs / "grid" / f"{rkl}/eval" / "eval.rows.jsonl.gz")
        assert rows and not any("thinking" in r for r in rows)
    # small: same plan as the grid reverse-KL arm would have, from the grid handoff
    p = g("opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-en/s1")
    assert p["start"]["task"] == "handoff/0.6b/s1" and p["objective"] == "rkl_sample" and p["snapshot_every"] == 2
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert check["finished"] == check["runs"] == check["curves"] == 4 + 12
    assert {r["series"] for r in rows} == {"train_batch", "heldout_eval", "heldout_eval_full"}
    assert not any(r["run"].startswith("rl/0.6b/") for r in rows)          # the reused runs: their own design's records
    res = analyze(ctx)
    t = res["tests"]
    assert set(t) == {"Z1", "Z2", "Q1", "Q2", "Q3", "Q4", "Q5", "Q6"}
    assert all(t[k]["pairs"] == t[k]["pairs_expected"] == 2 for k in ("Z1", "Z2", "Q1", "Q2", "Q3", "Q4"))
    assert t["Q5"]["pairs"] == t["Q5"]["pairs_expected"] == 4 and t["Q5"]["alternative"] == "less"
    assert "0.5b-instruct" in t["Q1"]["estimand"] and "1.5b-instruct" in t["Q3"]["estimand"]
    small = res["measured"]["small"]
    assert sorted(x["run"] for x in small["rl_from_earlier_designs"]) == ["rl/0.6b/gsm8k/s1", "rl/0.6b/mgsm-en/s1"]
    assert {x["block"] for x in small["rl_from_earlier_designs"]} == {"rl"}
    assert small["new_seeds"]["acc"]["n"] == 2 and set(small["new_seeds"]["acc"]["per_teacher"]) == {"1.7b", "30b-a3b"}
    assert small["new_seeds"]["acc"]["n_fkl"] == 2          # here the "new" seed is the grid seed, so v3 fkl exists
    assert set(res["measured"]["family"]["per_student"]) == {"0.5b-instruct", "1.5b-instruct"}
    text = report(dict(res, records=check))
    assert "Q1" in text and "Z1" in text and "plain RL runs come from earlier designs (rl)" in text
    # the v3 analysis reads no v11 evaluation
    for t_ in tasks:
        if t_["block"].startswith("v11") and t_["kind"] == "eval" and not t_["params"].get("curve"):
            f = ctx.runs / "grid" / t_["id"] / "COMPLETE.json"
            c = read_json(f)
            c.update(acc=0.987, strict_acc=0.876)
            c.setdefault("combined", {}).update(acc=0.987, strict_acc=0.876)
            f.write_text(json.dumps(c))
    norm = lambda x: json.loads(json.dumps(x, default=str))  # noqa: E731
    new, base = Context(load_config(overrides=over), root=tmp_path), Context(without, root=tmp_path)
    assert norm(analysis.analyze(new)) == norm(analysis.analyze(base))
    conf = tmp_path / "v11.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v11", "--records"])
    main(["--config", str(conf), "--root", str(tmp_path), "v11"])
    out = capsys.readouterr().out
    assert "v11 records:" in out and "PROBLEM" not in out and "design v11" in out
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v11 Qwen2.5 arms" in screen and "v11 0.6B new seeds" in screen and "screen counts disagree" not in screen, screen


def test_v11_registered_tests_on_synthetic_records(tmp_path):
    """Synthetic final evaluations for the registered configs: pair counts of every K / Z / Q test, Holm within
    each family, the built-in effects recovered with the expected verdicts, no verdict for a family while one of
    its pairs is missing (counted, not filled), and the records export with nothing finished."""
    import random
    import pytest
    from opdgrid.grid import PAIR, Context, build_queue, load_config, v11_run_id, v11_runs, v11_think_controls
    from opdgrid.stats import holm
    from opdgrid.util import write_json
    from opdgrid.v11 import FAMILIES, analyze, records, report
    cfg = load_config(V11_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}})
    ctx = Context(cfg, root=tmp_path)
    res = analyze(ctx)
    assert set(res["tests"]) == {k for names in FAMILIES.values() for k in names}
    assert all(r["pairs"] == 0 and r["verdict"].startswith("partial") for r in res["tests"].values())
    path, rows, check = records(ctx)
    assert check["ok"] and check["runs"] == check["missing"] == 108 + 204 + 216 and check["finished"] == 0
    assert all(r["status"] == "missing" for r in rows)
    rng = random.Random(0)
    # lenient pp added to 60 + noise; strict = lenient - 5 unless given
    effect = {"T-def+rkl_sample+think": (3, -5), "T-def+fkl+think": (-2, -7), "rl+think": (0, -5)}
    wanted = {v11_run_id(a) for a in v11_runs(cfg)} | {x for pair in v11_think_controls(cfg).values() for x in pair}
    n = 0
    for t in build_queue(ctx):
        p = t["params"]
        if t["kind"] != "eval" or p.get("curve") or p.get("split") or p.get("adapter") not in wanted \
                or not t["id"].endswith("/eval"):
            continue
        id = t["id"]
        acc = 60 + rng.gauss(0, 1)
        strict = None
        for key, (d, ds) in effect.items():
            if f"/{key}/" in id or id.startswith(key + "/"):
                acc, strict = acc + d, acc + ds
        if t["block"] == "v11-small" and id.startswith("opd/"):
            acc += 4                                  # small: rkl_sample 4 pp over rl under both scorers
        if t["block"] == "v11-family":
            if "T-def+fkl" in id:
                acc -= 5                              # family: fkl 5 pp under rl for both students
            elif "T-def+rkl_sample" in id:
                acc += 3 if "/0.5b-instruct/" in id else -3   # rkl over rl for 0.5B, under rl for 1.5B
        out = ctx.runs / PAIR / id
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "COMPLETE.json", {"acc": acc / 100, "strict_acc": (acc - 5 if strict is None else strict) / 100,
                                           "task": id, "combined": {"truncated": 0.1, "mean_tokens": 300}})
        n += 1
    assert n == 108 + 216 + 216 + 2 * 36
    missing = ctx.runs / PAIR / "opd/0.6b/14b/T-def+rkl_sample/mbpp/s521/eval" / "COMPLETE.json"
    kept = missing.read_text()
    missing.unlink()
    res = analyze(Context(cfg, root=tmp_path))
    t = res["tests"]
    assert t["Z1"]["pairs"] == t["Z2"]["pairs"] == 35 and t["Z1"]["missing"] == 1
    assert t["Z1"]["verdict"].startswith("partial") and t["Z1"]["p_holm"] is None
    assert not res["families"]["small primary"]["complete"] and res["families"]["think primary"]["complete"]
    assert t["K1"]["verdict"] == "supported" and t["Q1"]["verdict"] == "supported"   # other families are judged
    assert res["measured"]["small"]["new_seeds"]["acc"]["per_teacher"]["14b"]["n"] == 35
    missing.write_text(kept)
    res = analyze(Context(cfg, root=tmp_path))
    t = res["tests"]
    expected = {"K1": 36, "K2": 36, "K3": 36, "K4": 36, "K5": 36, "K6": 36, "Z1": 36, "Z2": 36, "Q1": 36, "Q2": 36,
                "Q3": 36, "Q4": 36, "Q5": 72, "Q6": 72}
    assert {k: (r["pairs"], r["pairs_expected"]) for k, r in t.items()} == {k: (v, v) for k, v in expected.items()}
    for fam, names in FAMILIES.items():
        adj = holm({k: t[k]["p"] for k in names})
        assert res["families"][fam] == {"tests": list(names), "complete": True, "alpha": 0.05}
        assert all(t[k]["p_holm"] == pytest.approx(adj[k]) and t[k]["family"] == fam for k in names)
    lenient = {"K1": "acc", "K3": "acc", "K5": "acc", "Z1": "acc", "Q1": "acc", "Q3": "acc", "Q5": "acc"}
    assert all(t[k]["metric"] == "acc" and t[k[0] + str(int(k[1]) + 1)]["metric"] == "strict_acc" for k in lenient)
    assert {k: t[k]["alternative"] for k in ("K1", "K3", "K5", "Z1", "Q1", "Q3", "Q5")} == {
        "K1": "greater", "K3": "two-sided", "K5": "two-sided", "Z1": "greater", "Q1": "greater", "Q3": "two-sided",
        "Q5": "less"}
    want = {"K1": (3, "supported"), "K2": (0, "not supported"), "K3": (-2, "differs, negative"),
            "K4": (-2, "differs, negative"), "K5": (3, "differs, positive"), "K6": (0, "no difference shown"),
            "Z1": (4, "supported"), "Z2": (4, "supported"), "Q1": (3, "supported"), "Q2": (3, "supported"),
            "Q3": (-3, "differs, negative"), "Q4": (-3, "differs, negative"), "Q5": (-5, "supported"),
            "Q6": (-5, "supported")}
    for k, (mean, verdict) in want.items():
        assert t[k]["mean"] == pytest.approx(mean, abs=0.7) and t[k]["verdict"] == verdict, (k, t[k]["mean"], t[k]["verdict"])
        assert t[k]["signflip"]["p"] is not None and t[k]["sd"] > 0 and t[k]["mde_pp"] > 0
    assert {k: t[k]["signflip"]["clusters"] for k in ("K1", "K5", "Z1", "Q1", "Q3", "Q5")} == {
        "K1": 12, "K5": 12, "Z1": 4, "Q1": 4, "Q3": 4, "Q5": 8}
    m = res["measured"]
    assert set(m["think"]["per_student"]) == {"0.6b", "4b", "8b"}
    assert m["think"]["per_student"]["4b"]["rkl_minus_rl"]["acc"]["n"] == 12
    assert m["think"]["rkl_minus_fkl"]["acc"]["mean"] == pytest.approx(5, abs=0.7)
    assert m["think"]["per_student"]["4b"]["rkl_minus_rl_thinking_off"]["acc"]["n"] == 12
    small = m["small"]
    assert small["new_seeds"]["acc"]["n"] == 36 and small["new_seeds"]["acc"]["n_fkl"] == 0
    assert set(small["new_seeds"]["acc"]["per_teacher"]) == {"1.7b", "4b", "8b", "14b", "30b-a3b"}
    assert all(x["n"] == 36 and x["rkl_minus_rl"] == pytest.approx(4, abs=0.7)
               for x in small["new_seeds"]["acc"]["per_teacher"].values())
    assert small["grid_seeds"]["seeds"] == [87, 97, 117, 127] and small["grid_seeds"]["acc"]["per_teacher"]["30b-a3b"]["n"] == 12
    assert len(small["rl_from_earlier_designs"]) == 12 and {x["block"] for x in small["rl_from_earlier_designs"]} == {"v8-control"}
    fam = m["family"]["per_student"]
    assert fam["0.5b-instruct"]["rkl_minus_rl"]["acc"]["mean"] == pytest.approx(3, abs=0.7)
    assert fam["1.5b-instruct"]["rkl_minus_fkl"]["acc"]["mean"] == pytest.approx(2, abs=0.7)
    text = report(res)
    assert all(k in text for k in want) and "small grid seeds" in text and "12 plain RL runs come from earlier designs (v8-control)" in text


def test_domains_paired_by_task_and_domain_on_synthetic_records(tmp_path, capsys):
    """Exploratory analysis by task and domain (opdgrid.domains) on synthetic finished runs of the registered
    configs: the 540 (cell, unit, seed) triples and their ids exist in the queue; paired differences per unit and per
    domain equal hand-computed values (mean, SE, t p, sign-flip p); the domain value averages the units within a cell
    and seed; a missing run is counted and leaves out that pair only; format / c / truncated / tokens / r come from
    the evaluation rows (r as the per-set mean) and the segment shares from updates.jsonl; the section is printed by
    the CLI command that run.sh report calls."""
    import json
    from math import sqrt
    from pathlib import Path
    import pytest
    from opdgrid import domains, train
    from opdgrid.cli import main
    from opdgrid.grid import PAIR, Context, build_queue, load_config
    from opdgrid.records import write_rows
    from opdgrid.stats import paired_t
    from opdgrid.util import write_json, write_jsonl
    assert domains.SEGMENTS == train.SEGMENTS
    root = Path(__file__).resolve().parents[1]
    run_sh = (root / "scripts" / "grid" / "run.sh").read_text()
    assert '-m opdgrid.report_all --config "$CONFIG"' in run_sh and "domains.txt" in run_sh and "runs-grid/analysis/domains.json" in run_sh
    cfg = load_config(V11_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}})
    ctx = Context(cfg, root=tmp_path)
    T, absent = domains.triples(ctx)
    have = {t["id"] for t in build_queue(ctx)}
    assert len(T) == 15 * 9 * 4 and not absent
    assert all(id in have for tr in T for id in list(tr["eval"].values()) + list(tr["train"].values()))
    first = T[0]
    assert first["eval"] == {"start": "start/0.6b/s87/mgsm-en", "fkl": "opd/0.6b/1.7b/T-def/mgsm-en/s87/eval",
                             "rkl": "opd/0.6b/1.7b/T-def+rkl_sample/mgsm-en/s87/eval", "rl": "rl/0.6b/mgsm-en/s87/eval"}
    assert domains.domain_units(cfg) == {"language": ["mgsm-en", "mgsm-de", "mgsm-ja", "mgsm-bn"],
                                         "math": ["gsm8k", "algebra", "number_theory"], "code": ["mbpp", "kc-algorithm"]}

    # nothing finished: every pair is counted as missing, nothing is filled; the CLI prints the section
    conf = tmp_path / "c.json"
    conf.write_text(json.dumps({"paths": {"runs": str(tmp_path / "r")}}))
    main(["--config", f"{V11_CONFIGS},{conf}", "--root", str(tmp_path), "domains"])
    text = capsys.readouterr().out
    assert "== by task and domain (paired; exploratory, not a registered test)" in text
    assert "complete 0; finished evaluations start 0/180 fkl 0/540 rkl 0/540 rl 0/180; ids not in the queue 0" in text
    saved = json.loads((tmp_path / "r" / "analysis" / "domains.json").read_text())
    e = saved["accuracy"]["mgsm-de"]["acc"]["fkl-rl"]
    assert (e["n"], e["expected"], e["missing"], e["mean"], e["p"]) == (0, 60, 60, None, None)
    assert len(saved["rows"]) == 540 and saved["rows"][0] == ["0.6b", "1.7b", "mgsm-en", 87] + [None] * 8

    # synthetic records. accuracy in pp: start 50, rl = 50 + R[u], fkl = rl + F[domain] + shift[u] + e[seed],
    # rkl = fkl + 2; strict = lenient - 10, and 4 more below for fkl
    R = dict(zip(cfg["grid"]["units"], (1, 2, 3, 4, 5, 6, 7, 8, 9)))
    F = {"language": -3.0, "math": 1.0, "code": -6.0}
    shift = {"mgsm-de": 1.0, "mgsm-ja": 2.0, "mgsm-bn": 5.0, "algebra": 3.0, "kc-algorithm": 4.0}
    e_seed = {87: -1.0, 97: 1.0, 117: -2.0, 127: 2.0}
    fmt = {"start": [1, 1, 1, 1], "fkl": [1, 1, 0, 0], "rkl": [1, 1, 1, 0], "rl": [1, 1, 1, 1]}
    tokens = {"start": 100, "fkl": 300, "rkl": 200, "rl": 100}
    rs = {"start": [1.0, 0.5, 0.0, None], "fkl": [1.0, 1.0, 1.0, None], "rkl": [1.0, 0.5, 0.0, None],
          "rl": [1.0, 0.5, 0.0, None]}   # sets mgsm, mgsm, msvamp, msvamp: per-set mean 37.5 (plain mean 50), fkl 100

    def acc_of(arm, tr):
        u, d = tr["unit"], domains.domain_name(tr["unit"])
        rl = 50 + R[u]
        fkl = rl + F[d] + shift.get(u, 0.) + e_seed[tr["seed"]]
        return {"start": 50., "rl": rl, "fkl": fkl, "rkl": fkl + 2}[arm]

    done = set()
    for tr in T:
        for arm, id in tr["eval"].items():
            if id in done:
                continue
            done.add(id)
            a = acc_of(arm, tr)
            out = ctx.runs / PAIR / id
            write_json(out / "COMPLETE.json", {"acc": a / 100, "strict_acc": (a - 10 - 4 * (arm == "fkl")) / 100})
            tok = tokens[arm] + (40 if arm == "fkl" and tr["seed"] == 87 else 0)
            rows = [{"id": f"i{k}", "unit": tr["unit"], "set": "mgsm" if k < 2 else "msvamp", "tokens": tok,
                     "format": fmt[arm][k], "c": int(arm == "fkl"), "truncated": int(arm == "fkl" and k == 0),
                     "lenient": 1, "strict": 1, "text": "x",
                     **({"r": rs[arm][k]} if tr["unit"].startswith("mgsm-") else {})} for k in range(4)]
            write_rows(out / "eval.rows.jsonl.gz", rows)
        for arm, id in tr["train"].items():
            write_json(ctx.runs / PAIR / id / "COMPLETE.json", {"updates": 2})
            zero = {k: 0. for k in domains.SEGMENTS}
            if arm == "fkl":
                kl = {**zero, "first": 1., "answer": 1. if tr["unit"] == "mgsm-bn" else 2.,
                      "body": 2. if tr["unit"] == "mgsm-bn" else 1.}
            else:
                kl = {**zero, "first": 3., "body": 1.5, "eos": -0.5}   # the reverse-KL estimate can be negative
            tok = {**{k: 0 for k in domains.SEGMENTS}, "first": 16, "answer": 4, "body": 59, "eos": 1}
            write_jsonl(ctx.runs / PAIR / id / "updates.jsonl",
                        [{"method": "opd", "kl_by_segment": kl, "tokens_by_segment": tok}] * 2)
    # one missing evaluation, one evaluation without its rows file, one run without token counts, one without updates
    (ctx.runs / PAIR / "opd/0.6b/1.7b/T-def+rkl_sample/mgsm-de/s87/eval" / "COMPLETE.json").unlink()
    gone = ctx.runs / PAIR / "rl/14b/mbpp/s127/eval"
    (gone / "eval.rows.jsonl.gz").unlink()
    write_json(gone / "COMPLETE.json", {"acc": .58, "strict_acc": .48, "combined": {
        "acc": .58, "strict_acc": .48, "format": 1.0, "c": 0.0, "truncated": 0.0, "mean_tokens": 100, "responses": 4}})
    no_tok = ctx.runs / PAIR / "opd/14b/30b-a3b/T-def+rkl_sample/mbpp/s127"
    write_jsonl(no_tok / "updates.jsonl", [{"method": "opd", "kl_by_segment": {"first": 3., "body": 1.5, "eos": -.5}}])
    no_ups = ctx.runs / PAIR / "opd/14b/30b-a3b/T-def/mbpp/s127"
    (no_ups / "updates.jsonl").unlink()
    write_json(no_ups / "COMPLETE.json", {"records": {"opd": {
        "updates": 2, "kl_share": {**{k: 0. for k in domains.SEGMENTS}, "first": .25, "answer": .5, "body": .25},
        "token_share": {**{k: 0. for k in domains.SEGMENTS}, "first": .2, "answer": .05, "body": .7375, "eos": .0125}}}})

    path, res = domains.write_domains(Context(cfg, root=tmp_path))
    assert json.loads(path.read_text())["pairs"] == res["pairs"] and path.stat().st_size < 300000   # fits the report
    P, A = res["pairs"], res["accuracy"]
    assert P["triples"] == 540 and P["complete"] == 539 and P["runs"]["rkl"] == {"in_queue": 540, "finished": 539}
    assert P["runs"]["rl"] == {"in_queue": 180, "finished": 180}
    se = sqrt(15 * (1 + 1 + 4 + 4) / 59) / sqrt(60)     # e[seed] over 15 cells x 4 seeds
    # per unit
    e = A["mgsm-ja"]["acc"]["fkl-rl"]
    assert (e["n"], e["expected"], e["missing"], e["clusters"]) == (60, 60, 0, 20)
    assert e["mean"] == pytest.approx(-3 + 2) and e["se"] == pytest.approx(se)
    hand = [-3 + 2 + e_seed[s] for s in (87, 97, 117, 127) for _ in range(15)]
    assert e["p"] == pytest.approx(paired_t(hand, "two-sided")["p"]) and 0 < e["signflip_p"] <= 1
    assert A["mgsm-ja"]["strict_acc"]["fkl-rl"]["mean"] == pytest.approx(-3 + 2 - 4)
    assert A["mgsm-ja"]["strict_acc"]["rkl-rl"]["mean"] == pytest.approx(-3 + 2 + 2)
    assert A["kc-algorithm"]["acc"]["rkl-rl"]["mean"] == pytest.approx(-6 + 4 + 2)
    e = A["gsm8k"]["acc"]["rkl-fkl"]
    assert e["mean"] == pytest.approx(2) and e["se"] == pytest.approx(0, abs=1e-9)
    assert e["signflip_p"] == pytest.approx(2 / 2 ** 20)          # every cluster mean is +2: only the two extremes
    assert A["algebra"]["acc"]["fkl-start"]["mean"] == pytest.approx(6 + 1 + 3)
    assert A["algebra"]["acc"]["rkl-start"]["mean"] == pytest.approx(6 + 1 + 3 + 2)
    e = A["number_theory"]["acc"]["rl-start"]                     # no teacher in it: one pair per student and seed
    assert (e["n"], e["expected"], e["mean"]) == (20, 20, pytest.approx(7))
    assert A["algebra"]["strict_acc"]["levels"]["fkl"] == {"mean": pytest.approx(50 + 6 + 1 + 3 - 14), "n": 60}
    # the missing run leaves out its own pair only
    e = A["mgsm-de"]["acc"]["rkl-rl"]
    assert (e["n"], e["expected"], e["missing"]) == (59, 60, 1)
    assert e["mean"] == pytest.approx(-3 + 1 + 2 + 1 / 59)        # the pair with e = -1 is gone
    assert A["mgsm-de"]["acc"]["fkl-rl"]["n"] == 60 and A["mgsm-en"]["acc"]["rkl-rl"]["n"] == 60
    assert A["mgsm-de"]["acc"]["rkl-fkl"]["n"] == 59 and A["mgsm-de"]["acc"]["levels"]["rkl"]["n"] == 59
    # per domain: the mean over the units within a cell and seed (shift mean: language 2, math 1, code 2)
    e = A["language"]["acc"]["fkl-rl"]
    assert (e["n"], e["expected"]) == (60, 60) and e["mean"] == pytest.approx(-3 + 2) and e["se"] == pytest.approx(se)
    e = A["language"]["acc"]["rkl-rl"]                            # that cell and seed has no language value for rkl
    assert (e["n"], e["expected"], e["missing"]) == (59, 60, 1) and e["mean"] == pytest.approx(-3 + 2 + 2 + 1 / 59)
    assert A["math"]["acc"]["fkl-rl"]["mean"] == pytest.approx(1 + 1) and A["math"]["acc"]["rkl-rl"]["n"] == 60
    assert A["code"]["strict_acc"]["fkl-rl"]["mean"] == pytest.approx(-6 + 2 - 4)
    assert A["code"]["acc"]["fkl-start"]["mean"] == pytest.approx(8.5 - 6 + 2)
    e = A["math"]["acc"]["rl-start"]
    assert (e["n"], e["expected"], e["mean"]) == (20, 20, pytest.approx(6))
    # per student size: five rows per domain; 14B has one cell, 0.6B five
    S = res["accuracy_by_student"]
    assert list(S["code"]) == ["0.6b", "1.7b", "4b", "8b", "14b"] and set(S) == {"language", "math", "code"}
    e = S["code"]["14b"]["acc"]["fkl-rl"]
    assert (e["n"], e["expected"], e["clusters"]) == (4, 4, 4) and e["mean"] == pytest.approx(-6 + 2)
    assert e["se"] == pytest.approx(sqrt(10 / 3) / 2) and e["signflip_p"] == pytest.approx(2 / 16)
    assert S["language"]["0.6b"]["acc"]["rkl-rl"]["n"] == 19 and S["language"]["0.6b"]["acc"]["fkl-rl"]["n"] == 20
    assert S["math"]["0.6b"]["acc"]["rl-start"]["n"] == 4

    # behaviour columns from the evaluation rows
    B = res["behaviour"]
    b = B["mbpp"]
    assert "```python block" in b["convention"] and "docstring" in b["convention"]
    assert "\\boxed" in B["gsm8k"]["convention"] and "language" in B["mgsm-de"]["convention"]
    assert [b["format"]["levels"][a]["mean"] for a in domains.ARMS] == [pytest.approx(x) for x in (100, 50, 75, 100)]
    assert [b["format"]["levels"][a]["n"] for a in domains.ARMS] == [20, 60, 60, 20]
    e = b["format"]["fkl-rl"]
    assert (e["n"], e["expected"]) == (60, 60) and e["mean"] == pytest.approx(-50) and e["se"] == pytest.approx(0)
    assert b["format"]["rkl-rl"]["mean"] == pytest.approx(-25) and b["c"]["fkl-rl"]["mean"] == pytest.approx(100)
    assert b["truncated"]["fkl-rl"]["mean"] == pytest.approx(25) and b["truncated"]["rkl-rl"]["mean"] == pytest.approx(0)
    e = b["tokens"]["fkl-rl"]                                     # 240 at seed 87, 200 at the other seeds
    assert e["mean"] == pytest.approx(210) and e["se"] == pytest.approx(sqrt(18000 / 59) / sqrt(60))
    assert b["tokens"]["rkl-rl"]["mean"] == pytest.approx(100)
    assert b["r"]["levels"]["fkl"] == {"mean": None, "n": 0} and b["r"]["fkl-rl"]["n"] == 0    # no r on code units
    e = B["mgsm-ja"]["r"]
    assert e["levels"]["rl"]["mean"] == pytest.approx(37.5) and e["levels"]["fkl"]["mean"] == pytest.approx(100)
    assert e["fkl-rl"]["mean"] == pytest.approx(62.5) and e["rkl-rl"]["mean"] == pytest.approx(0)
    assert B["language"]["r"]["fkl-rl"]["mean"] == pytest.approx(62.5) and B["language"]["r"]["rkl-rl"]["n"] == 59
    assert B["code"]["tokens"]["fkl-rl"]["mean"] == pytest.approx(210) and B["code"]["format"]["fkl-rl"]["n"] == 60
    N = res["behaviour_note"]
    assert N["source_evaluations"] == {"rows": 1438, "complete": 1}
    assert N["r_recorded_for"] == ["language", "mgsm-bn", "mgsm-de", "mgsm-en", "mgsm-ja"]

    # loss and token shares by segment from updates.jsonl
    G = res["segments"]
    g = G["mgsm-en"]["fkl"]
    assert (g["runs"], g["runs_expected"], g["missing"]) == (60, 60, 0)
    assert g["loss_share"]["answer"] == pytest.approx(.5) and g["loss_share"]["first"] == pytest.approx(.25)
    assert g["token_share"]["answer"] == pytest.approx(.05) and g["token_share"]["body"] == pytest.approx(59 / 80)
    assert g["concentration"]["answer"] == pytest.approx(10) and g["concentration"]["first"] == pytest.approx(1.25)
    assert g["concentration"]["boxed"] is None and g["loss_share"]["boxed"] == 0
    assert G["mgsm-bn"]["fkl"]["loss_share"]["answer"] == pytest.approx(.25)
    g = G["language"]["fkl"]                                      # mean over the four units within a cell and seed
    assert g["loss_share"]["answer"] == pytest.approx((3 * .5 + .25) / 4) and g["loss_share_n"] == 60
    assert g["concentration"]["answer"] == pytest.approx((3 * .5 + .25) / 4 / .05)
    g = G["gsm8k"]["rkl"]
    assert g["loss_share"]["first"] == pytest.approx(.75) and g["loss_share"]["eos"] == pytest.approx(-.125)
    assert g["concentration"]["first"] == pytest.approx(.75 / .2)
    g = G["mbpp"]["rkl"]                                          # one run has no token counts: its loss share stays
    assert (g["runs"], g["runs_without_token_counts"], g["loss_share_n"], g["token_share_n"]) == (60, 1, 60, 59)
    assert G["code"]["rkl"]["token_share_n"] == 59 and G["code"]["rkl"]["loss_share_n"] == 60
    assert G["mbpp"]["fkl"]["loss_share"]["answer"] == pytest.approx(.5) and G["mbpp"]["fkl"]["loss_share_n"] == 60
    M = res["segments_note"]
    assert M["source_runs"] == {"updates": 1079, "complete": 1} and M["runs_without_token_counts"] == 1
    assert "not recorded for 1 finished run(s)" in M["token_share"]

    text = domains.report(res)
    assert text.startswith("== by task and domain (paired; exploratory, not a registered test)")
    assert "no Holm, no verdicts" in text and "complete 539" in text and "n  59/60" in text
    for part in ("1.1 acc: against RLVR", "1.4 strict_acc: change from the start point", "2. domain differences per student",
                 "3. what is passed on besides accuracy", "4. OPD training loss by response segment",
                 "answer 50.0% of 5.0% tok x10.00", "not recorded for 1 finished run(s)"):
        assert part in text, part


# ================================================================ design v12 (docs/DESIGN-v12-relay-2026-12-15.md)
V12_CONFIGS = V11_CONFIGS + ",configs/v12.json"
V12_SEQUENCES = ("rkl_sample>rl", "rl>rkl_sample", "rkl_sample>rkl_sample", "rl>rl")


def test_prereg_fingerprint_designs_3_to_11_unchanged_with_v12(tmp_path):
    """The code changed for design v12 still builds the same v3-v11 queue (the v12 tasks taken out, order kept) and
    plans and gives the same v3-v11 analyses as the code before v12 (origin/main 50958c3, configs v4-v11), with the
    v12 tasks and their synthetic records present."""
    import json
    reg = json.load(open("configs/prereg-v12.json"))["v11_unchanged"]["fingerprint"]
    got = registration_fingerprint(V12_CONFIGS, tmp_path / "a", exclude=("v12",),
                                   later=("v7", "v8", "v9", "v10", "v11"))
    assert got == reg


def test_v12_leaves_the_v3_to_v11_queue_unchanged_and_runs_before_v11(tmp_path):
    """Adding configs/v12.json changes no v3-v11 task (ids, params, deps, hours, GPUs and their order are the same
    with the v12 tasks taken out), the v12 tasks form one stretch after the last v10 task and before the first v11
    task, no older task carries the new task params (relay, cycle_offset), and the plans of the older training runs
    that v12 starts from are the same with and without v12."""
    import json
    from opdgrid.grid import Context, build_plan, build_queue, load_config
    over = {"paths": {"runs": str(tmp_path / "r")}}
    old_ctx = Context(load_config(V11_CONFIGS, over), root=".")      # the plans read the processed data of the repo
    new_ctx = Context(load_config(V12_CONFIGS, over), root=".")
    old, tasks = build_queue(old_ctx), build_queue(new_ctx)
    rest = [t for t in tasks if not t["block"].startswith("v12")]
    assert json.dumps(rest, sort_keys=True) == json.dumps(old, sort_keys=True)
    assert [t["id"] for t in rest] == [t["id"] for t in old]
    where = [i for i, t in enumerate(tasks) if t["block"].startswith("v12")]
    assert where == list(range(where[0], where[-1] + 1)) and len(where) == len(tasks) - len(old)
    assert tasks[where[0] - 1]["block"].startswith("v10") and tasks[where[-1] + 1]["block"].startswith("v11")
    assert not any(t["block"].startswith("v11") for t in tasks[:where[0]])
    assert all(t["block"].startswith("v11") for t in tasks[where[-1] + 1:])
    assert not any("relay" in t["params"] or "cycle_offset" in t["params"] for t in rest)
    without = build_queue(Context(load_config(V12_CONFIGS, {**over, "v12": None}), root="."))
    assert json.dumps(without, sort_keys=True) == json.dumps(old, sort_keys=True)
    by_old, by_new = {t["id"]: t for t in old}, {t["id"]: t for t in tasks}
    fake = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64}  # noqa: E731
    old_ctx.complete = new_ctx.complete = fake
    for id in ("rl/0.6b/mgsm-bn/s87", "opd/4b/30b-a3b/T-def+rkl_sample/algebra/s127", "opd/0.6b/30b-a3b/T-def/mbpp/s97",
               "rl+think/4b/gsm8k/s87", "opd/0.6b/14b/T-def+rkl_sample/mbpp/s521"):
        assert by_old[id] == by_new[id]
        assert json.dumps(build_plan(old_ctx, by_old[id]), sort_keys=True) == \
            json.dumps(build_plan(new_ctx, by_new[id]), sort_keys=True)


def test_v12_registered_queue_counts_ids_and_dependencies(tmp_path):
    """The registered configs: 288 second-stage runs (2 students x 9 units x 4 seeds x 4 sequences), each with its
    full evaluation and held-out curve, and the kept-tail evaluation of the 72 OPD-then-RLVR runs; every run waits
    for its stage-1 run only, which is a finished-grid task of designs v3-v5 (never added again); the plan starts
    from that run's final adapter and goes over the same items as the next pass; a missing stage 1 is an error."""
    import copy
    from collections import Counter
    import pytest
    from opdgrid.grid import Context, build_plan, build_queue, load_config, v12_run_id, v12_runs
    cfg = load_config(V12_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}})
    ctx = Context(cfg, root=".")                 # the plans read the processed data of the repo
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    v12 = [t for t in tasks if t["block"].startswith("v12")]
    assert Counter(t["block"] for t in v12) == {"v12-relay": 576, "v12-relay-tail": 72, "v12-relay-curve": 288}
    runs = v12_runs(cfg)
    assert len(runs) == 288 and Counter(a["sequence"] for a in runs) == {q: 72 for q in V12_SEQUENCES}
    assert {a["student"] for a in runs} == {"Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B"}
    assert len({v12_run_id(a) for a in runs}) == 288
    assert set(cfg["v12"]["relay"]["dropped"]) == {"1.7B student", "fkl>rl", "separate tail-length arms"}
    stage1_blocks = Counter()
    for a in runs:
        id = v12_run_id(a)
        t = by[id]
        s1 = by[a["start"]]
        stage1_blocks[s1["block"]] += 1
        assert t["block"] == "v12-relay" and t["kind"] == "train" and t["deps"] == [a["start"]]
        assert s1["kind"] == "train" and not s1["block"].startswith("v12")
        assert (s1["params"]["student"], s1["params"]["unit"], s1["params"]["seed"]) == (a["student"], a["unit"], a["seed"])
        assert s1["params"]["start"] == f"handoff/{id.split('/')[1]}/s{a['seed']}" and "snapshot_every" not in s1["params"]
        p = t["params"]
        assert p["start"] == a["start"] and p["snapshot_every"] == 25 and p["cycle_offset"] == 1
        assert p["relay"] == {"stage": 2, "first": a["first"], "second": a["second"]}
        assert "rollout_budget" not in p and "updates" not in p and "lr" not in p      # the grid's stage budget
        ev, cv = by[f"{id}/eval"], by[f"{id}/curve"]
        assert ev["deps"] == cv["deps"] == [id] and ev["params"]["samples"] == 4 and "limit" not in ev["params"]
        assert cv["params"]["curve"] and cv["params"]["limit"] == 64 and cv["block"] == "v12-relay-curve"
        lang = a["unit"].startswith("mgsm-")
        assert ev["params"].get("language", False) == cv["params"].get("language", False) == lang
        if a["sequence"] == "rkl_sample>rl":
            assert p["snapshot_responses"] == [128]
            tail = by[f"{id}/eval@128"]
            assert tail["block"] == "v12-relay-tail" and tail["params"]["snapshot"] == "128" and tail["deps"] == [id]
            assert tail["hours"] == ev["hours"] and tail["params"].get("language", False) == lang
        else:
            assert "snapshot_responses" not in p and f"{id}/eval@128" not in by
        if a["second"] == "rl":
            assert id == f"rl+after-{a['first']}/{id.split('/')[1]}/{a['unit']}/s{a['seed']}"
            assert p["plan"] == "rl" and p["teacher"] is None and t["gpus"] == 1 and "objective" not in p
            assert t["hours"] == by[f"rl/{id.split('/')[1]}/{a['unit']}/s{a['seed']}"]["hours"]
        else:
            S = id.split("/")[1]
            assert id == f"opd/{S}/30b-a3b/T-def+rkl_sample+after-{a['first']}/{a['unit']}/s{a['seed']}"
            assert p["plan"] == "opd" and p["objective"] == "rkl_sample" and p["teacher"] == "Qwen/Qwen3-30B-A3B"
            assert t["gpus"] == (2 if S == "4b" else 1)
            assert t["hours"] == by[f"opd/{S}/30b-a3b/T-def+rkl_sample/{a['unit']}/s{a['seed']}"]["hours"]
    assert stage1_blocks == {"rl": 144, "v5-objective": 144}
    assert by["rl+after-rkl_sample/4b/mgsm-bn/s117"]["params"]["start"] == "opd/4b/30b-a3b/T-def+rkl_sample/mgsm-bn/s117"
    assert by["opd/0.6b/30b-a3b/T-def+rkl_sample+after-rl/algebra/s87"]["params"]["start"] == "rl/0.6b/algebra/s87"
    # plans: start = the stage-1 final adapter; same items, order and candidates as stage 1, counted as the next pass
    (tmp_path / "a").mkdir()
    def fake(id):
        f = tmp_path / "a" / (id.replace("/", "_") + ".pt")
        f.write_bytes(b"x")
        return {"adapter": str(f), "adapter_sha256": "1" * 64, "updates": 128, "responses": 512}
    ctx.complete = fake
    for id in ("rl+after-rkl_sample/0.6b/mgsm-bn/s87", "opd/4b/30b-a3b/T-def+rkl_sample+after-rl/algebra/s127"):
        t = by[id]
        plan, first = build_plan(ctx, t), build_plan(ctx, by[t["params"]["start"]])
        again = build_plan(ctx, by[id.replace("+after-rkl_sample", "").replace("+after-rl", "")])   # same method, stage 1
        assert plan["start"] == {"task": t["params"]["start"], "adapter": fake(t["params"]["start"])["adapter"],
                                 "sha256": "1" * 64}
        assert plan["relay"] == {"stage": 2, "first": t["params"]["relay"]["first"],
                                 "second": t["params"]["relay"]["second"], "stage1": t["params"]["start"],
                                 "stage1_updates": 128, "stage1_responses": 512}
        assert len(plan["steps"]) == 128 and {s["cycle"] for s in plan["steps"]} == {1}
        assert {s["cycle"] for s in first["steps"]} == {0}
        assert [s["item"] for s in plan["steps"]] == [s["item"] for s in first["steps"]]
        strip = lambda p: {k: v for k, v in p.items() if k not in ("start", "relay", "steps", "snapshot_every",  # noqa: E731
                                                                 "snapshot_responses")}
        assert strip(plan) == strip(again)                      # lr, clip, rollout, budget, objective: the grid plan
        assert [dict(s, cycle=0) for s in plan["steps"]] == again["steps"]
        assert plan["rollout_budget"] == 512 and plan["lr"] == 1e-4 and plan["snapshot_every"] == 25
    assert build_plan(ctx, by["rl+after-rkl_sample/0.6b/mgsm-bn/s87"])["snapshot_responses"] == [128]
    # the final adapter of stage 1 has to be on disk when the plan is built
    ctx.complete = lambda id: {"adapter": str(tmp_path / "a" / "gone.pt"), "adapter_sha256": "1" * 64}
    with pytest.raises(RuntimeError, match="is not on disk"):
        build_plan(ctx, by["rl+after-rl/0.6b/gsm8k/s87"])
    # a stage 1 that is not in the queue is an error, not a silent gap
    bad = copy.deepcopy(cfg)
    bad["v12"]["relay"]["seeds"] = [87, 999]
    with pytest.raises(ValueError, match="stage 1 .* is not in the queue"):
        build_queue(Context(bad, root=tmp_path))
    bad = copy.deepcopy(cfg)
    bad["v12"]["relay"]["tail"]["sequences"] = [["fkl", "rl"]]
    with pytest.raises(ValueError):
        build_queue(Context(bad, root=tmp_path))
    # the exploratory by-task analysis reads the same grid ids with v12 present
    from opdgrid import domains
    T, absent = domains.triples(ctx)
    assert len(T) == 540 and not absent and not any("after-" in str(x) for tr in T for x in tr["eval"].values())


def _v12_overrides(env, runs):
    m = env["models"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[m["Qwen3-0.6B"]], teachers=[m["Qwen3-30B-A3B"]], units=["mgsm-ru", "gsm8k", "mbpp"],
                       seeds=[1, 2], t_en=None)
    cfg["eval"]["passk"] = None
    cfg["v4"] = {"design": "docs/DESIGN-v4-reverse-kl-2026-11-30.md", "cells": [[m["Qwen3-0.6B"], m["Qwen3-30B-A3B"]]],
                 "objective": {"arms": ["rkl_sample"]}}
    cfg["v12"] = {"design": "docs/DESIGN-v12-relay-2026-12-15.md", "alpha": 0.05,
                  "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                  "relay": {"teacher": m["Qwen3-30B-A3B"], "students": [m["Qwen3-0.6B"]], "seeds": [1, 2],
                            "sequences": [["rkl_sample", "rl"], ["rl", "rkl_sample"], ["rkl_sample", "rkl_sample"],
                                          ["rl", "rl"]],
                            "tail": {"sequences": [["rkl_sample", "rl"]], "responses": 2},
                            "language_units": ["mgsm-ru"], "low_resource_units": ["mgsm-ru"],
                            "margins_pp": {"acc": 1.0, "r": 10.0, "format": 5.0}}}
    return cfg


def test_v12_relay_end_to_end_stage2_loads_stage1_records_analysis_status(grid_env, tmp_path, capsys):
    """Tiny models: the grid runs finish first and are not trained again; every second-stage run (RLVR then OPD,
    OPD then RLVR and the two single-method sequences) starts from the final adapter of its stage-1 run (same file
    sha256, same policy hash), trains with the grid plan over the same items as the next pass, keeps adapters, and
    the OPD-then-RLVR runs keep and evaluate the tail adapter; records carry the training-batch series and the
    held-out series apart, every held-out point no more than the record gap apart, with the answer-line share and
    (MGSM) r; analysis, recipe criterion, report, CLI and status work; older analyses do not read v12 tasks."""
    import json
    import pytest
    from opdgrid import analysis, v4
    from opdgrid.cli import main
    from opdgrid.grid import (Context, build_plan, build_queue, format_status, load_config, next_task, run_queue,
                              status, v12_run_id, v12_runs)
    from opdgrid.util import read_json, read_jsonl, sha256_file
    from opdgrid.v12 import analyze, records, report
    over = _v12_overrides(grid_env, tmp_path / "runs")
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    without = load_config(overrides={k: v for k, v in over.items() if k != "v12"})
    base_tasks = build_queue(Context(without, root=tmp_path))
    assert base_tasks == [t for t in tasks if not t["block"].startswith("v12")]
    runs = v12_runs(ctx.cfg)
    n = 3 * 2 * 4
    assert len(runs) == n and sum(t["block"] == "v12-relay" and t["kind"] == "train" for t in tasks) == n
    # stage 1 first, without v12: its run directories are what v12 reuses
    base_ctx = Context(without, root=tmp_path)
    assert run_queue(base_ctx, log=lambda m: None, gpus=2) == len(base_tasks)
    stage1 = sorted({a["start"] for a in runs})
    assert len(stage1) == 12
    before = {id: (sha256_file(ctx.runs / "grid" / id / "adapter.pt"),
                   (ctx.runs / "grid" / id / "COMPLETE.json").read_text()) for id in stage1}
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert run_queue(ctx, log=lambda m: None, gpus=2) == len(tasks) - len(base_tasks)   # only the v12 tasks ran
    assert next_task(ctx, build_queue(ctx), gpus=2) is None
    assert before == {id: (sha256_file(ctx.runs / "grid" / id / "adapter.pt"),
                           (ctx.runs / "grid" / id / "COMPLETE.json").read_text()) for id in stage1}
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    seen = set()
    for a in runs:
        id = v12_run_id(a)
        c, s1, plan, first = ctx.complete(id), ctx.complete(a["start"]), g(id), g(a["start"])
        seen.add(a["sequence"])
        assert plan["start"] == {"task": a["start"], "adapter": s1["adapter"], "sha256": s1["adapter_sha256"]}
        assert c["start_policy_hash"] == s1["final_policy_hash"] != s1["start_policy_hash"] or a["first"] == "rl"
        assert c["start_policy_hash"] == s1["final_policy_hash"]
        assert plan["relay"]["stage1"] == a["start"] and plan["relay"]["stage1_updates"] == s1["updates"]
        assert first["start"]["task"] == "handoff/0.6b/s%d" % a["seed"] and "relay" not in first
        assert [s["item"] for s in plan["steps"]] == [s["item"] for s in first["steps"]]
        assert {s["cycle"] for s in plan["steps"]} == {1} and {s["cycle"] for s in first["steps"]} == {0}
        assert plan["kind"] == a["method"] and plan.get("objective") == a["objective"]
        ups = read_jsonl(ctx.runs / "grid" / id / "updates.jsonl")
        assert len(ups) == c["updates"] >= 1 and c["responses"] <= 8 and all(u["method"] == a["method"] for u in ups)
        if a["method"] == "opd":
            assert c["updates"] == 4 and c["final_policy_hash"] != c["start_policy_hash"]
        cv = ctx.complete(f"{id}/curve")
        assert "0" in cv["points"] and all(pt["format"] is not None for pt in cv["points"].values())
        meta = read_json(ctx.runs / "grid" / f"{id}/curve" / "curve-u0.json")
        assert json.dumps(meta).count(s1["final_policy_hash"]) >= 1          # update 0 = the stage-1 final adapter
        ev = ctx.complete(f"{id}/eval")
        assert ev["acc"] is not None and (ev.get("language") is not None) == (a["unit"] == "mgsm-ru")
        if a["unit"] == "mgsm-ru":
            assert all(pt["language"]["r"] is not None for pt in cv["points"].values())
        if a["tail"]:
            snap = c["snapshots"]["2"]
            assert snap["step"] == 1 and snap["responses"] >= 2
            tail = ctx.complete(f"{id}/eval@2")
            assert tail["acc"] is not None and by[f"{id}/eval@2"]["params"]["snapshot"] == "2"
        else:
            assert "snapshots" not in c
    assert seen == set(V12_SEQUENCES)
    # records: both series for every run, exported at every kept adapter (every 2 updates here, 25 in the registered
    # config), the tail rows, the sequence and the stage-1 run on every row
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert check["finished"] == check["runs"] == check["curves"] == n and check["tails"] == 6 and check["missing"] == 0
    assert {r["series"] for r in rows} == {"train_batch", "heldout_eval", "heldout_eval_full", "heldout_eval_tail"}
    assert all(r["stage"] == 2 and r["stage1_run"] in stage1 and r["sequence"] for r in rows)
    for a in runs:
        id = v12_run_id(a)
        mine = [r for r in rows if r["run"] == id]
        tb = [r for r in mine if r["series"] == "train_batch"]
        he = [r for r in mine if r["series"] == "heldout_eval"]
        assert [r["update"] for r in tb] == list(range(1, ctx.complete(id)["updates"] + 1))
        assert all(r["train_strict_reward"] is not None and "acc" not in r for r in tb)
        pts = [r["update"] for r in he]
        assert pts[0] == 0 and pts[-1] == ctx.complete(id)["updates"] and all(b - a_ <= 2 for a_, b in zip(pts, pts[1:]))
        assert all(r["status"] == "measured" and r["acc"] is not None and r["format"] is not None
                   and "train_strict_reward" not in r for r in he)
        assert he[0]["checkpoint"] == "start"
        if a["unit"] == "mgsm-ru":
            assert all(r["r"] is not None for r in he) and all("train_r" in r for r in tb)
    assert len(read_jsonl(path)) == len(rows)
    res = analyze(ctx)
    t = res["tests"]
    assert set(t) == {"R1", "R2a", "R2b", "R3a", "R3b", "R3c", "R3d", "R3e", "R3f", "R4a", "R4b", "R5a", "R5b"}
    assert {k: (t[k]["pairs"], t[k]["pairs_expected"]) for k in t} == {
        **{k: (2, 2) for k in ("R1", "R2a", "R2b", "R4a", "R4b", "R5a", "R5b")},
        **{k: (6, 6) for k in ("R3a", "R3b", "R3c", "R3d", "R3e", "R3f")}}
    assert all(f["complete"] for f in res["families"].values()) and t["R1"]["units"] == ["mgsm-ru"]
    rc = res["recipe"]["sequences"]
    assert set(rc) == {"rkl>rl@2", "rkl>rl", "rl>rkl", "rkl>rkl", "rl>rl"}
    assert all(e["preferred"] is not None and e["accuracy"]["complete"] for e in rc.values())
    assert rc["rkl>rkl"]["language"]["holds"] and rc["rl>rl"]["answer line"]["holds"]        # against themselves
    props = res["measured"]["properties"]
    assert list(props) == ["rkl (stage 1)", "rl (stage 1)", "rkl>rl@2", "rkl>rl", "rl>rkl", "rkl>rkl", "rl>rl"]
    assert props["rl>rkl"]["language"]["r"]["n"] == 2 and props["rl (stage 1)"]["language"]["r"]["n"] == 2
    assert props["rkl>rl"]["math"]["format"]["n"] == 2 and props["rkl>rl"]["code"]["r"]["mean"] is None
    cur = res["measured"]["curves"]
    assert cur["rl>rkl"]["curves"] == 6 and list(cur["rl>rkl"]["points"]) == ["0", "2", "4", "end"]
    assert cur["rl>rkl"]["points"]["0"]["r_non_english"]["n"] == 2 and cur["rl>rkl"]["points"]["4"]["format_math"]["n"] == 2
    text = report(dict(res, records=check))
    for part in ("== design v12", "R1 ", "R5b", "registered recipe criterion", "properties at the end of stage 1",
                 "held-out curve of stage 2", f"v12 records: {n} runs", "6 tail evaluations"):
        assert part in text, part
    # the older analyses read no v12 evaluation
    for t_ in tasks:
        if t_["block"].startswith("v12") and t_["kind"] == "eval" and not t_["params"].get("curve"):
            f = ctx.runs / "grid" / t_["id"] / "COMPLETE.json"
            c = read_json(f)
            c.update(acc=0.987, strict_acc=0.876)
            c.setdefault("combined", {}).update(acc=0.987, strict_acc=0.876)
            f.write_text(json.dumps(c))
    norm = lambda x: json.loads(json.dumps(x, default=str))  # noqa: E731
    for metric in ("acc", "strict_acc"):
        new, base = Context(load_config(overrides=over), root=tmp_path), Context(without, root=tmp_path)
        assert analysis.collect(new, metric) == analysis.collect(base, metric)
        assert norm(v4.analyze(new, metric)) == norm(v4.analyze(base, metric))
    new, base = Context(load_config(overrides=over), root=tmp_path), Context(without, root=tmp_path)
    assert norm(analysis.analyze(new)) == norm(analysis.analyze(base))
    conf = tmp_path / "v12.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v12", "--records"])
    main(["--config", str(conf), "--root", str(tmp_path), "v12"])
    out = capsys.readouterr().out
    assert "v12 records:" in out and "PROBLEM" not in out and "design v12" in out
    assert read_json(ctx.runs / "analysis" / "v12.json")["records"]["ok"]
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    assert "v12 relay stage 2" in screen and "v12 RLVR tail" in screen and "screen counts disagree" not in screen, screen
    # a stage-1 adapter that is gone is reported when the plan is built, never replaced
    id = v12_run_id(runs[0])
    gone = ctx.runs / "grid" / runs[0]["start"] / "adapter.pt"
    gone.rename(gone.with_suffix(".kept"))
    with pytest.raises(RuntimeError, match="is not on disk"):
        build_plan(Context(load_config(overrides=over), root=tmp_path), by[id])
    gone.with_suffix(".kept").rename(gone)


def _v12_synthetic(ctx, rng):
    """Synthetic finished evaluations of every v12 end point for the registered configs. Returns
    {(end point, student, unit, seed): {field: pp}} as written (stage 1: "rkl_sample", "rl")."""
    from opdgrid.grid import PAIR, v12_run_id, v12_runs, v12_tail_eval
    from opdgrid.util import domain_of, write_json
    level = {   # r (MGSM), format (math), acc, strict below acc, c (code)
        "rkl_sample": (98, 88, 59, 5, 50), "rl": (80, 94, 58, 2, 55),
        "rkl_sample>rl": (78, 95, 62, 2, 55), "rl>rkl_sample": (90, 90, 60.5, 5, 50),
        "rkl_sample>rkl_sample": (98, 89, 61, 5, 50), "rl>rl": (75, 96, 60, 2, 55),
        "rkl_sample>rl@128": (94, 94, 61.5, 2, 55)}
    V = {}

    def write(point, id, s, u, seed):
        if (point, s, u, seed) in V:
            return
        r, fmt, acc, gap, c = level[point]
        dom = domain_of(u)
        v = {"acc": acc + rng.gauss(0, 1), "format": (fmt if dom == "math" else 99) + rng.gauss(0, 0.5),
             "c": (c if dom == "code" else 10) + rng.gauss(0, 1), "truncated": 5.0, "tokens": 300,
             "r": r + rng.gauss(0, 1) if dom == "mgsm" else None}
        v["strict_acc"] = v["acc"] - gap + rng.gauss(0, 0.5)
        V[(point, s, u, seed)] = v
        out = ctx.runs / PAIR / id
        out.mkdir(parents=True, exist_ok=True)
        done = {"acc": v["acc"] / 100, "strict_acc": v["strict_acc"] / 100, "task": id,
                "combined": {"acc": v["acc"] / 100, "strict_acc": v["strict_acc"] / 100, "format": v["format"] / 100,
                             "c": v["c"] / 100, "truncated": 0.05, "mean_tokens": 300, "responses": 2000}}
        if v["r"] is not None:
            done["language"] = {"r": v["r"] / 100}
        write_json(out / "COMPLETE.json", done)

    for a in v12_runs(ctx.cfg):
        key = (a["student"], a["unit"], a["seed"])
        write(a["first"], f"{a['start']}/eval", *key)
        write(a["sequence"], f"{v12_run_id(a)}/eval", *key)
        if a["tail"]:
            write(f"{a['sequence']}@{a['tail']}", v12_tail_eval(a), *key)
    return V


def test_v12_registered_tests_recipe_and_completeness_on_synthetic_records(tmp_path):
    """Synthetic finished evaluations for the registered configs: every registered difference and every recipe
    quantity equals the value computed by hand from the written records; pair counts, Holm within each family,
    built-in effects with the expected verdicts; the recipe criterion picks the sequence built to satisfy all three
    conditions; a family and a recipe condition have no verdict while one of their pairs is missing (counted, not
    filled); the records export with nothing finished."""
    import random
    import pytest
    from opdgrid.grid import PAIR, Context, load_config
    from opdgrid.stats import holm, noninferiority, paired_t
    from opdgrid.v12 import FAMILIES, analyze, records, report
    cfg = load_config(V12_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}})
    ctx = Context(cfg, root=tmp_path)
    res = analyze(ctx)
    assert set(res["tests"]) == {k for names in FAMILIES.values() for k in names}
    assert all(r["pairs"] == 0 and r["verdict"].startswith("partial") for r in res["tests"].values())
    assert all(e["preferred"] is None for e in res["recipe"]["sequences"].values())
    path, rows, check = records(ctx)
    assert check["ok"] and check["runs"] == check["missing"] == 288 and check["finished"] == 0 and check["tails"] == 0
    assert all(r["status"] == "missing" for r in rows) and sum(r["series"] == "heldout_eval_tail" for r in rows) == 72
    V = _v12_synthetic(ctx, random.Random(0))
    assert len(V) == 2 * 72 + 288 + 72
    S, seeds = ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B"], [87, 97, 117, 127]
    lang, math, code = ["mgsm-de", "mgsm-ja", "mgsm-bn"], ["gsm8k", "algebra", "number_theory"], ["mbpp", "kc-algorithm"]
    every = cfg["grid"]["units"]

    def hand(a, b, units, field):
        """Per pair: mean of the end points a minus mean of the end points b, straight from the written values."""
        return [sum(V[(p, s, u, seed)][field] for p in a) / len(a) - sum(V[(p, s, u, seed)][field] for p in b) / len(b)
                for s in S for u in units for seed in seeds]
    OR, RO, OO, RR, TAIL = "rkl_sample>rl", "rl>rkl_sample", "rkl_sample>rkl_sample", "rl>rl", "rkl_sample>rl@128"
    want = {"R1": ("r", [OR], [OO], lang, "less", "supported"),
            "R2a": ("format", [RO], [RR], math, "less", "supported"),
            "R2b": ("format", [OR], [OO], math, "greater", "supported"),
            "R3a": ("acc", [OR], [RR], every, "two-sided", "differs, positive"),
            "R3b": ("strict_acc", [OR], [RR], every, "two-sided", "differs, positive"),
            "R3c": ("acc", [OR], [OO], every, "two-sided", "differs, positive"),
            "R3d": ("strict_acc", [OR], [OO], every, "two-sided", "differs, positive"),
            "R3e": ("acc", [OR], [RO], every, "two-sided", "differs, positive"),
            "R3f": ("strict_acc", [OR], [RO], every, "two-sided", "differs, positive"),
            "R4a": ("c", [OR, RR], [RO, OO], code, "two-sided", "differs, positive"),
            "R4b": ("format", [OR, RR], [RO, OO], code, "two-sided", "no difference shown"),
            "R5a": ("format", [TAIL], [OO], math, "greater", "supported"),
            "R5b": ("r", [TAIL], [OR], ["mgsm-bn"], "greater", "supported")}
    res = analyze(Context(cfg, root=tmp_path))
    t = res["tests"]
    assert set(t) == set(want)
    for k, (field, a, b, units, alt, verdict) in want.items():
        d = hand(a, b, units, field)
        ref = paired_t(d, alt)
        assert t[k]["pairs"] == t[k]["pairs_expected"] == len(d) == 2 * len(units) * 4, k
        assert t[k]["mean"] == pytest.approx(sum(d) / len(d), abs=1e-9) and t[k]["p"] == pytest.approx(ref["p"]), k
        assert t[k]["sd"] == pytest.approx(ref["sd"]) and t[k]["metric"] == field and t[k]["alternative"] == alt, k
        assert t[k]["verdict"] == verdict, (k, t[k]["verdict"], t[k]["mean"])
        assert t[k]["signflip"]["clusters"] == 8 and t[k]["signflip"]["p"] is not None and t[k]["mde_pp"] > 0, k
    assert t["R1"]["mean"] == pytest.approx(-20, abs=1) and t["R2a"]["mean"] == pytest.approx(-6, abs=1)
    assert t["R5b"]["mean"] == pytest.approx(16, abs=1.5) and t["R4a"]["mean"] == pytest.approx(5, abs=1)
    for fam, names in FAMILIES.items():
        adj = holm({k: t[k]["p"] for k in names})
        assert res["families"][fam] == {"tests": list(names), "complete": True, "alpha": 0.05}
        assert all(t[k]["p_holm"] == pytest.approx(adj[k]) and t[k]["family"] == fam for k in names)
    # recipe criterion: quantities by hand, and the verdict of each condition
    rc = res["recipe"]
    assert rc["margins_pp"]["acc"] == 1.0 and rc["margins_pp"]["r"] == 10.0 and rc["margins_pp"]["format"] == 5.0
    name = {"rkl>rl": OR, "rl>rkl": RO, "rkl>rkl": OO, "rl>rl": RR, "rkl>rl@128": TAIL}
    assert set(rc["sequences"]) == set(name)
    for seq, e in rc["sequences"].items():
        P = name[seq]
        got = {(x["metric"], x["against"]): x for cond in ("accuracy", "language", "answer line") for x in e[cond]["tests"]}
        assert set(got) == {("acc", "rl>rl"), ("strict_acc", "rl>rl"), ("acc", "rkl>rkl"), ("strict_acc", "rkl>rkl"),
                            ("r", "rkl>rkl"), ("format", "rl>rl")}
        for (field, against), x in got.items():
            units = lang if field == "r" else math if field == "format" else every
            margin = 10.0 if field == "r" else 5.0 if field == "format" else 1.0
            d = hand([P], [name[against]], units, field)
            assert x["mean"] == pytest.approx(sum(d) / len(d), abs=1e-9) and x["margin_pp"] == margin, (seq, field)
            assert x["p"] == pytest.approx(noninferiority(d, margin)["p"]) and x["pairs"] == x["pairs_expected"] == len(d)
        for cond in ("accuracy", "language", "answer line"):
            assert e[cond]["holds"] == all(x["p"] < 0.05 for x in e[cond]["tests"]), (seq, cond)
        d = hand([P], [RR], math, "acc")
        assert e["by_domain"]["math"]["acc - rl>rl"]["mean"] == pytest.approx(sum(d) / len(d), abs=1e-9)
        d = hand([P], [OO], lang + ["mgsm-en"], "r")
        assert e["by_domain"]["language"]["r - rkl>rkl"]["mean"] == pytest.approx(sum(d) / len(d), abs=1e-9)
        assert "r - rkl>rkl" not in e["by_domain"]["math"] and "format - rl>rl" in e["by_domain"]["code"]
    holds = {seq: (e["accuracy"]["holds"], e["language"]["holds"], e["answer line"]["holds"], e["preferred"])
             for seq, e in rc["sequences"].items()}
    assert holds == {"rkl>rl@128": (True, True, True, True), "rkl>rl": (True, False, True, False),
                     "rl>rkl": (False, True, False, False), "rkl>rkl": (False, True, False, False),
                     "rl>rl": (False, False, True, False)}
    # properties at both stage ends, by domain
    props = res["measured"]["properties"]
    assert list(props) == ["rkl (stage 1)", "rl (stage 1)", "rkl>rl@128", "rkl>rl", "rl>rkl", "rkl>rkl", "rl>rl"]
    for point, key in (("rkl (stage 1)", "rkl_sample"), ("rl (stage 1)", "rl"), ("rkl>rl@128", TAIL), ("rl>rkl", RO)):
        for dom, units in (("language", lang + ["mgsm-en"]), ("math", math), ("code", code)):
            for field in ("acc", "strict_acc", "format", "c", "truncated", "tokens", "r"):
                xs = [V[(key, s, u, seed)][field] for s in S for u in units for seed in seeds]
                e = props[point][dom][field]
                if xs[0] is None:
                    assert e["mean"] is None and e["n"] == 0
                else:
                    assert e["mean"] == pytest.approx(sum(xs) / len(xs)) and e["n"] == e["expected"] == len(xs)
    unit = res["measured"]["by_unit"]
    xs = [V[(OR, s, "mgsm-bn", seed)]["r"] for s in S for seed in seeds]
    assert unit["rkl>rl"]["mgsm-bn"]["r"]["mean"] == pytest.approx(sum(xs) / 8) and unit["rkl>rl"]["mgsm-bn"]["r"]["n"] == 8
    xs = [V[("rl", s, "algebra", seed)]["format"] for s in S for seed in seeds]
    assert unit["rl (stage 1)"]["algebra"]["format"]["mean"] == pytest.approx(sum(xs) / 8)
    assert "r" not in unit["rl>rl"]["algebra"] and "format" not in unit["rl>rl"]["mgsm-bn"]
    per = res["measured"]["properties_per_student"]
    xs = [V[(OR, S[1], u, seed)]["format"] for u in math for seed in seeds]
    assert per["4b"]["rkl>rl"]["math"]["format"]["mean"] == pytest.approx(sum(xs) / len(xs))
    text = report(res)
    assert all(k in text for k in want) and "rkl>rl@128       PREFERRED" in text and "does not hold" in text
    assert "left out of v12 (recorded, not run)" in text and "1.7B student" in text
    # completeness: one tail evaluation missing
    missing = ctx.runs / PAIR / "rl+after-rkl_sample/4b/mgsm-bn/s127/eval@128" / "COMPLETE.json"
    kept = missing.read_text()
    missing.unlink()
    res = analyze(Context(cfg, root=tmp_path))
    t = res["tests"]
    assert (t["R5b"]["pairs"], t["R5b"]["pairs_expected"], t["R5b"]["missing"]) == (7, 8, 1)
    assert t["R5b"]["verdict"].startswith("partial") and t["R5a"]["verdict"].startswith("partial")
    assert t["R5a"]["pairs"] == 24 and t["R5a"]["p_holm"] is None and not res["families"]["relay tail"]["complete"]
    assert res["families"]["relay primary"]["complete"] and t["R1"]["verdict"] == "supported"
    e = res["recipe"]["sequences"]["rkl>rl@128"]
    assert e["accuracy"]["holds"] is None and e["language"]["holds"] is None and e["answer line"]["holds"] is True
    assert e["preferred"] is None and res["recipe"]["sequences"]["rkl>rl"]["preferred"] is False
    assert res["measured"]["properties"]["rkl>rl@128"]["language"]["acc"]["finished"] == 31
    assert "no verdict (71/72" in report(res)
    missing.write_text(kept)
    assert analyze(Context(cfg, root=tmp_path))["recipe"]["sequences"]["rkl>rl@128"]["preferred"] is True


# ================================================================ design v13 (docs/DESIGN-v13-causes-2026-12-16.md)
V13_CONFIGS = V12_CONFIGS + ",configs/v13.json"
V13_BLOCKS = {"v13-teacher": 48, "v13-probe": 432, "v13-reward": 120, "v13-reward-curve": 60, "v13-long": 256,
              "v13-long-curve": 128, "v13-relay": 192, "v13-relay-curve": 96}


def test_prereg_fingerprint_designs_3_to_12_unchanged_with_v13(tmp_path):
    """The code changed for design v13 still builds the same v3-v12 queue (the v13 tasks taken out, order kept) and
    plans and gives the same v3-v12 analyses as the code before v13 (origin/main 0f1407c, configs v4-v12), with the
    v13 tasks and their synthetic records present."""
    import json
    reg = json.load(open("configs/prereg-v13.json"))["v12_unchanged"]["fingerprint"]
    got = registration_fingerprint(V13_CONFIGS, tmp_path / "a", exclude=("v13",),
                                   later=("v7", "v8", "v9", "v10", "v11", "v12"))
    assert got == reg


def test_v13_leaves_the_v3_to_v12_queue_unchanged_and_runs_after_v12_before_v11(tmp_path):
    """Adding configs/v13.json changes no v3-v12 task (ids, params, deps, hours, GPUs and their order are the same
    with the v13 tasks taken out), the v13 tasks form one stretch after the last v12 task and before the first v11
    task, no older task carries the new task params (reward, probe, role), and the plans of older training runs
    are the same with and without v13."""
    import json
    from opdgrid.grid import Context, build_plan, build_queue, load_config
    over = {"paths": {"runs": str(tmp_path / "r")}}
    old_ctx = Context(load_config(V12_CONFIGS, over), root=".")
    new_ctx = Context(load_config(V13_CONFIGS, over), root=".")
    old, tasks = build_queue(old_ctx), build_queue(new_ctx)
    rest = [t for t in tasks if not t["block"].startswith("v13")]
    assert json.dumps(rest, sort_keys=True) == json.dumps(old, sort_keys=True)
    where = [i for i, t in enumerate(tasks) if t["block"].startswith("v13")]
    assert where == list(range(where[0], where[-1] + 1)) and len(where) == len(tasks) - len(old)
    assert tasks[where[0] - 1]["block"].startswith("v12") and tasks[where[-1] + 1]["block"].startswith("v11")
    assert not any(t["block"].startswith("v11") for t in tasks[:where[0]])
    assert all(t["block"].startswith("v11") for t in tasks[where[-1] + 1:])
    assert not any(k in t["params"] for t in rest for k in ("reward", "probe", "role"))
    without = build_queue(Context(load_config(V13_CONFIGS, {**over, "v13": None}), root="."))
    assert json.dumps(without, sort_keys=True) == json.dumps(old, sort_keys=True)
    by_old, by_new = {t["id"]: t for t in old}, {t["id"]: t for t in tasks}
    fake = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64}  # noqa: E731
    old_ctx.complete = new_ctx.complete = fake
    for id in ("rl/0.6b/mgsm-bn/s87", "rl/4b/algebra/s501", "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s127",
               "opd/0.6b/30b-a3b/T-def/mgsm-de/s97", "rl+lenE/4b/mgsm-bn/s87", "rl+think/4b/gsm8k/s87"):
        assert by_old[id] == by_new[id]
        plan = build_plan(new_ctx, by_new[id])
        assert json.dumps(build_plan(old_ctx, by_old[id]), sort_keys=True) == json.dumps(plan, sort_keys=True)
        assert "reward" not in plan


def test_v13_registered_queue_counts_ids_and_dependencies(tmp_path):
    """The registered v13 queue: task counts per block, ids, what every task waits for, one GPU each, adapters kept
    every 25 updates, and plans that differ from their control only where the design says."""
    from collections import Counter
    from opdgrid.grid import (Context, build_plan, build_queue, dry_run, load_config, v13_probes, v13_run_id, v13_runs,
                              v13_teacher_evals)
    ctx = Context(load_config(V13_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}}), root=".")
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    mine = [t for t in tasks if t["block"].startswith("v13")]
    assert dict(Counter(t["block"] for t in mine)) == V13_BLOCKS
    assert all(t["gpus"] == 1 for t in mine)
    order = list(dict.fromkeys(t["block"].replace("-curve", "") for t in mine))
    assert order == ["v13-teacher", "v13-probe", "v13-reward", "v13-long", "v13-relay"]
    older = {t["id"] for t in tasks if not t["block"].startswith(("v13", "v11"))}
    # teacher evaluations: 5 teachers x 9 units with the student's prompt, the T-en teacher on its 3 units
    T = v13_teacher_evals(ctx.cfg)
    assert len(T) == 48 and Counter(x["condition"] for x in T) == {"T-def": 45, "T-en": 3}
    t = by["teacher/30b-a3b/T-en/mgsm-bn"]
    assert t["kind"] == "eval" and t["deps"] == [] and t["params"]["role"] == "teacher" \
        and t["params"]["condition"] == "T-en" and "student" not in t["params"] and t["params"]["samples"] == 4
    # probes: 3 students x 9 units x 4 seeds x 4 arms, each waits for the finished run of an older design
    P = v13_probes(ctx.cfg)
    assert len(P) == 432 and Counter(x["arm"] for x in P) == {a: 108 for a in ("start", "fkl", "rkl_sample", "rl")}
    for x in P:
        t = by[x["id"]]
        assert t["deps"] == [x["adapter"]] and x["adapter"] in older and x["eval"] in older
        assert t["params"]["probe"] is True and t["params"]["adapter"] == x["adapter"] and t["params"]["samples"] == 1
    assert by["opd/4b/30b-a3b/T-def+rkl_sample/algebra/s127/probe"]["block"] == "v13-probe"
    assert by["start/0.6b/s87/mgsm-bn/probe"]["params"]["adapter"] == "handoff/0.6b/s87"
    # training runs
    runs = v13_runs(ctx.cfg)
    assert Counter(a["block"] for a in runs) == {"v13-reward": 60, "v13-long": 128, "v13-relay": 96}
    assert Counter((a["method"], a["objective"]) for a in runs if a["block"] == "v13-long") == {
        ("rl", None): 80, ("opd", "rkl_sample"): 24, ("opd", "fkl"): 24}
    assert Counter(a["unit"] for a in runs if a["block"] == "v13-long" and a["method"] == "rl") == {
        "mgsm-de": 20, "mgsm-ja": 20, "mgsm-bn": 40}
    for a in runs:
        id = v13_run_id(a)
        t = by[id]
        assert t["deps"] == [a["start"]] and a["start"] in older and t["params"]["snapshot_every"] == 25
        assert by[f"{id}/eval"]["deps"] == [id] and by[f"{id}/curve"]["params"]["curve"] is True
        if a["control"]:
            assert a["control"] in older and by[a["control"]]["params"]["start"] == a["start"]
    assert by["rl+lenient/14b/number_theory/s127"]["params"]["reward"] == "lenient"
    assert by["rl+len2048/8b/mgsm-bn/s531"]["params"]["rollout_max_new"] == 2048
    assert "objective" not in by["opd/1.7b/30b-a3b/T-def+fkl+len2048/mgsm-ja/s97"]["params"]
    assert by["opd/0.6b/30b-a3b/T-def+rkl_sample+len2048/mgsm-de/s87"]["params"]["objective"] == "rkl_sample"
    t = by["opd/1.7b/30b-a3b/T-def+rkl_sample+after-rl/gsm8k/s87"]
    assert t["deps"] == ["rl/1.7b/gsm8k/s87"] and t["params"]["relay"] == {"stage": 2, "first": "rl",
                                                                           "second": "rkl_sample"}
    assert t["params"]["cycle_offset"] == 1 and "rl+after-rkl_sample/1.7b/mgsm-bn/s127" in by
    # plans: the same as the control except for the registered difference
    fake = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64}  # noqa: E731
    ctx.complete = fake
    for new, control, key, value in (("rl+lenient/4b/algebra/s87", "rl/4b/algebra/s87", "reward", "lenient"),
                                     ("rl+len2048/4b/mgsm-bn/s501", "rl/4b/mgsm-bn/s501", "rollout", 2048),
                                     ("opd/0.6b/30b-a3b/T-def+fkl+len2048/mgsm-bn/s87",
                                      "opd/0.6b/30b-a3b/T-def/mgsm-bn/s87", "rollout", 2048),
                                     ("opd/1.7b/30b-a3b/T-def+rkl_sample+len2048/mgsm-de/s97",
                                      "opd/1.7b/30b-a3b/T-def+rkl_sample/mgsm-de/s97", "rollout", 2048)):
        a, b = build_plan(ctx, by[new]), build_plan(ctx, by[control])
        if key == "reward":
            assert a.pop("reward") == value and "reward" not in b
        else:
            assert a["rollout"].pop("max_new") == value and b["rollout"].pop("max_new") == 512
        assert a.pop("snapshot_every") == 25
        b.pop("snapshot_every", None)
        assert a == b
    d = dry_run(Context(load_config(V13_CONFIGS, {"paths": {"runs": str(tmp_path / "d")}}), root="."))
    hours = sum(h for b, (n, h) in d["blocks"].items() if b.startswith("v13"))
    assert 700 < hours < 900, hours
    # stored-output analysis: the evaluations it reads are finished-grid tasks (no new task), 40 start/RLVR pairs
    # per language unit (grid and replication seeds) and 20 evaluations per OPD loss
    from collections import Counter
    from opdgrid import v13
    where = v13.where_ids(ctx, set(by))
    assert len(where) == 360 and all(by[i]["kind"] == "eval" and not by[i]["block"].startswith("v13")
                                     for *_, i in where)
    assert Counter((arm, u) for arm, s, u, seed, i in where) == {
        (arm, u): n for u in ("mgsm-de", "mgsm-ja", "mgsm-bn")
        for arm, n in (("start", 40), ("rl", 40), ("fkl", 20), ("rkl_sample", 20))}


def _v13_overrides(env, runs):
    m = env["models"]
    S, M, T = m["Qwen3-0.6B"], m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[S, M], teachers=[M, T], units=["mgsm-ru", "gsm8k", "mbpp"], seeds=[1, 2], t_en=None)
    cfg["eval"]["passk"] = None
    seqs = [["rkl_sample", "rl"], ["rl", "rkl_sample"], ["rkl_sample", "rkl_sample"], ["rl", "rl"]]
    cfg["v4"] = {"design": "docs/DESIGN-v4-reverse-kl-2026-11-30.md", "cells": [[S, M], [S, T], [M, T]],
                 "objective": {"arms": ["rkl_sample"]}}
    cfg["v12"] = {"design": "docs/DESIGN-v12-relay-2026-12-15.md", "alpha": 0.05,
                  "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                  "relay": {"teacher": T, "students": [S], "seeds": [1, 2], "sequences": seqs,
                            "language_units": ["mgsm-ru"], "low_resource_units": ["mgsm-ru"],
                            "margins_pp": {"acc": 1.0, "r": 10.0, "format": 5.0}}}
    cfg["v13"] = {
        "design": "docs/DESIGN-v13-causes-2026-12-16.md", "alpha": 0.05,
        "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
        "language_units": ["mgsm-ru"], "low_resource_units": ["mgsm-ru"],
        "teacher": {"teachers": [M, T], "t_en": {"teacher": T, "units": ["mgsm-ru"]}, "min_spread_pp": 0.0,
                    "permutations": 200},
        "probe": {"teacher": T, "students": [S], "seeds": [1, 2], "arms": ["start", "fkl", "rkl_sample", "rl"]},
        "reward": {"reward": "lenient", "variant": "+lenient", "teacher": T, "students": [S, M], "units": ["gsm8k"],
                   "seeds": [1, 2]},
        "long": {"rollout_max_new": 12, "variant": "+len12", "teacher": T, "units": ["mgsm-ru"],
                 "rl": {"students": [S, M], "seeds": [1], "more": {"units": ["mgsm-ru"], "seeds": [2]}},
                 "opd": {"arms": ["rkl_sample", "fkl"], "students": [S], "seeds": [1, 2]}},
        "relay": {"teacher": T, "students": [M], "units": ["mgsm-ru", "gsm8k"], "seeds": [1, 2], "sequences": seqs},
        "stored": {"where": {"arms": ["start", "fkl", "rkl_sample", "rl"], "teacher": T, "min_latin_letters": 3,
                             "known_items": 4, "known_min_accuracy": 0.9},
                   "lid": {"sheet_per_language": 6, "text_chars": 40, "seed": 1},
                   "length_768": {"unit": "mgsm-ru"}}}
    return cfg


def test_v13_end_to_end_teacher_probe_reward_long_relay_records_analysis_status(grid_env, tmp_path, capsys):
    """Tiny models: the grid and the v12 runs finish first and are not trained again; then every v13 task type runs:
    the teacher alone on E_u (both prompts), the greedy / sampled probe of finished adapters with the entropy
    record (a probe that lost one pass redoes only that pass), RLVR with the last-number reward, the long rollout
    cap (RLVR and both OPD losses) and the relay for one more student. Records keep the training-batch series and
    the held-out series apart with adapters every record gap; analysis, report, CLI and both status screens work;
    older analyses and the experiment counts of older blocks do not change."""
    import json
    from conftest import StubIdentifier
    from opdgrid import analysis, v4
    from opdgrid import status as st
    from opdgrid.cli import main
    from opdgrid.grid import (Context, build_queue, format_status, load_config, next_task, run_queue, status,
                              v13_probes, v13_run_id, v13_runs, v13_teacher_evals, v13_teacher_id)
    from opdgrid.records import read_rows
    from opdgrid.util import read_json, read_jsonl, sha256_file
    from opdgrid.v13 import analyze, records, report
    over = _v13_overrides(grid_env, tmp_path / "runs")
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    without = load_config(overrides={k: v for k, v in over.items() if k != "v13"})
    base_tasks = build_queue(Context(without, root=tmp_path))
    assert base_tasks == [t for t in tasks if not t["block"].startswith("v13")]
    first = [i for i, t in enumerate(tasks) if t["block"].startswith("v13")][0]
    assert tasks[first - 1]["block"].startswith("v12") and len(tasks) - first == len(tasks) - len(base_tasks)
    runs = v13_runs(ctx.cfg)
    assert sorted(v13_run_id(a) for a in runs if a["block"] == "v13-long") == sorted(
        ["rl+len12/0.6b/mgsm-ru/s1", "rl+len12/0.6b/mgsm-ru/s2", "rl+len12/1.7b/mgsm-ru/s1", "rl+len12/1.7b/mgsm-ru/s2",
         "opd/0.6b/30b-a3b/T-def+rkl_sample+len12/mgsm-ru/s1", "opd/0.6b/30b-a3b/T-def+rkl_sample+len12/mgsm-ru/s2",
         "opd/0.6b/30b-a3b/T-def+fkl+len12/mgsm-ru/s1", "opd/0.6b/30b-a3b/T-def+fkl+len12/mgsm-ru/s2"])
    n = 4 + 8 + 16
    assert len(runs) == n
    base_ctx = Context(without, root=tmp_path)
    assert run_queue(base_ctx, log=lambda m: None, gpus=2) == len(base_tasks)
    old_trains = [t["id"] for t in base_tasks if t["kind"] == "train"]
    before = {id: (sha256_file(ctx.runs / "grid" / id / "adapter.pt"),
                   (ctx.runs / "grid" / id / "COMPLETE.json").read_text()) for id in old_trains}
    old_exps = len([x for x in st.experiments(st.task_model(base_ctx)["records"])[0]])
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert run_queue(ctx, log=lambda m: None, gpus=2) == len(tasks) - len(base_tasks)   # only the v13 tasks ran
    assert next_task(ctx, build_queue(ctx), gpus=2) is None
    assert before == {id: (sha256_file(ctx.runs / "grid" / id / "adapter.pt"),
                           (ctx.runs / "grid" / id / "COMPLETE.json").read_text()) for id in old_trains}
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    # teacher-only evaluations: no adapter, the teacher's own responses, r on the MGSM unit, both prompts
    T = v13_teacher_evals(ctx.cfg)
    assert len(T) == 7
    for x in T:
        id = v13_teacher_id(x["teacher"], x["condition"], x["unit"])
        c = ctx.complete(id)
        assert c["role"] == "teacher" and c["acc"] is not None and c["samples"] == 2
        rows = read_rows(ctx.runs / "grid" / id / "eval.rows.jsonl.gz")
        assert len(rows) == c["combined"]["responses"] and sha256_file(c["rows"]) == c["rows_sha256"]
        assert (c.get("language") is not None) == (x["unit"] == "mgsm-ru")
        assert not (ctx.runs / "grid" / id / "adapter.pt").exists()
        meta = read_json(ctx.runs / "grid" / id / "eval.json")
        assert meta["role"] == "teacher" and meta["condition"] == x["condition"]
    # probes: two passes per finished adapter, entropy records, greedy is deterministic
    P = v13_probes(ctx.cfg)
    assert len(P) == 3 * 2 * 4
    for x in P:
        c = ctx.complete(x["id"])
        assert c["probe"] and set(c["passes"]) == {"greedy", "sampled"} and c["adapter_task"] == x["adapter"]
        assert c["policy_hash"] == ctx.complete(x["adapter"])["final_policy_hash"]
        for name, p_ in c["passes"].items():
            rows = read_rows(ctx.runs / "grid" / x["id"] / f"probe-{name}.rows.jsonl.gz")
            assert len(rows) == p_["responses"] == c["items"] and all(r["sample"] == 0 for r in rows)
            assert all(r["entropy"] >= 0 and r["logprob"] <= 1e-9 and 0 < r["top1"] <= 1 for r in rows)
            assert p_["entropy"] >= 0 and p_["acc"] is not None
            assert (p_.get("language") is not None) == (x["unit"] == "mgsm-ru")
    runtime = ctx.runtime(student=grid_env["models"]["Qwen3-0.6B"])
    problems = ctx.dataset.eval_problems("gsm8k", limit=None)[:3]
    prompts = [runtime.student_prompt(q) for q in problems]
    plain = runtime.sample(runtime.student, prompts, [5, 6, 7], max_new=6)
    with_stats = runtime.sample(runtime.student, prompts, [5, 6, 7], max_new=6, stats=True)
    assert [o["response_ids"] for o in plain] == [o["response_ids"] for o in with_stats]   # stats change no token
    assert set(plain[0]) == {"response_ids", "truncated"} and "entropy" in with_stats[0]
    greedy = [runtime.sample(runtime.student, prompts, seeds, max_new=6, greedy=True, stats=True)
              for seeds in ([1, 2, 3], [9, 8, 7])]
    assert greedy[0] == greedy[1] and all(o["logprob"] <= 0 for o in greedy[0])
    # a probe that lost one pass (killed between the passes) redoes only that pass
    x = P[1]
    d = ctx.runs / "grid" / x["id"]
    kept = (d / "probe-greedy.json").stat().st_mtime_ns, sha256_file(d / "probe-greedy.rows.jsonl.gz")
    lost = read_rows(d / "probe-sampled.rows.jsonl.gz")
    for name in ("COMPLETE.json", "probe-sampled.json", "probe-sampled.rows.jsonl.gz"):
        (d / name).unlink()
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert run_queue(ctx, log=lambda m: None, gpus=2) == 1
    assert ((d / "probe-greedy.json").stat().st_mtime_ns, sha256_file(d / "probe-greedy.rows.jsonl.gz")) == kept
    assert read_rows(d / "probe-sampled.rows.jsonl.gz") == lost and ctx.complete(x["id"])["probe"]   # same seeds
    # training runs
    for a in runs:
        id = v13_run_id(a)
        c, plan = ctx.complete(id), g(id)
        ups = read_jsonl(ctx.runs / "grid" / id / "updates.jsonl")
        assert len(ups) == c["updates"] >= 1 and plan["snapshot_every"] == 2
        if a["block"] == "v13-reward":
            control = g(a["control"])
            assert plan["reward"] == "lenient" and "reward" not in control
            assert plan["start"] == control["start"] and plan["steps"] == control["steps"]
            assert all(u["reward"] == "lenient" and u["rewards"] == u["lenient"] and len(u["strict_rewards"]) == 2
                       and all("strict_rewards" in t for t in u["tries"]) for u in ups)
            assert not any("reward" in u for u in read_jsonl(ctx.runs / "grid" / a["control"] / "updates.jsonl"))
        elif a["block"] == "v13-long":
            control = g(a["control"])
            assert plan["rollout"]["max_new"] == 12 and control["rollout"]["max_new"] == 6
            assert plan["start"] == control["start"] and plan["steps"] == control["steps"]
            assert plan.get("objective") == control.get("objective") and "reward" not in plan
            assert max(max(u["response_tokens"]) for u in ups) <= 12
        else:
            s1 = ctx.complete(a["start"])
            assert plan["start"] == {"task": a["start"], "adapter": s1["adapter"], "sha256": s1["adapter_sha256"]}
            assert c["start_policy_hash"] == s1["final_policy_hash"] and plan["relay"]["stage1"] == a["start"]
            assert {s["cycle"] for s in plan["steps"]} == {1}
        cv = ctx.complete(f"{id}/curve")
        assert "0" in cv["points"] and all(pt["format"] is not None for pt in cv["points"].values())
        assert ctx.complete(f"{id}/eval")["acc"] is not None
    # records: both series for every run at every kept adapter, and the evaluation-only series
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert check["finished"] == check["runs"] == check["curves"] == n and check["missing"] == 0
    assert check["teacher_evals"] == 7 and check["probes"] == 24
    assert {r["series"] for r in rows} == {"train_batch", "heldout_eval", "heldout_eval_full", "teacher_eval",
                                           "probe_greedy", "probe_sampled"}
    for a in runs:
        id = v13_run_id(a)
        mine = [r for r in rows if r["run"] == id]
        tb = [r for r in mine if r["series"] == "train_batch"]
        he = [r for r in mine if r["series"] == "heldout_eval"]
        assert [r["update"] for r in tb] == list(range(1, ctx.complete(id)["updates"] + 1))
        assert all(r["train_strict_reward"] is not None and "acc" not in r for r in tb)
        pts = [r["update"] for r in he]
        assert pts[0] == 0 and pts[-1] == ctx.complete(id)["updates"] and all(b - a_ <= 2 for a_, b in zip(pts, pts[1:]))
        assert all(r["status"] == "measured" and r["acc"] is not None and "train_strict_reward" not in r for r in he)
        if a["block"] == "v13-reward":
            assert all(r["reward"] == "lenient" and r["train_reward"] == r["train_lenient_reward"] for r in tb)
        if a["unit"] == "mgsm-ru":
            assert all(r["r"] is not None for r in he) and all("train_r" in r for r in tb)
    assert len(read_jsonl(path)) == len(rows)
    assert all(r["entropy"] is not None for r in rows if r["series"].startswith("probe_"))
    # analysis (a stub as the second identifier), report
    res = analyze(ctx, glot=StubIdentifier())
    t = res["tests"]
    pairs = {k: (t[k]["pairs"], t[k]["pairs_expected"]) for k in t}   # no S1, S2: this queue has no design v7 arms
    assert pairs == {"L1": (4, 4), "L2": (2, 2), "L3": (4, 4), "L4a": (2, 2), "L4b": (2, 2), "L5a": (2, 2),
                     "L5b": (2, 2), "W1": (4, 4), "W2": (4, 4), "W3": (4, 4), "W4": (4, 4), "W5": (4, 4),
                     "E1": (6, 6), "E2": (6, 6), "E3": (6, 6), "E4": (6, 6), "T1": (2, 2), "T2": (2, 2),
                     "T3": (2, 2), "T4": (2, 2), "P1": (4, 4), "P2a": (4, 4), "P2b": (4, 4), "D1": (4, 4),
                     "D2": (4, 4)}, pairs
    assert all(f["complete"] for f in res["families"].values())
    m = res["measured"]
    assert len(m["teacher"]["table"]) == 7 and all(r["finished"] for r in m["teacher"]["table"])
    assert m["decoding"]["levels"]["fkl"]["math"]["n"] == 2 and "greedy_r" in m["decoding"]["levels"]["rl"]["language"]
    assert m["decoding"]["levels"]["rl"]["code"]["greedy_entropy"] is not None
    s_ = m["stored responses"]
    assert s_["known_text"]["passed"] and s_["evaluations_read"] == s_["evaluations_registered"] == 16
    assert set(s_["shares"]["mgsm-ru"]) == {"start", "fkl", "rkl", "rl"}
    assert s_["second_identifier"]["status"] == "ok" and "ru" in s_["second_identifier"]["languages"]
    sheet = read_json(ctx.runs / "analysis" / "v13-lid-sheet.json")
    key = read_json(ctx.runs / "analysis" / "v13-lid-sheet-key.json")["key"]
    assert len(sheet["items"]) == len(key) == 6 and all(i["human_reasoning_in_question_language"] is None
                                                        and "auto_r" not in i and len(i["text"]) <= 40
                                                        for i in sheet["items"])
    assert [i["n"] for i in sheet["items"]] == [k["n"] for k in key] and all(k["auto_r"] is not None for k in key)
    again = analyze(ctx, glot=StubIdentifier())
    assert read_json(ctx.runs / "analysis" / "v13-lid-sheet-key.json")["key"] == key          # same finished runs, same sheet
    assert again["tests"]["D1"]["mean"] == t["D1"]["mean"]
    text = report(dict(res, records=check))
    for part in ("== design v13", "L1 ", "W1 ", "E1 ", "T1 ", "P2b", "D2 ", "the teachers themselves on E_u",
                 "decoding probe by arm and domain", "share of the drift the long cap removes",
                 "check on text of known language (passed", "sheet for the human check"):
        assert part in text, part
    assert text.isascii()
    # the older analyses read no v13 evaluation
    for t_ in tasks:
        if t_["block"].startswith("v13") and t_["kind"] == "eval" and not t_["params"].get("curve") \
                and not t_["params"].get("probe"):
            f = ctx.runs / "grid" / t_["id"] / "COMPLETE.json"
            c = read_json(f)
            c.update(acc=0.987, strict_acc=0.876)
            c.setdefault("combined", {}).update(acc=0.987, strict_acc=0.876)
            f.write_text(json.dumps(c))
    norm = lambda x: json.loads(json.dumps(x, default=str))  # noqa: E731
    for metric in ("acc", "strict_acc"):
        new, base = Context(load_config(overrides=over), root=tmp_path), Context(without, root=tmp_path)
        assert analysis.collect(new, metric) == analysis.collect(base, metric)
        assert norm(v4.analyze(new, metric)) == norm(v4.analyze(base, metric))
    new, base = Context(load_config(overrides=over), root=tmp_path), Context(without, root=tmp_path)
    assert norm(analysis.analyze(new)) == norm(analysis.analyze(base))
    conf = tmp_path / "v13.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v13", "--records"])
    main(["--config", str(conf), "--root", str(tmp_path), "v13"])
    out = capsys.readouterr().out
    assert "v13 records:" in out and "PROBLEM" not in out and "design v13" in out
    assert "7 teacher evaluations, 24 probes" in out
    assert read_json(ctx.runs / "analysis" / "v13.json")["records"]["ok"]
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    for part in ("v13 teacher eval", "v13 decoding probe", "v13 last-number reward", "v13 long rollout cap",
                 "v13 relay 1.7B", "v13 teachers evaluated on E_u"):
        assert part in screen, part
    assert "screen counts disagree" not in screen, screen
    # the default screen counts a teacher evaluation and a probe as experiments of their own block: a probe does
    # not reopen the finished run it reads, and the older blocks keep their counts
    exps, prep = st.experiments(st.task_model(ctx)["records"])
    solo = [x for x in exps if x.get("solo")]
    assert len(solo) == 7 + 24 and {x["block"] for x in solo} == {"v13-teacher", "v13-probe"}
    assert len([x for x in exps if not x["block"].startswith("v13")]) == old_exps
    assert len(exps) == old_exps + 7 + 24 + n and all(x["state"] == "done" for x in exps)
    assert not any(r["block"].startswith("v13") for r in prep)
    assert f"ALL DONE {len(exps)} of {len(exps)}" in st.compact(st.task_model(ctx), root=tmp_path)
    gone = [ctx.runs / "grid" / id / "COMPLETE.json" for id in (v13_teacher_id(T[0]["teacher"], "T-def", "gsm8k"),
                                                               P[0]["id"])]
    saved = [f.read_text() for f in gone]
    for f in gone:
        f.unlink()
    compact = st.compact(st.task_model(Context(load_config(overrides=over), root=tmp_path)), root=tmp_path)
    for f, text_ in zip(gone, saved):
        f.write_text(text_)
    assert "v13 decoding probe" in compact and "v13 teacher eval" in compact and f"LEFT 2 of {len(exps)}" in compact
    assert all(label.isascii() for b, label, _ in st.BLOCKS if b.startswith("v13"))


def test_v13_split_letters_and_follow_the_teacher():
    """The letter split of the reasoning (question language / English / other Latin / other script) and the
    permutation test of the follow-the-teacher family on constructed values."""
    from conftest import StubIdentifier
    from opdgrid.v13 import split_letters
    stub = StubIdentifier()
    assert split_letters("У Тома яблоки.\n#### 7", "ru", stub) == [11, 0, 0, 0]
    assert split_letters("Tom has seven apples. So the answer is seven.\n#### 7", "ru", stub)[1] > 30
    mixed = split_letters("У Тома яблоки. Tom has seven apples.", "ru", stub)
    assert mixed[0] == 11 and mixed[1] == 17 and mixed[2] == mixed[3] == 0
    assert split_letters("У Тома x яблоки.", "ru", stub) == [11, 0, 1, 0]          # one Latin letter: not labelled
    assert split_letters("汤姆有七个苹果。", "ru", stub) == [0, 0, 0, 7]
    assert split_letters("12 + 3 = 15\n#### 15", "ru", stub) == [0, 0, 0, 0]
    assert split_letters("Tom has apples.\n#### Tom is not counted", "en", stub) == [12, 0, 0, 0]


def _v13_synthetic(ctx, tasks, rng):
    """Synthetic finished records for every evaluation task of the registered queue, with the effects the design
    expects written into the v13 end points (and the v12 relay levels for the pooled tests)."""
    import hashlib
    from opdgrid.grid import (PAIR, tag, v12_run_id, v12_runs, v13_probes, v13_run_id, v13_runs, v13_teacher_evals,
                              v13_teacher_id)
    from opdgrid.util import write_json
    V = {}

    def unit_(id, k):
        return hashlib.sha256(f"{id}|{k}".encode()).digest()[0] / 255

    def write(id, unit, acc=None, fmt=None, r=None):
        acc = 0.5 + 0.1 * unit_(id, "a") if acc is None else acc
        fmt = 0.85 + 0.05 * unit_(id, "f") if fmt is None else fmt
        if unit.startswith("mgsm-"):
            r = 0.7 + 0.1 * unit_(id, "r") if r is None else r
        else:
            r = None
        V[id] = {"acc": acc, "format": fmt, "r": r}
        done = {"acc": acc, "strict_acc": acc - 0.03, "task": id,
                "combined": {"acc": acc, "strict_acc": acc - 0.03, "format": fmt, "c": 0.3, "truncated": 0.05,
                             "mean_tokens": 300, "responses": 2000}}
        if r is not None:
            done["language"] = {"r": r}
        write_json(ctx.runs / PAIR / id / "COMPLETE.json", done)

    for t in tasks:
        p = t["params"]
        if t["kind"] == "eval" and not p.get("curve") and not p.get("probe"):
            write(t["id"], p["unit"])
    noise = lambda sd=0.01: rng.gauss(0, sd)  # noqa: E731
    teachers = list(dict.fromkeys(x["teacher"] for x in v13_teacher_evals(ctx.cfg)))
    for x in v13_teacher_evals(ctx.cfg):
        k = teachers.index(x["teacher"])
        write(v13_teacher_id(x["teacher"], x["condition"], x["unit"]), x["unit"], r=0.5 + 0.1 * k + noise(0.002),
              fmt=0.6 + 0.08 * k + noise(0.002))
    g = ctx.cfg["grid"]
    for s in g["students"]:
        for T in g["teachers"]:
            for u in g["units"]:
                tv = V.get(v13_teacher_id(T, "T-def", u))
                for seed in g["seeds"]:
                    for id in (f"opd/{tag(s)}/{tag(T)}/T-def/{u}/s{seed}/eval",
                               f"opd/{tag(s)}/{tag(T)}/T-def+rkl_sample/{u}/s{seed}/eval"):
                        if id in V:
                            write(id, u, acc=V[id]["acc"], r=None if tv["r"] is None else 0.4 + 0.5 * tv["r"] + noise(),
                                  fmt=0.4 + 0.5 * tv["format"] + noise())
    for a in v13_runs(ctx.cfg):
        id, u = f"{v13_run_id(a)}/eval", a["unit"]
        if a["block"] == "v13-long":
            c = V[f"{a['control']}/eval"]
            write(id, u, acc=c["acc"] + noise(), r=c["r"] + (0.15 if a["method"] == "rl" else 0.) + noise())
        elif a["block"] == "v13-reward":
            c = V[f"{a['control']}/eval"]
            write(id, u, acc=c["acc"] + noise(), fmt=c["format"] - 0.08 + noise())
    level = {"rkl_sample": (.98, .88), "rl": (.80, .94), "rkl_sample>rl": (.78, .95), "rl>rkl_sample": (.90, .90),
             "rkl_sample>rkl_sample": (.98, .89), "rl>rl": (.75, .96)}
    for a, run_id in [(a, v12_run_id(a)) for a in v12_runs(ctx.cfg)] + \
                     [(a, v13_run_id(a)) for a in v13_runs(ctx.cfg) if a["block"] == "v13-relay"]:
        r, fmt = level[a["sequence"]]
        write(f"{run_id}/eval", a["unit"], r=r + noise(), fmt=fmt + noise(0.005))
    entropy = {"start": 0.50, "fkl": 0.70, "rkl_sample": 0.35, "rl": 0.45}
    for x in v13_probes(ctx.cfg):
        stored = V[x["eval"]]["acc"]
        passes = {}
        for name in ("greedy", "sampled"):
            acc = stored + ((0.06 if x["arm"] == "fkl" else 0.02) if name == "greedy" else 0.) + noise(0.005)
            passes[name] = {"decoding": name, "acc": acc, "strict_acc": acc - 0.03, "format": 0.9, "truncated": 0.05,
                            "mean_tokens": 300, "items": 500, "responses": 500,
                            "entropy": entropy[x["arm"]] + noise(0.02) - (0.2 if name == "greedy" else 0.),
                            "logprob": -0.4, "top1": 0.8, "entropy_per_response": 0.5, "rows_sha256": "0" * 64}
            if x["unit"].startswith("mgsm-"):
                passes[name]["language"] = {"r": 0.9}
        write_json(ctx.runs / PAIR / x["id"] / "COMPLETE.json",
                   {"probe": True, "passes": passes, "items": 500, "samples": 1, "adapter_task": x["adapter"],
                    "policy_hash": "0", "task": x["id"]})
    return V


def test_v13_registered_tests_families_and_completeness_on_synthetic_records(tmp_path):
    """The registered config on synthetic finished evaluations: every family is complete with the registered number
    of pairs, the verdicts follow the written effects, the smallest detectable difference is printed from the
    measured pair SD, a missing pair removes the verdicts of its family only, and the destination tests give no
    verdict when the labelling fails its check on text of known language."""
    import random
    from conftest import StubIdentifier
    from opdgrid.grid import PAIR, Context, build_queue, load_config
    from opdgrid.tasks import register_identifier
    from opdgrid.v13 import FAMILIES, analyze, records, report
    register_identifier("stub", StubIdentifier())
    over = {"paths": {"runs": str(tmp_path / "r")}, "langid": {"backend": "stub"}}
    ctx = Context(load_config(V13_CONFIGS, over), root=".")
    tasks = build_queue(ctx)
    res = analyze(ctx, glot=None)
    assert not any(f["complete"] for f in res["families"].values())
    assert all(t["verdict"].startswith("partial") or "labelling" in t["verdict"] for t in res["tests"].values())
    _v13_synthetic(ctx, tasks, random.Random(13))
    ctx = Context(load_config(V13_CONFIGS, over), root=".")
    res = analyze(ctx, glot=None)
    t = res["tests"]
    assert {k for names in FAMILIES.values() for k in names} == set(t)
    pairs = {k: (t[k]["pairs"], t[k]["pairs_expected"]) for k in t if not k.startswith("D")}
    assert pairs == {"L1": (40, 40), "L2": (60, 60), "L3": (40, 40), "L4a": (24, 24), "L4b": (24, 24),
                     "L5a": (60, 60), "L5b": (60, 60), "S1": (12, 12), "S2": (12, 12),
                     **{k: (60, 60) for k in ("W1", "W2", "W3", "W4", "W5")},
                     **{k: (108, 108) for k in ("E1", "E2", "E3", "E4")},
                     **{k: (42, 42) for k in ("T1", "T2", "T3", "T4")},
                     **{k: (36, 36) for k in ("P1", "P2a", "P2b")}}, pairs
    assert all(f["complete"] for name, f in res["families"].items() if name != "destination")
    verdict = {k: t[k]["verdict"] for k in t}
    for k in ("L1", "L2", "W1", "E1", "E2", "E3", "E4", "T1", "T2", "T3", "T4", "P1", "P2a", "P2b"):
        assert verdict[k] == "supported", (k, verdict[k])
    assert verdict["L3"] == "not supported" and verdict["L4a"] == "no difference shown"
    assert verdict["W2"].startswith("differs, negative") and verdict["W3"] == "no difference shown"
    assert 13 < t["L1"]["mean"] < 17 and -9 < t["W1"]["mean"] < -7 and 3 < t["E1"]["mean"] < 5
    assert 0.9 < t["T1"]["mean"] <= 1 and 0.4 < t["T1"]["slope"] < 0.6 and t["T1"]["p_holm"] < 0.05
    assert all(t[k]["mde_pp"] is not None and t[k]["sd"] is not None for k in ("L1", "W1", "E1", "P1"))
    assert t["P1"]["pairs"] == 36 and res["measured"]["relay pooled"]["v13_student_alone"]["P1"]["pairs"] == 12
    assert res["measured"]["relay pooled"]["students"] == ["0.6b", "4b", "1.7b"]
    assert 0.9 < res["measured"]["length limit"]["drift"]["pairs"] / 40 <= 1
    closed = res["measured"]["decoding"]["gap_closed"]["fkl - rl"]["all"]
    assert closed["pairs"] == 108 and abs(closed["gap_greedy"] - closed["gap_temperature_1"] - 4) < 1
    assert len(res["measured"]["teacher"]["table"]) == 48
    # the stub labels every Latin-script sentence English, so German questions fail the known-language check
    known = res["measured"]["stored responses"]["known_text"]
    assert not known["passed"] and known["languages"]["de"]["labelled_question_language"] == 0.0
    assert known["languages"]["bn"]["labelled_question_language"] == 1.0
    assert known["languages"]["bn"]["english_labelled_english"] == 1.0 and known["languages"]["bn"]["r_match_on_english"] == 0.0
    assert all("no verdict" in t[k]["verdict"] for k in ("D1", "D2"))
    text = report(res)
    assert "check on text of known language (NOT passed" in text and "second identifier (GlotLID): missing" in text
    assert "DIAGNOSIS" in text and text.isascii()
    # records of unfinished runs: status missing, no values
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"][:5]
    assert check["runs"] == 284 and check["finished"] == 0 and check["missing"] == 284
    assert check["teacher_evals"] == 48 and check["probes"] == 432
    assert all(r["status"] == "missing" and r.get("acc") is None for r in rows if r["series"] in
               ("train_batch", "heldout_eval", "heldout_eval_full"))
    # one missing pair: its family gives no verdict, the others keep theirs
    (ctx.runs / PAIR / "rl+lenient/0.6b/gsm8k/s87/eval" / "COMPLETE.json").unlink()
    ctx = Context(load_config(V13_CONFIGS, over), root=".")
    res = analyze(ctx, glot=None)
    t = res["tests"]
    assert t["W1"]["pairs"] == 59 and t["W1"]["verdict"].startswith("partial (59/60")
    assert not res["families"]["reward format"]["complete"] and res["families"]["length limit"]["complete"]
    assert t["L1"]["verdict"] == "supported" and t["W4"]["verdict"].startswith("partial")


# ================================================================ design v14 (docs/DESIGN-v14-prescription-2026-12-18.md)
V14_CONFIGS = V13_CONFIGS + ",configs/v14.json"
V14_BLOCKS = {"v14-seed-setup": 112, "v14-setup": 496, "v14-teacher": 10, "v14-temp": 540, "v14-rkl": 864,
              "v14-rkl-curve": 72, "v14-gpu": 864, "v14-gpu-curve": 72, "v14-relay": 432, "v14-relay-curve": 216,
              "v14-ten": 72, "v14-long": 176}
V14_NEW_SEEDS = (581, 591, 601, 611, 621, 631, 641, 651)
V14_UNITS = ("mgsm-th", "mgsm-sw", "mgsm-es", "mgsm-zh", "prealgebra", "counting_and_probability", "geometry",
             "kc-leetcode", "kc-taco")


def test_prereg_fingerprint_designs_3_to_13_unchanged_with_v14(tmp_path):
    """The code changed for design v14 still builds the same v3-v13 queue (the v14 tasks taken out, order kept) and
    plans and gives the same v3-v13 analyses as the code before v14 (71666fa, configs v4-v13), with the v14 tasks
    and their synthetic records present."""
    import json
    reg = json.load(open("configs/prereg-v14.json"))["v13_unchanged"]["fingerprint"]
    got = registration_fingerprint(V14_CONFIGS, tmp_path / "a", exclude=("v14",),
                                   later=("v7", "v8", "v9", "v10", "v11", "v12", "v13"))
    assert got == reg


def test_v14_leaves_the_v3_to_v13_queue_unchanged_and_runs_after_v13_before_v11(tmp_path):
    """Adding configs/v14.json changes no v3-v13 task (ids, params, deps, hours, GPUs and order are the same with the
    v14 tasks taken out), the v14 tasks form one stretch after the last v13 task and before the first v11 task, and
    the plans of older training runs are the same with and without v14."""
    import json
    from opdgrid.grid import Context, build_plan, build_queue, load_config
    over = {"paths": {"runs": str(tmp_path / "r")}}
    old_ctx = Context(load_config(V13_CONFIGS, over), root=".")
    new_ctx = Context(load_config(V14_CONFIGS, over), root=".")
    old, tasks = build_queue(old_ctx), build_queue(new_ctx)
    rest = [t for t in tasks if not t["block"].startswith("v14")]
    assert json.dumps(rest, sort_keys=True) == json.dumps(old, sort_keys=True)
    where = [i for i, t in enumerate(tasks) if t["block"].startswith("v14")]
    assert where == list(range(where[0], where[-1] + 1)) and len(where) == len(tasks) - len(old)
    assert tasks[where[0] - 1]["block"].startswith("v13") and tasks[where[-1] + 1]["block"].startswith("v11")
    without = build_queue(Context(load_config(V14_CONFIGS, {**over, "v14": None}), root="."))
    assert json.dumps(without, sort_keys=True) == json.dumps(old, sort_keys=True)
    by_old, by_new = {t["id"]: t for t in old}, {t["id"]: t for t in tasks}
    fake = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64}  # noqa: E731
    old_ctx.complete = new_ctx.complete = fake
    for id in ("rl/0.6b/mgsm-bn/s87", "rl/4b/mgsm-th/s501", "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s127",
               "rl+u128/8b/algebra/s97", "rl+lenient/4b/algebra/s87"):
        assert by_old[id] == by_new[id]
        plan = build_plan(new_ctx, by_new[id])
        assert json.dumps(build_plan(old_ctx, by_old[id]), sort_keys=True) == json.dumps(plan, sort_keys=True)
    # the v14 units are units no earlier design trained on (v9 trained plain RLVR on th and sw at seeds 501-531)
    trained = {t["params"]["unit"] for t in old if t["kind"] == "train" and t["params"].get("unit")}
    assert not (set(V14_UNITS) - {"mgsm-th", "mgsm-sw"}) & trained and trained & set(V14_UNITS) == {"mgsm-th", "mgsm-sw"}
    assert all(t["params"]["seed"] in (501, 511, 521, 531) for t in old if t["kind"] == "train"
               and t["params"].get("unit") in ("mgsm-th", "mgsm-sw"))


def test_v14_registered_queue_counts_ids_dependencies_and_plans(tmp_path):
    """The registered v14 queue: task counts per block, ids, what every task waits for, GPUs, adapters kept every 25
    updates, curves only on the low-resource units; rl+gpu has the v6 RLVR plan with a GPU-time stop read from its
    reverse-KL run (no rl+u128 run); th and sw only at seeds 87-127, math also at 501-531, 0.6B at 87-127 and
    541-571; a relay starts from its v14 stage-1 run and the two stage-2 RLVR runs stop at the GPU-seconds of the
    OPD-twice stage 2; the dry-run total."""
    from collections import Counter
    from opdgrid import grid
    from opdgrid.grid import (Context, build_plan, build_queue, dry_run, load_config, v14_run_id, v14_runs,
                              v14_teacher_evals, v14_units)
    ctx = Context(load_config(V14_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}}), root=".")
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    mine = [t for t in tasks if t["block"].startswith("v14")]
    assert dict(Counter(t["block"] for t in mine)) == V14_BLOCKS
    order = list(dict.fromkeys(t["block"].replace("-curve", "") for t in mine))
    assert order == ["v14-seed-setup", "v14-setup", "v14-teacher", "v14-temp", "v14-rkl", "v14-gpu", "v14-relay",
                     "v14-ten", "v14-long"]
    assert tuple(v14_units(ctx.cfg)) == V14_UNITS
    older = {t["id"] for t in tasks if not t["block"].startswith(("v14", "v11"))}
    assert by["start/8b/s87/geometry"]["block"] == "v14-setup" and by["start/8b/s87/geometry"]["deps"] == ["handoff/8b/s87"]
    assert by["start/8b/s501/geometry"]["block"] == "v14-setup" and by["start/0.6b/s571/kc-taco"]["block"] == "v14-setup"
    assert "start/8b/s501/kc-taco" not in by and "start/0.6b/s501/mgsm-es" not in by
    T = v14_teacher_evals(ctx.cfg)
    assert [x["unit"] for x in T] == list(V14_UNITS) + ["mgsm-th"]   # E reads th only (sw is exploratory)
    assert [x["condition"] for x in T][-2:] == ["T-def", "T-en"] and "teacher/30b-a3b/T-en/mgsm-sw" not in by
    t = by["teacher/30b-a3b/T-def/mgsm-th"]
    assert t["kind"] == "eval" and t["deps"] == [] and t["params"]["role"] == "teacher" and t["params"]["language"]
    runs = v14_runs(ctx.cfg)
    assert Counter(a["block"] for a in runs) == {"v14-rkl": 432, "v14-gpu": 432, "v14-relay": 216, "v14-ten": 36,
                                                 "v14-long": 88}
    assert {a["unit"] for a in runs if a["block"] == "v14-ten"} == {"mgsm-th"}
    assert Counter(a["group"] for a in runs if a["block"] == "v14-rkl") == {"main": 360, "small": 72}
    assert Counter(a["seed"] for a in runs if a["block"] == "v14-rkl" and a["group"] == "main") == {
        **{s: 27 for s in (87, 97, 117, 127) + V14_NEW_SEEDS}, 501: 9, 511: 9, 521: 9, 531: 9}
    # addition A: the new seeds are new (no earlier task used them) and get the grid preparation of design v6
    older_seeds = {t["params"].get("seed") for t in tasks if not t["block"].startswith("v14")}
    assert not older_seeds & set(V14_NEW_SEEDS)
    setup = [t for t in mine if t["block"] == "v14-seed-setup"]
    assert Counter(t["kind"] for t in setup) == {"teacher_targets": 72, "train": 40}
    h = by["handoff/4b/s621"]
    assert h["params"]["plan"] == "handoff" and h["deps"] == [f"targets/30b-a3b/{u}/s621" for u in
                                                            ctx.cfg["grid"]["units"]]
    assert by["start/4b/s621/geometry"]["deps"] == ["handoff/4b/s621"] and "handoff/14b/s651" in by
    assert by["opd/8b/30b-a3b/T-def+rkl_sample/mgsm-sw/s651"]["deps"] == ["handoff/8b/s651"]
    # addition E: the English-reasoning teacher, same plan as the rkl control
    ten = by["opd/4b/30b-a3b/T-en+rkl_sample/mgsm-th/s631"]
    ctl = by["opd/4b/30b-a3b/T-def+rkl_sample/mgsm-th/s631"]
    assert ten["params"]["condition"] == "T-en" and ten["deps"] == ctl["deps"] and ten["gpus"] == ctl["gpus"]
    assert {k: v for k, v in ten["params"].items() if k != "condition"} == \
        {k: v for k, v in ctl["params"].items() if k != "condition"}
    assert "opd/4b/30b-a3b/T-en+rkl_sample/mgsm-th/s631/curve" not in by
    # addition D: long cap and grid cap on mgsm-bn, new pairs only; no grid-plan RLVR run of an earlier design on
    # mgsm-bn from the same handoff (the 0.6B v9 rl+lrsel runs at 541-571 used lr 1e-4, the grid plan)
    long_ = [a for a in runs if a["block"] == "v14-long"]
    assert len({(a["student"], a["seed"]) for a in long_}) == 44 and {a["unit"] for a in long_} == {"mgsm-bn"}
    assert not any(a["student"] == "Qwen/Qwen3-0.6B" and a["seed"] in (541, 551, 561, 571) for a in long_)
    lrsel = {(t["params"]["student"], t["params"]["seed"]) for t in tasks if t["kind"] == "train"
             and t["params"].get("unit") == "mgsm-bn" and t["id"].startswith("rl+lrsel/")}
    assert ("Qwen/Qwen3-0.6B", 541) in lrsel and ("Qwen/Qwen3-8B", 541) in lrsel
    assert not {(a["student"], a["seed"]) for a in long_} & {(s, seed) for s in ctx.cfg["v13"]["long"]["rl"]["students"]
                                                            for seed in (87, 97, 117, 127, 501, 511, 521, 531)}
    ln, cp = by["rl+len2048/14b/mgsm-bn/s581"], by["rl/14b/mgsm-bn/s581"]
    assert ln["params"]["rollout_max_new"] == 2048 and "rollout_max_new" not in cp["params"]
    assert ln["deps"] == cp["deps"] == ["handoff/14b/s581"] and by["rl/8b/mgsm-bn/s541"]["block"] == "v14-long"
    assert "rl/0.6b/mgsm-bn/s541" not in by and "rl+len2048/0.6b/mgsm-bn/s541" not in by
    assert by["start/8b/s541/mgsm-bn"]["block"] != "v14-setup"   # an earlier start evaluation is reused
    # addition C: temperature probes of finished grid adapters
    tp = by["opd/8b/30b-a3b/T-def/algebra/s97/temp"]
    assert tp["block"] == "v14-temp" and tp["deps"] == ["opd/8b/30b-a3b/T-def/algebra/s97"]
    assert tp["params"]["temperatures"] == [0.2, 0.4, 0.6, 0.8, 1.0] and tp["params"]["samples"] == 2
    assert by["rl/14b/mgsm-bn/s127/temp"]["params"]["temperatures"] == [0.6, 1.0]
    # temperature 1 of the 0.6B-4B adapters comes from the design v13 probe of the same adapter (not sampled again)
    assert by["opd/1.7b/30b-a3b/T-def/algebra/s97/temp"]["params"]["temperatures"] == [0.2, 0.4, 0.6, 0.8]
    assert by["rl/0.6b/mgsm-bn/s127/temp"]["params"]["temperatures"] == [0.6]
    probes = {x["id"]: x for x in grid.v14_temp_probes(ctx.cfg)}
    assert probes["rl/4b/gsm8k/s87/temp"]["t1_probe"] == "rl/4b/gsm8k/s87/probe" in by
    assert probes["rl/8b/gsm8k/s87/temp"]["t1_probe"] is None
    assert by["opd/0.6b/30b-a3b/T-def+rkl_sample/mbpp/s87/temp"]["kind"] == "eval"
    assert Counter(a["seed"] for a in runs if a["group"] == "small" and a["block"] == "v14-rkl") == {
        s: 9 for s in (87, 97, 117, 127, 541, 551, 561, 571)}
    # th and sw (trained by design v9 at seeds 501-531, students 0.6B-8B) run only at seeds no design used there
    assert {a["seed"] for a in runs if a["unit"] in ("mgsm-th", "mgsm-sw")} == \
        {87, 97, 117, 127, 541, 551, 561, 571} | set(V14_NEW_SEEDS)
    assert not any(a["seed"] in (501, 511, 521, 531) and a["unit"] in ("mgsm-th", "mgsm-sw") for a in runs)
    assert not any(t["id"].startswith("rl+u128/") for t in mine)
    for a in runs:
        id = v14_run_id(a)
        t = by[id]
        assert t["params"]["snapshot_every"] == 25 and by[f"{id}/eval"]["deps"] == [id]
        assert t["params"]["unit"] in V14_UNITS or (a["block"] == "v14-long" and t["params"]["unit"] == "mgsm-bn")
        assert (f"{id}/curve" in by) == (a["group"] == "main" and a["unit"] in ("mgsm-th", "mgsm-sw"))
        if a["block"] in ("v14-ten", "v14-long"):
            assert t["deps"] == [a["start"]] and a["start"].startswith("handoff/")
            continue
        assert bool(by[f"{id}/eval"]["params"].get("language")) == a["unit"].startswith("mgsm-")
        if a["block"] == "v14-gpu":
            assert t["deps"] == [a["start"], a["gpu_source"]] and t["params"]["rollout_budget"] is None
            assert by[a["gpu_source"]]["block"] == "v14-rkl" and "match_gpu" not in t["params"]
            assert t["params"]["gpu_budget"] == {"source": a["gpu_source"], "source_gpus": by[a["gpu_source"]]["gpus"],
                                                 "gpus": t["gpus"], "max_updates": 512}
        elif a["block"] == "v14-relay":
            assert by[a["start"]]["block"] in ("v14-rkl", "v14-gpu") and a["unit"] in ("mgsm-th", "mgsm-sw")
            assert t["params"]["cycle_offset"] == 1 and t["params"]["relay"]["first"] == a["first"]
            if a["second"] == "rl":   # stage 2 of RLVR stops at the OPD-twice stage 2 of the same pair
                src = f"opd/{a['student'].split('-')[-1].lower()}/30b-a3b/T-def+rkl_sample+after-rkl_sample/" \
                      f"{a['unit']}/s{a['seed']}"
                assert t["deps"] == [a["start"], src] and a["gpu_source"] == src and by[src]["block"] == "v14-relay"
                assert tasks.index(by[src]) < tasks.index(t) and t["params"]["rollout_budget"] is None
                assert t["params"]["gpu_budget"]["source_gpus"] == by[src]["gpus"]
            else:
                assert t["deps"] == [a["start"]] and "gpu_budget" not in t["params"]
        else:
            assert t["deps"] == [a["start"]] and a["start"].startswith("handoff/")
            assert (a["start"] in older) == (a["seed"] not in V14_NEW_SEEDS)
            assert a["seed"] not in V14_NEW_SEEDS or by[a["start"]]["block"] == "v14-seed-setup"
    assert by["opd/8b/30b-a3b/T-def+rkl_sample/mgsm-th/s87"]["gpus"] == 2
    assert by["opd/1.7b/30b-a3b/T-def+rkl_sample/geometry/s87"]["gpus"] == 1
    assert by["rl+gpu/8b/kc-taco/s127"]["gpus"] == 1
    assert "rl+after-rl+gpu/4b/mgsm-sw/s127" in by and "opd/1.7b/30b-a3b/T-def+rkl_sample+after-rkl_sample/mgsm-th/s87" in by
    assert by["rl+after-rkl_sample/8b/mgsm-th/s87"]["deps"] == [
        "opd/8b/30b-a3b/T-def+rkl_sample/mgsm-th/s87", "opd/8b/30b-a3b/T-def+rkl_sample+after-rkl_sample/mgsm-th/s87"]
    assert not any(k in t["params"] for t in mine for k in ("reward", "thinking", "lr_select", "match_gpu"))
    assert all((t["block"] == "v14-temp") == bool(t["params"].get("probe")) for t in mine)
    # plans (finished runs faked): rl+gpu = the v6 RLVR plan with up to 512 steps and the GPU-time stop
    fake = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64}  # noqa: E731
    ctx.complete = fake
    real = grid.v14_gpu_budget
    grid.v14_gpu_budget = lambda ctx_, b: {**b, "target_gpu_seconds": 1234.5, "source_updates": 128}
    import pathlib
    real_exists = pathlib.Path.exists
    pathlib.Path.exists = lambda self, *a, **kw: True if str(self).startswith("/a/") else real_exists(self, *a, **kw)
    try:
        g = build_plan(ctx, by["rl+gpu/4b/geometry/s97"])
        r = build_plan(ctx, by["rl+after-rl+gpu/1.7b/mgsm-th/s87"])
        o = build_plan(ctx, by["opd/1.7b/30b-a3b/T-def+rkl_sample+after-rkl_sample/mgsm-th/s87"])
    finally:
        grid.v14_gpu_budget = real
        pathlib.Path.exists = real_exists
    assert len(g["steps"]) == 512 and g["rollout_budget"] is None and g["start"]["task"] == "handoff/4b/s97"
    assert g["gpu_budget"]["target_gpu_seconds"] == 1234.5 and g["gpu_budget"]["source"].startswith("opd/4b/")
    assert all("candidates" in s for s in g["steps"]) and {s["cycle"] for s in g["steps"][:10]} == {0}
    k = build_plan(ctx, by["opd/4b/30b-a3b/T-def+rkl_sample/geometry/s97"])
    assert k["objective"] == "rkl_sample" and k["start"] == g["start"] and len(k["steps"]) == 128
    assert [s["item"] for s in k["steps"]] == [s["item"] for s in g["steps"][:128]]
    assert r["start"]["task"] == "rl+gpu/1.7b/mgsm-th/s87" and r["relay"]["first"] == "rl+gpu"
    assert {s["cycle"] for s in r["steps"][:10]} == {1} and r["rollout_budget"] is None and len(r["steps"]) == 512
    assert r["gpu_budget"]["source"] == "opd/1.7b/30b-a3b/T-def+rkl_sample+after-rkl_sample/mgsm-th/s87"
    assert o["start"]["task"] == "opd/1.7b/30b-a3b/T-def+rkl_sample/mgsm-th/s87" and len(o["steps"]) == 128
    assert "gpu_budget" not in o
    d = dry_run(Context(load_config(V14_CONFIGS, {"paths": {"runs": str(tmp_path / "d")}}), root="."))
    hours = sum(h for b, (n, h) in d["blocks"].items() if b.startswith("v14"))
    assert 3560 < hours < 3680, hours


def test_v14_gpu_budget_reads_the_source_run_and_the_unit_stops_at_it(tmp_path):
    """grid.v14_gpu_budget: target = summed update seconds x GPUs of the finished source run; train.Unit stops before
    the next update once its own GPU-seconds reach the target (the first update that reaches it is the last), or
    after its last step (capped), and records what it did."""
    import json
    import pytest
    from opdgrid import train
    from opdgrid.grid import PAIR, Context, load_config, v14_gpu_budget
    from opdgrid.util import read_json, write_json
    ctx = Context(load_config(V14_CONFIGS, {"paths": {"runs": str(tmp_path / "r")}}), root=".")
    src = "opd/4b/30b-a3b/T-def+rkl_sample/geometry/s97"
    b = {"source": src, "source_gpus": 2, "gpus": 1, "max_updates": 512}
    with pytest.raises(RuntimeError):
        v14_gpu_budget(ctx, b)
    d = ctx.runs / PAIR / src
    d.mkdir(parents=True)
    (d / "updates.jsonl").write_text("".join(json.dumps({"step": i, "seconds": 1.5}) + "\n" for i in range(10)))
    write_json(d / "COMPLETE.json", {"updates": 10})
    got = v14_gpu_budget(ctx, b)
    assert got["target_gpu_seconds"] == 30.0 and got["source_updates"] == 10 and got["max_updates"] == 512

    class Fake(train.Unit):
        def __init__(self, plan, out, seconds):
            self.plan, self.out, self.plan_hash, self.thinking, self._s = plan, out, "h", False, seconds
            self.runtime = type("R", (), {"policy_hash": lambda self: "p", "optimizer": lambda self, lr: None,
                                          "thinking": False})()

        def step(self, optimizer, index, spec, budget_left=None):
            return {"method": "fake", "seconds": self._s, "responses": 4}

        def _checkpoint(self, optimizer, step):
            pass

    real = (train.start_adapter, train.save_adapter)
    def save_adapter(path, *args):
        path.write_bytes(b"fixture")
        return train.sha256_file(path)

    train.start_adapter, train.save_adapter = (lambda *a, **k: None), save_adapter
    try:
        plan = {"kind": "rl", "lr": 1e-4, "steps": [{}] * 20, "rollout": {"samples": 4}, "rollout_budget": None,
                "gpu_budget": {**got, "gpus": 1}}
        c = Fake(plan, tmp_path / "a", 7.0).run()        # 7, 14, 21, 28, 35 >= 30: five updates
        assert c["adapter_bytes"] == len(b"fixture")
        assert c["updates"] == 5 and c["gpu_budget"] == {"source": src, "target_gpu_seconds": 30.0,
                                                         "spent_gpu_seconds": 35.0, "reached": True, "capped": False}
        c = Fake(dict(plan, steps=[{}] * 3), tmp_path / "b", 7.0).run()   # every step used before the target
        assert c["updates"] == 3 and c["gpu_budget"]["capped"] and not c["gpu_budget"]["reached"]
        c = Fake(dict(plan, gpu_budget={**got, "gpus": 2}), tmp_path / "c", 7.0).run()   # two GPUs count twice
        assert c["updates"] == 3 and c["gpu_budget"]["spent_gpu_seconds"] == 42.0
        p = read_json(tmp_path / "a" / "progress.json")
        assert p["gpu_target"] == 30.0 and p["gpu_spent"] == 35.0
    finally:
        train.start_adapter, train.save_adapter = real


_EN_WORDS = {"the", "and", "is", "of", "to", "a", "in", "how", "many", "what", "does", "he", "she", "her", "his"}


class _V14Identifier:
    """Stub labels for the synthetic v14 responses and the E_u questions: among mostly-ASCII sentences, English when
    the sentence carries a common English word and Swahili otherwise; another language for other scripts."""
    def predict(self, text):
        words = set("".join(c if c.isalpha() else " " for c in text.lower()).split())
        letters = [c for c in text if c.isalpha()]
        if letters and sum(c.isascii() for c in letters) / len(letters) > 0.5 and not words & _EN_WORDS:
            return "sw"
        letters = [c for c in text if c.isalpha()]
        return "en" if letters and sum(c.isascii() for c in letters) / len(letters) > 0.5 else "xx"


class _V14NoIdentifier:
    def predict(self, text):
        raise FileNotFoundError("lid.176.bin")


class _V14Glot(_V14Identifier):
    """Second identifier for the synthetic records: the same labels, except that it calls a Swahili sentence with
    'mbili' English when `disagree` is set (so the two identifiers give different sw values)."""
    def __init__(self, disagree=False):
        self.disagree = disagree

    def predict(self, text):
        if self.disagree and "mbili" in text.lower():
            return "en"
        return super().predict(text)


def _v14_ctx(over, glot=None, configs=None):
    """A context on the registered configs with the synthetic second identifier (addition B)."""
    from opdgrid.grid import Context, load_config
    ctx = Context(load_config(configs or V14_CONFIGS, over), root=".")
    ctx.__dict__["_v14_glot"] = (glot if glot is not None else _V14Glot(), {"status": "ok"})
    return ctx


def _v14_synthetic(ctx, tasks, rng, effects):
    """Finished-evaluation records for every v14 evaluation and the grid starts it reads: acc / strict_acc in the
    COMPLETE record and rows with lenient, format, r and text (32 items x 2 samples)."""
    import gzip
    import json
    from opdgrid.grid import PAIR, v14_runs, v14_run_id
    from opdgrid.v14 import ARM_POINT
    from opdgrid.util import write_json
    point_of = {f"{v14_run_id(a)}/eval": ARM_POINT[a["arm"]] for a in v14_runs(ctx.cfg)}
    point_of_run = {k[:-len("/eval")] for k in point_of}
    cls = {u: c for c, us in ctx.cfg["v14"]["units"].items() if isinstance(us, list) for u in us}
    cls["mgsm-bn"] = "bn"
    teacher_items, en_items = {}, {}
    for t in tasks:
        if t["kind"] != "eval" or t["params"].get("curve"):
            continue
        p = t["params"]
        u = p.get("unit")
        if t["block"] == "v14-teacher":
            point = "teacher_en" if "/T-en/" in t["id"] else "teacher"
        elif t["id"].startswith("start/") and (u in cls or u in ("mgsm-en", "mgsm-bn")) and \
                (u != "mgsm-bn" or t["block"].startswith("v14") or f"rl/{t['id'].split('/')[1]}/mgsm-bn/"
                 f"{t['id'].split('/')[2]}" in point_of_run):
            point = "start"
        elif t["id"] in point_of:
            point = point_of[t["id"]]
        else:
            continue
        small = "0.6b" in t["id"]
        e = effects(point, cls.get(u, "en"), small, rng)
        items = [f"{u}:{k}" for k in range(32)]
        if u not in teacher_items:
            teacher_items[u] = {x: float(rng.random() < 0.6) for x in items}
            en_items[u] = {x: rng.random() for x in items}   # how strongly the English-reasoning teacher moves an item
        rows = []
        for x in items:
            for sample in range(2):
                if point == "teacher" or (point in ("rkl", "rkl>rkl") and rng.random() < 0.9):
                    ok = teacher_items[u][x]
                else:
                    ok = float(rng.random() < e["acc"] / 100)
                r = e.get("r")
                english = r is not None and rng.random() * 100 > r
                if r is not None and point in ("teacher_en", "rkl_ten") and e.get("follow", True):
                    english = en_items[u][x] > (0.4 if point == "teacher_en" else 0.7)
                if u == "mgsm-th":
                    text = ("The total is twelve apples." if english else "แอปเปิ้ล") + "\n#### 12"
                elif u == "mgsm-sw":
                    text = ("The total is twelve apples." if english else "habari tunda kumi na mbili") + "\n#### 12"
                else:
                    text = "x\n#### 12"
                rows.append({"id": x, "unit": u, "set": "mgsm" if u.startswith("mgsm-") else u, "sample": sample,
                             "text": text, "tokens": 50, "truncated": 0, "lenient": ok, "strict": ok,
                             "format": float(rng.random() * 100 < e["format"]),
                             **({"r": 0.0 if english else 1.0} if r is not None else {})})
        d = ctx.runs / PAIR / t["id"]
        d.mkdir(parents=True, exist_ok=True)
        with gzip.open(d / "eval.rows.jsonl.gz", "wt", encoding="utf-8") as h:
            for row in rows:
                h.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_json(d / "COMPLETE.json", {"task": t["id"], "acc": e["acc"] / 100, "strict_acc": e["strict"] / 100,
                                         "combined": {"acc": e["acc"] / 100, "strict_acc": e["strict"] / 100}})


def _v14_effects_with(rlg_acc=-0.1, small_gap=5., relay_r_rlg=80., low_start_format=90., long_gain=3., ten_shift=10.,
                      ten_follow=True):
    """The written effects: rkl and rlg within a few tenths of a point on accuracy (rlg_acc = rlg - rkl), rkl
    small_gap pp higher for 0.6B, rlg lower r on the low units only and a higher answer-line share and strict
    accuracy on math; the relay keeps both (relay_r_rlg = r after RLVR twice on the low units); low_start_format =
    the start answer-line share on the low units."""
    def effects(point, cls, small, rng):
        n = lambda s=0.3: rng.gauss(0, s)  # noqa: E731
        base = {"en": 80., "low": 60., "high": 75., "math": 70., "code": 55., "bn": 55.}[cls]
        acc = {"start": base, "teacher": 85., "teacher_en": 85., "rkl": base + 3, "rlg": base + 3 + rlg_acc,
               "rkl>rl": base + 3.5, "rkl>rkl": base + 3.3, "rlg>rl": base + 3.2, "rkl_ten": base + 3,
               "rl_cap": base + 2, "rl_len": base + 2}[point] + n()
        if cls == "bn":   # addition D: RLVR drifts with the grid cap, the long cap removes most of it
            r = {"start": 95., "rl_cap": 65., "rl_len": 65. + long_gain}[point] + n(1.)
            return {"acc": acc, "strict": acc - 1, "r": r, "format": 90.}
        if small and point == "rkl":
            acc += small_gap
        r = None
        if cls in ("low", "high"):
            r = {"rkl": 98., "rkl>rkl": 98., "rkl>rl": 97.5, "teacher": 97., "teacher_en": 40.,
                 "rkl_ten": 98. - ten_shift}.get(point, 96.)
            if cls == "low" and point == "rlg":
                r = 88.
            if cls == "low" and point == "rlg>rl":
                r = relay_r_rlg
            r += n(1.)
        fmt = 90. + n(1.)
        if cls == "math" and point == "rlg":
            fmt = 97. + n(1.)
        if cls == "low" and point == "rkl>rl":
            fmt = 98. + n(1.)
        if cls == "low" and point == "rlg>rl":
            fmt = 93. + n(1.)
        if cls == "low" and point == "start":
            fmt = low_start_format + n(1.)
        strict = acc - (0.2 if fmt > 95 else 1.5)
        return {"acc": acc, "strict": strict, "r": r, "format": fmt, "follow": ten_follow}
    return effects


def _v14_synthetic_grid(ctx, rng, explains=True, low_rkl_entropy=None):
    """Addition C and F records on the finished grid: the temperature probes and, for the 0.6B-4B adapters, the design
    v13 probe that gives their temperature-1 entropy. Entropy (nats x 100) = slope x temperature with slope 90
    (forward KL), 45 (RLVR) and 35 (reverse KL; `low_rkl_entropy` for 0.6B); accuracy on one line in entropy for
    every arm (base - 4 (H - 45) / 45), so forward KL at an arm's entropy equals the arm when `explains`, else it is 3
    points below on the math units. The stored final evaluations sit on the same line; r of the relay pairs of v13
    P1."""
    from opdgrid.grid import PAIR, v14_temp_probes
    from opdgrid.util import read_json, write_json
    T = "30b-a3b"
    math_units = ("gsm8k", "algebra", "number_theory")

    def put(id, **rec):
        d = ctx.runs / PAIR / id
        d.mkdir(parents=True, exist_ok=True)
        old = read_json(d / "COMPLETE.json") if (d / "COMPLETE.json").exists() else {}
        write_json(d / "COMPLETE.json", {**old, "task": id, **rec})

    bases = {}
    for x in v14_temp_probes(ctx.cfg):
        s, u, seed = x["student"].split("-")[-1].lower(), x["unit"], x["seed"]
        base = bases.setdefault((s, u, seed), 60. + rng.gauss(0, 1.))
        slope = {"fkl": 90., "rl": 45.}.get(x["arm"]) or (low_rkl_entropy if low_rkl_entropy is not None and
                                                           s == "0.6b" else 35.)
        acc = lambda h: base - 4 * (h - 45) / 45 - (3 if x["arm"] == "fkl" and not explains  # noqa: E731
                                                     and u in math_units else 0)
        eid = {"fkl": f"opd/{s}/{T}/T-def/{u}/s{seed}/eval", "rl": f"rl/{s}/{u}/s{seed}/eval"}.get(
            x["arm"], f"opd/{s}/{T}/T-def+rkl_sample/{u}/s{seed}/eval")
        put(eid, acc=acc(slope) / 100, strict_acc=(acc(slope) - 1) / 100)
        passes = {f"t{t:g}": {"temperature": t, "entropy": slope * t / 100,
                              "acc": (acc(slope * t) + rng.gauss(0, 0.1)) / 100} for t in x["temperatures"]}
        put(x["id"], probe=True, passes=passes, samples=2)
        if x["t1_probe"]:
            put(x["t1_probe"], probe=True, passes={"sampled": {"decoding": "sampled", "entropy": slope / 100,
                                                               "acc": acc(slope) / 100},
                                                   "greedy": {"decoding": "greedy", "entropy": slope / 200,
                                                              "acc": acc(slope) / 100}})
    F = ctx.cfg["v14"]["relay_contrast"]
    level = {"start": 96., "rl": 80., "rkl": 98.8, "rkl>rl": 98.4, "rkl>rkl": 98.8}
    for st in F["students"]:
        s = st.split("-")[-1].lower()
        for u in F["units"]:
            for seed in F["seeds"]:
                for arm, id in (("start", f"start/{s}/s{seed}/{u}"), ("rl", f"rl/{s}/{u}/s{seed}/eval"),
                                ("rkl", f"opd/{s}/{T}/T-def+rkl_sample/{u}/s{seed}/eval"),
                                ("rkl>rl", f"rl+after-rkl_sample/{s}/{u}/s{seed}/eval"),
                                ("rkl>rkl", f"opd/{s}/{T}/T-def+rkl_sample+after-rkl_sample/{u}/s{seed}/eval")):
                    if (ctx.runs / PAIR / id / "eval.rows.jsonl.gz").exists():
                        continue
                    acc = {} if (ctx.runs / PAIR / id / "COMPLETE.json").exists() else {"acc": 0.6, "strict_acc": 0.59}
                    put(id, **acc, language={"r": (level[arm] + rng.gauss(0, 0.3)) / 100})


def test_v14_registered_tests_families_and_completeness_on_synthetic_records(tmp_path):
    """The registered config on synthetic finished evaluations: every family is complete with the registered number
    of pairs and clusters, the verdicts follow the written effects (A1 equivalent, P1-P3 hold, D4-D6, E1-E2, C1-C2
    and L1b supported, the prescription confirmed as a whole), the registered p is the larger of the cluster t and the
    sign-flip p, the intersection-union p is the largest component p, a missing pair removes the verdicts of its
    family only, the exploratory D2 says when the resource classes do not hold, and the records of unfinished runs
    carry no values. The r components read th only; sw is exploratory with both identifiers (addition B)."""
    import json
    import random
    from opdgrid.grid import PAIR, build_queue
    from opdgrid.tasks import register_identifier
    from opdgrid.v14 import FAMILIES, analyze, records, report
    register_identifier("v14stub", _V14Identifier())
    over = {"paths": {"runs": str(tmp_path / "r")}, "langid": {"backend": "v14stub"}}
    ctx = _v14_ctx(over)
    tasks = build_queue(ctx)
    res = analyze(ctx)
    assert not any(f["complete"] for f in res["families"].values()) and res["success"] is None
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"][:5]
    assert check["runs"] == 1204 and check["finished"] == 0 and check["missing"] == 1204 and check["teacher_evals"] == 0
    assert all(r["status"] == "missing" and r.get("acc") is None for r in rows)
    _v14_synthetic(ctx, tasks, random.Random(14), _v14_effects_with())
    _v14_synthetic_grid(ctx, random.Random(41))
    ctx = _v14_ctx(over)
    res = analyze(ctx)
    t = res["tests"]
    assert {k for names in FAMILIES.values() for k in names} == set(t)
    pairs = {k: (t[k]["pairs"], t[k]["pairs_expected"]) for k in t}
    kinds = t["D5"]["teacher_items"]   # units with fewer than 10 always-wrong or always-right items are not D5 pairs
    five = sum(36 for u, k in kinds.items() if min(k) >= 10)
    assert 0 < five <= 324 and set(kinds) == set(V14_UNITS)
    assert pairs == {"A1": (324, 324), "A2": (324, 324), "P1": (108, 108), "P2": (288, 288), "P3": (360, 360),
                     "D4": (324, 324), "D5": (five, five), "D6": (396, 396), "E1": (36, 36), "E2": (36, 36),
                     "C1": (180, 180), "C2": (180, 180), "L1b": (44, 44)}, pairs
    clusters = {k: t[k]["clusters"] for k in t}
    assert clusters == {"A1": 36, "A2": 36, "P1": 36, "P2": 48, "P3": 36, "D4": 36, "D5": 36, "D6": 44, "E1": 36,
                        "E2": 36, "C1": 20, "C2": 20, "L1b": 44}, clusters
    assert [c["clusters"] for c in t["P2"]["components"]] == [48, 48]
    assert all(f["complete"] for f in res["families"].values()), res["families"]
    verdict = {k: t[k]["verdict"] for k in t}
    assert verdict["A1"] == "equivalent within +-1 pp", verdict["A1"]
    assert all(verdict[k] == "rule holds" for k in ("P1", "P2", "P3")), verdict
    assert all(verdict[k] == "supported" for k in ("D4", "D5", "D6", "E1", "E2", "L1b")), verdict
    assert all(verdict[k] == "non-inferior" for k in ("C1", "C2")), verdict
    assert res["success"] == {"confirmed": True, "held": ["A1", "P1", "P2", "P3"], "not_held": []}
    for k in ("P1", "P2", "P3"):
        assert t[k]["p"] == max(c["p"] for c in t[k]["components"])
        for c in t[k]["components"]:
            assert c["p"] == max(c["p_t"], c["p_signflip"])
    for k in ("A1", "A2", "D4", "D5", "D6", "E1", "E2", "C1", "L1b"):
        assert t[k]["p"] == max(t[k]["p_t"], t[k]["p_signflip"])
    assert t["P2"]["components"][0]["p_signflip"] is not None   # 48 clusters: Monte Carlo sign patterns
    assert len(t["P3"]["components"]) == 6 and t["P3"]["format_room"]["room"] is True
    assert set(t["P1"]["components"][1]["by_unit"]) == {"mgsm-th"} and t["P1"]["components"][1]["mean"] > 5
    assert set(t["P1"]["components"][0]["by_unit"]) == {"mgsm-th", "mgsm-sw"}
    assert {u for c in t["P3"]["components"] if c["name"].startswith("r ") for u in c["by_unit"]} == {"mgsm-th"}
    gate = t["P1"]["identifier_gate"]
    assert set(gate) == {"mgsm-th"} and gate["mgsm-th"]["passed"] is True, gate
    assert set(gate["mgsm-th"]["identifiers"]) == {"r"}
    assert 4 < t["D6"]["mean"] < 6 and t["D6"]["clusters_small"] == 8 and t["D6"]["clusters_main"] == 36
    assert all(t[k]["mde_pp"] is not None for k in ("A1", "A2", "D4", "D6", "E1", "C1", "L1b"))
    assert t["A1"]["rlvr_gain"] is not None and t["P2"]["rlvr_gain"] is not None
    assert t["E1"]["manipulation"]["units"] == ["mgsm-th"] and t["E1"]["mean"] > 5
    assert t["C2"]["out_of_range"] == 0 and abs(t["C1"]["mean"]) < 0.5 and t["C1"]["gap_at_temperature_1"] < -3
    assert abs(t["C2"]["mean"]) < 0.5 and t["C2"]["gap_at_temperature_1"] < -4
    mp = t["C1"]["measured_part"]
    assert mp["clusters"] == 20 and mp["pairs"] == 60 and mp["ci95"][0] < mp["mean"] < mp["ci95"][1]
    assert 1 < t["L1b"]["mean"] < 5 and 0 < t["L1b"]["share_removed"] < 0.2 and t["L1b"]["drift"]["pairs"] == 44
    assert t["L1b"]["alternative"] == "less" and t["L1b"]["margin"] == 14.76
    ex = res["exploratory"]
    assert set(ex) == {"D2", "P1-sw", "P3-sw"} and all(r["verdict"] == "exploratory (no verdict)" for r in ex.values())
    assert ex["P1-sw"]["pairs"] == 36 and set(ex["P1-sw"]["identifiers"]) == {"GlotLID", "smaller"}
    assert ex["P1-sw"]["identifiers"]["smaller"]["pairs"] == 36 and ex["P3-sw"]["identifiers"]["GlotLID"]["pairs"] == 36
    assert ex["D2"]["resource_check"]["holds"] is True
    m = res["measured"]["tests"]
    assert m["English share rlg - rkl, mgsm-sw"]["pairs"] == 36 and m["English share rlg - rkl, mgsm-sw"]["mean"] > 0
    assert m["A1 mgsm"]["pairs"] == 144 and m["A1 other"]["pairs"] == 180 and m["strict rlg - rkl, math"]["pairs"] == 144
    rc = res["measured"]["relay_contrast"]["contrasts"]
    assert all(v["pairs"] == v["pairs_expected"] == 36 for v in rc.values()), rc
    assert -0.8 < rc["stage 2: r(rkl>rl) - r(rkl>rkl) [v13 P1]"]["mean"] < 0
    assert 15 < rc["matched difference: [rkl>rl - rkl] - [rl - start]"]["mean"] < 16.2
    text = report(res)
    for part in ("== design v14", "A1 ", "A2 ", "P3 ", "r rkl>rl - rlg>rl", "D6 ", "resource check", "pair level",
                 "RLVR gain over the start", "answer-line room", "prescription as a whole", "CONFIRMED", "exploratory",
                 "end points by unit class", "the teacher itself on the v14 units", "differences by unit",
                 "identifier check on question text", "manipulation check", "pairs left out", "drift r(grid cap)",
                 "relay on matching pairs", "-- teacher language", "-- entropy", "-- length", "T-en ",
                 "former C3", "sw with the other identifier", "power inputs from earlier runs", "registered bound"):
        assert part in text, part
    assert text.isascii()
    # one missing pair: its families have no verdict, the prescription as a whole none either
    (ctx.runs / PAIR / "rl+gpu/4b/geometry/s97/eval" / "COMPLETE.json").unlink()
    res = analyze(_v14_ctx(over))
    t = res["tests"]
    assert t["A1"]["pairs"] == 323 and t["A1"]["verdict"].startswith("partial (323/324")
    assert t["P2"]["verdict"].startswith("partial") and not res["families"]["prescription"]["complete"]
    assert not res["families"]["directions"]["complete"] and res["success"] is None
    assert res["families"]["entropy"]["complete"] and res["families"]["length"]["complete"]
    # resource classes that do not hold on the start evaluations: the exploratory D2 says so
    for s_ in ("1.7b", "4b", "8b"):
        for seed in (87, 97, 117, 127) + V14_NEW_SEEDS:
            for u in ("mgsm-es", "mgsm-zh"):
                f = ctx.runs / PAIR / f"start/{s_}/s{seed}/{u}" / "COMPLETE.json"
                c = json.loads(f.read_text())
                c["acc"] = 0.40
                f.write_text(json.dumps(c))
    res = analyze(_v14_ctx(over))
    assert res["exploratory"]["D2"]["resource_check"]["holds"] is False


def test_v14_verdicts_when_parts_of_the_prescription_fail(tmp_path):
    """Synthetic records written against the prescription and the additions: rlg 1.5 pp below rkl (A1 not shown
    equivalent, the P2 accuracy component fails so P2 is 'rule not shown'), RLVR twice keeps r on the low units (the
    P3 r component fails), the 0.6B difference equal to the 1.7B-8B one (D6 not supported), a start answer-line share
    above the room limit (the P3 answer-line components are dropped before the trained arms are read); the student
    does not follow the English-reasoning teacher item by item and moves little (E1, E2 not supported); the
    forward-KL deficit stays 3 points at matched entropy in math (the measured math part sits near -3 with an
    interval below -1) and the 0.6B reverse-KL entropies lie below the forward-KL range (those pairs leave C2); the
    long cap removes most of the drift (L1b, the upper bound, not supported). The prescription is then not confirmed
    as a whole and the report names the parts."""
    import random
    from opdgrid.grid import build_queue
    from opdgrid.tasks import register_identifier
    from opdgrid.v14 import analyze, report
    register_identifier("v14stub", _V14Identifier())
    over = {"paths": {"runs": str(tmp_path / "r")}, "langid": {"backend": "v14stub"}}
    ctx = _v14_ctx(over)
    _v14_synthetic(ctx, build_queue(ctx), random.Random(15),
                   _v14_effects_with(rlg_acc=-1.5, small_gap=0., relay_r_rlg=97.5, low_start_format=97.,
                                     long_gain=25., ten_shift=0., ten_follow=False))
    _v14_synthetic_grid(ctx, random.Random(51), explains=False, low_rkl_entropy=20.)
    res = analyze(_v14_ctx(over))
    t = res["tests"]
    assert all(f["complete"] for f in res["families"].values()), res["families"]
    assert t["A1"]["verdict"].startswith("not shown equivalent (mean +1.") and 1.3 < t["A1"]["mean"] < 1.7
    assert t["P2"]["verdict"] == "rule not shown" and t["P2"]["components"][0]["p"] > 0.5
    assert t["P1"]["verdict"] == "rule holds"
    assert t["P3"]["verdict"] == "rule not shown" and len(t["P3"]["components"]) == 4
    assert t["P3"]["format_room"]["room"] is False and "format_dropped" in t["P3"]
    assert t["P3"]["components"][3]["name"] == "r rkl>rl - rlg>rl" and t["P3"]["components"][3]["p"] > 0.05
    assert t["D6"]["verdict"] == "not supported" and abs(t["D6"]["mean"]) < 1
    assert t["E1"]["verdict"] == "not supported" and t["E2"]["verdict"] == "not supported"
    mp = t["C1"]["measured_part"]
    assert "C3" not in t and mp["mean"] < -2.5 and mp["ci95"][1] < -1
    assert t["C2"]["out_of_range"] == 36 and t["C2"]["pairs_expected"] == 144 and t["C2"]["clusters"] == 16
    assert t["L1b"]["verdict"] == "not supported" and 20 < t["L1b"]["mean"] < 30
    assert res["success"] == {"confirmed": False, "held": ["P1"], "not_held": ["A1", "P2", "P3"]}
    text = report(res)
    assert "NOT confirmed as a whole; held: P1; not held: A1, P2, P3" in text and "components DROPPED" in text


def test_v14_language_identifiers_gate_and_missing_tools(tmp_path):
    """Addition B (revised), boundary cases. (1) The identifiers disagree on sw: the registered r components read th
    only (its r does not depend on an identifier) and the exploratory sw lines print lid.176, GlotLID and the smaller
    value per pair. (2) A second identifier that does not recognise Swahili changes nothing registered. (3) No
    lid.176: the verdicts that need it wait (never a dropped unit) and the English share says why. (4) The teacher
    with the English-reasoning prompt moves r by less than the registered 30 pp: E1 and E2 are not run."""
    import json
    import random
    from opdgrid.grid import PAIR, build_queue
    from opdgrid.tasks import register_identifier
    from opdgrid.v14 import analyze, glot_r, layout, r_combo, value
    register_identifier("v14stub", _V14Identifier())
    over = {"paths": {"runs": str(tmp_path / "r")}, "langid": {"backend": "v14stub"}}
    ctx = _v14_ctx(over)
    _v14_synthetic(ctx, build_queue(ctx), random.Random(16), _v14_effects_with())
    _v14_synthetic_grid(ctx, random.Random(61))
    # (1) disagreement: GlotLID calls the Swahili sentence English, so its sw r is lower
    ctx = _v14_ctx(over, glot=_V14Glot(disagree=True))
    L = layout(ctx.cfg)
    assert L["units"]["r"] == ["mgsm-th"] and L["units"]["two"] == [] and L["units"]["explore_two"] == ["mgsm-sw"]
    key = ("Qwen/Qwen3-4B", "mgsm-sw", 97)
    a, b = value(ctx, L, "rkl", key, "r"), value(ctx, L, "rkl", key, "r_glot")
    assert a > 90 and b < 10 and glot_r(ctx, "start/4b/s97/mgsm-sw")["r"] < 10
    th = ("Qwen/Qwen3-4B", "mgsm-th", 97)   # th: one value, the evaluation's r
    assert r_combo(ctx, L, [(1., "rkl"), (-1., "rlg")], [th])[0][1] == value(ctx, L, "rkl", th, "r") - \
        value(ctx, L, "rlg", th, "r")
    res = analyze(ctx)
    t, ex = res["tests"], res["exploratory"]
    import shutil
    shutil.rmtree(ctx.runs / "analysis" / "v14-glot")   # GlotLID values are cached by rows file; use the plain stub
    base = analyze(_v14_ctx(over))
    assert t["P1"]["components"][1]["mean"] == base["tests"]["P1"]["components"][1]["mean"]
    assert t["P1"]["verdict"] == base["tests"]["P1"]["verdict"] == "rule holds"
    ids = ex["P1-sw"]["identifiers"]
    assert ids["smaller"]["pairs"] == ids["GlotLID"]["pairs"] == ex["P1-sw"]["pairs"] == 36
    assert ids["smaller"]["mean"] <= min(ids["GlotLID"]["mean"], ex["P1-sw"]["mean"]) + 1e-9
    # (2) a second identifier that does not recognise Swahili: nothing registered changes
    class Blind:
        def predict(self, text):
            return "en"
    shutil.rmtree(ctx.runs / "analysis" / "v14-glot")
    res = analyze(_v14_ctx(over, glot=Blind()))
    t = res["tests"]
    assert set(t["P1"]["identifier_gate"]) == {"mgsm-th"} and t["P1"]["components"][1]["pairs"] == 36
    assert res["families"]["prescription"]["complete"] and res["success"] == base["success"]
    assert res["exploratory"]["P1-sw"]["identifiers"]["GlotLID"]["mean"] == 0
    assert t["E1"]["manipulation"]["units"] == ["mgsm-th"] and t["E1"]["pairs_expected"] == 36
    # (3) no lid.176: what needs it waits, never a dropped unit
    register_identifier("v14none", _V14NoIdentifier())
    res = analyze(_v14_ctx({**over, "langid": {"backend": "v14none"}}))
    t = res["tests"]
    assert t["P1"]["identifier_gate"]["mgsm-th"]["passed"] in (True, None)
    if t["P1"]["identifier_gate"]["mgsm-th"]["passed"] is None:
        assert "identifier_open" in t["P1"] and not res["families"]["prescription"]["complete"]
        assert t["P1"]["verdict"].startswith("partial") and t["E1"]["verdict"].startswith("partial")
    assert "could not run" in res["measured"]["tests"]["English share rlg - rkl, mgsm-th"]["reason"]
    assert res["families"]["accuracy"]["complete"] and res["families"]["entropy"]["complete"]
    # (4) a weak manipulation: the English-reasoning teacher keeps its r on th
    f = ctx.runs / PAIR / "teacher/30b-a3b/T-en/mgsm-th" / "eval.rows.jsonl.gz"
    g = ctx.runs / PAIR / "teacher/30b-a3b/T-def/mgsm-th" / "eval.rows.jsonl.gz"
    f.write_bytes(g.read_bytes())
    res = analyze(_v14_ctx(over))
    t = res["tests"]
    assert t["E1"]["manipulation"]["units"] == [] and t["E1"]["verdict"].startswith("no teacher_language unit")
    assert t["E2"]["verdict"] == t["E1"]["verdict"] and res["families"]["teacher language"]["complete"]
    assert json.dumps(t["E1"]["manipulation"]["shift_pp"])


def test_v14_matched_entropy_interpolation_and_follow_boundaries():
    """at_entropy interpolates linearly between the bracketing entropies (in any temperature order) and gives None
    outside the measured range (the pair then leaves the test); _follow_corr gives 0 when either change has no spread and None with fewer than 3
    common items; the temperature, long-cap, teacher-language and new-seed settings refuse wrong values."""
    import pytest
    from opdgrid.grid import load_config, v14_runs, v14_seed_tasks, v14_temp_probes
    from opdgrid.v14 import _follow_corr, at_entropy
    pts = [(90., 50.), (30., 60.), (60., 55.)]
    assert at_entropy(pts, 45.) == 57.5 and at_entropy(pts, 60.) == 55. and at_entropy(pts, 90.) == 50.
    assert at_entropy(pts, 20.) is None and at_entropy(pts, 95.) is None and at_entropy([], 1.) is None
    assert at_entropy([(40., 1.), (40., 3.)], 40.) == 1. and at_entropy([(40., 2.)], 40.) == 2.
    assert _follow_corr({"a": 1, "b": 2, "c": 3}, {"a": 0, "b": 0, "c": 0}) == 0.
    assert _follow_corr({"a": 1, "b": 2}, {"a": 1, "b": 2}) is None
    assert abs(_follow_corr({"a": 1, "b": 2, "c": 3}, {"a": 2, "b": 4, "c": 6.5}) - 99.83) < 0.1
    cfg = load_config(V14_CONFIGS, {"paths": {"runs": "/tmp/none"}})
    bad = json_copy(cfg)
    bad["v14"]["temperature"]["arms"]["fkl"] = [0.4, 1.2]
    with pytest.raises(ValueError):
        v14_temp_probes(bad)
    bad = json_copy(cfg)
    bad["v14"]["long"]["groups"][1]["seeds"] = [581]
    bad["v14"]["long"]["groups"][1]["students"] = ["Qwen/Qwen3-8B"]
    with pytest.raises(ValueError):
        v14_runs(bad)
    bad = json_copy(cfg)   # temperature 1 read from the v13 probe leaves no temperature to sample
    bad["v14"]["temperature"]["arms"]["rl"] = [1.0]
    with pytest.raises(ValueError):
        v14_temp_probes(bad)
    bad["v14"]["temperature"]["t1_from_v13_probe"] = False
    assert {tuple(x["temperatures"]) for x in v14_temp_probes(bad) if x["arm"] == "rl"} == {(1.0,)}
    bad = json_copy(cfg)
    bad["v14"]["teacher_language"]["condition"] = "T-priv"
    with pytest.raises(ValueError):
        v14_runs(bad)

    class C:
        def __init__(self, cfg):
            self.cfg = cfg
    with pytest.raises(ValueError):   # a "new" seed that already has a handoff
        v14_seed_tasks(C(cfg), {"handoff/4b/s581"})
    assert len(v14_seed_tasks(C(cfg), {"handoff/4b/s87"})) == 112


def json_copy(x):
    import json
    return json.loads(json.dumps(x))


def test_v14_cluster_tests_and_permutation_boundaries():
    """The co-primary tests: clusters are (student, seed) means with equal weight per unit; the sign-flip p is exact
    up to 2^exact_max patterns and Monte Carlo above; a TOST whose clusters sit at +-1.5 is not equivalent; the
    two-sample D6 test is not significant when the two groups agree and is when they differ by far more than their
    spread."""
    from opdgrid.v14 import clustered, signflip_p, two_sample
    S = {"exact_max": 20, "draws": 20000, "seed": 1}
    d = [((s, u, seed), 1.5 + (0.1 if u == "a" else -0.1)) for s in ("1.7b", "4b", "8b") for seed in (1, 2, 3, 4)
         for u in ("a", "b")]
    r = clustered(d, 24, "tost", 1.0, S)
    assert r["clusters"] == 12 and abs(r["mean"] - 1.5) < 1e-9 and r["p"] > 0.5 and r["complete"]
    assert abs(r["by_unit"]["a"]["mean"] - 1.6) < 1e-9 and abs(r["by_unit"]["b"]["mean"] - 1.4) < 1e-9
    r = clustered([((s, u, seed), 0.1 * (-1) ** seed) for s in ("x", "y", "z") for seed in range(4) for u in "ab"], 24,
                  "tost", 1.0, S)
    assert r["p"] < 0.01 and r["p_signflip"] <= r["p"]
    p, how = signflip_p([1., 2., 3.], "greater", 0., S)
    assert how == "exact" and p == 1 / 8
    p, how = signflip_p([1.] * 22, "greater", 0., S)
    assert how == "monte-carlo" and p == 1 / 20001
    same = two_sample([1., 2., 3., 1.5], [1.2, 2.1, 2.9, 1.4, 1.8], (9, 9), S)
    assert same["p"] > 0.2 and same["signflip_method"] == "exact"
    far = two_sample([5.1, 4.9, 5.3, 4.8], [0.1, -0.2, 0.3, 0.0, 0.2], (9, 9), S)
    assert far["p"] == max(far["p_t"], far["p_signflip"]) and far["p"] < 0.05 and abs(far["mean"] - 4.945) < 1e-9


def _v14_overrides(env, runs):
    m = env["models"]
    S, M, T = m["Qwen3-0.6B"], m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[S, M], teachers=[M, T], units=["mgsm-en"], seeds=[1, 2], t_en=None)
    cfg["eval"]["passk"] = None
    cfg["v14"] = {
        "design": "docs/DESIGN-v14-prescription-2026-12-18.md", "alpha": 0.05,
        "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2,
                   "curve_classes": ["low"]},
        "teacher": T, "students": [M], "seeds": [1], "small": {"students": [S], "seeds": [1]},
        "more_seeds": {"seeds": [2], "classes": ["math"]},
        "units": {"low": ["mgsm-zh"], "high": ["mgsm-ru"], "math": ["gsm8k"], "code": ["mbpp"]},
        "confirm": {"r_units": ["mgsm-zh"]},
        "gpu": {"variant": "+gpu", "max_updates": 8},
        "relay": {"students": [M], "seeds": [1], "units": "low",
                  "sequences": [["rkl_sample", "rkl_sample"], ["rkl_sample", "rl"], ["rl+gpu", "rl"]]},
        "margins_pp": {"acc": 1.0, "keep_share": 0.5},
        "format_room": {"max_start_format": 100.0},
        "resource_check": {"min_gap_pp": -100.0},
        "follow": {"min_items": 1},
        "where": {"min_latin_letters": 3},
        "signflip": {"exact_max": 20, "draws": 1000, "seed": 1}}
    return cfg


def _v14_additions_overrides(env, runs):
    m = env["models"]
    S, M, T = m["Qwen3-0.6B"], m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]
    cfg = _v14_overrides(env, runs)
    V = cfg["v14"]
    V.update(seeds=[1, 3], new_seeds={"seeds": [3], "students": [M]},
             teacher_language={"condition": "T-en", "units": ["mgsm-zh"], "students": [M], "seeds": [1, 3],
                               "min_teacher_shift_pp": -100.0},
             temperature={"teacher": T, "students": [S], "seeds": [1], "arms": {"fkl": [0.5, 1.0], "rl": [1.0]},
                          "samples": 1, "margin_pp": 1.0},
             long={"unit": "mgsm-ru", "rollout_max_new": 12, "variant": "+len2048", "groups": [
                 {"students": [M], "seeds": [3]}], "alpha": 0.05, "bound_pp": 14.76},
             relay_contrast={"students": [S], "teacher": T, "units": ["mgsm-en"], "seeds": [1]})
    return cfg


def test_v14_additions_end_to_end_new_seed_temperature_teacher_language_long_cap(grid_env, tmp_path, capsys):
    """Tiny models, every task type of the additions: the grid preparation at a new seed (targets, handoff SFT,
    starts) and the v14 arms on it; temperature probes of finished grid adapters (one pass per temperature with the
    entropy of the distribution sampled from; a lower temperature gives a lower entropy); reverse-KL OPD with the
    English-reasoning teacher (same plan as its control except the teacher prompt); RLVR with the longer rollout cap
    against the grid cap at the new seed. Records, analysis, report and status work; the older analyses and the
    grid runs do not change; no task of an earlier design runs again."""
    from opdgrid import status as st
    from opdgrid.grid import (Context, build_queue, format_status, load_config, next_task, run_queue, status,
                              v14_run_id, v14_runs)
    from opdgrid.util import read_json, sha256_file
    from opdgrid.v14 import analyze, records, report
    over = _v14_additions_overrides(grid_env, tmp_path / "runs")
    without = load_config(overrides={k: v for k, v in over.items() if k != "v14"})
    base_tasks = build_queue(Context(without, root=tmp_path))
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    assert base_tasks == [t for t in tasks if not t["block"].startswith("v14")]
    base_ctx = Context(without, root=tmp_path)
    assert run_queue(base_ctx, log=lambda m: None, gpus=2) == len(base_tasks)
    before = {t["id"]: sha256_file(ctx.runs / "grid" / t["id"] / "adapter.pt") for t in base_tasks
              if t["kind"] == "train"}
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert run_queue(ctx, log=lambda m: None, gpus=2) == len(tasks) - len(base_tasks)
    assert next_task(ctx, build_queue(ctx), gpus=2) is None
    assert before == {id: sha256_file(ctx.runs / "grid" / id / "adapter.pt") for id in before}
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    # addition A: the new seed has its own targets and handoff, and the v14 arms start from it
    assert ctx.complete("targets/30b-a3b/mgsm-en/s3") is not None and ctx.complete("handoff/1.7b/s3") is not None
    assert g("opd/1.7b/30b-a3b/T-def+rkl_sample/mgsm-zh/s3")["start"]["task"] == "handoff/1.7b/s3"
    # addition C: one pass per temperature, entropy of the sampled distribution
    for arm_id in ("opd/0.6b/30b-a3b/T-def/mgsm-en/s1", "rl/0.6b/mgsm-en/s1"):
        c = ctx.complete(f"{arm_id}/temp")
        assert c["probe"] and set(c["passes"]) == ({"t0.5", "t1"} if arm_id.startswith("opd") else {"t1"})
        for p in c["passes"].values():
            assert p["temperature"] in (0.5, 1.0) and p["entropy"] is not None and p["acc"] is not None
    c = ctx.complete("opd/0.6b/30b-a3b/T-def/mgsm-en/s1/temp")["passes"]
    assert c["t0.5"]["entropy"] < c["t1"]["entropy"]
    # addition E: the English-reasoning teacher, everything else as the control
    ten, ctl = g("opd/1.7b/30b-a3b/T-en+rkl_sample/mgsm-zh/s1"), g("opd/1.7b/30b-a3b/T-def+rkl_sample/mgsm-zh/s1")
    assert {x["condition"] for x in ten["steps"]} == {"T-en"} and {x["condition"] for x in ctl["steps"]} == {"T-def"}
    strip = lambda plan: {**plan, "steps": [{k: v for k, v in x.items() if k != "condition"}  # noqa: E731
                                            for x in plan["steps"]]}
    assert strip(ten) == strip(ctl)
    assert ctx.complete("teacher/30b-a3b/T-en/mgsm-zh")["role"] == "teacher"
    # addition D: the long cap is the only difference to its grid-cap control
    ln, cp = g("rl+len2048/1.7b/mgsm-ru/s3"), g("rl/1.7b/mgsm-ru/s3")
    assert ln["rollout"]["max_new"] == 12 and cp["rollout"]["max_new"] == 6 and ln["steps"] == cp["steps"]
    assert {**ln, "rollout": {**ln["rollout"], "max_new": 6}} == cp
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    n = len(v14_runs(ctx.cfg))
    assert check["finished"] == check["runs"] == n
    res = analyze(ctx)
    t = res["tests"]
    assert {"E1", "E2", "C1", "L1b"} <= set(t) and "C2" not in t and "C3" not in t
    assert t["C1"]["pairs"] == t["C1"]["pairs_expected"] == 1 - t["C1"]["out_of_range"]
    assert t["L1b"]["pairs"] == 1 and t["E1"]["pairs"] == 2
    text = report(dict(res, records=check))
    assert "-- entropy" in text and "-- length" in text and "-- teacher language" in text and text.isascii()
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    for part in ("v14 temperature probe", "v14 rKL T-en teacher", "v14 long cap bn"):
        assert part in screen, part
    assert "screen counts disagree" not in screen, screen
    exps, _ = st.experiments(st.task_model(ctx)["records"])
    mine = [x for x in exps if x["block"].startswith("v14")]
    assert len(mine) == n + sum(t_["block"] in ("v14-teacher", "v14-temp") for t_ in tasks)
    assert all(x["state"] == "done" for x in exps)
    assert all(v14_run_id(a) in {t_["id"] for t_ in tasks} for a in v14_runs(ctx.cfg))
    # the sampler: temperature None (every earlier call) and 1.0 draw the same tokens; 0 or below is refused;
    # a lower temperature lowers the entropy of the distribution sampled from
    import pytest
    runtime = ctx.runtime(student=grid_env["models"]["Qwen3-0.6B"])
    problems = ctx.dataset.eval_problems("gsm8k", limit=None)[:3]
    prompts = [runtime.student_prompt(q) for q in problems]
    plain = runtime.sample(runtime.student, prompts, [5, 6, 7], max_new=6, stats=True)
    one = runtime.sample(runtime.student, prompts, [5, 6, 7], max_new=6, stats=True, temperature=1.0)
    cold = runtime.sample(runtime.student, prompts, [5, 6, 7], max_new=6, stats=True, temperature=0.3)
    assert plain == one and sum(o["entropy"] for o in cold) < sum(o["entropy"] for o in plain)
    with pytest.raises(ValueError):
        runtime.sample(runtime.student, prompts, [5, 6, 7], max_new=6, temperature=0.)
    # a temperature probe killed after its first pass redoes only the missing pass
    d = ctx.runs / "grid" / "opd/0.6b/30b-a3b/T-def/mgsm-en/s1/temp"
    kept = sha256_file(d / "probe-t0.5.rows.jsonl.gz")
    for name in ("COMPLETE.json", "probe-t1.json", "probe-t1.rows.jsonl.gz"):
        (d / name).unlink()
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert run_queue(ctx, log=lambda m: None, gpus=2) == 1
    assert sha256_file(d / "probe-t0.5.rows.jsonl.gz") == kept and set(ctx.complete(
        "opd/0.6b/30b-a3b/T-def/mgsm-en/s1/temp")["passes"]) == {"t0.5", "t1"}


def test_prereg_v13_stored_response_analysis_unchanged_with_v14(tmp_path):
    """Addition G: the design v13 analysis of stored responses (where the reasoning goes, D1 and D2, and the check of
    the language measure), which needs lid.176 and so is left out of the registration fingerprint, runs here with stub
    identifiers on synthetic rows: the v14 code with configs v4-v14 gives the digest of the code of 71666fa with
    configs v4-v13 (configs/prereg-v14.json "v13_stored_unchanged"), and a change of the v13 letter split changes it."""
    import json
    from opdgrid import v13
    from v13_stored_fingerprint import stored_fingerprint
    reg = json.load(open("configs/prereg-v14.json"))["v13_stored_unchanged"]["fingerprint"]
    got = stored_fingerprint(V14_CONFIGS, tmp_path / "a")
    assert got == reg and got["evaluations"] == 360
    real = v13.split_letters
    v13.split_letters = lambda *a, **k: [x + (1 if i == 1 else 0) for i, x in enumerate(real(*a, **k))]
    try:
        assert stored_fingerprint(V14_CONFIGS, tmp_path / "b")["analysis"] != reg["analysis"]
    finally:
        v13.split_letters = real


def test_v14_end_to_end_runs_records_analysis_status(grid_env, tmp_path, capsys):
    """Tiny models: the grid runs finish first and are not trained again; then every v14 task type runs on units
    the grid did not train on: new-unit starts, the teacher alone on E_u, reverse-KL OPD, RLVR that stops at the
    reverse-KL run's measured training GPU-seconds, the OPD-twice relay and the two relays whose RLVR stage 2 stops at
    its GPU-seconds. Records keep the series apart with adapters every record gap and curves only on the low unit;
    analysis, report, CLI and the status screens work; older analyses do not change."""
    import json
    from opdgrid import analysis
    from opdgrid import status as st
    from opdgrid.cli import main
    from opdgrid.grid import (Context, build_queue, format_status, load_config, next_task, run_queue, status,
                              v14_run_id, v14_runs, v14_teacher_evals)
    from opdgrid.util import read_json, read_jsonl, sha256_file
    from opdgrid.v14 import analyze, records, report
    over = _v14_overrides(grid_env, tmp_path / "runs")
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    without = load_config(overrides={k: v for k, v in over.items() if k != "v14"})
    base_tasks = build_queue(Context(without, root=tmp_path))
    assert base_tasks == [t for t in tasks if not t["block"].startswith("v14")]
    runs = v14_runs(ctx.cfg)
    n = len(runs)
    assert n == 5 + 4 + 5 + 4 + 3
    base_ctx = Context(without, root=tmp_path)
    assert run_queue(base_ctx, log=lambda m: None, gpus=2) == len(base_tasks)
    old_trains = [t["id"] for t in base_tasks if t["kind"] == "train"]
    before = {id: sha256_file(ctx.runs / "grid" / id / "adapter.pt") for id in old_trains}
    old_exps = len(st.experiments(st.task_model(base_ctx)["records"])[0])
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert run_queue(ctx, log=lambda m: None, gpus=2) == len(tasks) - len(base_tasks)   # only the v14 tasks ran
    assert next_task(ctx, build_queue(ctx), gpus=2) is None
    assert before == {id: sha256_file(ctx.runs / "grid" / id / "adapter.pt") for id in old_trains}
    g = lambda id: read_json(ctx.runs / "grid" / id / "plan.json")  # noqa: E731
    for x in v14_teacher_evals(ctx.cfg):
        c = ctx.complete(f"teacher/30b-a3b/T-def/{x['unit']}")
        assert c["role"] == "teacher" and c["acc"] is not None
        assert (c.get("language") is not None) == x["unit"].startswith("mgsm-")
    for a in runs:
        id = v14_run_id(a)
        c, plan = ctx.complete(id), g(id)
        ups = read_jsonl(ctx.runs / "grid" / id / "updates.jsonl")
        assert len(ups) == c["updates"] >= 1
        assert plan["snapshot_every"] == 2 and ctx.complete(f"{id}/eval")["acc"] is not None
        if a.get("gpu_source"):
            b, src = plan["gpu_budget"], ctx.complete(a["gpu_source"])
            src_secs = [r["seconds"] for r in read_jsonl(ctx.runs / "grid" / a["gpu_source"] / "updates.jsonl")]
            assert b["source"] == a["gpu_source"] and src is not None and len(plan["steps"]) == 8
            assert abs(b["target_gpu_seconds"] - round(sum(src_secs) * b["source_gpus"], 3)) < 1e-6
            done, spent = c["gpu_budget"], [r["seconds"] * b["gpus"] for r in ups]
            assert 1 <= c["updates"] <= 8 and abs(done["spent_gpu_seconds"] - round(sum(spent), 3)) < 1e-6
            if done["reached"]:   # the first update that reaches the target is the last one
                assert sum(spent[:-1]) < b["target_gpu_seconds"] <= sum(spent)
            else:
                assert c["updates"] == 8 and done["capped"]
            if a["arm"] == "rl+gpu":
                assert plan["start"] == g(a["gpu_source"])["start"]
        if a.get("sequence"):
            s1 = ctx.complete(a["start"])
            assert plan["start"] == {"task": a["start"], "adapter": s1["adapter"], "sha256": s1["adapter_sha256"]}
            assert c["start_policy_hash"] == s1["final_policy_hash"] and min(s["cycle"] for s in plan["steps"]) == 1
            assert all(s["cycle"] == 1 for s in plan["steps"][:c["updates"]] if a["second"] != "rl")
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    curves = [a for a in runs if a["group"] == "main" and a["unit"] == "mgsm-zh"]
    assert check["finished"] == check["runs"] == n and check["curves"] == len(curves) == 5
    assert check["teacher_evals"] == 4
    assert {r["series"] for r in rows} == {"train_batch", "heldout_eval", "heldout_eval_full", "teacher_eval"}
    assert {r["status"] for r in rows if r["series"] == "heldout_eval"} == {"measured", "not registered"}
    for a in runs:
        mine = [r for r in rows if r["run"] == v14_run_id(a) and r["series"] == "heldout_eval"]
        assert all(r["status"] == ("measured" if a in curves else "not registered") for r in mine)
        if a["language"]:
            assert all(r["r"] is not None for r in rows if r["run"] == v14_run_id(a) and r["status"] == "measured"
                       and r["series"] in ("heldout_eval", "heldout_eval_full"))
    res = analyze(ctx)
    t = res["tests"]
    pairs = {k: (t[k]["pairs"], t[k]["pairs_expected"]) for k in t}
    assert pairs == {"A1": (4, 4), "A2": (4, 4), "P1": (2, 2), "P2": (4, 4), "P3": (6, 6), "D4": pairs["D4"],
                     "D5": pairs["D5"], "D6": (8, 8)}, pairs
    assert t["D4"]["pairs_expected"] == 4 and res["families"]["accuracy"]["complete"]
    assert len(res["measured"]["teacher"]) == 4 and all(r["finished"] for r in res["measured"]["teacher"])
    gm = res["measured"]["gpu_match"]
    assert gm["rlg 1.7b"]["runs"] == 5 and gm["rlg 0.6b"]["runs"] == 4 and gm["rkl>rl 1.7b"]["runs"] == 1
    text = report(dict(res, records=check))
    assert "== design v14" in text and "RLVR runs against their GPU-time target" in text and text.isascii()
    # the older analyses read no v14 evaluation
    for t_ in tasks:
        if t_["block"].startswith("v14") and t_["kind"] == "eval" and not t_["params"].get("curve"):
            f = ctx.runs / "grid" / t_["id"] / "COMPLETE.json"
            c = read_json(f)
            c.update(acc=0.987, strict_acc=0.876)
            c.setdefault("combined", {}).update(acc=0.987, strict_acc=0.876)
            f.write_text(json.dumps(c))
    norm = lambda x: json.loads(json.dumps(x, default=str))  # noqa: E731
    new, base = Context(load_config(overrides=over), root=tmp_path), Context(without, root=tmp_path)
    assert norm(analysis.analyze(new)) == norm(analysis.analyze(base))
    conf = tmp_path / "v14.json"
    conf.write_text(json.dumps(over))
    main(["--config", str(conf), "--root", str(tmp_path), "v14", "--records"])
    main(["--config", str(conf), "--root", str(tmp_path), "v14"])
    out = capsys.readouterr().out
    assert "v14 records:" in out and "PROBLEM" not in out and "design v14" in out and "4 teacher evaluations" in out
    screen = format_status(status(ctx), gpus=[], host="here", width=200, full=True)
    for part in ("v14 teacher eval", "v14 reverse-KL OPD", "v14 RLVR equal GPU-h", "v14 relay stage 2",
                 "v14 teachers evaluated on E_u"):
        assert part in screen, part
    assert "screen counts disagree" not in screen, screen
    exps, prep = st.experiments(st.task_model(ctx)["records"])
    assert len([x for x in exps if x["block"].startswith("v14")]) == n + 4
    assert len([x for x in exps if not x["block"].startswith("v14")]) == old_exps
    assert all(x["state"] == "done" for x in exps)
    assert all(label.isascii() for b, label, _ in st.BLOCKS if b.startswith("v14"))


def _stall_fixture(tmp_path):
    from types import SimpleNamespace
    from opdgrid.lease import Leases
    task = {"pair": "grid", "id": "opd/x/eval", "kind": "eval", "block": "b", "hours": 0.1}
    out = tmp_path / "task"
    out.mkdir()
    ctx = SimpleNamespace(sign=0., downloading=False, dir=lambda t: out)
    leases = Leases(tmp_path / "runs", worker="host:gpu0:pid1", beat=0.05)
    return task, out, ctx, leases


def test_stall_watch_restarts_a_worker_whose_task_gives_no_sign_of_life(tmp_path):
    """2026-12-20: an evaluation hung after loading its weights; the lease heartbeat kept the task 'running' for 8
    hours. The watch records the failure with the stack of the hung thread, gives the lease back and restarts."""
    import threading, time
    from opdgrid import grid
    task, out, ctx, leases = _stall_fixture(tmp_path)
    lease = leases.acquire(task)
    acted, lines = threading.Event(), []
    watch = grid.StallWatch(ctx, task, lease, leases, log=lines.append, limit=0.3, tick=0.05, act=acted.set)
    assert acted.wait(5), "the watch did not fire"      # this thread 'hangs' here, like the task thread did
    assert watch.fired and any(line.startswith("STALL opd/x/eval") for line in lines)
    assert leases.failure_count(task) == 1
    record = leases.failed_list()[0]["error"]
    assert "no sign of life" in record and "test_stall_watch_restarts" in record   # where the task thread hung
    assert not lease.path.exists()                      # the next worker takes the task at once
    assert leases.acquire(task) is not None


def test_stall_watch_stays_quiet_while_the_task_reports_writes_or_downloads(tmp_path):
    import threading, time
    from opdgrid import grid
    task, out, ctx, leases = _stall_fixture(tmp_path)
    lease = leases.acquire(task)
    acted = threading.Event()
    watch = grid.StallWatch(ctx, task, lease, leases, log=lambda line: None, limit=2.0, tick=0.05, act=acted.set)
    end = time.time() + 3.0
    while time.time() < end:                            # ctx.report of every batch
        ctx.sign = time.time()
        time.sleep(0.05)
    end = time.time() + 3.0
    while time.time() < end:                            # a training run writes progress.json at every update
        (out / "progress.json").write_text("{}")
        time.sleep(0.05)
    ctx.downloading = True                              # a model download has its own stall restart
    time.sleep(3.0)
    assert not acted.is_set() and not watch.fired
    watch.stop()
    ctx.downloading = False
    time.sleep(3.0)                                     # stopped with the task: a finished task is never restarted
    assert not acted.is_set() and leases.failure_count(task) == 0
    lease.release()


def test_restart_worker_starts_the_same_command_again_in_the_same_process(tmp_path):
    import os, subprocess, sys
    code = ("import os, sys\n"
            "print('pid', os.getpid(), flush=True)\n"
            "if os.environ.get('OPD_TEST_RESTARTED'):\n"
            "    print('restarted', sys.argv[1:], flush=True); sys.exit(0)\n"
            "os.environ['OPD_TEST_RESTARTED'] = '1'\n"
            "from opdgrid import grid\n"
            "grid._restart_worker()\n")
    script = tmp_path / "worker.py"
    script.write_text(code)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    env.pop("OPD_TEST_RESTARTED", None)
    done = subprocess.run([sys.executable, str(script), "queue", "worker", "--wait"], env=env, capture_output=True,
                          text=True, timeout=120)
    lines = done.stdout.split("\n")
    assert done.returncode == 0, done.stderr[-2000:]
    assert lines[0] == lines[1] and lines[0].startswith("pid ")       # same process id: run.sh still waits on it
    assert lines[2] == "restarted ['queue', 'worker', '--wait']"


def test_worker_takes_a_stalled_task_again_and_finishes_the_queue(grid_env, grid_overrides, tmp_path, monkeypatch):
    """The worker loop itself: the first task hangs once; the watch fires, the task is run again and every task of
    the queue finishes with one recorded failure (in the cluster the restart replaces the worker process)."""
    import threading
    from opdgrid import grid
    from opdgrid.grid import Context, build_queue, load_config, run_queue
    from opdgrid.lease import Leases
    over = grid_overrides(grid_env, tmp_path / "runs")
    over["queue"] = {**over.get("queue", {}), "stall_minutes": 0.01}
    ctx = Context(load_config(overrides=over), root=tmp_path)
    leases = Leases(ctx.runs)
    real, released, hung = grid.execute, threading.Event(), []

    def execute(c, t):
        if not hung:
            hung.append(t["id"])
            assert released.wait(60), "the stall watch did not fire"
            return None                     # the hung attempt ends without a result, like the replaced process
        return real(c, t)
    monkeypatch.setattr(grid, "execute", execute)
    monkeypatch.setattr(grid, "_restart_worker", lambda health: released.set())
    lines = []
    run_queue(ctx, log=lines.append, leases=leases, wait=True, poll=0.2, max_tasks=6)
    first = next(t for t in build_queue(ctx) if t["id"] == hung[0])
    assert any(x.startswith(f"STALL {hung[0]}") for x in lines)
    assert leases.failure_count(first) == 1 and ctx.done(first)


def test_worker_command_restarts_itself_after_a_stall_and_goes_on(grid_env, grid_overrides, tmp_path):
    """The real worker command (`python -m opdgrid ... queue worker`, as run.sh starts it): its first task hangs for
    good, as on 2026-12-20. The process replaces itself (same process id, same command line), the failure is
    recorded with the stack of the hung thread, and the new process finishes tasks."""
    import json, os, subprocess, sys
    from pathlib import Path
    from opdgrid.grid import Context, build_queue, load_config
    from opdgrid.lease import Leases
    over = grid_overrides(grid_env, tmp_path / "runs")
    # 6 s: the restarted worker must reach its first task (imports) within the limit on a busy machine too
    over["queue"] = {**over.get("queue", {}), "stall_minutes": 0.1}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(over))
    site = tmp_path / "site"
    site.mkdir()
    marker = tmp_path / "hung-once"
    (site / "sitecustomize.py").write_text(
        "import os, sys, threading\n"
        "if 'opdgrid' in ' '.join(getattr(sys, 'orig_argv', sys.argv)):\n"
        "    print('worker pid', os.getpid(), flush=True)\n"
        "    import conftest\n"
        "    from opdgrid import grid\n"
        "    from opdgrid.tasks import register_identifier\n"
        "    register_identifier('stub', conftest.StubIdentifier())\n"
        "    real = grid.execute\n"
        "    def execute(ctx, t):\n"
        f"        marker = {str(marker)!r}\n"
        "        if not os.path.exists(marker):\n"
        "            open(marker, 'w').write(t['id'])\n"
        "            threading.Event().wait()          # hangs for good\n"
        "        return real(ctx, t)\n"
        "    grid.execute = execute\n")
    here = Path(__file__).resolve().parent
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join([str(site), str(here), str(here.parent / "src"), *sys.path])}
    done = subprocess.run([sys.executable, "-m", "opdgrid", "--config", str(config), "queue", "worker",
                           "--gpus", "1", "--max-tasks", "3"], env=env, capture_output=True, text=True, timeout=600, cwd=tmp_path)
    assert done.returncode == 0, (done.stdout[-1500:], done.stderr[-1500:])
    pids = [line for line in done.stdout.split("\n") if line.startswith("worker pid ")]
    assert len(pids) == 2 and pids[0] == pids[1], (pids, done.stdout[-1500:], done.stderr[-1500:])   # one restart
    assert "STALL " in done.stdout and "Thread" in done.stderr  # stacks of all threads in the worker log
    ctx = Context(load_config(str(config)), root=tmp_path)
    hung = next(t for t in build_queue(ctx) if t["id"] == marker.read_text())
    leases = Leases(ctx.runs)
    assert leases.failure_count(hung) == 1 and "threading.Event().wait()" in leases.failed_list()[0]["error"]
    assert ctx.done(hung) and done.stdout.count("done  ") == 3
    assert not any(leases.root.glob("grid__*"))                 # no lease left behind


def _stall_workers(grid_env, grid_overrides, tmp_path, gpus):
    """The real worker command, one process per entry of `gpus`; every task hangs for good on GPU 0. Returns
    (ctx, leases, {gpu: output}, [task ids that hung, in order])."""
    import json, os, subprocess, sys
    from pathlib import Path
    from opdgrid.grid import Context, load_config
    from opdgrid.lease import Leases
    over = grid_overrides(grid_env, tmp_path / "runs")
    over["queue"] = {**over.get("queue", {}), "stall_minutes": 0.1}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(over))
    site = tmp_path / "site"
    site.mkdir()
    hangs = tmp_path / "hangs"
    (site / "sitecustomize.py").write_text(
        "import os, sys, threading, time\n"
        "if 'opdgrid' in ' '.join(getattr(sys, 'orig_argv', sys.argv)):\n"
        "    import conftest\n"
        "    from opdgrid import grid, lease\n"
        "    from opdgrid.tasks import register_identifier\n"
        "    register_identifier('stub', conftest.StubIdentifier())\n"
        "    lease.Leases.worker_beat = 1.\n"
        "    real, hangs = grid.execute, " + repr(str(hangs)) + "\n"
        "    def execute(ctx, t):\n"
        "        if os.environ['CUDA_VISIBLE_DEVICES'] == '0':\n"
        "            open(hangs, 'a').write(t['id'] + '\\n')\n"
        "            threading.Event().wait()          # hangs for good\n"
        "        while not os.path.exists(hangs):      # the good GPU stays busy until the broken one has a task\n"
        "            ctx.sign = time.time(); time.sleep(.1)\n"
        "        return real(ctx, t)\n"
        "    grid.execute = execute\n")
    here = Path(__file__).resolve().parent
    running = {}
    for gpu in gpus:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu,
               "PYTHONPATH": os.pathsep.join([str(site), str(here), str(here.parent / "src"), *sys.path])}
        log = open(tmp_path / f"gpu{gpu}.log", "w")
        running[gpu] = subprocess.Popen(
            [sys.executable, "-c", "import sys, runpy; from opdgrid import grid; f = grid.run_queue\n"
             "grid.run_queue = lambda *a, **k: f(*a, **{**k, 'poll': 1.})\n"
             "sys.argv[0] = 'opdgrid'; runpy.run_module('opdgrid', run_name='__main__')",
             "--config", str(config), "queue", "worker", "--gpus", "1", "--wait"],
            env=env, stdout=log, stderr=subprocess.STDOUT, cwd=tmp_path)
    try:
        codes = {gpu: p.wait(timeout=300) for gpu, p in running.items()}
    finally:
        for p in running.values():
            p.kill()
    out = {gpu: (tmp_path / f"gpu{gpu}.log").read_text() for gpu in gpus}
    assert set(codes.values()) == {0}, (codes, {g: o[-1500:] for g, o in out.items()})
    ctx = Context(load_config(str(config)), root=tmp_path)
    return ctx, Leases(ctx.runs), out, hangs.read_text().split()


def test_stalls_of_a_broken_gpu_stop_its_worker_and_not_the_tasks(grid_env, grid_overrides, tmp_path):
    """Two workers, one on a GPU where every task hangs: no task hangs there twice, none ends STOPPED, and the
    worker on the good GPU finishes the whole queue."""
    from opdgrid.grid import build_queue
    ctx, leases, out, hung = _stall_workers(grid_env, grid_overrides, tmp_path, ["1", "0"])
    tasks = build_queue(ctx)
    assert 1 <= len(hung) <= 3 and len(hung) == len(set(hung)), hung
    assert not any(leases.failed(t) for t in tasks)
    left = [t["id"] for t in tasks if not ctx.done(t)]
    assert not left, (left[:5], out["1"][-1500:])
    assert not any(leases.root.glob("grid__*"))


def test_a_lone_worker_stops_after_stalls_in_a_row(grid_env, grid_overrides, tmp_path):
    """No other worker: the health of the worker survives its restarts, so it ends after two or three stalls and
    does not strike out the queue (before: 16 restarts, every ready task STOPPED)."""
    ctx, leases, out, hung = _stall_workers(grid_env, grid_overrides, tmp_path, ["0"])
    assert 2 <= len(hung) <= 3, hung
    assert "stopping this worker" in out["0"] and "gave no sign of life" in out["0"]


def test_failed_task_goes_to_another_live_gpu_until_this_one_has_finished_a_task(tmp_path):
    import json, time
    from opdgrid import grid
    from opdgrid.lease import Leases
    make = lambda name: Leases(tmp_path, worker=name)  # noqa: E731
    me, same, other, pair = make("n1:gpu0:pid1"), make("n1:gpu0,1:pid2"), make("n1:gpu2:pid3"), make("n2:gpu0,1:pid4")
    one = {"pair": "grid", "id": "a", "kind": "eval", "gpus": 1, "params": {}}
    two = {**one, "id": "b", "gpus": 2}
    tasks = [one, two]
    key = lambda t: (t["pair"], t["id"])  # noqa: E731
    assert grid.failed_here(tasks, me) == set()
    for t in tasks:
        me.record_failure(t, RuntimeError("x"))
    beat = lambda w, gpus, state="running", age=0: (w.beat_worker("stopped", gpus=gpus), _age(w, state, age))  # noqa: E731

    def _age(w, state, age):
        path = tmp_path / ".workers" / (w.worker.replace(":", "_") + ".json")
        path.write_text(json.dumps({**json.loads(path.read_text()), "state": state, "time": time.time() - age}))
    beat(me, 1)
    beat(same, 2)                                         # shares the GPU: no second opinion
    assert grid.failed_here(tasks, me) == set()           # nobody else: tried again here at once
    beat(other, 1, age=600)
    assert grid.failed_here(tasks, me) == set()           # gone
    beat(other, 1)
    assert grid.failed_here(tasks, me) == {key(one)}      # too small for the 2-GPU task
    beat(pair, 2)
    assert grid.failed_here(tasks, me) == {key(one), key(two)}
    assert grid.failed_here(tasks, other) == set()        # the other GPU may take them
    assert grid.failed_here(tasks, make("n2:gpu0:pid9")) == set()   # same number on another node


def test_worker_health_survives_the_restart_of_the_same_process_only(monkeypatch):
    import json, os
    from opdgrid.grid import Health
    a, b = ({"kind": k, "gpus": 1, "params": {"student": "s"}} for k in ("eval", "train"))
    monkeypatch.setenv(Health.ENV, "null")
    h = Health()
    h.failure(a, stall=True)
    assert h.broken(3) is None
    h.save()
    back = Health.load()
    assert back.__dict__ == h.__dict__ and Health.ENV not in os.environ
    back.failure(b, stall=True)
    assert "no sign of life" in back.broken(3)
    back.success(b)
    assert back.broken(3) is None and back.streak == 0 and len(back.avoid) == 1
    for _ in range(3):
        assert back.broken(3) is None
        back.failure(a, stall=True)
    assert back.broken(3)
    monkeypatch.setenv(Health.ENV, json.dumps({"pid": os.getpid() + 1, "streak": 5, "stalls": 5}))
    assert Health.load().__dict__ == Health().__dict__


def test_errors_on_a_broken_gpu_leave_the_tasks_to_the_other_worker(grid_env, grid_overrides, tmp_path, monkeypatch):
    """The same with errors in place of hangs: this worker fails every task once and never a second time while
    another GPU is live."""
    from opdgrid import grid
    from opdgrid.grid import Context, build_queue, load_config, run_queue
    from opdgrid.lease import Leases
    ctx = Context(load_config(overrides=grid_overrides(grid_env, tmp_path / "runs")), root=tmp_path)
    bad, good = Leases(ctx.runs, worker="n1:gpu0:pid1"), Leases(ctx.runs, worker="n1:gpu1:pid2")
    good.beat_worker("running", gpus=1)
    tried = []

    def execute(c, t):
        tried.append(t["id"])
        raise RuntimeError("CUDA error: device lost")
    monkeypatch.setattr(grid, "execute", execute)
    try:
        run_queue(ctx, log=lambda line: None, leases=bad, max_streak=99)
    finally:
        good.beat_worker("stopped")
    assert tried and len(tried) == len(set(tried))
    assert not any(good.failed(t) for t in build_queue(ctx))
