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
    screen = format_status(status(ctx, leases), gpus=[], host="here", width=140)
    assert "no worker has started yet" in screen and "not finished %d of %d" % (len(tasks), len(tasks)) in screen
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
    screen = format_status(model, gpus=[("0", 0, 0)], host="here", width=160)
    lease.release()
    other.beat_worker("stopped")
    leases.beat_worker("stopped")
    states = {r["id"]: r["state"] for r in model["records"]}
    assert states[ready[0]["id"]] == "running" and states[ready[1]["id"]] == "retrying"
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
    screen = format_status(model, gpus=[], host="here", width=140)
    assert all(r["state"] == "done" for r in model["records"])
    assert "not finished 0 of" in screen and "finished" in screen and "screen counts disagree" not in screen
    assert "recently finished" in screen and "interim accuracy" in screen and "0.6b" in screen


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
    assert "size grid status" in out and "2576 tasks" in out and "cleared 0 failure record(s)" in out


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
    from opdgrid.lease import Leases, key_of
    t = task("a", "x", "eval")
    path = tmp_path / ".leases" / key_of(t)
    path.mkdir(parents=True)
    (path / "owner.json").write_text(json.dumps({"worker": f"{socket.gethostname()}:gpu0:pid999999", "task": "a"}))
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
    (lock / "owner").write_text(f"{models.HOST} 999999999\n")     # dead process on this host: taken at once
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
