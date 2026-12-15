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
    short = format_status(status(ctx, leases), gpus=[], host="here", width=140)
    screen = format_status(status(ctx, leases), gpus=[], host="here", width=140, full=True)
    assert "no worker has started yet" in screen and "not finished %d of %d" % (len(tasks), len(tasks)) in screen
    n = f"{len(tasks):,}"
    for text in (screen,):   # --full: title first, summary box as the last two lines
        lines = text.splitlines()
        assert lines[0].startswith("opd-multilingual-acl2027/grid status · code ") and lines[0].endswith("KST")
        assert lines[-2] == f"┃ LEFT {n} of {n}   RUNNING 0   DONE 0   FAILED 0   WAITING {n}", lines[-2]
        assert lines[-1] == "┃ no node is working · start: bash scripts/grid/run.sh", lines[-1]
        assert lines[-3].startswith(" total ")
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
    assert "recently finished" in screen and "interim accuracy" not in screen and "results: bash scripts/grid/run.sh report" in screen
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
    c0 = ctx.complete("opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s3/curve")["points"]["0"]
    r0 = ctx.complete("rl/1.7b/gsm8k/s3/curve")["points"]["0"]
    assert c0["rows_sha256"] == r0["rows_sha256"]   # update 0 = the same start adapter, same evaluation seeds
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
    (design v8: exclude ("v8",), later ("v7",) gives configs/prereg-v8.json "v7_unchanged")."""
    import hashlib
    import json
    from opdgrid import analysis, v4, v5, v6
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
    plans = {t["id"]: build_plan(ctx, t) for t in old if t["kind"] == "train" and t["params"]["plan"] != "handoff"}
    ctx.complete = real
    out["plans"], out["n_plans"] = h(plans), len(plans)
    for t in tasks:
        if t["kind"] != "eval":
            continue
        d = hashlib.sha256(t["id"].encode()).digest()
        a, s = 0.3 + d[0] / 400, 0.25 + d[1] / 400
        p = ctx.runs / PAIR / t["id"]
        p.mkdir(parents=True, exist_ok=True)
        write_json(p / "COMPLETE.json", {"acc": a, "strict_acc": s, "task": t["id"],
                                         "combined": {"acc": a, "strict_acc": s, "truncated": 0.1, "mean_tokens": 300}})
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
    queue: the default screen stays within 30 lines, ends with the summary box, and the table total equals the box."""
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
    text = "\n".join(st.summary_screen(model, root=tmp_path))
    lines = text.splitlines()
    print(text)
    assert len(lines) <= 30, len(lines)
    assert lines[-2] == "┃ LEFT 1,260 of 2,400   RUNNING 400   DONE 1,140   FAILED 60   WAITING 800", lines[-2]
    assert "· 53 nodes, 403 GPUs working" in lines[-1]
    assert lines[-3].split()[:5] == ["total", "1,140/2,400", "400", "1,260", "60"]
    assert " nodes 50 working · 3 idle (n61, n62, n63) · 1 silent >30 min (n70)" in lines
    assert any(l.startswith("   40× STOPPED: torch.OutOfMemoryError: CUDA out of memory") for l in lines)
    assert any(l.startswith("   20× restarting: OSError: disk quota") for l in lines)
    assert any("hung? no progress record" in l for l in lines) and "self-check" not in text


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
    assert lines[-2] == "┃ LEFT 5 of 10   RUNNING 2   DONE 5   FAILED 1   WAITING 2"
    assert lines[-1].endswith("· 1 node, 4 GPUs working")
    assert "   n01   3 tasks running: 2 v9 OLMo arms (evaluation, training), 1 preparation (v9 OLMo setup)" in lines
    assert "   rl/olmo-3-32b/mgsm-en/s0 · n02 · STOPPED · CUDA out of memory" in lines
    head = next(i for i, l in enumerate(lines) if l.startswith(" experiments "))
    assert lines[head + 2].split()[:7] == ["v9", "OLMo", "arms", "0/4", "2", "4", "0"]
    assert lines[head + 4].split()[:5] == ["total", "5/10", "2", "5", "1"]


def test_compact_status_counts_experiments_waiting_on_running_preparation(tmp_path):
    """12-15: every node ran teacher targets and the screen said RUNNING 0. An experiment whose unfinished tasks wait
    (through unfinished tasks) on a running preparation task counts as RUNNING; one waiting on nothing running does
    not; the box still adds up."""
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
    assert lines[-2] == "┃ LEFT 3 of 4   RUNNING 2   DONE 1   FAILED 0   WAITING 1", lines[-2]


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
