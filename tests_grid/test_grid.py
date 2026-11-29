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


def test_status_report_after_queue(grid_env, grid_overrides, tmp_path):
    import json, os, time
    from opdgrid.grid import Context, build_queue, format_status, load_config, run_queue, status
    from opdgrid.lease import Leases
    cfg = load_config(overrides=grid_overrides(grid_env, tmp_path / "runs"))
    ctx = Context(cfg, root=tmp_path)
    leases = Leases(ctx.runs)
    empty = format_status(status(ctx, leases))
    assert "0.0%" in empty and "아직 기록 없음" in empty and "남은 일" in empty
    run_queue(ctx, log=lambda m: None, leases=leases, max_tasks=12)
    r = status(ctx, leases)
    assert r["total"]["done"] == 12 and r["gpus_alive"] == 0 and r["eta_hours"] is None  # worker stopped
    host = r["recent"][-1]["host"]
    assert r["hosts"][host]["finished"] == 12
    # a second node: one worker running a task (with progress), one lost lease, one stopped failure
    tasks = {t["id"]: t for t in build_queue(ctx)}
    ready = [t for t in tasks.values() if not ctx.done(t) and all(ctx.complete(d) for d in t["deps"])]
    other = Leases(ctx.runs, worker="node-b:gpu0,1:pid7")
    other.beat_worker("running", gpus=2)
    lease = other.acquire(ready[0])
    ctx.dir(ready[0]).mkdir(parents=True, exist_ok=True)
    (ctx.dir(ready[0]) / "progress.json").write_text(json.dumps({"stage": "train", "done": 3, "total": 4,
                                                                 "responses": 24, "budget": 32, "time": time.time()}))
    dead = Leases(ctx.runs, worker="node-c:gpu3:pid9")
    dead_lease = dead.acquire(ready[1])
    dead_lease._stop.set()
    old = time.time() - 3600
    os.utime(dead_lease.path / "owner.json", (old, old))
    for _ in range(2):
        leases.record_failure(ready[2], RuntimeError("CUDA out of memory"))
    leases.beat_worker("waiting", gpus=1)
    r = status(ctx, leases, log_dir=tmp_path)
    text = format_status(r)
    lease.release()
    assert set(r["hosts"]) >= {host, "node-b"} and r["gpus_alive"] == 3 and r["eta_hours"] is not None
    assert "학습 3/4 업데이트, 응답 24/32" in text and "응답 없음" in text and "CUDA out of memory" in text
    assert "실패로 멈춤" in text and "[node-b]" in text and "노드 " in text
    leases.clear_failures()
    import shutil
    shutil.rmtree(dead_lease.path)
    run_queue(ctx, log=lambda m: None, leases=leases)
    r = status(ctx, leases)
    text = format_status(r)
    assert r["total"]["done"] == len(tasks) and r["results"]
    assert "중간 결과" in text and "100.0%" in text and "완료" in text
