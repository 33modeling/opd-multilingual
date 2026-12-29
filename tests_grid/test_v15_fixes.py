"""Design v15 checks added after review: the reference checker reads MGSM and gsm8k numbers like the scorers do
(thousands commas, both readings of "1.000" and "2,5", the first number of the answer line) and never joins a pair
or list into one number; the tuning dev evaluations leave out the F/U questions of the selection seeds; a training run
whose lease was taken over stops before writing results, and two writers never share a temporary file. CPU only."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from test_v15 import _ctx


def test_reference_checker_reads_mgsm_and_gsm8k_numbers():
    from opdgrid.v15 import reference_correct
    for unit in ("mgsm-en", "gsm8k"):
        assert reference_correct("#### 1,000", "1000", unit)
        assert reference_correct("The answer is 1,000.", "1000", unit)
        assert reference_correct("So:\n#### 18 Euro, also 3 pro Tag", "18", unit)
        assert not reference_correct("#### 1,000", "100", unit)
    assert reference_correct("#### 1.000", "1000", "mgsm-de")
    assert reference_correct("#### 2,5", "2.5", "mgsm-de")
    assert reference_correct("#### 18 Euro, also 3 pro Tag", "18", "mgsm-de")
    assert reference_correct("১২ টাকা\n#### ১২", "12", "mgsm-bn")
    assert reference_correct("He has 7 apples.\nSo 2 + 5 = 7", "7", "mgsm-en")
    assert not reference_correct("He has 7 apples, not 8", "7", "mgsm-en")
    assert reference_correct("So 2 + 5 = 7. \\boxed{7}", "7", "mgsm-en")


def test_reference_checker_keeps_pairs_and_lists_apart():
    from opdgrid.v15 import _sym, reference_correct
    for ans, gold in (("#### (1,2)", "12"), ("#### 1,2", "12"), ("#### 12", "1,2"), ("#### 12", "(1,2)")):
        assert not reference_correct(ans, gold, "algebra"), (ans, gold)
    assert _sym("1,2") is None and _sym("(1,2)") is None
    assert _sym("1,000") == 1000 and _sym("1{,}000") == 1000
    assert reference_correct("#### 1,000", "1000", "number_theory")


def test_v15_tuning_dev_tasks_carry_the_selection_seeds(tmp_path):
    from opdgrid.grid import build_queue
    ctx = _ctx(tmp_path)
    seeds = [int(x) for x in ctx.cfg["v15"]["tuning"]["select_seeds"]]
    dev = [t for t in build_queue(ctx) if t["block"] == "v15-tune-select" and t["kind"] == "eval"]
    assert dev and all(t["params"]["split"] == "dev" and t["params"]["dev_exclude_seeds"] == seeds for t in dev)


def test_run_eval_dev_uses_the_task_exclusion_seeds(tmp_path, monkeypatch):
    from opdgrid import grid, measure, train
    calls = []

    class DS:
        def dev_problems(self, unit, *, exclude_seeds=(), units=()):
            calls.append((unit, list(exclude_seeds), list(units)))
            return [{"id": "a"}]

    def fake_evaluate(runtime, problems, *, out_dir, **k):
        (out_dir / "eval.rows.jsonl.gz").write_bytes(b"")
        c = {"acc": 1.0, "strict_acc": 1.0, "items": len(problems)}
        return {"combined": c, "per_set": {}}

    monkeypatch.setattr(measure, "evaluate", fake_evaluate)
    monkeypatch.setattr(train, "load_adapter", lambda *a, **k: None)
    monkeypatch.setattr(grid, "task_max_new", lambda *a, **k: 8)
    cfg = {"v7": {"lr": {"dev": {"exclude_seeds": [87, 97]}}}, "grid": {"units": ["gsm8k", "mgsm-bn"]},
           "eval": {"eval_seed": 1}, "runtime": {"sample_batch": 4}}
    ctx = SimpleNamespace(cfg=cfg, dataset=DS(), executor=None, identifier=None, runtime=lambda **k: None,
                          complete=lambda id: {"adapter": "/a", "adapter_sha256": "0", "final_policy_hash": "p"})
    t = {"id": "x/dev", "params": {"student": "s", "adapter": "x", "unit": "gsm8k", "samples": 1, "split": "dev",
                                   "dev_exclude_seeds": [741, 751]}}
    r = grid.run_eval(ctx, t, tmp_path)
    assert calls == [("gsm8k", [741, 751], ["gsm8k", "mgsm-bn"])] and r["item_ids"] == ["a"]
    calls.clear()
    del t["params"]["dev_exclude_seeds"]   # earlier designs: the v7 rule as before
    grid.run_eval(ctx, t, tmp_path)
    assert calls == [("gsm8k", [87, 97], ["gsm8k", "mgsm-bn"])]


def _fake_unit(train, guard):
    class Fake(train.Unit):
        def __init__(self, plan, out):
            self.plan, self.out, self.plan_hash, self.thinking, self.guard = plan, out, "h", False, guard
            self.runtime = type("R", (), {"policy_hash": lambda self: "p", "optimizer": lambda self, lr: None,
                                          "thinking": False})()

        def step(self, optimizer, index, spec, budget_left=None):
            return {"method": "fake", "seconds": 1.0, "responses": 4}

        def _checkpoint(self, optimizer, step):
            pass
    return Fake


def test_training_stops_without_results_once_the_lease_is_lost(tmp_path, monkeypatch):
    from opdgrid import train
    monkeypatch.setattr(train, "start_adapter", lambda *a, **k: None)
    def save_adapter(path, *args):
        path.write_bytes(b"fixture")
        return train.sha256_file(path)

    monkeypatch.setattr(train, "save_adapter", save_adapter)
    lost = {"n": 0}

    def guard():
        lost["n"] += 1
        return lost["n"] > 2
    plan = {"kind": "rl", "lr": 1e-4, "steps": [{}] * 5, "rollout": {"samples": 4}, "rollout_budget": None}
    with pytest.raises(RuntimeError, match="lease"):
        _fake_unit(train, guard)(plan, tmp_path / "a").run()
    assert not (tmp_path / "a" / "COMPLETE.json").exists()
    assert _fake_unit(train, lambda: False)(plan, tmp_path / "b").run()["updates"] == 5
    assert _fake_unit(train, None)(plan, tmp_path / "c").run()["updates"] == 5


def test_run_train_passes_the_lease_to_the_unit(monkeypatch, tmp_path):
    from opdgrid import grid, train
    seen = {}

    class U:
        def __init__(self, runtime, dataset, plan, out, *, executor=None, identifier=None, guard=None, lease=None):
            seen["lease"] = lease
            seen["guard"] = guard

        def run(self):
            return {}
    monkeypatch.setattr(train, "Unit", U)
    monkeypatch.setattr(grid, "build_plan", lambda ctx, t: {"steps": [{}]})
    lease = SimpleNamespace(lost=False)
    lease.check = lambda: lease.lost   # the guard looks at owner.json itself, not at the last heartbeat
    ctx = SimpleNamespace(dataset=None, executor=None, identifier=None, runtime=lambda **k: None, lease=lease)
    t = {"id": "x", "gpus": 1, "params": {"student": "s", "plan": "rl"}}
    grid.run_train(ctx, t, tmp_path)
    assert seen["lease"] is lease
    assert seen["guard"]() is False
    lease.lost = True
    assert seen["guard"]() is True


def test_adapter_and_checkpoint_temporaries_are_per_process(tmp_path, monkeypatch):
    from opdgrid import train
    names = []

    def fake_save(obj, path):
        names.append(path.name)
        path.write_bytes(b"x")
    monkeypatch.setattr(train.torch, "save", fake_save)
    monkeypatch.setattr(train.lora, "adapter_state", lambda m: {})
    rt = SimpleNamespace(student=None, policy_hash=lambda: "p")
    train.save_adapter(tmp_path / "adapter.pt", rt)
    u = train.Unit.__new__(train.Unit)
    u.out, u.runtime, u.plan_hash = tmp_path, rt, "h"
    u._checkpoint(SimpleNamespace(state_dict=lambda: {}), 1)
    pid = str(os.getpid())
    assert names == [f"adapter.pt.tmp{pid}", f"latest.pt.tmp{pid}"]
    assert (tmp_path / "adapter.pt").exists() and (tmp_path / "latest.pt").exists()
