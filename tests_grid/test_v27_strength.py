"""CPU checks of opd-v27 on the tiny Qwen3 pair."""
import itertools

import pytest
import torch

from opdgrid import lora
from opdgrid.data import Dataset
from opdgrid.runtime import Runtime
from opdgrid.train import Unit, save_adapter
from opdgrid.util import read_jsonl
from opdgrid.v27_strength import alpha, mixed_objective, reference_logprobs


def test_schedules_use_the_whole_budget():
    for arm, value in (("weak", 0.25), ("medium", 0.625), ("full", 1.0)):
        assert alpha(arm, 0, 1) == value
        assert [alpha(arm, i, 25) for i in range(25)] == [value] * 25
    for n in (2, 4, 8, 16, 25):
        up = [alpha("up", i, n) for i in range(n)]
        assert up == [alpha("down", i, n) for i in reversed(range(n))]
        assert up[0] == 0.25 and up[-1] == 1.0 and sum(up) / n == pytest.approx(0.625)
        assert [b - a for a, b in itertools.pairwise(up)] == pytest.approx([0.75 / (n - 1)] * (n - 1))
    for args in (("up", 0, 1), ("down", 0, 1), ("bad", 0, 2), ("weak", -1, 2), ("up", 2, 2)):
        with pytest.raises(ValueError):
            alpha(*args)


@pytest.fixture
def runtime(grid_env):
    models = grid_env["models"]
    settings = {"device": "cpu", "lora": {"rank": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
                "vocab_chunk": 3, "max_context": 1024}
    rt = Runtime({"student": models["Qwen3-0.6B"], "teacher": models["Qwen3-1.7B"]}, settings, adapter_seed=1)
    # A nonzero adapter distinguishes the pre-OPD policy from the bare student.
    with torch.no_grad():
        for p in rt.parameters().values():
            p.add_(0.045)
    return rt


def plan(runtime, tmp_path, arm, n):
    path = tmp_path / "rl.pt"
    start = {"adapter": str(path), "sha256": save_adapter(path, runtime)}
    p = {"kind": "opd", "objective": "rkl_sample", "start": start, "seed": 11, "lr": 0.003,
         "rollout": {"samples": 4, "max_new": 6}, "record_cost": True, "snapshot_every": 1,
         "checkpoint_every": 1, "steps": [{"item": f"train:{i}", "unit": "mgsm-ru"} for i in range(n)]}
    if arm:
        p["v27_arm"] = arm
        for i, step in enumerate(p["steps"]):
            step["v27_alpha"] = alpha(arm, i, n)
    return p


def test_mixed_gradient_matches_two_sampled_reverse_kls(runtime):
    prompt, ids = [3, 4, 5], [8, 11, 12, 9]
    teacher, _ = runtime.teacher_logprobs(prompt, ids)
    reference = runtime.sequence_logprob(runtime.student, prompt, ids)
    params = list(runtime.parameters().values())
    with torch.no_grad():
        for p in params:
            p.add_(0.05)
    # Only the selected columns of the sampled objective matter.
    q0 = torch.zeros_like(teacher)
    q0[range(len(ids)), ids] = reference
    a = 0.625
    lt, kt = runtime.student_objective(prompt, ids, teacher, "rkl_sample")
    lr, kr = runtime.student_objective(prompt, ids, q0, "rkl_sample")
    expected = a * lt + (1 - a) * lr
    loss, record, teacher_kl, reference_kl = mixed_objective(runtime, prompt, ids, teacher, reference, a)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(record, a * kt + (1 - a) * kr)
    assert not record.requires_grad and teacher_kl == float(kt.mean()) and reference_kl == float(kr.mean())
    torch.testing.assert_close(torch.autograd.grad(loss.mean(), params), torch.autograd.grad(expected.mean(), params))


def test_full_matches_original_without_reference(runtime, grid_env, tmp_path, monkeypatch):
    data = Dataset.load(grid_env["base"] / "mgsm.json")
    original = plan(runtime, tmp_path, None, 2)
    full = dict(original, v27_arm="full", steps=[dict(s, v27_alpha=1.) for s in original["steps"]])
    monkeypatch.setattr(runtime, "sequence_logprob", lambda *a: pytest.fail("unexpected reference pass"))
    standard = Unit(runtime, data, original, tmp_path / "original").run()
    result = Unit(runtime, data, full, tmp_path / "full").run()
    assert result["final_policy_hash"] == standard["final_policy_hash"]
    assert result["records"] == standard["records"]
    for old, row in zip(*[read_jsonl(tmp_path / k / "updates.jsonl") for k in ("original", "full")]):
        assert "v27_arm" not in old
        assert all(row[k] == v for k, v in old.items() if k != "seconds")
        assert row["teacher_kl"] == old["kl_mean"] and row["reference_kl"] is None
        assert row["reference_tokens"] == row["reference_input_tokens"] == 0


def test_resume_keeps_the_pre_opd_adapter(runtime, grid_env, tmp_path, monkeypatch):
    data = Dataset.load(grid_env["base"] / "mgsm.json")
    p = plan(runtime, tmp_path, "down", 3)
    original = Unit(runtime, data, p, tmp_path / "original").run()
    out = tmp_path / "resume"
    interrupted = Unit(runtime, data, p, out)
    checkpoint = interrupted._checkpoint

    def stop(optimizer, step):
        checkpoint(optimizer, step)
        raise InterruptedError

    monkeypatch.setattr(interrupted, "_checkpoint", stop)
    with pytest.raises(InterruptedError):
        interrupted.run()
    assert runtime.policy_hash() != original["start_policy_hash"]
    runtime.reset_adapter()
    score, seen = runtime.sequence_logprob, []

    def track(network, prompt, ids):
        assert runtime.policy_hash() == original["start_policy_hash"]
        seen.append(ids)
        return score(network, prompt, ids)

    monkeypatch.setattr(runtime, "sequence_logprob", track)
    result = Unit(runtime, data, p, out).run()
    assert result["final_policy_hash"] == original["final_policy_hash"]
    assert set(result["update_snapshots"]) == {"1", "2", "3"}
    rows = read_jsonl(out / "updates.jsonl")
    assert seen == [ids for row in rows[1:] for ids in row["response_ids"]]
    for i, (old, row) in enumerate(zip(read_jsonl(tmp_path / "original" / "updates.jsonl"), rows)):
        assert all(row[k] == v for k, v in old.items() if k != "seconds")
        assert len(row["response_ids"]) == len(row["strict_rewards"]) == len(row["language_ok"]) == 4
        tokens = sum(map(len, row["response_ids"]))
        assert row["teacher_tokens"] == tokens
        assert row["teacher_input_tokens"] == tokens + 4 * row["teacher_prompt_tokens"]
        assert row["v27_arm"] == "down" and row["v27_alpha"] == alpha("down", i, 3)
        if i == 0:
            assert row["reference_kl"] is None and row["reference_tokens"] == 0
        else:
            a = row["v27_alpha"]
            assert row["reference_tokens"] == tokens
            assert row["reference_input_tokens"] == tokens + 4 * row["prompt_tokens"]
            assert row["kl_mean"] == pytest.approx(a * row["teacher_kl"] + (1 - a) * row["reference_kl"], abs=1e-7)


def test_empty_responses_are_unmeasured(runtime, grid_env, tmp_path, monkeypatch):
    data = Dataset.load(grid_env["base"] / "mgsm.json")
    p = plan(runtime, tmp_path, "weak", 1)
    monkeypatch.setattr(runtime, "sample", lambda *a, **kw: [{"response_ids": [], "truncated": True} for _ in range(4)])
    Unit(runtime, data, p, tmp_path / "empty").run()
    row, = read_jsonl(tmp_path / "empty" / "updates.jsonl")
    assert row["kl_mean"] is row["teacher_kl"] is row["reference_kl"] is None
    assert row["teacher_tokens"] == row["teacher_input_tokens"] == 0
    assert row["reference_tokens"] == row["reference_input_tokens"] == 0


def test_reference_failure_restores_adapter_and_mode(runtime, monkeypatch):
    reference = lora.adapter_state(runtime.student)
    runtime.reset_adapter()
    runtime.student.train()
    current = runtime.policy_hash()

    def fail(network, prompt, ids):
        assert runtime.policy_hash() != current and not network.training
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(runtime, "sequence_logprob", fail)
    with pytest.raises(RuntimeError, match="scoring failed"):
        reference_logprobs(runtime, reference, [3], [{"response_ids": [1, 2]}])
    assert runtime.policy_hash() == current and runtime.student.training
