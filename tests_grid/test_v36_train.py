"""CPU checks of OPD-v36 measurements and the exact-token ablation."""
import json

import numpy as np
import pytest
import torch

from conftest import StubIdentifier
from opdgrid.data import Dataset
from opdgrid.runtime import Runtime
from opdgrid.train import Unit, save_adapter
from opdgrid.util import read_jsonl
from opdgrid.v36_train import Step, gradient_sketch, loss_positions


def test_balance_and_distinct_midpoints():
    lengths = [1, 14, 49, 512]
    picked = loss_positions(lengths, 64)
    assert list(map(len, picked)) == [1, 14, 25, 24]
    for n, indices in zip(lengths, picked):
        assert indices == sorted(set(indices)) and 0 <= indices[0] <= indices[-1] < n
    assert loss_positions([32] * 4, 64) == [list(range(1, 32, 2))] * 4
    assert loss_positions(lengths, 0) == [list(range(n)) for n in lengths]
    for invalid in (True, -1, 64., 65):
        with pytest.raises(ValueError, match="budget"):
            loss_positions(lengths, invalid)
    with pytest.raises(ValueError, match="nonempty"):
        loss_positions([0, 32, 32, 32], 64)


def test_language_fields_and_token_gradient():
    class Identifier:
        def predict(self, text):
            return "es" if text.startswith("Tres") else "en"

    samples = [{"response_ids": [1] * 32, "text": text, "score": {"r": r}} for text, r in
               [("Tres. #### 3", 1.), ("Three. #### 3", 0.), ("2+1=3 #### Three", None), ("Tres. Two.", 5/9)]]
    probe = Step({"tokens": 64}, samples, "mgsm-es", Identifier(), "rkl_sample")
    p = torch.arange(128, dtype=torch.float32, requires_grad=True)
    for i, x in enumerate(p.view(4, 32)):
        (probe.loss(i, x, x.detach()) / 4).backward()
    assert torch.equal(p.grad[::2], torch.zeros(64))
    assert torch.equal(p.grad[1::2], torch.full((64,), 1 / 64))
    row = probe.finish({"test": p})
    assert row["no_letters"] == [0, 0, 1, 0]
    assert row["target_lid_r"] == [1., 0., None, 5/9]
    assert row["english_r"] == [0., 1., None, 4/9]
    assert row["loss_tokens"] == 64 and row["loss_tokens_per_response"] == [16] * 4
    assert row["loss_kl"] == 64 and row["teacher_logprob_gap"] == -64
    json.dumps(row, allow_nan=False)


def test_projection_reproducible_without_changing_rng_or_grads():
    a = torch.nn.Parameter(torch.zeros(11))
    b = torch.nn.Parameter(torch.zeros(2**18 + 1))
    b.grad = torch.ones_like(b)
    torch_state, numpy_state = torch.get_rng_state(), np.random.get_state()
    expected = gradient_sketch({"b": b, "a": a})
    assert len(expected["gradient_sketch"]) == 4096 and any(expected["gradient_sketch"])
    assert torch.equal(torch.get_rng_state(), torch_state)
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert a.grad is None and b.grad.eq(1).all()
    a.grad = torch.zeros_like(a)
    assert gradient_sketch({"a": a, "b": b}) == expected
    b.grad.neg_()
    assert gradient_sketch({"a": a, "b": b})["gradient_sketch"] == [-v for v in expected["gradient_sketch"]]
    assert gradient_sketch({"a": a, "c": b})["gradient_layout"] != expected["gradient_layout"]
    b.grad[0] = float("nan")
    with pytest.raises(RuntimeError, match="nonfinite"):
        gradient_sketch({"a": a, "b": b})


@pytest.fixture
def tiny(grid_env, tmp_path):
    models = grid_env["models"]
    settings = {"device": "cpu", "lora": {"rank": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
                "vocab_chunk": 8, "max_context": 1024}
    rt = Runtime({"student": models["Qwen3-0.6B"], "teacher": models["Qwen3-1.7B"]}, settings, adapter_seed=1)
    data = Dataset.load(grid_env["base"] / "mgsm.json")
    adapter = tmp_path / "start.pt"
    plan = {"kind": "opd", "objective": "rkl_sample", "seed": 11, "lr": .003, "clip": 1.e-7,
            "rollout": {"samples": 4, "max_new": 8}, "start": {"adapter": str(adapter),
            "sha256": save_adapter(adapter, rt)}, "record_cost": True, "snapshot_every": 1,
            "checkpoint_every": 1, "steps": [{"item": f"train:{i}", "unit": "mgsm-en"} for i in range(2)]}
    return rt, data, plan


def test_full_loss_keeps_original_policy_and_records_preclip_gradient(tiny, tmp_path, monkeypatch):
    rt, data, plan = tiny
    original = Unit(rt, data, plan, tmp_path / "plain", identifier=StubIdentifier()).run()
    for step in plan["steps"]:
        step["v36"] = {"tokens": 0}
    observed = []
    clip = torch.nn.utils.clip_grad_norm_

    def capture(params, limit):
        observed.append(gradient_sketch(rt.parameters()))
        return clip(params, limit)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", capture)
    measured = Unit(rt, data, plan, tmp_path / "measured", identifier=StubIdentifier()).run()
    assert measured["final_policy_hash"] == original["final_policy_hash"]
    assert measured["records"] == original["records"]
    a, b = (read_jsonl(tmp_path / k / "updates.jsonl") for k in ("plain", "measured"))
    for old, row, projection in zip(a, b, observed, strict=True):
        assert "gradient_sketch" not in old
        assert all(row[k] == v for k, v in old.items() if k != "seconds")
        assert row["gradient_norm"] > plan["clip"] and row["gradient_sketch"] == projection["gradient_sketch"]
        assert row["loss_tokens_per_response"] == row["response_tokens"]
        assert row["loss_kl"] == row["kl_mean"]
        assert row["english_r"] == row["target_lid_r"] == row["r"]


def test_short_rollouts_fail_before_any_update(tiny, tmp_path):
    rt, data, plan = tiny
    plan["steps"][0]["v36"] = {"tokens": 64}
    before = rt.policy_hash()
    with pytest.raises(ValueError, match="need 64 distinct loss tokens"):
        Unit(rt, data, plan, tmp_path / "short", identifier=StubIdentifier()).run()
    assert rt.policy_hash() == before and not (tmp_path / "short" / "COMPLETE.json").exists()


def test_matched_loss_restarts_with_the_same_projection(tiny, tmp_path, monkeypatch):
    rt, data, plan = tiny
    plan["rollout"]["max_new"] = 32
    for step in plan["steps"]:
        step["v36"] = {"tokens": 64}
    # Replay fixed student token sequences through the real teacher, student and optimizer.
    def sample(*args, **kwargs):
        return [{"response_ids": [8, 11, 12, 9] * n, "truncated": False} for n in (2, 5, 6, 7)]

    monkeypatch.setattr(rt, "sample", sample)
    original = Unit(rt, data, plan, tmp_path / "original", identifier=StubIdentifier()).run()
    out = tmp_path / "resume"
    interrupted = Unit(rt, data, plan, out, identifier=StubIdentifier())
    save = interrupted._checkpoint

    def stop(optimizer, step):
        save(optimizer, step)
        raise InterruptedError

    monkeypatch.setattr(interrupted, "_checkpoint", stop)
    with pytest.raises(InterruptedError):
        interrupted.run()
    rt.reset_adapter()
    resumed = Unit(rt, data, plan, out, identifier=StubIdentifier()).run()
    assert original["final_policy_hash"] == resumed["final_policy_hash"]
    for a, b in zip(read_jsonl(tmp_path / "original" / "updates.jsonl"), read_jsonl(out / "updates.jsonl"), strict=True):
        assert a["loss_tokens"] == 64 and a["loss_tokens_per_response"] == [8, 19, 19, 18]
        assert all(b[k] == v for k, v in a.items() if k != "seconds")
