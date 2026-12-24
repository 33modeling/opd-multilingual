from itertools import product

import pytest
import torch

from opdgrid import train, v18, v18_run
from opdgrid.util import L10, read_json, sha256_file, read_jsonl
from opdgrid.data import Dataset


def test_projection_independent_oracle():
    torch.manual_seed(83)
    z = torch.randn(23, 7, dtype=torch.double, requires_grad=True)
    tokens = torch.arange(23) % 7
    labels = torch.tensor([2, 2, 0, 1, 1, -1, -1])
    for a in (0., 1.2, -0.8):
        raw = a * z.log_softmax(1).gather(1, tokens[:, None]).flatten()
        odds = z[:, :2].logsumexp(1) - z[:, 2:5].logsumexp(1)
        g, = torch.autograd.grad(raw.sum(), z)
        d, = torch.autograd.grad(odds.sum(), z)
        out, stats = v18.objective(z, tokens, a, labels, 2, True)
        projected, = torch.autograd.grad(out.sum(), z)
        eligible = tokens < 5
        harmful = ((g*d).sum(1) < 0) & eligible
        assert torch.allclose(out, raw)
        assert torch.allclose(projected[~harmful], g[~harmful])
        assert ((projected*d).sum(1)[eligible] >= -1e-10).all()
        assert torch.allclose((projected*g).sum(1), projected.square().sum(1))
        assert abs(stats[-1]) < 1e-10
        assert stats[3] == harmful.sum()
        control, _ = v18.objective(z, tokens, a, labels, 2, False)
        assert torch.allclose(torch.autograd.grad(control.sum(), z)[0], g)


def test_controls():
    for group in product(product(range(2), repeat=2), repeat=4):
        samples = [{"score": {"strict": c, "language_match": l}, "truncated": False, "response_ids": [2]}
                   for c, l in group]
        spec = {"unit": "mgsm-fr", "item": "x"}
        answers = {arm: v18.signals(samples, arm, 7, spec) for arm in v18.ARMS}
        for arm in ("project", "shuffle"):
            assert answers[arm][0] == answers["strict"][0]
            assert torch.equal(answers[arm][-1], answers["strict"][-1])
        assert answers["gate"][0] == [c*l for c, l in group]
        for lang in (0, 1):
            assert abs(sum(x for x, (_, l) in zip(answers["within"][-1], group) if l == lang)) < 1e-6
        assert torch.equal(answers["papo"][-1], v18.v17.components(samples, "papo-lang")[0])


def test_balanced_training_split(tmp_path):
    cfg = read_json("configs/grid.json")
    data = Dataset.load(cfg["paths"]["mgsm_data"], splits=cfg["splits"])
    plan = v18_run.schedule(data, 781, 100)
    assert v18_run.schedule(data, 781, 10) == plan[:10]
    assert len({x["item"] for x in plan}) == 100
    for k in range(0, 100, 10):
        assert {x["unit"][5:] for x in plan[k:k+10]} == set(L10)
    for x in plan:
        assert x["item"] in data.splits(781, x["unit"])["U"]
    with pytest.raises(ValueError):
        v18_run.schedule(data, 781, 11)
    p = tmp_path / "identity.json"
    v18_run.immutable(p, {"seed": 1})
    with pytest.raises(ValueError):
        v18_run.immutable(p, {"seed": 2})


def test_vocab_shuffle():
    words = {l: [i, i+12] for i, l in enumerate(L10)}
    v, w = [v18.cue_vector(words, 32, 781, b) for b in (False, True)]
    assert not torch.equal(v, w)
    assert torch.equal(v.sort().values, w.sort().values)
    assert torch.equal(v == -1, w == -1)
    words["en"].append(1)
    with pytest.raises(ValueError):
        v18.cue_vector(words, 32, 781)


def test_tiny_actual_optimizer_and_interval(grid_env, tmp_path):
    from opdgrid.runtime import Runtime
    rt = Runtime({"student": grid_env["models"]["Qwen3-1.7B"]},
                 {"device": "cpu", "dtype": "float32", "vocab_chunk": 2, "max_context": 128,
                  "lora": {"targets": ["q_proj", "v_proj"], "rank": 4, "alpha": 8}},
                 adapter_seed=123, load_teacher=False)
    labels = torch.full((rt._head(rt.student)[0].shape[0],), -1)
    labels[7:11] = torch.tensor([1, 2, 1, 2])
    samples = [{"score": {"strict": int(i < 2), "language_match": i % 2, "c": 1-i%2,
                          "format": 1, "lenient": int(i < 2)},
                "response_ids": [7+i, 3, 4], "truncated": False} for i in range(4)]
    for arm in v18.ARMS:
        path = tmp_path / arm
        n = 26 if arm == "project" else 1
        plan = dict(arm=arm, kind="rl", seed=1, adapter_seed=123, checkpoint_every=1,
                    snapshot_every=25, lr=1e-4, rollout_budget=4*n, rollout={"samples": 4},
                    steps=[dict(unit="mgsm-es", item=str(i)) for i in range(n)])
        unit = v18.MultilingualUnit(rt, None, plan, path, labels=labels)
        unit.rollouts = lambda spec: (None, [3, 4, 5], samples)
        result = unit.run()
        assert result["updates"] == n
        assert result["final_policy_hash"] != result["start_policy_hash"]
        rows = read_jsonl(path / "updates.jsonl")
        assert len(rows) == n and rows[0]["strict_rewards"] == [1, 1, 0, 0]
        if n == 26:
            assert result["update_snapshots"]["25"]["adapter_sha256"] == sha256_file(path / "adapter@u25.pt")
            assert rows[0]["corrected"] and rows[0]["harm_after"] < 1e-5
            assert unit.run() == result


def test_selection_before_query():
    from opdgrid import v18_teacher as teacher
    spec = dict(unit="mgsm-sw", item="train:0")
    assert teacher.select("mismatch", [None, .5, .499, 0], 1, spec) == [2, 3]
    assert teacher.select("mismatch", [1, 1, 1, 1], 1, spec) == []
    assert teacher.query(None, None, None, [], False) == ({}, 0, 0.)
    assert len(teacher.select("random", [None, .5, .2, 1], 1, spec, 2)) == 2
    for flags in product((None, 0., .5, 1.), repeat=4):
        assert teacher.select("mismatch", flags, 1, spec) == [i for i, x in enumerate(flags) if x == 0.]
    with pytest.raises(ValueError):
        teacher.select("mismatch", [float("nan")]*4, 1, spec)


def test_sampled_opd_gradient():
    from opdgrid.v18_teacher import _term
    h = torch.randn(6, 4, requires_grad=True)
    w, tokens, q = torch.randn(7, 4), torch.arange(6), torch.randn(6)
    labels = torch.tensor([1, 1, 2, 3, 2, -1, -1])
    for a in (0., .9, -.3):
        logp = (h @ w.T).log_softmax(-1).gather(1, tokens[:, None]).flatten()
        ref = (a + q - logp.detach()) * logp
        value, _, delta = _term(h, w, None, tokens, q, a, labels, 2, False)
        assert torch.allclose(delta, q - logp.detach())
        assert torch.allclose(torch.autograd.grad(value.sum(), h)[0],
                              torch.autograd.grad(ref.sum(), h)[0], atol=2e-6)


def test_target_is_teacher_even_when_not_question():
    from opdgrid import v18_lid as lid

    class Fixed:
        def predict(self, text):
            return "fr" if text.startswith("Donc") else "en"

    group = [{"text": text} for text in ("Donc il y en a deux.", "Thus two.", "#### 2", "Donc deux.")]
    chosen, r = lid.classify("teacher-ratio", group, "en", "fr", Fixed(), None)
    assert chosen == [1] and r == [1, 0, None, 1]
    assert lid.classify("teacher-ratio", group, "en", None, Fixed(), None)[0] == []


def test_learnt_gate_not_math_condition(monkeypatch):
    from opdgrid import v18_lid as lid
    monkeypatch.setattr(lid, "decide", lambda _, text, ref, model: float(text != ref))
    group = [dict(text=t, score={"strict": int(i%2)}) for i, t in enumerate(["es", "es", "fr", "fr"])]
    for arm, chosen in (("teacher-decision", [0, 1]), ("question-decision", [2, 3])):
        assert lid.classify(arm, group, "es", "fr", None, {"cutoff": .2})[0] == chosen
