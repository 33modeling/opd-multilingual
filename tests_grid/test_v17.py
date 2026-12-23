"""Independent CPU checks for the optional order, language and length controls."""
from collections import Counter
from itertools import product
import json

import pytest
import torch

from opdgrid import grid, train, v17, v17_report
from opdgrid.records import response_rows, write_rows

CONFIG = ",".join(f"configs/v{x}.json" for x in range(4, 18))


def group(bits):
    return [dict(response_ids=range(512 if e else 513), truncated=False,
                 score=dict(strict=c, language_match=l, lenient=c, r=float(l), c=1-l, format=1))
            for c, l, e in bits]


def test_all_binary_groups():
    # Every assignment of correct / language / early to four responses, including singletons.
    counts = Counter()
    for bits in product(list(product([0, 1], repeat=3)), repeat=4):
        samples = group(bits)
        a, parts = v17.components(samples, "matched-time")
        assert torch.isfinite(a).all() and abs(a.sum().item()) < 2e-6
        for lang in [0, 1]:
            assert abs(sum(x for x, b in zip(parts["timing_adv"], bits) if b[1] == lang)) < 1e-6
        mixed = len({t[0] for t in bits}) == 2
        pooled, other = v17.components(samples, "pooled-time")
        papo, _ = v17.components(samples, "papo-lang")
        eligible = all(len({b[k] for b in bits if b[0]}) == 2 for k in (1, 2))
        assert eligible == (not torch.allclose(a, pooled))
        mass = sum(t for t, b in zip(other["timing_adv"], bits) if b[1])
        counts.update(mixed=mixed, eligible=eligible, positive=mass > 1e-6, negative=mass < -1e-6,
                      papo_flip=mixed and any(t < 0 for t, b in zip(papo.tolist(), bits) if b[0]))
        for i, (c, _, _) in enumerate(bits):
            if not c:
                assert a[i].item() == parts["outcome_adv"][i]
            if mixed:
                assert bool(a[i] > 0) == bool(c)
                assert bool(pooled[i] > 0) == bool(c)
    assert counts == Counter(mixed=3584, eligible=1156, positive=566, negative=566, papo_flip=768)


def test_counterexample_and_ties():
    samples = group([(1, 1, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)])
    a, x = v17.components(samples, "matched-time")
    _, y = v17.components(samples, "pooled-time")
    assert y["timing_adv"][2] > 0 and not any(x["timing_adv"])
    assert a[0] == a[1] and a[0] > a[2] > 0 > a[3]
    for progress, high in [(0, 1.2), (0.5, 2.), (1, 3.)]:
        _, schedule = v17.components(samples, "adaptive-lang", progress)
        assert schedule["scaled_scores"] == pytest.approx([high, high, 1, 0])
    b, _ = v17.components(samples, "papo-lang")
    assert b[2] < 0
    samples[0]["response_ids"] = range(512)
    _, z = v17.components(samples, "matched-time")
    assert z["timing_adv"][0] > 0 > z["timing_adv"][1]
    samples[0]["truncated"] = True
    assert not any(v17.components(samples, "matched-time")[1]["timing_adv"])
    with pytest.raises(ValueError):
        v17.components(samples[:3], "matched-time")


def test_real_update_and_dynamic_sampling():
    # All samples correct, so the base gradient vanishes, but timing can still supply a gradient.
    from types import SimpleNamespace
    model = torch.nn.Linear(1, 1, bias=False)
    rt = SimpleNamespace(student=model, parameters=lambda: dict(model.named_parameters()),
                         student_logprob_and_kl=lambda prompt, ids: (model.weight * len(ids), None))
    u = object.__new__(train.Unit)
    u.plan = {"reward": "matched-time", "rollout": {"samples": 4}}
    u.runtime = rt
    u.rollouts = lambda spec: (None, None, group([(1, 1, 0)] * 3 + [(1, 1, int(spec["item"] == "b"))]))
    old = model.weight.item()
    row = u.rl_step(torch.optim.SGD(model.parameters(), lr=0.1),
                    {"unit": "mgsm-bn", "candidates": ["a", "b"], "item": "a"}, 8)
    assert row["item"] == "b" and row["responses"] == 8
    assert row["zero_advantage"] == 0 and row["timing_adv"][3] > 0
    assert model.weight.item() != old
    assert row["tries"][0]["language_ok"] == [1] * 4
    json.dumps(row, allow_nan=False)
    d = v17_report.diagnostic([row], "matched-time", 8)
    assert d["no_contrast"] and d["active"] == 1 and d["attempts"] == 2 and d["timing_active"] == 1
    assert d["tokens"] == 513 * 7 + 512
    with pytest.raises(ValueError, match="budget"):
        v17_report.diagnostic([row], "matched-time")
    u.plan.update(reward="adaptive-lang", rollout_budget=512)
    u.rollouts = lambda spec: (None, None, group([(1, 1, 0)] * 3 + [(1, 0, 1)]))
    row = u.rl_step(torch.optim.SGD(model.parameters(), lr=0.1), {"unit": "mgsm-bn", "item": "a"}, 4)
    assert row["language_weight"] == 2 and not row["tries"][0]["zero_advantage"]
    assert row["progress"] == 1 and row["advantages"][3] < 0


def test_size_plan_and_guard(tmp_path):
    cfg = grid.load_config(CONFIG, {"paths": {"runs": str(tmp_path)}})
    ctx = grid.Context(cfg)
    old = grid.build_queue(grid.Context({k: v for k, v in cfg.items() if k != "v17"}))
    queue = grid.build_queue(ctx)
    assert queue[:len(old)] == old
    extra, points = v17.experiment(ctx, old)
    assert len(points) == len(set(points.values())) == 832
    assert extra == queue[len(old):]
    assert Counter(t["block"] for t in extra) == {"v17-rl": 400, "v17-eval": 736, "v17-sft": 16}
    seen = {t["id"] for t in old}
    for t in extra:
        assert t["id"] not in seen and set(t["deps"]) <= seen
        seen.add(t["id"])
    assert not v17_report.analyze(ctx).get("tests")
    adapter = tmp_path / "weights"
    adapter.touch()
    ctx.complete = lambda name: {"adapter": str(adapter), "adapter_sha256": "0"*64}
    ctx.stage2_order = lambda seed, unit: list(range(128))
    t = next(t for t in extra if t["id"].startswith("v17/matched-time/") and t["kind"] == "train")
    p = grid.build_plan(ctx, t)
    assert p["reward"] == "matched-time" and p["rollout"]["max_new"] == 2048
    assert p["rollout_budget"] == 512 and p["steps"][0]["cycle"] == 1
    assert "T-def+rkl_sample" in p["start"]["task"]
    for bad in ({"unit": "mgsm-de"}, {"rollout_samples": 8}, {"rollout_max_new": 512}):
        with pytest.raises(ValueError, match="v17"):
            grid.build_plan(ctx, dict(t, params={**t["params"], **bad}))
    # the v17 runs sit on the cells of the v16 confirmation and are added after it: the v16 analysis and the
    # v3 run records read the queue without them
    from opdgrid import analysis, v16
    plain = grid.Context(grid.load_config(CONFIG, {"paths": {"runs": str(tmp_path / "other")}}))
    assert v16.confirm_plan(plain)["cells"]
    trained = {t["id"] for t in extra if t["kind"] == "train"}
    record = {"updates": 128, "responses": 512, "records": {"rollout_truncation_rate": .9}}
    plain.complete = lambda name: record if name in trained else None
    assert trained and analysis.run_records(plain) == {}
    cfg["v17"]["seeds"].append(581)
    with pytest.raises(ValueError, match="repeated"):
        grid.build_queue(ctx)


def panel():
    texts = ["সঠিক উত্তর\n#### 18", "Answer\n#### 18", "ভুল\n#### 17", "#### 18"]
    return [row for subset in ("mgsm", "msvamp") for row in response_rows(
        texts, [{"set": subset, "id": "x", "unit": "mgsm-bn", "gold": "18"}] * 4,
        response_ids=[[1, 2]]*4, truncated=[False]*4, extras=[{"sample": j} for j in range(4)])]


def test_joint_uses_actual_responses():
    rows = panel()
    _, m = v17_report.summarize(rows, "mgsm-bn", 768, items=1)
    assert m["joint"] == m["strict_joint"] == 25 and m["acc"] == 75
    assert m["match"] == 50 and m["missing"] == 25
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], tokens=769)] + rows[1:]):
        with pytest.raises(ValueError):
            v17_report.summarize(bad, "mgsm-bn", 768, items=1)


def test_measure_guard_and_comparisons(tmp_path):
    ctx = grid.Context(grid.load_config(CONFIG, {"paths": {"runs": str(tmp_path)}}))
    ctx.complete = lambda _: {"final_policy_hash": "same"}
    folder = tmp_path / "grid" / "e"
    folder.mkdir(parents=True)
    meta = {"unit": "mgsm-bn", "task": "e", "adapter_task": "a", "policy_hash": "same", "samples": 4,
            "eval_seed": ctx.cfg["eval"]["eval_seed"], "max_new_tokens": 768}
    (folder / "eval.json").write_text(json.dumps(meta))
    rows = panel()
    write_rows(folder / "eval.rows.jsonl.gz", [dict(r, id=i) for i in range(250) for r in rows])
    key = ("s", 0, "mgsm-bn", "plain", "mgsm-bn", 768)
    args = (ctx, {key: "e"}, {"e": {"params": {"adapter": "a"}}})
    assert v17_report.measure(*args)[0][key]["joint"] == 25
    (folder / "eval.json").write_text(json.dumps(dict(meta, policy_hash="stale")))
    with pytest.raises(ValueError, match="unmatched"):
        v17_report.measure(*args)
    tasks = [t for t in grid.build_queue(ctx) if not t["block"].startswith("v17-")]
    _, addresses = v17.experiment(ctx, tasks)
    vals = {k: dict.fromkeys(["acc", "match", "strict_joint", "joint", "truncated"],
                             50 + int(k[3] == "matched-time")) for k in addresses}
    tests = v17_report.contrasts(ctx.cfg, vals)
    assert {k: len(t) for k, t in tests.items()} == {"main": 54, "direct": 6, "order": 3, "warmup": 6, "long": 6, "transfer": 9}
    assert tests["main"]["mgsm-bn/pooled-time/acc"]["mean"] == 1
    assert tests["main"]["mgsm-bn/pooled-time/acc"]["n"] == 8
    assert tests["order"]["short-minus-long/acc"]["holm"] == 1
    json.dumps(tests, allow_nan=False)


def test_credit_diagnostic():
    samples = group([(1, 1, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)])
    for key in ("matched-time", "pooled-time"):
        _, parts = v17.components(samples, key)
        attempt = dict(**parts, **train.Unit._common(samples), strict_rewards=[1, 1, 1, 0])
        row = dict(reward=key, responses=4, tries=[attempt], zero_advantage=0)
        d = v17_report.diagnostic([row], key, 4)
        assert d["eligible_rate"] == 1 and d["strict"] == 3
        if key == "pooled-time":
            assert d["language_credit"] < 0
            with pytest.raises(ValueError, match="leaked"):
                v17_report.diagnostic([dict(row, reward="matched-time")], "matched-time", 4)
        else:
            assert d["abs_language_credit"] == 0


def test_order_stage_only_reuses_existing_adapters(tmp_path):
    cfg = grid.load_config(CONFIG + ",configs/v17-order.json", {"paths": {"runs": str(tmp_path)}})
    ctx = grid.Context(cfg)
    tasks = grid.build_queue(ctx)
    extra = [t for t in tasks if t["block"].startswith("v17-")]
    assert len(extra) == 32 and all(t["kind"] == "eval" and t["params"]["max_new"] == 2048 for t in extra)
    full = grid.build_queue(grid.Context(grid.load_config(CONFIG, {"paths": {"runs": str(tmp_path)}})))
    assert [t for t in full if t["id"] in {e["id"] for e in extra}] == extra
    blank = v17_report.analyze(ctx)
    assert blank["stage"] == "order" and len(blank["missing"]) == 64 and "tests" not in blank
    _, keys = v17.experiment(ctx, [t for t in tasks if not t["block"].startswith("v17-")])
    values = {key: dict.fromkeys(["acc", "strict_joint", "truncated"], int(key[3] == "or" and key[-1] == 768))
              for key in keys}
    result = v17_report.contrasts(cfg, values)
    assert list(result) == ["order"] and result["order"]["short-minus-long/acc"]["mean"] == 1
    values.pop(next(iter(values)))
    with pytest.raises(ValueError, match="missing paired"):
        v17_report.contrasts(cfg, values)


def test_policy_updates_on_tiny_qwen(grid_env):
    """Exercise the real LoRA loss with a fixed off-line minibatch, independent of generation luck."""
    from opdgrid.runtime import Runtime
    rt = Runtime({"student": grid_env["models"]["Qwen3-1.7B"], "teacher": None},
                 {"device": "cpu", "dtype": "float32", "vocab_chunk": 128, "max_context": 768,
                  "lora": {"targets": ["q_proj", "v_proj"], "rank": 4, "alpha": 8}},
                 adapter_seed=123, load_teacher=False)
    unit = object.__new__(train.Unit)
    unit.runtime = rt
    responses = group([(1, 1, 0), (1, 1, 1), (1, 0, 1), (0, 1, 1)])
    for i, s in enumerate(responses):
        s["response_ids"] = [7 + i] * len(s["response_ids"])
    unit.rollouts = lambda spec: (None, [3, 4, 5], responses)
    for key in v17.ARMS.values():
        rt.reset_adapter(seed=123)
        original = rt.policy_hash()
        unit.plan = {"reward": key, "rollout": {"samples": 4}, "rollout_budget": 512}
        out = unit.rl_step(rt.optimizer(1e-4), {"unit": "mgsm-bn", "item": "x"}, 512)
        assert out["gradient_norm"] > 0 and rt.policy_hash() != original
        assert out["responses"] == 4 and not out["zero_advantage"]
        json.dumps(out, allow_nan=False)


def test_order_stage_in_run_script_and_report(tmp_path, capsys):
    """The order stage as the user runs it: its config line, the v17 command on an empty tree, and a complete table."""
    from opdgrid import cli
    from opdgrid.status import BLOCK_LABEL, SOLO_BLOCKS
    from opdgrid.util import sha256_file
    text = open("scripts/grid/run.sh").read()
    assert "CONFIG=$CONFIG,configs/v17.json,configs/v17-order.json" in text
    reg = json.load(open("configs/prereg-v17-order.json"))
    for name, digest in reg["sha256"].items():
        assert sha256_file(name) == digest, name
    over = tmp_path / "runs.json"
    over.write_text(json.dumps({"paths": {"runs": str(tmp_path / "runs")}}))
    files = f"{CONFIG},configs/v17-order.json,{over}"
    ctx = grid.Context(grid.load_config(files))
    added = [t for t in grid.build_queue(ctx) if t["block"].startswith("v17")]
    assert sorted(t["id"] for t in added) == reg["tasks"] and {t["gpus"] for t in added} == {1}
    assert {t["block"] for t in added} <= set(BLOCK_LABEL) & set(SOLO_BLOCKS)   # own line on the short screen
    cli.main(["--config", files, "v17"])
    out = capsys.readouterr().out
    assert "evaluations 0 of 64, status incomplete" in out and "tests wait for 64" in out
    _, keys = v17.experiment(ctx, [t for t in grid.build_queue(ctx) if not t["block"].startswith("v17")])
    names = ["acc", "strict_joint", "truncated", "match"]
    vals = {k: dict.fromkeys(names, 50. + (k[1] % 7 + 9) * (k[3] == "or" and k[-1] == 768)) for k in keys}
    result = {"stage": "order", "expected": 64, "available": 64, "status": "complete", "missing": [],
              "cells": [{"arm": k[3], "cap": k[-1], **v} for k, v in vals.items()],
              "tests": v17_report.contrasts(ctx.cfg, vals)}
    shown = v17_report.report(result)
    assert shown.count("changes with the limit") == 3 and "cells 16/16" in shown
    flat = {k: dict.fromkeys(names, 50.) for k in keys}
    assert v17_report.report(dict(result, tests=v17_report.contrasts(ctx.cfg, flat))).count("no change shown") == 3
