"""Design v15 (domain teacher): queue placement and counts, plans (teacher RLVR from the base model, OPD from the
domain teacher, RLVR stopped at summed GPU-seconds), the teacher adapter in the runtime, and the registered analysis
on synthetic records. CPU only; nothing is downloaded."""
from __future__ import annotations

import json

import pytest

from test_grid import V14_CONFIGS

V15_CONFIGS = V14_CONFIGS + ",configs/v15.json"
V15_BLOCKS = {"v15-seed-setup": 88, "v15-setup": 48, "v15-teacher-rl": 24, "v15-teacher": 24, "v15-rkl": 96,
              "v15-rkld": 96, "v15-rlgd": 96, "v15-rlgt": 96, "v15-decode": 432, "v15-contam": 6, "v15-q-setup": 136,
              "v15-reward": 96, "v15-tune-select": 444, "v15-tune": 264, "v15-family-setup": 96, "v15-family": 64,
              "v15-long": 64, "v15-long-curve": 32}


def _ctx(tmp_path, configs=V15_CONFIGS, extra=None):
    from opdgrid.grid import Context, load_config
    return Context(load_config(configs, {"paths": {"runs": str(tmp_path / "r")}, **(extra or {})}), root=".")


def test_v15_leaves_the_v3_to_v14_queue_unchanged_and_runs_after_v14_before_v11(tmp_path):
    from opdgrid.grid import build_plan, build_queue
    old_ctx, new_ctx = _ctx(tmp_path, V14_CONFIGS), _ctx(tmp_path)
    old, tasks = build_queue(old_ctx), build_queue(new_ctx)
    rest = [t for t in tasks if not t["block"].startswith("v15")]
    assert json.dumps(rest, sort_keys=True) == json.dumps(old, sort_keys=True)
    where = [i for i, t in enumerate(tasks) if t["block"].startswith("v15")]
    assert where == list(range(where[0], where[-1] + 1)) and len(where) == len(tasks) - len(old)
    assert tasks[where[0] - 1]["block"].startswith("v14") and tasks[where[-1] + 1]["block"].startswith("v11")
    without = build_queue(_ctx(tmp_path, extra={"v15": None}))
    assert json.dumps(without, sort_keys=True) == json.dumps(old, sort_keys=True)
    by_old, by_new = {t["id"]: t for t in old}, {t["id"]: t for t in tasks}
    fake = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64}  # noqa: E731
    old_ctx.complete = new_ctx.complete = fake
    for id in ("rl/0.6b/mgsm-bn/s87", "opd/1.7b/30b-a3b/T-def+rkl_sample/gsm8k/s127", "rl/4b/mgsm-th/s501"):
        assert by_old[id] == by_new[id]
        assert json.dumps(build_plan(old_ctx, by_old[id]), sort_keys=True) == \
            json.dumps(build_plan(new_ctx, by_new[id]), sort_keys=True)
    # the v15 seeds are new: no earlier design has a handoff at them
    old_seeds = {int(t["id"].split("/s")[-1]) for t in old if t["id"].startswith("handoff/")}
    assert not old_seeds & set(new_ctx.cfg["v15"]["seeds"])


def test_v15_registered_queue_counts_ids_dependencies_and_plans(tmp_path):
    from opdgrid.grid import PAIR, build_plan, build_queue
    ctx = _ctx(tmp_path)
    tasks = build_queue(ctx)
    ids = {t["id"]: t for t in tasks}
    counts = {}
    for t in tasks:
        if t["block"].startswith("v15"):
            counts[t["block"]] = counts.get(t["block"], 0) + 1
    assert counts == V15_BLOCKS
    trl, dom = "rl+teacher/8b/algebra/s661", "opd/0.6b/8b/T-def+rkl_sample+dom/algebra/s661"
    base, rlgd, rlgt = "opd/0.6b/8b/T-def+rkl_sample/algebra/s661", "rl+gpudom/0.6b/algebra/s661", \
        "rl+gputot/0.6b/algebra/s661"
    assert ids[trl]["deps"] == [] and ids[trl]["params"]["from_base"] and ids[trl]["params"]["student"] == "Qwen/Qwen3-8B"
    assert ids["teacher/8b+dom/s661/T-def/algebra"]["deps"] == [trl]
    assert ids["teacher/8b+dom/s661/T-def/algebra"]["params"]["teacher_adapter"] == trl
    assert "teacher/8b/T-def/algebra" in ids and ids["teacher/8b/T-def/algebra"]["block"].startswith("v13")
    assert ids[dom]["deps"] == ["handoff/0.6b/s661", trl] and ids[dom]["params"]["teacher_adapter"] == trl
    assert ids[base]["deps"] == ["handoff/0.6b/s661"] and "teacher_adapter" not in ids[base]["params"]
    assert ids[rlgd]["deps"] == ["handoff/0.6b/s661", dom]
    assert ids[rlgt]["deps"] == ["handoff/0.6b/s661", dom, trl]
    assert ids[rlgt]["params"]["gpu_budget"]["max_updates"] == 2048
    assert ids["handoff/1.7b/s731"]["block"] == "v15-seed-setup"
    for t in tasks:
        if t["block"] in ("v15-teacher-rl", "v15-rkl", "v15-rkld", "v15-rlgd", "v15-rlgt") and t["kind"] == "train":
            assert t["params"]["snapshot_every"] == 25 and t["gpus"] == 1

    fake = {"handoff/0.6b/s661": {"adapter": "/h", "adapter_sha256": "1" * 64},
            trl: {"adapter": "/t", "adapter_sha256": "2" * 64}, dom: {"adapter": "/d", "adapter_sha256": "3" * 64}}
    real = ctx.complete
    ctx.complete = lambda id: fake.get(id) or real(id)
    plan = build_plan(ctx, ids[trl])
    assert plan["from_base"] and "start" not in plan and plan["student"] == "Qwen/Qwen3-8B" and plan["kind"] == "rl"
    plan = build_plan(ctx, ids[dom])
    assert plan["teacher_adapter"] == {"task": trl, "adapter": "/t", "sha256": "2" * 64}
    assert plan["objective"] == "rkl_sample" and plan["start"]["task"] == "handoff/0.6b/s661"
    assert "teacher_adapter" not in build_plan(ctx, ids[base])
    for id, secs in ((dom, 2.0), (trl, 3.0)):
        d = ctx.runs / PAIR / id
        d.mkdir(parents=True)
        (d / "updates.jsonl").write_text("".join(json.dumps({"step": i, "seconds": secs}) + "\n" for i in range(10)))
    plan = build_plan(ctx, ids[rlgt])
    b = plan["gpu_budget"]
    assert b["target_gpu_seconds"] == 50.0 and [x["source"] for x in b["sources"]] == [dom, trl]
    assert b["max_updates"] == 2048 and b["gpus"] == 1 and len(plan["steps"]) == 2048 and plan["rollout_budget"] is None
    b = build_plan(ctx, ids[rlgd])["gpu_budget"]
    assert b["target_gpu_seconds"] == 20.0 and b["max_updates"] == 512


def test_v15_runtime_attaches_the_teacher_adapter(grid_env):
    """The domain teacher is the base teacher plus the frozen adapter: logits change when the adapter is not zero,
    the student is untouched, and without teacher_frozen the teacher is the base model."""
    import torch
    from opdgrid import lora
    from opdgrid.runtime import Runtime
    from transformers import AutoModelForCausalLM
    m = grid_env["models"]
    settings = {"device": "cpu", "dtype": "float32", "cpu_dtype": "float32", "teacher_offload": False,
                "gradient_checkpointing": False, "vocab_chunk": 7, "max_context": 256, "local_files_only": True,
                "lora": {"targets": ["q_proj", "v_proj"], "rank": 4, "alpha": 8}}
    donor = AutoModelForCausalLM.from_pretrained(m["Qwen3-1.7B"], dtype=torch.float32, local_files_only=True)
    lora.inject(donor, targets=("q_proj", "v_proj"), rank=4, alpha=8, seed=3)
    with torch.no_grad():
        for n, p in lora.adapter_parameters(donor).items():
            if n.endswith("lora_B"):
                p.normal_(0, 0.5)
    state = lora.adapter_state(donor)
    models = {"student": m["Qwen3-0.6B"], "teacher": m["Qwen3-1.7B"]}
    plain = Runtime(models, settings, adapter_seed=0)
    dom = Runtime(models, settings, adapter_seed=0, teacher_frozen={"state": state, "rank": 4, "alpha": 8})
    ids = torch.tensor([[5, 6, 7, 8, 9]])
    with torch.no_grad():
        a, b = plain.teacher(ids).logits, dom.teacher(ids).logits
        sa, sb = plain.student(ids).logits, dom.student(ids).logits
    assert not torch.allclose(a, b) and torch.allclose(sa, sb)
    assert not any(p.requires_grad for p in dom.teacher.parameters())
    assert sum(isinstance(x, lora.FrozenLoRA) for x in dom.teacher.modules()) == len(state) // 2


def _write_eval(ctx, id, acc, strict, fmt, r=None):
    from opdgrid.grid import PAIR
    from opdgrid.util import write_json
    d = ctx.runs / PAIR / id
    d.mkdir(parents=True, exist_ok=True)
    rec = {"acc": acc / 100, "strict_acc": strict / 100, "combined": {"format": fmt / 100, "responses": 8}}
    if r is not None:
        rec["language"] = {"r": r / 100}
    write_json(d / "COMPLETE.json", rec)


def _synthetic(ctx, *, teacher_fmt=20., teacher_r=-20., student_fmt=8., student_r=-6., c1=3., c2=4.):
    from opdgrid.grid import tag, v15_runs, v15_teacher_eval_id
    V = ctx.cfg["v15"]
    T = V["teacher"]
    noise = lambda *k: ((hash(k) % 7) - 3) * 0.3  # noqa: E731  (deterministic within a run is enough)
    for u in ("mgsm-bn", "algebra", "mbpp"):
        lang = u == "mgsm-bn"
        _write_eval(ctx, v15_teacher_eval_id(T, u), 60, 50, 70, 90 if lang else None)
        for i, seed in enumerate(V["seeds"]):
            tf = teacher_fmt + (i - 3.5) * 2
            tr = teacher_r + (i - 3.5) * 2
            _write_eval(ctx, v15_teacher_eval_id(T, u, seed), 65, 60, 70 + tf, (90 + tr) if lang else None)
    for a in v15_runs(ctx.cfg):
        if a["arm"] == "teacher-rl":
            continue
        s, u, seed = a["student"], a["unit"], a["seed"]
        i = V["seeds"].index(seed)
        lang = u == "mgsm-bn"
        base = {"acc": 40., "strict": 30., "fmt": 60., "r": 95.}
        k = (tag(s), u, seed)
        if a["arm"] == "rkl":
            v = base
        elif a["arm"] == "rkld":
            v = {"acc": 42., "strict": 34., "fmt": 60. + student_fmt + (i - 3.5) * 1.0 + noise(*k),
                 "r": 95. + student_r + (i - 3.5) * 1.0 + noise(*k)}
        elif a["arm"] == "rlgd":
            v = dict(base, acc=42. - c1 + noise(*k, "d"))
        else:
            v = dict(base, acc=42. + c2 + noise(*k, "t"))
        _write_eval(ctx, f"{a['id']}/eval", v["acc"], v["strict"], v["fmt"], v["r"] if lang else None)


def test_v15_registered_tests_on_synthetic_records(tmp_path):
    from opdgrid.v15 import analyze, report
    ctx = _ctx(tmp_path)
    res = analyze(ctx)
    assert all(not F["complete"] for F in res["families"].values())
    assert res["tests"]["C1"]["verdict"].startswith("partial")
    _synthetic(ctx)
    res = analyze(ctx)
    T = res["tests"]
    assert res["families"]["transfer"]["complete"] and res["families"]["cost"]["complete"]
    assert T["T1"]["pairs"] == 16 and T["T1"]["clusters"] == 16 and T["T1"]["verdict"] == "supported"
    assert T["T2"]["teacher_sign"] == -1. and T["T2"]["verdict"] == "supported"
    assert T["T3"]["pairs"] == 48 and T["T3"]["mean"] > 0.5 and T["T3"]["verdict"] == "supported"
    assert T["C1"]["pairs"] == 48 and T["C1"]["verdict"] == "supported"
    assert T["C2"]["verdict"] == "supported"
    assert "family transfer" in report(res)


def test_v15_failed_manipulation_check_leaves_the_family(tmp_path):
    from opdgrid.v15 import analyze
    ctx = _ctx(tmp_path)
    _synthetic(ctx, teacher_fmt=1., c2=-4.)
    res = analyze(ctx)
    T = res["tests"]
    assert T["T1"]["verdict"].startswith("no verdict (manipulation check failed")
    assert res["families"]["transfer"]["live"] == ["T2", "T3"] and T["T1"]["p_holm"] is None
    assert T["T2"]["p_holm"] is not None and T["C2"]["verdict"] == "not supported"


def test_v15_status_lists_every_v15_block():
    from opdgrid import status
    names = {b for b, *_ in status.BLOCKS} if hasattr(status, "BLOCKS") else None
    text = open(status.__file__).read()
    for b in V15_BLOCKS:
        assert f'("{b}",' in text
    assert "v15-teacher" in status.SOLO_BLOCKS
    assert names is None or set(V15_BLOCKS) <= names


def v14_fingerprint(configs, runs, exclude=()):
    """Digest of the v3-v14 queue (ids, params, deps, order), every v3-v14 training plan (handoffs excluded, start
    adapters faked, the GPU-time stops of v10 and v14 built with their max_updates) and the v3-v13 registered analyses
    on synthetic records (test_grid.registration_fingerprint with the v14 tasks kept). The same function run on the code
    before v15 (171639e, configs v4-v14) gave configs/prereg-v15.json "v14_unchanged"."""
    from opdgrid import grid
    from test_grid import registration_fingerprint
    real = grid.v14_gpu_budget
    grid.v14_gpu_budget = lambda ctx, b: {**b, "target_gpu_seconds": 1.0, "stub": True}
    try:
        return registration_fingerprint(configs, runs, exclude=exclude,
                                        later=("v7", "v8", "v9", "v10", "v11", "v12", "v13"))
    finally:
        grid.v14_gpu_budget = real


def test_prereg_fingerprint_designs_3_to_14_unchanged_with_v15(tmp_path):
    reg = json.load(open("configs/prereg-v15.json"))["v14_unchanged"]["fingerprint"]
    assert v14_fingerprint(V15_CONFIGS, tmp_path / "a", exclude=("v15",)) == reg


def test_v15_additions_queue_order_ids_and_plans(tmp_path):
    """Additions B-E: evaluation-only blocks right after the domain-teacher blocks, training blocks after them;
    recommended-decoding evaluations of finished grid adapters; tuning runs with their own samples and lr, the
    choice read by the confirmation runs; random-reward RLVR; family RLVR stopped at its OPD run."""
    from opdgrid.grid import PAIR, build_plan, build_queue, run_config_select
    from opdgrid.util import write_json
    ctx = _ctx(tmp_path)
    tasks = build_queue(ctx)
    blocks = []
    for t in tasks:
        if t["block"].startswith("v15") and (not blocks or blocks[-1] != t["block"]):
            blocks.append(t["block"])
    first = {b: blocks.index(b) for b in dict.fromkeys(blocks)}
    assert first["v15-rlgt"] < first["v15-decode"] < first["v15-contam"] < first["v15-q-setup"] < first["v15-reward"] \
        < first["v15-tune-select"] < first["v15-family-setup"] < first["v15-long"]
    ids = {t["id"]: t for t in tasks}
    rec = ids["opd/0.6b/30b-a3b/T-def/mgsm-bn/s87/eval/rec"]
    assert rec["deps"] == ["opd/0.6b/30b-a3b/T-def/mgsm-bn/s87"] and rec["params"]["decoding"] == \
        {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "eval_seed": 20261219}
    assert ids["start/4b/s127/kc-algorithm/rec"]["params"]["adapter"] == "handoff/4b/s127"
    tune = ids["rl+g16lr0.0003/0.6b/gsm8k/s741"]["params"]
    assert tune["rollout_samples"] == 16 and tune["updates"] == 32 and tune["lr"] == 3e-4 and tune["rollout_budget"] == 512
    sel = ids["v15/select/opd/1.7b/mbpp"]
    assert len(sel["params"]["configs"]) == 9 and len(sel["deps"]) == 18
    best = ids["opd/1.7b/30b-a3b/T-def+rkl_sample+best/mbpp/s811"]
    assert "v15/select/opd/1.7b/mbpp" in best["deps"]
    rnd = ids["rl+random/0.6b/algebra/s761"]["params"]
    assert rnd["reward"] == "random" and "rl/0.6b/mgsm-bn/s761" in ids
    fam = ids["rl+gpu/olmo-3-7b-instruct/algebra/s841"]
    assert fam["deps"][1] == "opd/olmo-3-7b-instruct/olmo-3.1-32b-instruct/T-def+rkl_sample/algebra/s841"
    assert ids["opd/olmo-3-7b-instruct/olmo-3.1-32b-instruct/T-def+rkl_sample/algebra/s841"]["gpus"] == 2
    assert ids["handoff/1.5b-instruct/s851"]["params"]["target_tasks"]["mbpp"] == "targets/7b-instruct/mbpp/s851"
    assert ids["rl+r2048/1.7b/mgsm-bn/s791/curve"]["params"]["curve"]
    # the selection rule and the confirmation plan
    for k, c in enumerate(sel["params"]["configs"]):
        for i, d in enumerate(c["dev"]):
            write_json(ctx.runs / PAIR / d / "COMPLETE.json", {"acc": 0.5 + (0.1 if (c["samples"], c["lr"]) == (8, 3e-4)
                                                                                 else 0.) + 0.001 * i})
    out = ctx.runs / PAIR / sel["id"]
    out.mkdir(parents=True)
    got = run_config_select(ctx, sel, out)
    assert got["choice"] == {"samples": 8, "lr": 3e-4}
    write_json(out / "COMPLETE.json", got)
    fake = {"handoff/1.7b/s811": {"adapter": "/h", "adapter_sha256": "1" * 64}}
    real = ctx.complete
    ctx.complete = lambda id: fake.get(id) or real(id)
    plan = build_plan(ctx, best)
    assert plan["lr"] == 3e-4 and plan["rollout"]["samples"] == 8 and len(plan["steps"]) == 64
    assert plan["config_select"]["task"] == sel["id"]
    assert build_plan(ctx, ids["rl+random/0.6b/algebra/s761"] | {"params": {**rnd, "start": "handoff/1.7b/s811"}}) \
        ["reward"] == "random"


def test_v15_selection_ties_go_to_the_grid_default(tmp_path):
    from opdgrid.grid import PAIR, run_config_select
    from opdgrid.util import write_json
    ctx = _ctx(tmp_path)
    configs = [{"samples": g, "lr": lr, "dev": [f"d/{g}/{lr}"]} for g in (4, 8) for lr in (3e-5, 1e-4)]
    for c in configs:
        write_json(ctx.runs / PAIR / c["dev"][0] / "COMPLETE.json", {"acc": 0.4})
    t = {"id": "v15/select/x", "params": {"configs": configs, "metric": "acc", "method": "rl", "cell": "x",
                                          "default": {"samples": 4, "lr": 1e-4}}}
    (ctx.runs / PAIR / "v15/select/x").mkdir(parents=True)
    assert run_config_select(ctx, t, ctx.runs / PAIR / "v15/select/x")["choice"] == {"samples": 4, "lr": 1e-4}
    t["params"]["default"] = {"samples": 16, "lr": 1e-3}
    assert run_config_select(ctx, t, ctx.runs / PAIR / "v15/select/x")["choice"] == {"samples": 4, "lr": 3e-5}


def test_v15_top_k_top_p_truncation():
    import torch
    from opdgrid.runtime import truncate_logits
    x = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    assert torch.isinf(truncate_logits(x, top_k=2)[0, 2:]).all() and torch.isfinite(truncate_logits(x, top_k=2)[0, :2]).all()
    y = truncate_logits(x, top_p=0.8)    # 0.5 + 0.3 reaches 0.8: two tokens stay
    assert torch.isfinite(y[0, :2]).all() and torch.isinf(y[0, 2:]).all()
    y = truncate_logits(x, top_p=0.81)   # three tokens
    assert torch.isfinite(y[0, :3]).all() and torch.isinf(y[0, 3])
    assert torch.isfinite(truncate_logits(x, top_p=0.1)[0, 0])   # the most likely token always stays
    assert torch.equal(truncate_logits(x), x)


def test_v15_reference_checker():
    from opdgrid.v15 import reference_answer, reference_correct
    assert reference_correct("So the area is 12.\n#### 12", "12", "gsm8k")
    assert reference_correct("We get \\boxed{\\frac{1}{2}}.", "0.5", "algebra")
    assert reference_correct("The answer is \\boxed{\\dfrac{\\sqrt{2}}{2}}", "\\frac{\\sqrt{2}}{2}", "algebra")
    assert not reference_correct("We get \\boxed{3}.", "4", "algebra")
    assert reference_correct("He has 7 apples.\nSo 2 + 5 = 7", "7", "mgsm-en")
    assert not reference_correct("He has 7 apples, not 8", "7", "mgsm-en")
    assert reference_answer("x\n#### 5\nThe end 9") == "5"
    # a pair or an interval whose second entry has three digits is not a number with a thousands comma
    assert not reference_correct("So \\boxed{(1,234)}", "1234", "algebra")
    assert not reference_correct("So \\boxed{12,345}", "(12,345)", "algebra")
    assert reference_correct("So \\boxed{12,345}", "12345", "algebra")


def test_v15_random_reward_ignores_the_response():
    """train.Unit.rl_step with reward "random": rewards come from (seed, unit, item, cycle, sample) only."""
    from opdgrid import train
    calls = []

    class U(train.Unit):
        def __init__(self, correct):
            self.plan = {"seed": 761, "reward": "random", "rollout": {"samples": 4}}
            self.correct = correct
            self.runtime = None

        @staticmethod
        def _common(samples):
            return {}

        def rollouts(self, spec):
            calls.append(spec)
            return None, None, [{"score": {"strict": self.correct, "lenient": self.correct}, "response_ids": []}
                                for _ in range(4)]

    def rewards(correct):
        u = U(correct)
        out = []
        real = train.grpo_advantages
        try:
            train.grpo_advantages = lambda r: (_ for _ in ()).throw(StopIteration(list(r)))
            u.rl_step(None, {"item": "a", "unit": "algebra", "cycle": 3})
        except StopIteration as stop:
            out = stop.value
        finally:
            train.grpo_advantages = real
        return out
    a, b = rewards(1), rewards(0)
    assert a == b and len(a) == 4 and set(a) <= {0, 1}


def test_v15_completion_probe_and_truncated_sampling_on_tiny_models(grid_env, grid_overrides, tmp_path):
    """The contamination probe runs end to end on a tiny model (both item sets, rates in [0, 1]); sampling with
    top_k = 1 gives the greedy tokens, and top_p / top_k reach the sampler through evaluate()."""
    from opdgrid.grid import Context, load_config, run_completion
    m = grid_env["models"]
    ctx = Context(load_config(None, grid_overrides(grid_env, tmp_path / "r")), root=".")
    t = {"id": "contam/0.6b/gsm8k", "params": {"student": m["Qwen3-0.6B"], "unit": "gsm8k", "seed": 1,
                                                "new_tokens": 4, "match_tokens": 2, "completion": True}}
    out = tmp_path / "c"
    out.mkdir()
    got = run_completion(ctx, t, out)
    for split in ("eval", "U"):
        r = got["splits"][split]
        assert r["items"] > 0 and 0 <= r["exact_rate"] <= 1 and (out / f"completion-{split}.json").exists()
    rt = ctx.runtime(student=m["Qwen3-0.6B"])
    prompt = rt.tokenizer.encode("Tom has 3 apples", add_special_tokens=False)
    greedy = rt.sample(rt.student, [prompt], [5], max_new=6, greedy=True)[0]["response_ids"]
    top1 = rt.sample(rt.student, [prompt], [5], max_new=6, top_k=1)[0]["response_ids"]
    assert greedy == top1
    a = rt.sample(rt.student, [prompt] * 3, [1, 2, 3], max_new=6, temperature=0.7, top_p=0.8, top_k=20)
    assert len(a) == 3
