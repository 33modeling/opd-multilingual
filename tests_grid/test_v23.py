"""Design v23: queue, registration, the registered tests on synthetic values, the logits of the added model families
and the tiny-model path through the worker loop."""
import json
from pathlib import Path

import pytest

from opdgrid import grid, v23
from opdgrid.util import read_json, sha256_file
from test_v16 import _noise, _write_eval
from test_v22 import OLD as BEFORE

OLD = BEFORE + ",configs/v24.json,configs/v22.json"
NEW = ("olmo3-7b", "gemma4-e4b", "llama3-3b", "qwen2.5-1.5b", "granite4-3b", "qwen3-8b")


def _ctx(tmp_path, config=OLD + ",configs/v23.json"):
    return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "r")}}), root=".")


def test_queue_crosses_every_pair_with_every_language(tmp_path):
    ctx = _ctx(tmp_path)
    old, tasks = grid.build_queue(_ctx(tmp_path, OLD)), grid.build_queue(ctx)
    assert tasks[:len(old)] == old
    new, reg = tasks[len(old):], json.load(open("configs/prereg-v23.json"))
    assert [t["id"] for t in new] == reg["tasks"] and len({t["id"] for t in tasks}) == len(tasks)
    assert (len(new), sum(t["kind"] == "train" for t in new)) == (reg["new_tasks"], reg["new_training_runs"])
    before = {t["id"] for t in old}
    for t in new:
        assert set(t["deps"]) <= before and t["block"].startswith("v23-"), t["id"]
        before.add(t["id"])
    by = {t["id"]: t for t in tasks}
    cells = v23.cells(ctx.cfg) + v23.cells(ctx.cfg, known=True)
    assert len(cells) == 8 * 9 * 8 and tuple(ctx.cfg["v23"]["pairs"]) == NEW
    assert all(i in by for c in cells for i in (*c["ids"].values(), *c["evals"].values()))
    # known and new cells differ in the models only: same plan, seed and language
    plan = {}
    for c in cells:
        for q in v23.POINTS[1:]:
            p = {k: v for k, v in by[c["ids"][q]]["params"].items() if k not in ("student", "teacher", "start")}
            assert plan.setdefault((c["unit"], c["seed"], q), p) == p, c["ids"][q]
    for t in new:
        big = t["params"].get("teacher") in ("allenai/Olmo-3.1-32B-Instruct", "google/gemma-4-31B-it")
        big = big or (t["params"].get("teacher") == "Qwen/Qwen3-30B-A3B" and t["block"] == "v23-qwen3-8b")
        assert t["gpus"] == (2 if t["kind"] == "train" and big else 1), t["id"]
    for name in NEW[:5]:   # every added family writes the targets of its own SFT start
        x = ctx.cfg["v23"]["pairs"][name]
        h = by[f"handoff/{grid.tag(x['student'])}/s581"]
        assert {by[d]["params"]["teacher"] for d in h["deps"]} == {x["teacher"]} and len(h["deps"]) == 9
    assert by[f"{next(c for c in cells if c['key'] == ('olmo-3-7b-instruct', 'mgsm-bn', 581))['ids']['rl>rkl']}/v23-eval/2048"][
        "params"]["max_new"] == 2048


def test_registration_hashes_names_and_default_script(tmp_path):
    from opdgrid.rescore import GRID_DESIGNS, method_of
    from opdgrid.status import BLOCK_LABEL
    from opdgrid.util import model_size
    reg = json.load(open("configs/prereg-v23.json"))
    for name, digest in reg["sha256"].items():
        assert sha256_file(name) == digest, name
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v23" in STUDIES and "opdgrid.report_all" in script
    for text in ("CONFIG=$CONFIG,configs/v23.json", "v23 --records", "analysis/v23.json"):
        assert text in script, text
    cfg = _ctx(tmp_path).cfg
    assert "v23" in GRID_DESIGNS and {f"v23-{p}" for p in NEW} | {"v23-setup", "v23-long"} <= set(BLOCK_LABEL)
    sizes = {n: (model_size(x["student"]), model_size(x["teacher"])) for n, x in cfg["v23"]["pairs"].items()}
    assert sizes == {"olmo3-7b": (7, 32), "gemma4-e4b": (4, 31), "llama3-3b": (3, 8), "qwen2.5-1.5b": (1.5, 7),
                     "granite4-3b": (3, 8), "qwen3-8b": (8, 30)}
    tags = [grid.tag(m) for x in cfg["v23"]["pairs"].values() for m in (x["student"], x["teacher"])]
    assert len(set(tags)) == 12 and "gemma-4-e4b-it" in tags
    assert method_of("rl/gemma-4-e4b-it/mgsm-bn/s581/eval") == method_of("rl/1.7b/mgsm-bn/s581/eval") == "rl"
    # every model of the design is pinned or was downloaded by an earlier design
    pinned = {*cfg["model_revisions"], "allenai/Olmo-3-7B-Instruct", "allenai/Olmo-3.1-32B-Instruct", "Qwen/Qwen3-8B",
              "Qwen/Qwen3-30B-A3B"}
    assert {m for x in cfg["v23"]["pairs"].values() for m in (x["student"], x["teacher"])} <= pinned


# ---------------------------------------------------------------- registered tests on synthetic values
def _synthetic(ctx, *, negative=(), skip=(), follow=.6):
    """The fall during RLVR differs by language and OPD prevents 80% of it; OPD after RLVR ends at a mix of the teacher's
    share (weight follow, teachers differ by language) and r(R). negative: pairs where RLVR undoes OPD, as OLMo did on
    Bengali."""
    from opdgrid.grid import v13_teacher_id
    V = ctx.cfg["v23"]
    units = [*V["tested_units"], *V["measured_units"]]
    own = {u: 98. - 5. * ((3 * k) % 5) for k, u in enumerate(units)}
    for name, x in (*V["pairs"].items(), *V["known_pairs"].items()):
        for u in units:
            if v13_teacher_id(x["teacher"], "T-def", u) not in skip:
                _write_eval(ctx, v13_teacher_id(x["teacher"], "T-def", u), 80., r=own[u])
    for c in v23.cells(ctx.cfg) + v23.cells(ctx.cfg, known=True):
        n = [_noise(*c["key"], x) for x in "abc"]
        fall = 4. * (1 + units.index(c["unit"]))
        rl = 85. - fall + n[0]
        opd = 88. - (60. if c["pair"] in negative else .2 * fall) + n[1]
        v = {"start": 85., "rl": rl, "rkl": 88., "rkl>rl": opd,
             "rl>rkl": 12. + follow * own[c["unit"]] + .4 * rl + n[2]}
        for p, r in v.items():
            if c["evals"][p] not in skip:
                _write_eval(ctx, c["evals"][p], 50., r=r)


def _with_joint(monkeypatch):
    plain = v23.record

    def joint(ctx, id):      # joint success needs the stored responses: here a stand-in with a 2-point gap
        x = plain(ctx, id)
        return None if x is None else dict(x, joint=40. + 2. * ("+after-rkl_sample" in id) + _noise(id))
    monkeypatch.setattr(v23, "record", joint)


def test_registered_tests_on_synthetic_records(tmp_path, monkeypatch):
    _with_joint(monkeypatch)
    ctx = _ctx(tmp_path)
    res = v23.analyze(ctx)
    assert not any(F["complete"] for F in res["families"].values()) and "0/64 cells" in v23.report(res)
    assert {k: F["holm"] for k, F in res["families"].items()} == {"preserve": 6, "keep": 6, "recover": 6, "joint": 6,
                                                                  "models": 2, "teacher": 1}
    _synthetic(ctx, negative=("olmo3-7b",))
    res = v23.analyze(_ctx(tmp_path))
    T = res["tests"]
    assert all(F["complete"] for F in res["families"].values())
    assert (T["P-llama3-3b"]["pairs"], T["P-llama3-3b"]["clusters"], T["K-models"]["clusters"]) == (64, 8, 6)
    assert T["P-olmo3-7b"]["verdict"] == "lower" and abs(T["P-olmo3-7b"]["mean"] + 42) < 1
    assert T["K-olmo3-7b"]["verdict"] == "lower" and abs(T["K-olmo3-7b"]["mean"] + 39) < 1
    assert T["P-llama3-3b"]["verdict"] == "higher" and abs(T["P-llama3-3b"]["mean"] - 14.4) < 1
    assert T["K-llama3-3b"]["verdict"] == "higher" and abs(T["K-llama3-3b"]["mean"] - 17.4) < 1
    assert all(T[f"R-{p}"]["verdict"] == "supported" and T[f"J-{p}"]["verdict"] == "higher" for p in NEW)
    assert T["K-models"]["verdict"] == "not shown" and T["K-models"]["positive_pairs"] == 5
    assert T["R-models"]["verdict"] == "supported" and "(5 of 6 pairs above 0)" in v23.report(res)
    assert abs(T["T-models"]["mean"] - .6) < .1 and T["T-models"]["verdict"] == "supported"
    assert set(T["T-models"]["by_pair"]) == set(NEW) and set(T["T-models"]["known_pairs"]) == {"qwen3-1.7b", "qwen3-4b"}
    assert len(res["measured"]) == 72 and not res["measured"]["olmo3-7b mgsm-sw"]["tested"]
    assert "gemma4-e4b mgsm-sw (no test)" in v23.report(res)
    # a missing cell stops the families that read it, a missing Swahili evaluation stops nothing
    part = _ctx(tmp_path / "c")
    _synthetic(part, skip=("rl/8b/mgsm-ru/s651/eval",))
    assert {k for k, x in v23.analyze(part)["families"].items() if x["complete"]} == {"joint"}
    part = _ctx(tmp_path / "d")
    _synthetic(part, skip=("rl/8b/mgsm-sw/s651/eval", "teacher/llama-3.1-8b-instruct/T-def/mgsm-sw"))
    assert all(x["complete"] for x in v23.analyze(part)["families"].values())
    part = _ctx(tmp_path / "e")
    _synthetic(part, skip=("teacher/llama-3.1-8b-instruct/T-def/mgsm-th",))
    assert {k for k, x in v23.analyze(part)["families"].items() if not x["complete"]} == {"teacher"}


def test_a_teacher_without_influence_gives_no_teacher_effect(tmp_path, monkeypatch):
    """OPD after RLVR still raises the share in every language, but not towards the teacher's own share."""
    _with_joint(monkeypatch)
    ctx = _ctx(tmp_path)
    _synthetic(ctx, follow=0.)
    T = v23.analyze(ctx)["tests"]
    assert abs(T["T-models"]["mean"]) < .1 and T["T-models"]["verdict"] == "not shown"


def test_teacher_coefficient():
    import random
    rng = random.Random(5)
    rl = [90, 80, 40, 95, 20, 60, 85, 70.]
    teacher = [97, 60, 98, 30, 90, 75, 99, 50.]
    end = [5 + .5 * t + .3 * r for t, r in zip(teacher, rl)]
    assert abs(v23.teacher_coefficient(end, rl, teacher) - .5) < 1e-9
    assert v23.teacher_coefficient(end, rl, [97.] * 8) is None                       # the same share in every language
    assert v23.teacher_coefficient(end, rl, [50 + .5 * r for r in rl]) is None       # not separable from r(R)
    # no influence of the teacher although r(R) differs a lot between languages: centred on 0
    draws = [v23.teacher_coefficient([90 + rng.gauss(0, 2) for _ in rl], rl, teacher) for _ in range(400)]
    assert abs(sum(draws) / 400) < .02


def test_floor_after_opd_is_not_preservation(tmp_path, monkeypatch):
    """A teacher that explains in English leaves nothing for RLVR to remove: P is high, K shows that nothing was kept."""
    _with_joint(monkeypatch)
    ctx = _ctx(tmp_path)
    for c in v23.cells(ctx.cfg):
        n = [_noise(*c["key"], x) for x in "ab"]
        for p, r in {"start": 60., "rl": 4. + n[0], "rkl": 5., "rkl>rl": 4. + n[1], "rl>rkl": 5.}.items():
            _write_eval(ctx, c["evals"][p], 50., r=r)
    T = v23.analyze(ctx)["tests"]
    assert T["P-llama3-3b"]["verdict"] == "higher" and T["K-llama3-3b"]["verdict"] == "not shown"


def test_the_second_scoring_reads_the_tests(tmp_path):
    from opdgrid.rescore import compare_tests, tests_of
    ctx = _ctx(tmp_path)
    _synthetic(ctx)
    res = v23.analyze(ctx)
    assert set(tests_of(res)) == {("tests", k) for k in res["tests"]} and len(res["tests"]) == 27
    assert all(not x["flip"] for x in compare_tests(res, res))


def test_a_changed_earlier_run_is_an_error(tmp_path):
    ctx = _ctx(tmp_path)
    old = json.loads(json.dumps(grid.build_queue(_ctx(tmp_path, OLD))))
    next(t for t in old if t["id"] == "opd/8b/30b-a3b/T-def+rkl_sample/mgsm-th/s581")["params"]["lr"] = 1
    with pytest.raises(ValueError, match="exists with other parameters"):
        v23.experiment(ctx, old)


# ---------------------------------------------------------------- added model families
def _gemma(path, tokenizer, *, layers, seed, per_layer=8, shared=0):
    import torch
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration
    torch.manual_seed(seed)
    n = len(tokenizer)
    text = dict(vocab_size=n, vocab_size_per_layer_input=n, hidden_size=32, hidden_size_per_layer_input=per_layer,
                intermediate_size=64, num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                global_head_dim=16, num_kv_shared_layers=shared, max_position_embeddings=1024, sliding_window=64,
                layer_types=(["sliding_attention", "full_attention"] * layers)[:layers], final_logit_softcapping=3.0,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, bos_token_id=None)
    vision = dict(hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                  head_dim=8)
    config = Gemma4Config(text_config=text, vision_config=vision, audio_config=None, image_token_id=n - 1,
                          video_token_id=n - 2, tie_word_embeddings=True)
    model = Gemma4ForConditionalGeneration(config)
    with torch.no_grad():
        model.get_input_embeddings().weight.mul_(20)     # logits large enough for the cap to matter
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def _granite(path, tokenizer, *, layers, seed):
    import torch
    from transformers import GraniteConfig, GraniteForCausalLM
    torch.manual_seed(seed)
    GraniteForCausalLM(GraniteConfig(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                                     num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
                                     max_position_embeddings=1024, logits_scaling=0.25, tie_word_embeddings=True,
                                     eos_token_id=tokenizer.eos_token_id,
                                     pad_token_id=tokenizer.pad_token_id)).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="module")
def families(grid_env, tmp_path_factory):
    """Tiny checkpoints under the Hub names. The Gemma teacher has its own template, as the 31B checkpoint."""
    import copy
    base, tok = tmp_path_factory.mktemp("v23"), grid_env["tokenizer"]
    other = copy.deepcopy(tok)
    other.chat_template = tok.chat_template.replace("{% if add_generation_prompt %}", "{% if add_generation_prompt %}own ", 1)
    assert other.chat_template != tok.chat_template
    return {"gemma": (_gemma(base / "gemma-4-E4B-it", tok, layers=4, seed=1, shared=2),
                      _gemma(base / "gemma-4-31B-it", other, layers=2, seed=2, per_layer=0)),
            "granite": (_granite(base / "granite-4.1-3b", tok, layers=1, seed=3),
                        _granite(base / "granite-4.1-8b", tok, layers=2, seed=4))}


SETTINGS = {"device": "cpu", "dtype": "float32", "cpu_dtype": "float32", "vocab_chunk": 5, "max_context": 512,
            "gradient_checkpointing": False, "lora": {"targets": ["q_proj", "v_proj"], "rank": 2, "alpha": 4}}


@pytest.mark.parametrize("name", ["gemma", "granite"])
def test_scored_probabilities_are_those_of_the_model(families, name):
    """The chunked scoring gives the log-probabilities of the model's own forward pass, for both models, and sampling
    draws from the same distribution. Without the family's rule for its logits it would not."""
    import torch
    from opdgrid import runtime as R
    s, t = families[name]
    rt = R.Runtime({"student": s, "teacher": t, "same_vocabulary": True, "teacher_own_template": name == "gemma"},
                   SETTINGS, adapter_seed=1)
    prompt = rt.tokenizer.encode("Tom has 3 apples", add_special_tokens=False)
    out = rt.sample(rt.student, [prompt] * 2, [5, 6], max_new=12, stats=True)
    for row in out:
        ids = row["response_ids"]
        whole = torch.tensor([prompt + ids])
        for net, scored in ((rt.student, rt.student_logprob_and_kl(prompt, ids)[0].detach()),
                            (rt.teacher, rt.teacher_logprobs(prompt, ids)[0].gather(1, torch.tensor(ids)[:, None])[:, 0]),
                            (rt.student, rt.sequence_logprob(rt.student, prompt, ids))):
            with torch.no_grad():
                native = net(input_ids=whole).logits[0, len(prompt) - 1:-1].float().log_softmax(-1)
            native = native.gather(1, torch.tensor(ids)[:, None])[:, 0]
            assert torch.allclose(native, scored, atol=1e-4)
        assert abs(row["logprob"] - float(rt.sequence_logprob(rt.student, prompt, ids).mean())) < 1e-4
        h = rt.hidden(rt.student, prompt, ids)
        plain = R._logp_chunk(h, *rt._head(rt.student), torch.tensor(ids))
        assert not torch.allclose(plain, rt.sequence_logprob(rt.student, prompt, ids), atol=1e-2)
    names = list(rt.parameters())
    assert names and not any("vision" in n or "audio" in n for n in names)
    logp, kl = rt.student_logprob_and_kl(prompt, ids, rt.teacher_logprobs(prompt, ids)[0])
    kl.sum().backward()
    assert all(p.grad is not None for n, p in rt.parameters().items() if n.endswith("lora_B")), \
        [n for n, p in rt.parameters().items() if p.grad is None]


def test_rules_leave_the_earlier_families_alone(grid_env, olmo_env):
    from opdgrid import runtime as R
    for m in (grid_env["models"]["Qwen3-1.7B"], olmo_env["student"]):
        rt = R.Runtime({"student": m}, SETTINGS, adapter_seed=1, load_teacher=False)
        assert R.output_rule(rt.student) is None and rt.teacher_template is None


def test_batch_cap_counts_the_cache_of_each_layer(monkeypatch):
    """Gemma 4 31B: 50 layers with 16 x 256 and 10 full layers with 4 x 512; memory kept from the last batch is free."""
    import torch
    from types import SimpleNamespace
    from opdgrid import runtime as R
    kinds = (["sliding_attention"] * 5 + ["full_attention"]) * 10
    gemma = SimpleNamespace(num_hidden_layers=60, num_key_value_heads=16, head_dim=256, global_head_dim=512, layer_types=kinds,
                            num_global_key_value_heads=4, attention_k_eq_v=True, num_kv_shared_layers=0)
    qwen = SimpleNamespace(num_hidden_layers=28, num_key_value_heads=8, head_dim=128)
    gb = 10 ** 9
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (10 * gb, 80 * gb))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d: 70 * gb)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 62 * gb)
    cap = lambda c, n: R.kv_batch_cap(SimpleNamespace(config=c), torch.device("cuda"), n, 1000)  # noqa: E731
    assert cap(gemma, 900) == int(.6 * 18 * gb / (4 * (50 * 16 * 256 + 10 * 4 * 512) * 900))
    assert cap(qwen, 900) == int(.6 * 18 * gb / (4 * 28 * 8 * 128 * 900))


def test_teacher_reads_its_own_template_and_vocabularies_must_match(families, grid_env, olmo_env):
    from opdgrid import runtime as R
    s, t = families["gemma"]
    problem = {"unit": "mgsm-en", "question": "Tom has 3 apples", "domain": "mgsm"}
    models = {"student": s, "teacher": t, "same_vocabulary": True}
    own = R.Runtime({**models, "teacher_own_template": True}, SETTINGS, adapter_seed=1)
    assert "own" in own.decode(own.teacher_prompt(problem, "T-def")) and "own" not in own.decode(own.student_prompt(problem))
    shared = R.Runtime(models, SETTINGS, adapter_seed=1)
    assert shared.teacher_prompt(problem, "T-def") == shared.student_prompt(problem)
    with pytest.raises(ValueError, match="tokenizers differ"):
        R.Runtime({"student": s, "teacher": olmo_env["teacher"], "same_vocabulary": True}, SETTINGS, adapter_seed=1)


@pytest.mark.parametrize("name", ["gemma", "granite"])
def test_worker_queue_trains_an_added_family(families, grid_env, olmo_env, tmp_path, capsys, name):
    """Targets, SFT, the teacher, both orders and the long evaluation of one cell run; records and the command work."""
    from opdgrid.cli import main
    from test_grid import _v9_overrides
    s, t = families[name]
    m = grid_env["models"]
    over = _v9_overrides(grid_env, olmo_env, tmp_path / "runs")
    over["model_settings"] = {**over.get("model_settings", {}),
                              t: {"same_vocabulary": True, **({"teacher_own_template": True} if name == "gemma" else {})}}
    over["v23"] = {"design": "configs/prereg-v23.json", "record": {"snapshot_every": 2, "max_gap_updates": 2},
                   "tested_units": ["mgsm-ru"], "measured_units": [], "seeds": [3],
                   "pairs": {"tiny": {"student": s, "teacher": t, "setup": True}}, "known_pairs": {},
                   "long": {"units": ["mgsm-ru"], "points": ["rkl>rl", "rl>rkl"], "max_new": 9}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    new = [x for x in grid.build_queue(ctx) if x["block"].startswith("v23-")]
    assert {x["block"] for x in new} == {"v23-setup", "v23-tiny", "v23-long"}
    for x in new:
        grid.execute(ctx, x)
        assert ctx.done(x), x["id"]
    c = v23.cells(ctx.cfg)[0]
    x = {p: ctx.complete(id) for p, id in c["ids"].items()}
    assert x["rl"]["start_policy_hash"] == x["rkl"]["start_policy_hash"] == x["start"]["final_policy_hash"]
    assert x["rkl>rl"]["start_policy_hash"] == x["rkl"]["final_policy_hash"] != x["start"]["final_policy_hash"]
    assert x["rl>rkl"]["start_policy_hash"] == x["rl"]["final_policy_hash"]
    _, _, check = v23.records(ctx)
    assert check["ok"] and check["runs"] == check["finished"] == 4, check["problems"]
    config = tmp_path / "c.json"
    config.write_text(json.dumps(over))
    capsys.readouterr()
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v23"])
    out = capsys.readouterr().out
    assert "family teacher (Holm 1; complete)" in out and "PROBLEM" not in out and "rkl>rl@long [1]" in out.replace("  ", " ")
    assert read_json(ctx.runs / "analysis" / "v23.json")["measured"]
