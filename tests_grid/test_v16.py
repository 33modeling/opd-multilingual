"""Design v16 (language-checking reward, long evaluation limit, code properties): the reward function, plan
validation, queue placement, ids, dependencies and counts, the unchanged v3-v15 registration, the registered analysis on
synthetic records (complete and incomplete), and the real worker path on tiny models (queue, lease, training with the
new reward interrupted and resumed, evaluation with the long limit, records, analysis and report). CPU only; nothing is
downloaded."""
from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from test_v15 import V15_CONFIGS

V16_CONFIGS = V15_CONFIGS + ",configs/v16.json"
V16_BLOCKS = {"v16-lang": 32, "v16-evallong": 64, "v16-order-sft-setup": 36, "v16-order-usft-setup": 48,
              "v16-order-usft": 48, "v16-order-loss": 48,
              "v16-order-teacher": 48, "v16-order-sft": 48, "v16-order-length": 32, "v16-order-length-curve": 16,
              "v16-confirm-setup": 16, "v16-confirm-rl": 32, "v16-confirm-rkl": 64, "v16-confirm-relay": 128}
SIZES = ("0.6b", "1.7b", "4b", "8b")
SEEDS = (87, 97, 117, 127)


def _ctx(tmp_path, configs=V16_CONFIGS, extra=None):
    from opdgrid.grid import Context, load_config
    return Context(load_config(configs, {"paths": {"runs": str(tmp_path / "r")}, **(extra or {})}), root=".")


# ================================================================ reward
def _bn(text, gold="18"):
    from opdgrid.tasks import score_mgsm
    return score_mgsm(text, {"unit": "mgsm-bn", "gold": gold})


def test_v16_language_reward_on_bengali_english_and_mixed_responses():
    """reward "strict+lang" = strict-correct and r >= 0.5, r = the evaluation's script rule on the text before the
    last answer line (digits, symbols and the answer line itself do not count)."""
    from opdgrid.tasks.langid import MATCH_THRESHOLD, language_metrics
    from opdgrid.train import LANGUAGE_REWARD, REWARDS, language_ok, language_reward
    assert LANGUAGE_REWARD == "strict+lang" and LANGUAGE_REWARD in REWARDS and MATCH_THRESHOLD == 0.5
    bengali = "টমের কাছে ১০টি আপেল আছে এবং সে আরও ৮টি কেনে। মোট ১৮টি আপেল।"
    english = "Tom has 10 apples and buys 8 more, so he has 18 apples."
    cases = [   # (response, strict, language condition, reward)
        (f"{bengali}\n#### 18", 1, 1, 1),            # Bengali reasoning, right answer line
        (f"{english}\n#### 18", 1, 0, 0),            # right, but the reasoning is in English
        (f"{bengali}\n#### 17", 0, 1, 0),            # Bengali, wrong answer
        (f"{bengali}\nমোট 18", 0, 1, 0),              # Bengali, right number without the answer line (strict 0)
        (f"{english}\n#### 17", 0, 0, 0),
        ("#### 18", 1, 0, 0),                         # no reasoning: no letters, r undefined, the condition fails
        ("10 + 8 = 18\n#### 18", 1, 0, 0),            # digits and symbols only
        (f"{bengali} {bengali}\nTom has apples.\n#### 18", 1, 1, 1),        # mostly Bengali
        (f"টম\n{english} {english}\n#### 18", 1, 0, 0),                       # mostly English
        (f"{bengali}\n#### ১৮", 1, 1, 1),            # native digits on the answer line are read by the scorer
        # r reads the text before the last answer line, as in the evaluation: text after it is not counted
        (f"{bengali}\n#### 18\nThe answer is eighteen, as computed above in full.", 1, 1, 1),
    ]
    for text, strict, ok, reward in cases:
        s = _bn(text)
        assert (s["strict"], language_ok(s), language_reward(s)) == (strict, ok, reward), text
        assert language_ok(s) == int(s["r"] is not None and s["r"] >= MATCH_THRESHOLD) == 1 - s["c"]
        # the same value the evaluation reports, read without a language-identifier model
        assert s["r"] == language_metrics(text, "bn", identifier=None)["r"]
    half = _bn("আপেল apple\n#### 18")          # 4 Bengali letters (with 1 vowel sign) and 5 Latin letters
    assert half["r"] < 0.5 and language_reward(half) == 0
    edge = _bn("কখগ abc\n#### 18")             # exactly half: the threshold is inclusive
    assert edge["r"] == 0.5 and language_reward(edge) == 1
    with pytest.raises(ValueError):
        language_ok({"strict": 1})              # a unit without a language value (math, code) cannot use the reward


def test_v16_rl_step_trains_on_strict_times_language_and_records_both():
    from opdgrid import train
    scores = [{"strict": 1, "lenient": 1, "language_match": 1, "c": 0, "r": 1.0},
              {"strict": 1, "lenient": 1, "language_match": 0, "c": 1, "r": 0.1},
              {"strict": 0, "lenient": 1, "language_match": 1, "c": 0, "r": 0.9},
              {"strict": 0, "lenient": 0, "language_match": 0, "c": 1, "r": None}]

    class U(train.Unit):
        def __init__(self):
            self.plan = {"seed": 1, "reward": "strict+lang", "rollout": {"samples": 4}}
            self.runtime = None

        @staticmethod
        def _common(samples):
            return {}

        def rollouts(self, spec):
            return None, None, [{"score": s, "response_ids": []} for s in scores]
    got = []
    real = train.grpo_advantages
    try:
        train.grpo_advantages = lambda r: (_ for _ in ()).throw(StopIteration(list(r)))
        U().rl_step(None, {"item": "a", "unit": "mgsm-bn", "cycle": 0})
    except StopIteration as stop:
        got = stop.value
    finally:
        train.grpo_advantages = real
    assert got == [1, 0, 0, 0]


# ================================================================ plans and queue
def test_v16_plan_validation(tmp_path):
    from opdgrid.grid import build_plan, build_queue, script_language_unit
    ctx = _ctx(tmp_path)
    by = {t["id"]: t for t in build_queue(ctx)}
    ctx.complete = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64}
    new, old = by["rl+lang/1.7b/mgsm-bn/s97"], by["rl/1.7b/mgsm-bn/s97"]
    a, b = build_plan(ctx, new), build_plan(ctx, old)
    assert a["reward"] == "strict+lang" and "reward" not in b
    assert a["snapshot_every"] == 25 and not b.get("snapshot_every")
    for k in set(a) | set(b):   # the grid RLVR plan with one change (and the kept adapters)
        if k not in ("reward", "snapshot_every"):
            assert a.get(k) == b.get(k), k
    assert a["steps"] == b["steps"] and a["rollout"] == b["rollout"] and a["start"] == b["start"] and a["lr"] == b["lr"]
    assert [script_language_unit(u) for u in ("mgsm-bn", "mgsm-th", "mgsm-ru", "mgsm-zh", "mgsm-ja")] == [True] * 5
    assert not any(script_language_unit(u) for u in ("mgsm-en", "mgsm-sw", "mgsm-de", "gsm8k", "mbpp", "algebra"))
    for unit in ("mgsm-de", "gsm8k", "mbpp"):   # r needs a language identifier, or the unit has no r
        bad = json.loads(json.dumps(by[f"rl/1.7b/{unit}/s97"]))
        bad["params"]["reward"] = "strict+lang"
        with pytest.raises(ValueError, match="strict\\+lang"):
            build_plan(ctx, bad)
    bad = json.loads(json.dumps(new))
    bad["params"]["reward"] = "strict+language"
    with pytest.raises(ValueError):
        build_plan(ctx, bad)
    opd = json.loads(json.dumps(by["opd/1.7b/30b-a3b/T-def+rkl_sample/mgsm-bn/s97"]))
    opd["params"]["reward"] = "strict+lang"
    with pytest.raises(ValueError):
        build_plan(ctx, opd)
    # config validation: units whose r is not the script rule, another threshold, a limit that is not longer
    for extra, match in (({"language_reward": {"units": ["mgsm-de"]}}, "script rule"),
                         ({"language_reward": {"min_r": 0.7}}, "min_r"),
                         ({"language_reward": {"reward": "lenient"}}, "strict\\+lang"),
                         ({"eval_limit": {"max_new": 768}}, "not above"),
                         ({"eval_limit": {"points": ["start", "tkl"]}}, "points"),
                         ({"code": {"grid": {"units": ["gsm8k"]}}}, "not a code unit")):
        with pytest.raises(ValueError, match=match):
            build_queue(_ctx(tmp_path, extra={"v16": extra}))


def test_v16_leaves_the_v3_to_v15_queue_unchanged_and_runs_after_v13_before_v14(tmp_path):
    from opdgrid.grid import build_plan, build_queue
    old_ctx, new_ctx = _ctx(tmp_path, V15_CONFIGS), _ctx(tmp_path)
    old, tasks = build_queue(old_ctx), build_queue(new_ctx)
    rest = [t for t in tasks if not t["block"].startswith("v16")]
    # line by line: the task list with v16 removed is the list before v16
    assert [json.dumps(t, sort_keys=True) for t in rest] == [json.dumps(t, sort_keys=True) for t in old]
    where = [i for i, t in enumerate(tasks) if t["block"].startswith("v16")]
    assert where == list(range(where[0], where[-1] + 1)) and len(where) == len(tasks) - len(old) == sum(V16_BLOCKS.values()) == 660
    assert tasks[where[0] - 1]["block"].startswith("v13") and tasks[where[-1] + 1]["block"].startswith("v14")
    assert not any(t["block"].startswith("v13") for t in tasks[where[-1]:])
    assert not any(t["block"].startswith(("v14", "v15", "v11")) for t in tasks[:where[0]])
    without = build_queue(_ctx(tmp_path, extra={"v16": None}))
    assert json.dumps(without, sort_keys=True) == json.dumps(old, sort_keys=True)
    by_old, by_new = {t["id"]: t for t in old}, {t["id"]: t for t in tasks}
    fake = lambda id: {"adapter": f"/a/{id}", "adapter_sha256": "0" * 64}  # noqa: E731
    old_ctx.complete = new_ctx.complete = fake
    for id in ("rl/0.6b/mgsm-bn/s87", "opd/8b/30b-a3b/T-def+rkl_sample/mgsm-bn/s127", "rl+lenient/1.7b/gsm8k/s87",
               "opd/0.6b/30b-a3b/T-def/mgsm-bn/s97"):
        assert by_old[id] == by_new[id]
        assert json.dumps(build_plan(old_ctx, by_old[id]), sort_keys=True) == \
            json.dumps(build_plan(new_ctx, by_new[id]), sort_keys=True)
    # no v16 task is a dependency of another design, and no earlier task changed its dependencies
    mine = {tasks[i]["id"] for i in where}
    assert not any(set(t["deps"]) & mine for t in rest)


def test_v16_registered_queue_counts_ids_and_dependencies(tmp_path):
    from opdgrid.grid import build_queue, dry_run, max_new, task_max_new, v16_code_pairs, v16_long_evals, v16_runs
    ctx = _ctx(tmp_path)
    cfg = ctx.cfg
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    assert len(by) == len(tasks)
    counts = {}
    for t in tasks:
        if t["block"].startswith("v16"):
            counts[t["block"]] = counts.get(t["block"], 0) + 1
    assert counts == V16_BLOCKS
    lang = [t for t in tasks if t["block"] == "v16-lang"]
    assert sum(t["kind"] == "train" for t in lang) == 16 and sum(t["kind"] == "eval" for t in lang) == 16
    assert {t["id"] for t in lang if t["kind"] == "train"} == {f"rl+lang/{s}/mgsm-bn/s{seed}" for s in SIZES
                                                                for seed in SEEDS}
    runs = v16_runs(cfg)
    assert len(runs) == 16
    for a in runs:
        s, seed = a["id"].split("/")[1], a["seed"]
        t, e, control = by[a["id"]], by[f"{a['id']}/eval"], by[f"rl/{s}/mgsm-bn/s{seed}"]
        assert t["deps"] == [f"handoff/{s}/s{seed}"] == control["deps"]
        assert a["control"] == control["id"] and a["rkl"] == f"opd/{s}/30b-a3b/T-def+rkl_sample/mgsm-bn/s{seed}"
        assert a["rkl"] in by and f"{a['rkl']}/eval" in by and f"{a['control']}/eval" in by
        # the grid RLVR task with one more parameter (and the kept adapters)
        assert {k: v for k, v in t["params"].items() if k not in ("reward", "snapshot_every")} == control["params"]
        assert t["params"]["reward"] == "strict+lang" and t["params"]["snapshot_every"] == 25
        assert (t["hours"], t["gpus"]) == (control["hours"], control["gpus"])
        assert e["deps"] == [a["id"]] and e["params"] == dict(by[f"{control['id']}/eval"]["params"], adapter=a["id"], language=True)
        assert e["hours"] == by[f"{control['id']}/eval"]["hours"]
    longs = v16_long_evals(cfg)
    assert len(longs) == 64 and {x["point"] for x in longs} == {"start", "fkl", "rkl", "rl"}
    assert {x["id"] for x in longs} == {t["id"] for t in tasks if t["block"] == "v16-evallong"}
    assert {"start/0.6b/s87/mgsm-bn/max2048", "opd/1.7b/30b-a3b/T-def/mgsm-bn/s97/eval/max2048",
            "opd/4b/30b-a3b/T-def+rkl_sample/mgsm-bn/s117/eval/max2048",
            "rl/8b/mgsm-bn/s127/eval/max2048"} <= {x["id"] for x in longs}
    assert max_new(cfg, "eval", "mgsm-bn") == 768   # the grid evaluation limit the long limit is compared with
    for x in longs:
        t, base = by[x["id"]], by[x["base"]]
        assert t["kind"] == "eval" and t["deps"] == [x["adapter"]] == base["deps"]
        # the stored grid evaluation with one more parameter: same adapter, unit, samples and (no decoding key) the
        # grid sampling seed and temperature 1
        assert t["params"] == dict(base["params"], max_new=2048, language=True)   # language: r kept in the record
        assert task_max_new(cfg, "eval", t["params"]) == 2048 and task_max_new(cfg, "eval", base["params"]) == 768
        assert "decoding" not in t["params"] and cfg["eval"]["eval_seed"] == 20261201
        assert abs(t["hours"] - base["hours"] * 2048 / 768) < 0.011
    pairs = v16_code_pairs(cfg)
    assert len(pairs) == 2 * 5 * 4 + 2 * 4 * 4
    assert all(x["rkl"] in by and x["rl"] in by for x in pairs)
    assert {x["rl"].split("/")[0] for x in pairs if x["group"] == "v14"} == {"rl+gpu"}
    assert {x["rl"].split("/")[0] for x in pairs if x["group"] == "grid"} == {"rl"}
    d = dry_run(ctx)
    assert {b: n for b, (n, _) in d["blocks"].items() if b.startswith("v16")} == V16_BLOCKS
    hours = {b: h for b, (_, h) in d["blocks"].items() if b.startswith("v16")}
    assert 14 < hours["v16-lang"] < 15 and 63 < hours["v16-evallong"] < 65   # planned GPU-hours (prereg-v16 cost)
    assert 341 < sum(hours.values()) < 345


def test_v16_status_lists_every_v16_block(tmp_path):
    from opdgrid import status
    from opdgrid.grid import V16_SOLO
    names = [b for b, *_ in status.BLOCKS]
    assert set(V16_BLOCKS) <= set(names)
    assert names.index("v13-relay-curve") < names.index("v16-lang") < names.index("v16-evallong") < \
        names.index("v14-seed-setup")
    assert set(V16_SOLO) == {"v16-evallong"} <= set(status.SOLO_BLOCKS) and "v16-lang" not in status.SOLO_BLOCKS
    assert not any(b.startswith(("v16-order", "v16-confirm")) for b in status.SOLO_BLOCKS)


def v15_fingerprint(configs, runs, exclude=()):
    """Digest of the v3-v15 queue (ids, params, deps, order), every v3-v15 training plan (handoffs excluded, start
    adapters faked, the GPU-time stops of v10, v14 and v15 and the configuration choices of the v15 tuning built from
    stubs) and the v3-v15 registered analyses on synthetic records (test_grid.registration_fingerprint with the v15
    tasks kept, plus the v14 and v15 analyses with stub language identifiers, later_analyses). The same function run
    on the code before v16 (795e791, configs v4-v15) gave configs/prereg-v16.json "v15_unchanged"."""
    from opdgrid import grid
    from test_grid import registration_fingerprint
    real14, real15, real_plan = grid.v14_gpu_budget, grid.v15_gpu_budget, grid.build_plan
    grid.v14_gpu_budget = grid.v15_gpu_budget = lambda ctx, b: {**b, "target_gpu_seconds": 1.0, "stub": True}

    def plan(ctx, t):   # a tuned run reads the configuration its selection task picked: a fixed stub choice here
        if not t["params"].get("config_select"):
            return real_plan(ctx, t)
        fake = ctx.complete
        ctx.complete = lambda id: {**fake(id), "choice": {"samples": 8, "lr": 1e-4, "stub": True}}
        try:
            return real_plan(ctx, t)
        finally:
            ctx.complete = fake
    grid.build_plan = plan
    try:
        out = registration_fingerprint(configs, runs, exclude=exclude,
                                       later=("v7", "v8", "v9", "v10", "v11", "v12", "v13"))
    finally:
        grid.v14_gpu_budget, grid.v15_gpu_budget, grid.build_plan = real14, real15, real_plan
    out["analyses"].update(later_analyses(configs, runs))
    return out


def later_analyses(configs, runs):
    """Digests of the v14 and v15 registered analyses on the synthetic records in `runs`. Both read language
    identifiers; here the first is the stub of conftest and the second (GlotLID) is absent, so the digest does not
    depend on the model files of the machine."""
    from conftest import StubIdentifier
    from opdgrid import v13, v14, v15
    from opdgrid.grid import Context, load_config
    from opdgrid.tasks import register_identifier
    from test_grid import _round4
    register_identifier("stub", StubIdentifier())
    ctx = Context(load_config(configs, {"paths": {"runs": str(runs)}, "langid": {"backend": "stub"}}), root=".")
    h = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()  # noqa: E731
    real = v13.second_identifier
    v13.second_identifier = lambda ctx: (None, {"status": "missing", "reason": "stub"})
    try:
        return {name: h(_round4(json.loads(json.dumps(f(ctx), default=str).replace(str(runs), "RUNS"))))
                for name, f in (("v14", v14.analyze), ("v15", v15.analyze))}
    finally:
        v13.second_identifier = real


def test_prereg_fingerprint_designs_3_to_15_unchanged_with_v16(tmp_path):
    reg = json.load(open("configs/prereg-v16.json"))["v15_unchanged"]["fingerprint"]
    assert v15_fingerprint(V16_CONFIGS, tmp_path / "a", exclude=("v16",)) == reg


def test_prereg_v16_file_hashes_and_counts(tmp_path):
    from opdgrid.grid import dry_run
    from opdgrid.util import sha256_file
    reg = json.load(open("configs/prereg-v16.json"))
    assert reg["registered_before_any_run"] is True
    assert reg["design_sha256"] == sha256_file("configs/v16.json") == reg["sha256"]["configs/v16.json"]
    d = dry_run(_ctx(tmp_path))
    n = sum(c for b, (c, _) in d["blocks"].items() if b.startswith("v16"))
    hours = sum(h for b, (_, h) in d["blocks"].items() if b.startswith("v16"))
    assert f"v16 total {n} tasks, {hours:.1f} planned GPU-hours" in reg["cost"]


# ================================================================ code properties
def test_v16_code_properties_of_one_response():
    from opdgrid.tasks.mc_scoring import code_c
    from opdgrid.v16 import code_properties as P
    plain = "```python\ndef add(a, b):\n    return a + b\n```"
    p = P(plain)
    assert (p["block"], p["parsed"]) == (1, 1) and p["outside_share"] == 0.
    assert [p[k] for k in ("comment_or_docstring", "docstring", "type_hints", "multiple_functions", "import")] == [0.] * 5
    assert p["code_lines"] == 2.
    rich = ("Here is the solution.\n```python\nimport math\nfrom typing import List\n\n# helper\n"
            "def area(r: float) -> float:\n    \"\"\"Area of a circle.\"\"\"\n    return math.pi * r * r\n\n\n"
            "def total(rs: List[float]):\n    return sum(area(r) for r in rs)  # sum\n```\nIt runs in O(n).")
    p = P(rich)
    assert [p[k] for k in ("comment_or_docstring", "docstring", "type_hints", "multiple_functions", "import")] == [1.] * 5
    assert p["code_lines"] == 7. and p["comment_or_docstring"] == float(code_c(rich))
    outside = len("Here is the solution.\n") + len("\nIt runs in O(n).")
    assert abs(p["outside_share"] - outside / len(rich)) < 1e-9
    # each syntax-tree property alone
    one = lambda body: P(f"```python\n{body}\n```")  # noqa: E731
    assert one("def f(a):\n    # note\n    return a")["docstring"] == 0. and one("def f(a):\n    # n\n    return a")[
        "comment_or_docstring"] == 1.
    assert one('"""Module text."""\nx = 1')["docstring"] == 1.
    assert one("class A:\n    'doc'\n    x = 1")["docstring"] == 1.
    assert one("def f(a) -> int:\n    return a")["type_hints"] == 1. and one("def f(*a: int):\n    return a")[
        "type_hints"] == 1.
    assert one("def f(a, *, k: str = ''):\n    return a")["type_hints"] == 1.
    assert one("x: int = 3\ndef f(a):\n    return a")["type_hints"] == 0.   # a variable annotation is not a signature
    assert one("def f(a):\n    def g(b):\n        return b\n    return g(a)")["multiple_functions"] == 1.
    assert one("class A:\n    def f(self):\n        pass\n    async def g(self):\n        pass")["multiple_functions"] == 1.
    assert one("def f():\n    import os\n    return os.sep")["import"] == 1.
    assert one("x = 1\n\n\n# only a comment\n   \ny = 2")["code_lines"] == 2.
    # a block that does not parse: the syntax-tree properties are missing, the text properties stay
    bad = P("Text\n```python\ndef f(:\n    return 1  # c\n```")
    assert bad["parsed"] == 0 and bad["block"] == 1
    assert all(bad[k] is None for k in ("docstring", "type_hints", "multiple_functions", "import"))
    assert bad["code_lines"] == 2. and bad["comment_or_docstring"] == 1. and 0 < bad["outside_share"] < 1
    # an indented block parses after removing the common indentation
    assert P("```python\n    def f(a):\n        return a\n```")["parsed"] == 1
    # no block: every block property is missing, all characters are outside
    none = P("I cannot write this function.")
    assert (none["block"], none["parsed"], none["outside_share"], none["code_lines"]) == (0, None, 1., None)
    assert none["comment_or_docstring"] == 0. and none["docstring"] is None
    empty = P("")
    assert empty["block"] == 0 and empty["outside_share"] is None
    # only the first block is read (the block the existing measure and the tests use)
    two = P("```python\nx = 1\n```\n```python\nimport os\ndef f(a: int):\n    return a\n```")
    assert two["import"] == 0. and two["type_hints"] == 0. and two["code_lines"] == 1.
    for weird in ("```python\n\x00\n```", "```python\n" + "(" * 5000 + "\n```", "```python\n```", "```\n```"):
        assert P(weird)["parsed"] in (0, 1, None)   # never raises


# ================================================================ analysis on synthetic records
def _write_eval(ctx, id, acc, strict=None, fmt=60., r=None, truncated=10., tokens=300.):
    from opdgrid.grid import PAIR
    from opdgrid.util import write_json
    d = ctx.runs / PAIR / id
    d.mkdir(parents=True, exist_ok=True)
    rec = {"acc": acc / 100, "strict_acc": (acc if strict is None else strict) / 100,
           "combined": {"format": fmt / 100, "responses": 8, "truncated": truncated / 100, "mean_tokens": tokens}}
    if r is not None:
        rec["language"] = {"r": r / 100}
    write_json(d / "COMPLETE.json", rec)


def _noise(*k):
    return ((int(hashlib.sha256(repr(k).encode()).hexdigest(), 16) % 7) - 3) * 0.3


def _synthetic_language(ctx, *, gain=30., acc=0.5, skip=()):
    """Grid end points of mgsm-bn and the rl+lang evaluations: r 40 (rl), 90 (rkl), 40 + gain (rl+lang)."""
    from opdgrid.v16 import language_rows
    for row in language_rows(ctx.cfg):
        k = row["key"]
        _write_eval(ctx, row["start"], 30., r=85.)
        _write_eval(ctx, row["rl"], 50., r=40. + _noise(k, "a"), fmt=90.)
        _write_eval(ctx, row["rkl"], 50., r=90. + _noise(k, "b"), fmt=60.)
        if row["new"] not in skip:
            _write_eval(ctx, row["new"], 50. + acc + _noise(k, "c"), r=40. + gain + _noise(k, "d"), fmt=88.)


def _synthetic_limit(ctx, *, acc=0.5, gap=-20., skip=()):
    """Stored grid evaluations and their long-limit versions: the format gap rl - rkl is 30 at the grid limit and
    30 + gap at the long limit; acc(rkl) - acc(rl) = acc at the long limit."""
    from opdgrid.v16 import limit_rows
    for row in limit_rows(ctx.cfg):
        k = row["key"]
        _write_eval(ctx, row["start"], 30., r=85.)
        _write_eval(ctx, row["fkl"], 45., r=88., fmt=65.)
        _write_eval(ctx, row["rl"], 50., r=40., fmt=90., truncated=2.)
        _write_eval(ctx, row["rkl"], 44., r=90., fmt=60., truncated=35.)
        for p, v in (("start", 31.), ("fkl", 47.), ("rl", 50.)):
            if row[f"{p}@long"] not in skip:
                _write_eval(ctx, row[f"{p}@long"], v, r=40. if p == "rl" else 88., fmt=90., truncated=0., tokens=420.)
        if row["rkl@long"] not in skip:
            _write_eval(ctx, row["rkl@long"], 50. + acc + _noise(k, "e"), r=91., fmt=60. - gap + _noise(k, "f"),
                        truncated=1., tokens=700.)


def _response(kind, k):
    doc = '    """Add."""\n' if kind in ("doc", "all") else ""
    hint = " -> int" if kind in ("hint", "all") else ""
    imp = "import math\n" if kind in ("import", "all") else ""
    more = "\n\ndef g(x):\n    return x\n" if kind in ("multi", "all") else ""
    talk = "Explanation: we add the numbers and return them.\n" * (3 if kind in ("talk", "all") else 0)
    return f"{talk}```python\n{imp}def add(a, b){hint}:\n{doc}    return a + b + {k}{more}\n```"


def _write_rows(ctx, id, texts):
    from opdgrid.grid import PAIR
    from opdgrid.util import write_json
    d = ctx.runs / PAIR / id
    d.mkdir(parents=True, exist_ok=True)
    with gzip.open(d / "eval.rows.jsonl.gz", "wt") as handle:
        for i, text in enumerate(texts):
            handle.write(json.dumps({"item": f"i{i // 2}", "sample": i % 2, "text": text}) + "\n")
    write_json(d / "COMPLETE.json", {"acc": 0.5, "strict_acc": 0.5, "combined": {"responses": len(texts)}})


def _synthetic_code(ctx, *, skip_units=(), flip_unit=None):
    """Stored responses: reverse-KL responses carry a docstring in 6 of 8 responses (RLVR: 2 of 8) on every unit
    (on flip_unit the other way round); type hints differ only by noise; everything else is equal."""
    from opdgrid.grid import v16_code_pairs
    for x in v16_code_pairs(ctx.cfg):
        if x["unit"] in skip_units:
            continue
        j = int(hashlib.sha256(repr(x["key"]).encode()).hexdigest(), 16)
        many, few = 6 + j % 2, 2 - j % 2
        if x["unit"] == flip_unit:
            many, few = few, many
        hint_a, hint_b = (j // 2) % 3, (j // 6) % 3
        for id, docs, hints in ((x["rkl"], many, hint_a), (x["rl"], few, hint_b)):
            texts = [_response("doc" if i < docs else "plain", i) for i in range(8)]
            for i in range(hints):
                texts[7 - i] = _response("hint", i)
            _write_rows(ctx, id, texts)


def test_v16_registered_tests_on_synthetic_records(tmp_path):
    from opdgrid.v16 import analyze, report
    ctx = _ctx(tmp_path)
    res = analyze(ctx)
    assert set(res["families"]) == {"language-reward", "eval-limit", "code-properties", "order", "order-confirm"}
    assert all(not F["complete"] for F in res["families"].values())
    for k, r in res["tests"].items():
        assert r["verdict"].startswith("incomplete") and r["p_holm"] is None and r["pairs"] == 0, k
    assert {k: (r["pairs_expected"], r["family"]) for k, r in res["tests"].items()} == {
        "R1": (16, "language-reward"), "R2": (16, "language-reward"), "R3": (16, "language-reward"),
        "V1": (16, "eval-limit"), "V2": (16, "eval-limit"),
        **{f"C{i}": (64, "code-properties") for i in range(1, 8)},
        "O1": (24, "order"), "O2": (24, "order"), "O3": (24, "order"), "O4": (8, "order"),
        "O5": (24, "order"),
        "E1": (32, "order-confirm"), "E2": (16, "order-confirm")}
    assert "incomplete" in report(res)
    _synthetic_confirm(ctx)
    _synthetic_order(ctx)       # first: the end points it shares with A and B are written again below
    _synthetic_language(ctx)
    _synthetic_limit(ctx)
    _synthetic_code(ctx)
    ctx = _ctx(tmp_path)
    res = analyze(ctx)
    T, F = res["tests"], res["families"]
    assert all(f["complete"] for f in F.values())
    assert [F[k]["holm"] for k in ("language-reward", "eval-limit", "code-properties", "order", "order-confirm")] \
        == [3, 2, 7, 5, 2]
    assert T["E1"]["verdict"] == T["E2"]["verdict"] == "supported"
    for k, n, c in (("O1", 24, 12), ("O2", 24, 12), ("O3", 24, 12), ("O4", 8, 8), ("O5", 24, 12)):
        assert (T[k]["pairs"], T[k]["clusters"]) == (n, c) and T[k]["verdict"] == "supported", k
    # A: r rises by 30 pp, more than half of the 50 pp OPD minus RLVR gap; accuracy within the margin
    for k in ("R1", "R2", "R3"):
        assert (T[k]["pairs"], T[k]["clusters"]) == (16, 16)
    assert abs(T["R1"]["mean"] - 30) < 1 and T["R1"]["verdict"] == "supported"
    assert abs(T["R2"]["mean"] - 5) < 1 and T["R2"]["keep_share"] == 0.5 and T["R2"]["verdict"] == "supported"
    assert abs(T["R3"]["mean"] - 0.5) < 1 and T["R3"]["verdict"] == "non-inferior"
    assert T["R1"]["p"] >= max(T["R1"]["p_t"], T["R1"]["p_signflip"]) - 1e-12 and T["R1"]["mde"] > 0
    # B
    assert (T["V1"]["pairs"], T["V1"]["clusters"]) == (16, 16) and T["V1"]["verdict"] == "non-inferior"
    assert abs(T["V2"]["mean"] + 20) < 1 and T["V2"]["verdict"] == "supported"
    # C: 16 clusters with all four units = 64 pairs; the 14B grid pairs are measured only
    for k in (f"C{i}" for i in range(1, 8)):
        assert (T[k]["pairs"], T[k]["pairs_expected"], T[k]["clusters"]) == (64, 64, 16), k
        assert set(T[k]["by_unit"]) == {"mbpp", "kc-algorithm", "kc-leetcode", "kc-taco"}
    assert T["C2"]["property"] == "docstring" and T["C2"]["mean"] > 40 and T["C2"]["same_sign"]
    assert T["C2"]["verdict"] == "separates the methods across tasks (rkl higher)"
    assert T["C1"]["verdict"].startswith("separates")            # a docstring also counts for the existing measure
    assert T["C3"]["verdict"] == "does not separate the methods across tasks"   # type hints: noise only
    for k in ("C5", "C6"):
        assert T[k]["mean"] == 0 and T[k]["verdict"] == "does not separate the methods across tasks"
    M = res["measured"]
    assert M["code"]["pairs_listed"] == 72 and M["code"]["pairs_tested"] == 64 and M["code"]["clusters_tested"] == 16
    assert M["code"]["per_unit"]["docstring"]["mbpp"]["pairs"] == 20        # with the 14B pairs
    assert M["code"]["per_unit"]["docstring"]["kc-taco"]["pairs"] == 16
    assert M["code"]["blocks"]["mbpp"]["rkl"] == {"evaluations": 20, "unparsable": 0., "no_block": 0.}
    assert M["eval_limit"]["grid_limit"] == {"mgsm-bn": 768} and M["eval_limit"]["long_limit"] == 2048
    assert M["eval_limit"]["levels"]["grid limit"]["rkl"]["truncated"] == 35.
    assert M["eval_limit"]["levels"]["long limit"]["rkl"]["evaluations"] == 16
    assert abs(M["eval_limit"]["r(rkl) - r(rl) at the long limit"]["mean"] - 51) < 1e-6
    assert M["language_reward"]["levels"]["new"]["evaluations"] == 16
    text = report(res)
    for needle in ("family language-reward (Holm 3; complete)", "family eval-limit (Holm 2; complete)",
                   "family code-properties (Holm 7; complete)", "separates the methods across tasks"):
        assert needle in text
    # the code cache follows the rows file: a changed evaluation is read again
    from opdgrid.grid import v16_code_pairs
    from opdgrid.v16 import code_eval
    x = v16_code_pairs(ctx.cfg)[0]
    before = code_eval(ctx, x["rkl"])
    assert code_eval(ctx, x["rkl"]) == before
    _write_rows(ctx, x["rkl"], [_response("all", i) for i in range(8)])
    after = code_eval(_ctx(tmp_path), x["rkl"])
    assert after["rows_sha256"] != before["rows_sha256"] and after["values"]["import"] == 100.


def test_v16_negative_results_and_sign_rule(tmp_path):
    from opdgrid.v16 import analyze
    ctx = _ctx(tmp_path)
    _synthetic_language(ctx, gain=10., acc=-6.)     # r rises, but less than half the gap; accuracy drops
    _synthetic_limit(ctx, acc=-5., gap=0.)
    _synthetic_code(ctx, flip_unit="kc-taco")
    T = analyze(ctx)["tests"]
    assert T["R1"]["verdict"] == "supported" and T["R2"]["verdict"] == "not supported"
    assert T["R3"]["verdict"] == "non-inferiority not shown"
    assert T["V1"]["verdict"] == "non-inferiority not shown" and T["V2"]["verdict"] == "not supported"
    # significant on average, but the sign differs on one unit: no "separates" verdict
    assert T["C2"]["p_holm"] < 0.05 and not T["C2"]["same_sign"]
    assert T["C2"]["verdict"].startswith("does not separate the methods across tasks (differs on average")


def test_v16_incomplete_families_have_no_verdict(tmp_path):
    from opdgrid.v16 import analyze, report
    ctx = _ctx(tmp_path)
    _synthetic_language(ctx, skip=("rl+lang/4b/mgsm-bn/s117/eval",))
    _synthetic_limit(ctx, skip=("opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-bn/s87/eval/max2048",))
    _synthetic_code(ctx, skip_units=("kc-leetcode", "kc-taco"))    # the design v14 runs are not finished
    res = analyze(ctx)
    T = res["tests"]
    assert not any(F["complete"] for F in res["families"].values())
    for k in ("R1", "R2", "R3", "V1", "V2"):
        assert T[k]["pairs"] == 15 and T[k]["verdict"].startswith("incomplete (15/16 pairs") and T[k]["p_holm"] is None
    assert all(T[k]["verdict"].startswith("incomplete (0/") for k in ("O1", "O2", "O3", "O4", "O5", "E1", "E2"))
    for k in (f"C{i}" for i in range(1, 8)):
        assert T[k]["pairs"] == 0 and T[k]["verdict"].startswith("incomplete (0/64 pairs")
    # the grid units are still reported as measured
    per = res["measured"]["code"]["per_unit"]["docstring"]
    assert per["mbpp"]["pairs"] == 20 and per["mbpp"]["difference"] > 40 and per["kc-algorithm"]["pairs"] == 20
    assert per["kc-taco"] == {"rkl": None, "rl": None, "difference": None, "pairs": 0, "pairs_listed": 16}
    text = report(res)
    assert "(Holm 7; incomplete)" in text and "separates the methods across tasks (rkl" not in text
    # one family complete, the others not: verdicts only in the complete one
    _synthetic_language(ctx)
    res = analyze(_ctx(tmp_path))
    assert res["families"]["language-reward"]["complete"] and res["tests"]["R1"]["verdict"] == "supported"
    assert res["tests"]["V1"]["verdict"].startswith("incomplete")


# ================================================================ part D: RLVR after another stage
D_SIZES = ("0.6b", "1.7b", "4b")
D_UNITS = ("mgsm-bn", "mgsm-de")


def test_v16_order_ids_dependencies_counts_and_controls(tmp_path):
    from opdgrid.grid import build_plan, build_queue, v16_order_controls, v16_order_runs, v16_sft2_runs, v16_usft_runs
    ctx = _ctx(tmp_path)
    cfg = ctx.cfg
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    runs = v16_order_runs(cfg)
    per = {}
    for a in runs:
        per.setdefault(a["arm"], []).append(a)
    assert {k: len(v) for k, v in per.items()} == {"loss": 24, "teacher": 24, "sft": 24, "usft": 24, "len-sft": 8,
                                                       "len-rkl": 8}
    ids = {a["arm"]: {x["id"] for x in per[a["arm"]]} for a in runs}
    grid3 = [(s, u, seed) for s in D_SIZES for u in D_UNITS for seed in SEEDS]
    assert ids["loss"] == {f"rl+after-fkl/{s}/{u}/s{seed}" for s, u, seed in grid3}
    assert ids["teacher"] == {f"rl+after-rkl_sample-8b/{s}/{u}/s{seed}" for s, u, seed in grid3}
    assert ids["sft"] == {f"rl+after-sft2/{s}/{u}/s{seed}" for s, u, seed in grid3}
    assert ids["usft"] == {f"rl+after-sft2u/{s}/{u}/s{seed}" for s, u, seed in grid3}
    assert ids["len-sft"] == {f"rl+r2048/{s}/mgsm-bn/s{seed}" for s in D_SIZES[:2] for seed in SEEDS}
    assert ids["len-rkl"] == {f"rl+r2048+after-rkl_sample/{s}/mgsm-bn/s{seed}" for s in D_SIZES[:2] for seed in SEEDS}
    # the controls are finished runs of earlier designs, all in the queue and none in a v16 block
    controls = v16_order_controls(cfg)
    assert len(controls) == 24
    for c in controls:
        s, u, seed = c["key"]
        assert c["sft"] == {"run": f"rl/{s}/{u}/s{seed}", "eval": f"rl/{s}/{u}/s{seed}/eval",
                            "start": f"handoff/{s}/s{seed}", "start_eval": f"start/{s}/s{seed}/{u}"}
        assert c["rkl"] == {"run": f"rl+after-rkl_sample/{s}/{u}/s{seed}",
                            "eval": f"rl+after-rkl_sample/{s}/{u}/s{seed}/eval",
                            "start": f"opd/{s}/30b-a3b/T-def+rkl_sample/{u}/s{seed}",
                            "start_eval": f"opd/{s}/30b-a3b/T-def+rkl_sample/{u}/s{seed}/eval"}
        for id in list(c["sft"].values()) + list(c["rkl"].values()):
            assert id in by and not by[id]["block"].startswith("v16"), id
        assert by[c["rkl"]["run"]]["block"] == ("v13-relay" if s == "1.7b" else "v12-relay")
    # the RLVR stage after a checkpoint is the design v12 second-stage task (the 1.7B one carries no tail adapter)
    model = by["rl+after-rkl_sample/1.7b/mgsm-bn/s97"]
    starts = {"loss": "opd/{s}/30b-a3b/T-def/{u}/s{seed}", "teacher": "opd/{s}/8b/T-def+rkl_sample/{u}/s{seed}",
              "sft": "handoff+sft2/{s}/s{seed}", "usft": "handoff+sft2-{l}/{s}/s{seed}"}
    first = {"loss": "fkl", "teacher": "rkl_sample-8b", "sft": "sft2", "usft": "sft2u"}
    for arm in ("loss", "teacher", "sft", "usft"):
        for a in per[arm]:
            t, s = by[a["id"]], a["id"].split("/")[1]
            start = starts[arm].format(s=s, u=a["unit"], seed=a["seed"], l=a["unit"].split("-")[1])
            assert t["block"] == f"v16-order-{arm}" and t["deps"] == [start] and start in by
            assert set(t["params"]) == set(model["params"])
            assert t["params"] == dict(model["params"], student=a["student"], unit=a["unit"], seed=a["seed"],
                                       start=start, relay={"stage": 2, "first": first[arm], "second": "rl"})
            assert by[f"{a['id']}/eval"]["deps"] == [a["id"]] and by[f"{a['id']}/eval"]["params"]["language"]
            assert f"{a['id']}/curve" not in by and a["start_eval"] in by
    assert by["opd/4b/8b/T-def+rkl_sample/mgsm-de/s127"]["block"].startswith(("v4", "v5"))
    # the second SFT stage: one per student and seed, its start evaluations on both units
    sft2 = v16_sft2_runs(cfg)
    assert len(sft2) == 12 and {x["id"] for x in sft2} == {f"handoff+sft2/{s}/s{seed}" for s in D_SIZES for seed in SEEDS}
    for x in sft2:
        t, h = by[x["id"]], by[x["start"]]
        assert t["block"] == "v16-order-sft-setup" and t["kind"] == "train" and t["deps"][0] == x["start"]
        assert t["deps"][1:] == h["deps"] and x["start"] == x["id"].replace("handoff+sft2", "handoff")
        assert t["params"] == dict(h["params"], start=x["start"], sft_stage=2, updates=128, snapshot_every=25)
        assert abs(t["hours"] - h["hours"] * 128 / 32) < 0.011
        assert set(x["evals"]) == set(D_UNITS)
        for u, id in x["evals"].items():
            assert id == x["id"].replace("handoff+sft2", "start+sft2") + f"/{u}"
            assert by[id]["deps"] == [x["id"]] and by[id]["params"]["adapter"] == x["id"]
            assert by[id]["params"] == dict(by[id.replace("start+sft2", "start")]["params"], adapter=x["id"],
                                            language=True)
    # the second SFT stage on one unit: one per student, unit and seed; the mixed stage's task with the targets of
    # that unit alone, read from their first one; its own start evaluation on the unit
    usft = v16_usft_runs(cfg)
    assert len(usft) == 24 and {x["id"] for x in usft} == {f"handoff+sft2-{u[5:]}/{s}/s{seed}" for s, u, seed in grid3}
    for x in usft:
        t, s, u = by[x["id"]], x["id"].split("/")[1], x["unit"]
        mixed = by[f"handoff+sft2/{s}/s{x['seed']}"]
        assert t["block"] == "v16-order-usft-setup" and t["kind"] == "train"
        assert t["deps"] == [f"handoff/{s}/s{x['seed']}", f"targets/30b-a3b/{u}/s{x['seed']}"]
        assert t["params"] == dict(mixed["params"], units=[u], sequence_offset=0)
        assert t["hours"] == mixed["hours"] and t["gpus"] == mixed["gpus"]
        id = f"start+sft2-{u[5:]}/{s}/s{x['seed']}/{u}"
        assert x["evals"] == {u: id} and by[id]["deps"] == [x["id"]] and by[id]["block"] == "v16-order-usft-setup"
        assert by[id]["params"] == dict(by[f"start/{s}/s{x['seed']}/{u}"]["params"], adapter=x["id"], language=True)
        run = by[f"rl+after-sft2u/{s}/{u}/s{x['seed']}"]
        assert run["deps"] == [x["id"]] and [a for a in per["usft"] if a["id"] == run["id"]][0]["start_eval"] == id
    # 2048 responses: the grid RLVR task (from the handoff) and the second-stage task (from reverse KL), each with
    # its final evaluation and a held-out curve
    for a in per["len-sft"] + per["len-rkl"]:
        t, c = by[a["id"]], by[f"{a['id']}/curve"]
        assert t["block"] == "v16-order-length" and c["block"] == "v16-order-length-curve"
        assert t["params"]["updates"] == 512 and t["params"]["rollout_budget"] == 2048
        assert t["params"]["snapshot_every"] == 25 and t["deps"] == [a["start"]]
        assert c["params"]["curve"] and (c["params"]["limit"], c["params"]["samples"]) == (64, 4)
        assert c["deps"] == [a["id"]] and by[f"{a['id']}/eval"]["deps"] == [a["id"]]
        s = a["id"].split("/")[1]
        if a["arm"] == "len-sft":
            base = by[f"rl/{s}/mgsm-bn/s{a['seed']}"]
            assert t["params"] == dict(base["params"], updates=512, rollout_budget=2048, snapshot_every=25)
            assert abs(t["hours"] - 4 * base["hours"]) < 0.011
        else:
            assert t["params"]["cycle_offset"] == 1 and t["params"]["relay"]["first"] == "rkl_sample"
            assert a["start"] == f"opd/{s}/30b-a3b/T-def+rkl_sample/mgsm-bn/s{a['seed']}"
    counts = {}
    for t in tasks:
        if t["block"].startswith("v16-order"):
            counts[(t["block"], t["kind"])] = counts.get((t["block"], t["kind"]), 0) + 1
    assert counts == {("v16-order-sft-setup", "train"): 12, ("v16-order-sft-setup", "eval"): 24,
                      ("v16-order-loss", "train"): 24, ("v16-order-loss", "eval"): 24,
                      ("v16-order-teacher", "train"): 24, ("v16-order-teacher", "eval"): 24,
                      ("v16-order-sft", "train"): 24, ("v16-order-sft", "eval"): 24,
                      ("v16-order-usft-setup", "train"): 24, ("v16-order-usft-setup", "eval"): 24,
                      ("v16-order-usft", "train"): 24, ("v16-order-usft", "eval"): 24,
                      ("v16-order-length", "train"): 16, ("v16-order-length", "eval"): 16,
                      ("v16-order-length-curve", "eval"): 16}
    # plans: the second stage counts the items as the next pass; the long run from the handoff as the first
    ctx.complete = lambda id: {"adapter": __file__, "adapter_sha256": "0" * 64, "updates": 128, "responses": 512}
    a, b = build_plan(ctx, by["rl+after-fkl/1.7b/mgsm-bn/s97"]), build_plan(ctx, model)
    assert a["steps"] == b["steps"] and a["steps"][0]["cycle"] == 1 and len(a["steps"]) == 128
    assert a["rollout_budget"] == 512 and a["relay"]["stage1"] == "opd/1.7b/30b-a3b/T-def/mgsm-bn/s97"
    assert {k: v for k, v in a.items() if k not in ("start", "relay")} == \
        {k: v for k, v in b.items() if k not in ("start", "relay")}
    long_a, long_b = build_plan(ctx, by["rl+r2048/0.6b/mgsm-bn/s87"]), \
        build_plan(ctx, by["rl+r2048+after-rkl_sample/0.6b/mgsm-bn/s87"])
    grid_rl = build_plan(ctx, by["rl/0.6b/mgsm-bn/s87"])
    assert len(long_a["steps"]) == len(long_b["steps"]) == 512 and long_a["rollout_budget"] == 2048
    assert long_a["steps"][:128] == grid_rl["steps"] and long_a["steps"][0]["cycle"] == 0
    assert long_b["steps"][0]["cycle"] == 1 and [x["item"] for x in long_b["steps"]] == [x["item"] for x in long_a["steps"]]
    # a missing control is an error of the queue, not a silent gap
    with pytest.raises(ValueError, match="control"):
        build_queue(_ctx(tmp_path, extra={"v13": {"relay": None}}))


def test_v16_second_sft_stage_plan_continues_the_handoff(grid_env, grid_overrides, tmp_path):
    """plan "handoff" with sft_stage: starts from the handoff adapter, same targets and order continued after the
    part the handoff used, its own number of updates; the handoff's own plan is unchanged by the new key."""
    from opdgrid.grid import Context, build_plan, build_queue, load_config, run_queue
    over = _v16_overrides(grid_env, tmp_path / "runs")
    ctx = Context(load_config(overrides=over), root=tmp_path)
    by = {t["id"]: t for t in build_queue(ctx)}
    hand, more = by["handoff/0.6b/s1"], by["handoff+sft2/0.6b/s1"]
    while ctx.complete("handoff/0.6b/s1") is None:
        assert run_queue(ctx, log=lambda m: None, max_tasks=1) == 1
    h, m = build_plan(ctx, hand), build_plan(ctx, more)
    assert "start" not in h and "sft_stage" not in h and len(h["steps"]) == 2 and len(h["targets"]) == 4
    assert m["start"]["task"] == "handoff/0.6b/s1" and m["start"]["sha256"] == ctx.complete("handoff/0.6b/s1")["adapter_sha256"]
    assert m["sft_stage"] == {"stage": 2, "start": "handoff/0.6b/s1", "updates": 3, "batch": 2, "sequence_offset": 4,
                              "stage1_updates": 2, "units": hand["params"]["units"],
                              "verified_targets": m["sft_stage"]["verified_targets"], "sequences": 6,
                              "distinct_targets": len({(x["item"], x["unit"]) for x in m["targets"]}), "passes":
                              6 / len({(x["item"], x["unit"]) for x in m["targets"]})}
    assert len(m["steps"]) == 3 and len(m["targets"]) == 6 and m["snapshot_every"] == 2
    assert (m["kind"], m["lr"], m["seed"]) == (h["kind"], h["lr"], h["seed"])
    # the continued sequence: a handoff of 2 + 3 updates would train on the handoff's targets, then on these
    longer = json.loads(json.dumps(ctx.cfg))
    longer["train"]["handoff"]["updates"] = 5
    full = build_plan(Context(longer, root=tmp_path), hand)
    assert full["targets"][:4] == h["targets"] and full["targets"][4:] == m["targets"]
    # the stage on one unit: only that unit's verified targets, in the handoff's order for the unit from its first
    # one, cycled over as often as the same number of updates needs; the plan records targets and passes
    from opdgrid.util import read_json
    one = build_plan(ctx, by["handoff+sft2-ru/0.6b/s1"])
    verified = [x for x, v in read_json(ctx.runs / "grid" / "targets/30b-a3b/mgsm-ru/s1" / "targets.json").items() if v]
    assert {x["unit"] for x in one["targets"]} == {"mgsm-ru"} == set(one["composition"]) and len(one["targets"]) == 6
    assert len(one["steps"]) == len(m["steps"]) == 3 and one["start"] == m["start"]
    assert {x["item"] for x in one["targets"]} <= set(verified)
    in_hand = [x["item"] for x in full["targets"] if x["unit"] == "mgsm-ru"]
    n = len(verified)
    k = min(n, len(in_hand), 6)
    assert k and [x["item"] for x in one["targets"]][:k] == in_hand[:k]
    assert [x["item"] for x in one["targets"]] == [one["targets"][k % n]["item"] for k in range(6)]      # cycled
    assert one["sft_stage"] == dict(m["sft_stage"], sequence_offset=0, units=["mgsm-ru"],
                                    verified_targets={"mgsm-ru": n}, sequences=6, distinct_targets=min(n, 6),
                                    passes=6 / min(n, 6))
    assert {k: v for k, v in one.items() if k not in ("targets", "sft_stage", "composition")} == \
        {k: v for k, v in m.items() if k not in ("targets", "sft_stage", "composition")}
    none = json.loads(json.dumps(by["handoff+sft2-ru/0.6b/s1"]))
    none["params"]["target_tasks"] = {"mgsm-ru": "targets/none"}
    (ctx.runs / "grid" / "targets/none").mkdir(parents=True)
    (ctx.runs / "grid" / "targets/none" / "targets.json").write_text(json.dumps({x: None for x in verified}))
    with pytest.raises(RuntimeError, match="no verified target"):
        build_plan(ctx, none)
    bad = json.loads(json.dumps(more))
    bad["params"]["start"] = "handoff/1.7b/s2"     # not finished
    with pytest.raises(RuntimeError):
        build_plan(ctx, bad)


def _synthetic_order(ctx, *, sft2_after=45., usft_after=57., skip=()):
    """r of every start checkpoint and end point of part D: RLVR from the handoff loses 45 pp (512 responses) and 65
    pp (2048), from OPD checkpoints 1 to 8 pp, from the second SFT stage 86 - sft2_after."""
    from opdgrid.grid import PAIR
    from opdgrid.util import write_json
    from opdgrid.v16 import order_rows
    R = order_rows(ctx.cfg)
    start = {"sft": 85., "rkl": 90., "loss": 88., "teacher": 89., "more_sft": 86., "unit_sft": 87., "len-sft": 85.,
             "len-rkl": 90.}
    end = {"sft": 40., "rkl": 89., "loss": 80., "teacher": 84., "more_sft": sft2_after, "unit_sft": usft_after,
           "len-sft": 20., "len-rkl": 85.}
    for arm, by in R.items():
        for key, x in by.items():
            _write_eval(ctx, x["start_eval"], 40., r=start[arm], fmt=60.)
            if x["eval"] not in skip:
                _write_eval(ctx, x["eval"], 50., r=end[arm] + _noise(key, arm), fmt=90.)
            if arm.startswith("len-"):
                drop = 12. if arm == "len-sft" else 2.
                d = ctx.runs / PAIR / f"{x['run']}/curve"
                d.mkdir(parents=True, exist_ok=True)
                write_json(d / "COMPLETE.json", {"curve": True, "points": {
                    str(k): {"acc": 0.5, "format": 0.6 + k / 2000, "language": {"r": (start[arm] - drop * k / 100) / 100}}
                    for k in (0, 25, 50, 75, 512)}})
            if arm == "sft":   # a stored design v13 probe of the handoff
                d = ctx.runs / PAIR / f"{x['start_eval']}/probe"
                d.mkdir(parents=True, exist_ok=True)
                write_json(d / "COMPLETE.json", {"passes": {"sampled": {"entropy": 0.5}, "greedy": {"entropy": 0.4}}})


def test_v16_order_tests_on_synthetic_records(tmp_path):
    from opdgrid.v16 import analyze, report
    ctx = _ctx(tmp_path)
    _synthetic_order(ctx)
    res = analyze(ctx)
    T = res["tests"]
    assert res["families"]["order"] == {"tests": ["O1", "O2", "O3", "O4", "O5"], "complete": True, "alpha": 0.05,
                                       "holm": 5}
    assert not res["families"]["order-confirm"]["complete"]
    assert abs(T["O1"]["mean"] - 37) < 1 and abs(T["O2"]["mean"] - 40) < 1 and abs(T["O3"]["mean"] + 40) < 1
    assert abs(T["O4"]["mean"] - 60) < 1 and abs(T["O5"]["mean"] + 29) < 1     # (57 - 87) - (89 - 90)
    assert [T[k]["alternative"] for k in ("O1", "O2", "O3", "O4", "O5")] == ["greater", "greater", "less", "greater",
                                                                             "less"]
    assert all(T[k]["verdict"] == "supported" and T[k]["p_holm"] < 0.05 for k in ("O1", "O2", "O3", "O4", "O5"))
    assert T["O5"]["estimand"] == "d(after unit-only SFT) - d(after rkl) < 0" and T["O5"]["pairs"] == 24
    assert set(T["O1"]["by_unit"]) == {"mgsm-bn", "mgsm-de"} and set(T["O4"]["by_unit"]) == {"mgsm-bn"}
    M = res["measured"]["order"]
    U = M["unit_sft"]      # measured only: against the handoff and the mixed second stage, and the checkpoint's own r
    assert abs(U["d_vs_sft"]["mean"] - 15) < 1 and abs(U["d_vs_more_sft"]["mean"] - 11) < 1
    assert U["r_vs_handoff"]["mean"] == 2. and U["r_vs_rkl"]["mean"] == -3.
    assert all(U[k]["measured_only"] and U[k]["pairs"] == 24 and "p_holm" not in U[k] for k in U if k != "stages")
    assert U["stages"] == {} and abs(M["arms"]["unit_sft"]["d"] + 30) < 1
    assert abs(M["arms"]["sft"]["d"] + 45) < 1 and abs(M["arms"]["rkl"]["d"] + 1) < 1
    assert M["arms"]["sft"]["pairs"] == 24 and M["arms"]["len-rkl"]["pairs"] == 8
    assert M["arms"]["sft"]["start_entropy"] == {"mean": 0.5, "probes": 24}
    assert "start_entropy" not in M["arms"]["more_sft"] and "start_entropy" not in M["arms"]["teacher"]   # no probe
    assert M["arms"]["loss"]["end"]["format"] == 90. and M["arms"]["loss"]["start"]["r"] == 88.
    curves = M["curves"]["runs"]
    assert len(curves) == 16
    assert curves["rl+r2048/0.6b/mgsm-bn/s87"]["first_update_r_below_start"] == 50       # 12 pp per 100 updates
    assert curves["rl+r2048+after-rkl_sample/0.6b/mgsm-bn/s87"]["first_update_r_below_start"] == 512
    assert list(M["curves"]["mean"]["len-sft"]) == ["0", "25", "50", "75", "512"]
    text = report(res)
    assert "family order (Holm 5; complete)" in text and "r(unit-only SFT checkpoint) - r(handoff): +2.00" in text
    assert "r is more than 5 pp below the start from update 50" in text
    # more SFT protects as well as OPD: O3 is not supported, the others stay
    other = _ctx(tmp_path / "b")
    _synthetic_order(other, sft2_after=85., usft_after=86.)
    T = analyze(other)["tests"]
    assert T["O3"]["verdict"] == T["O5"]["verdict"] == "not supported" and T["O1"]["verdict"] == "supported"
    # one end point missing: the family has no verdict
    part = _ctx(tmp_path / "c")
    _synthetic_order(part, skip=("rl+after-fkl/4b/mgsm-de/s117/eval",))
    res = analyze(part)
    assert not res["families"]["order"]["complete"] and res["tests"]["O1"]["pairs"] == 23
    assert all(res["tests"][k]["verdict"].startswith("incomplete") and res["tests"][k]["p_holm"] is None
               for k in ("O1", "O2", "O3", "O4", "O5"))
    assert res["tests"]["O2"]["pairs"] == 24 and "(Holm 5; incomplete)" in report(res)
    # a control that is not finished (the v12 relay run) leaves O3 without pairs
    late = _ctx(tmp_path / "d")
    _synthetic_order(late, skip=tuple(f"rl+after-rkl_sample/{s}/{u}/s{seed}/eval" for s in D_SIZES for u in D_UNITS
                                      for seed in SEEDS))
    res = analyze(late)
    assert res["tests"]["O3"]["pairs"] == res["tests"]["O5"]["pairs"] == 0 and res["tests"]["O1"]["pairs"] == 24
    assert res["measured"]["order"]["arms"]["rkl"]["pairs"] == 0


# ================================================================ part E: confirmation on new seeds
E_SEEDS = (581, 591, 601, 611, 621, 631, 641, 651)
E_SIZES = ("1.7b", "4b")


def _others(tasks):
    return [t for t in tasks if not t["block"].startswith("v16-confirm")]


def test_v16_confirm_ids_dependencies_counts_reuse_and_exclusions(tmp_path):
    from opdgrid.grid import build_plan, build_queue, v16_confirm_plan
    ctx = _ctx(tmp_path)
    cfg = ctx.cfg
    tasks = build_queue(ctx)
    by = {t["id"]: t for t in tasks}
    where = {t["id"]: i for i, t in enumerate(tasks)}
    P = v16_confirm_plan(cfg, _others(tasks))
    cells = {c["key"]: c for c in P["cells"]}
    assert set(cells) == {(s, u, seed) for s in E_SIZES for u in D_UNITS for seed in E_SEEDS} and len(cells) == 32
    # the optional 0.6B cells at 541-571 are left out on both units: design v9 ran RLVR there
    assert [(x["student"], x["unit"], x["seed"]) for x in P["excluded"]] == \
        [("Qwen/Qwen3-0.6B", u, seed) for u in D_UNITS for seed in (541, 551, 561, 571)]
    for x in P["excluded"]:
        assert f"rl+lrsel/0.6b/{x['unit']}/s{x['seed']}" in x["reason"] and "already in the queue" in x["reason"]
        assert f"handoff/0.6b/s{x['seed']}" in by
    # reused: on mgsm-bn the start evaluation (v14-setup) and the grid-limit RLVR run of v14-long, identical tasks
    assert sorted(P["reused"]) == sorted([f"start/{s}/s{seed}/mgsm-bn" for s in E_SIZES for seed in E_SEEDS] +
                                         [f"rl/{s}/mgsm-bn/s{seed}" for s in E_SIZES for seed in E_SEEDS])
    grid_rl = by["rl/1.7b/mgsm-bn/s87"]
    for key, c in cells.items():
        s, u, seed = key
        h = f"handoff/{s}/s{seed}"
        assert c["handoff"] == h and by[h]["block"] == "v14-seed-setup"        # no new handoff
        assert c["prior_known"] == ([f"rl+len2048/{s}/mgsm-bn/s{seed}"] if u == "mgsm-bn" else [])
        ids = {"start": f"start/{s}/s{seed}/{u}", "rl": f"rl/{s}/{u}/s{seed}",
               "rkl": f"opd/{s}/30b-a3b/T-def+rkl_sample/{u}/s{seed}",
               "rkl>rl": f"rl+after-rkl_sample/{s}/{u}/s{seed}",
               "rl>rkl": f"opd/{s}/30b-a3b/T-def+rkl_sample+after-rl/{u}/s{seed}"}
        assert (c["start_eval"], c["rl"], c["rkl"], c["rkl>rl"], c["rl>rkl"]) == tuple(ids.values())
        blocks = {"start": "v14-setup" if u == "mgsm-bn" else "v16-confirm-setup",
                  "rl": "v14-long" if u == "mgsm-bn" else "v16-confirm-rl", "rkl": "v16-confirm-rkl",
                  "rkl>rl": "v16-confirm-relay", "rl>rkl": "v16-confirm-relay"}
        deps = {"start": [h], "rl": [h], "rkl": [h], "rkl>rl": [ids["rkl"]], "rl>rkl": [ids["rl"]]}
        for name, id in ids.items():
            t = by[id]
            assert t["block"] == blocks[name] and t["deps"] == deps[name], id
            if name != "start":
                e = by[f"{id}/eval"]
                assert e["deps"] == [id] and e["params"]["language"] and e["block"] == t["block"]
                assert t["params"]["snapshot_every"] == 25 and t["params"]["seed"] == seed
        # the grid plans: RLVR is the grid RLVR task, the second stages carry the design v12 settings
        rl = by[ids["rl"]]["params"]
        assert {k: v for k, v in rl.items() if k != "snapshot_every"} == \
            dict(grid_rl["params"], student=rl["student"], unit=u, seed=seed, start=h)
        assert by[ids["rkl>rl"]]["params"] == dict(by["rl+after-rkl_sample/1.7b/mgsm-bn/s87"]["params"],
                                                   student=rl["student"], unit=u, seed=seed, start=ids["rkl"])
        assert by[ids["rkl"]]["params"] == dict(by["opd/1.7b/30b-a3b/T-def+rkl_sample/mgsm-bn/s87"]["params"],
                                                student=rl["student"], unit=u, seed=seed, start=h, snapshot_every=25)
        second = by[ids["rl>rkl"]]["params"]
        assert second == dict(by[ids["rkl"]]["params"], start=ids["rl"], cycle_offset=1,
                              relay={"stage": 2, "first": "rl", "second": "rkl_sample"})
        # the tasks sit with v16, before the v14 handoff they wait for
        assert where[ids["rkl"]] < where[h] and tasks[where[ids["rkl"]]]["block"].startswith("v16")
    counts = {}
    for t in tasks:
        if t["block"].startswith("v16-confirm"):
            counts[(t["block"], t["kind"])] = counts.get((t["block"], t["kind"]), 0) + 1
    assert counts == {("v16-confirm-setup", "eval"): 16, ("v16-confirm-rl", "train"): 16, ("v16-confirm-rl", "eval"): 16,
                      ("v16-confirm-rkl", "train"): 32, ("v16-confirm-rkl", "eval"): 32,
                      ("v16-confirm-relay", "train"): 64, ("v16-confirm-relay", "eval"): 64}
    assert by["opd/4b/30b-a3b/T-def+rkl_sample/mgsm-de/s651"]["gpus"] == by["opd/4b/30b-a3b/T-def+rkl_sample/mgsm-de/s87"]["gpus"]
    # plans: the same plan as the grid run of the same kind at a grid seed, the second stage as the next pass
    ctx.complete = lambda id: {"adapter": __file__, "adapter_sha256": "0" * 64, "updates": 128, "responses": 512}
    a = build_plan(ctx, by["rl+after-rkl_sample/4b/mgsm-de/s601"])
    assert a["rollout_budget"] == 512 and len(a["steps"]) == 128 and a["steps"][0]["cycle"] == 1
    assert a["relay"]["stage1"] == "opd/4b/30b-a3b/T-def+rkl_sample/mgsm-de/s601"
    b = build_plan(ctx, by["opd/4b/30b-a3b/T-def+rkl_sample+after-rl/mgsm-bn/s601"])
    assert b["objective"] == "rkl_sample" and b["steps"][0]["cycle"] == 1 and b["relay"]["stage1"] == "rl/4b/mgsm-bn/s601"
    first = build_plan(ctx, by["opd/4b/30b-a3b/T-def+rkl_sample/mgsm-bn/s601"])
    assert first["steps"][0]["cycle"] == 0 and [x["item"] for x in first["steps"]] == [x["item"] for x in b["steps"]]


def test_v16_confirm_refuses_cells_with_an_earlier_rlvr_or_relay_run(tmp_path):
    from opdgrid.grid import build_queue, task, v16_confirm_plan
    ctx = _ctx(tmp_path)
    cfg = ctx.cfg
    others = _others(build_queue(ctx))
    by = {t["id"]: t for t in others}
    assert len(v16_confirm_plan(cfg, others)["cells"]) == 32

    def with_task(id, **params):
        return others + [task(id, "x", "train", deps=[], hours=1., **params)]
    S, h = "Qwen/Qwen3-4B", "handoff/4b/s611"
    # another RLVR run on a registered cell: an error, not a silent reuse
    extra = with_task("rl+lrsel/4b/mgsm-de/s611", plan="rl", student=S, unit="mgsm-de", seed=611, start=h)
    with pytest.raises(ValueError, match="already in the queue for \\(4b, mgsm-de, s611\\): rl\\+lrsel/4b/mgsm-de/s611"):
        v16_confirm_plan(cfg, extra)
    # a relay stage (here an OPD second stage after some other run) counts too
    extra = with_task("opd/4b/8b/T-def+rkl_sample+after-x/mgsm-de/s611", plan="opd", student=S, unit="mgsm-de",
                      seed=611, start=h, relay={"stage": 2, "first": "x", "second": "rkl_sample"})
    with pytest.raises(ValueError, match="already in the queue"):
        v16_confirm_plan(cfg, extra)
    # a first-stage OPD run of another teacher or another unit or seed does not
    extra = with_task("opd/4b/8b/T-def+rkl_sample/mgsm-de/s611", plan="opd", student=S, unit="mgsm-de", seed=611, start=h)
    extra += [task("rl+x/4b/mgsm-ja/s611", "x", "train", deps=[], hours=1., plan="rl", student=S, unit="mgsm-ja",
                   seed=611, start=h)]
    assert len(v16_confirm_plan(cfg, extra)["cells"]) == 32
    # the needed run exists with another plan: an error (it would not be the registered run)
    changed = [dict(t, params=dict(t["params"], rollout_max_new=2048)) if t["id"] == "rl/4b/mgsm-bn/s611" else t
               for t in others]
    with pytest.raises(ValueError, match="rl/4b/mgsm-bn/s611"):
        v16_confirm_plan(cfg, changed)
    # without the registered exception the 2048-limit runs of v14-long stop the mgsm-bn cells
    strict = json.loads(json.dumps(cfg))
    strict["v16"]["confirm"]["known_prior"] = []
    with pytest.raises(ValueError, match="rl\\+len2048/1.7b/mgsm-bn/s581"):
        v16_confirm_plan(strict, others)
    with pytest.raises(ValueError, match="rl\\+len2048"):
        build_queue(_ctx(tmp_path, extra={"v16": {"confirm": {"known_prior": []}}}))
    # a registered student without a handoff at a seed: an error; an optional one is left out with the reason
    with pytest.raises(ValueError, match="handoff/1.7b/s541 is not in the queue"):
        build_queue(_ctx(tmp_path, extra={"v16": {"confirm": {"seeds": [541]}}}))
    opt = json.loads(json.dumps(cfg))
    opt["v16"]["confirm"]["optional"] = [{"student": "Qwen/Qwen3-4B", "seeds": [999]},
                                         {"student": "Qwen/Qwen3-0.6B", "seeds": [581]}]
    P = v16_confirm_plan(opt, others)
    assert [x["reason"] for x in P["excluded"]] == ["handoff/4b/s999 is not in the queue (no handoff at this seed)"] * 2
    assert {c["key"] for c in P["cells"]} >= {("0.6b", "mgsm-bn", 581), ("0.6b", "mgsm-de", 581)}   # a clean cell stays
    assert "rl/0.6b/mgsm-bn/s581" in by


def _synthetic_confirm(ctx, *, after_opd=-2., opd_after=35., skip=()):
    """r of every end point of part E: RLVR from the handoff loses 40 pp, RLVR after OPD after_opd; OPD after RLVR
    gains opd_after."""
    from opdgrid.v16 import confirm_rows
    for row in confirm_rows(ctx):
        k = row["key"]
        values = {"start": 85., "rl": 45. + _noise(k, "a"), "rkl": 90.}
        values["rkl>rl"] = 90. + after_opd + _noise(k, "b")
        values["rl>rkl"] = values["rl"] + opd_after + _noise(k, "c")
        for point, r in values.items():
            if row[point] not in skip:
                _write_eval(ctx, row[point], 50., r=r, fmt=70.)


def test_v16_confirm_tests_on_synthetic_records(tmp_path):
    from opdgrid.v16 import analyze, report
    ctx = _ctx(tmp_path)
    _synthetic_confirm(ctx)
    res = analyze(ctx)
    T = res["tests"]
    assert res["families"]["order-confirm"] == {"tests": ["E1", "E2"], "complete": True, "alpha": 0.05, "holm": 2}
    assert (T["E1"]["pairs"], T["E1"]["pairs_expected"], T["E1"]["clusters"]) == (32, 32, 16)
    assert (T["E2"]["pairs"], T["E2"]["pairs_expected"], T["E2"]["clusters"]) == (16, 16, 16)
    assert abs(T["E1"]["mean"] - 38) < 1 and abs(T["E2"]["mean"] - 35) < 1
    assert T["E1"]["verdict"] == T["E2"]["verdict"] == "supported" and T["E1"]["p_holm"] < 0.05
    assert set(T["E1"]["by_unit"]) == {"mgsm-bn", "mgsm-de"} and set(T["E2"]["by_unit"]) == {"mgsm-bn"}
    assert T["E1"]["by_unit"]["mgsm-bn"]["pairs"] == T["E1"]["by_unit"]["mgsm-de"]["pairs"] == 16   # equal weight
    M = res["measured"]["confirm"]
    assert M["cells"] == 32 and len(M["excluded"]) == 8 and len(M["reused"]) == 32
    assert M["known_prior"] == sorted(f"rl+len2048/{s}/mgsm-bn/s{seed}" for s in E_SIZES for seed in E_SEEDS)
    term = M["terms"]["mgsm-de 4b"]
    assert abs(term["r(rkl>rl) - r(rkl)"] + 2) < 1 and abs(term["r(rl) - r(start)"] + 40) < 1
    assert term["pairs_after_opd"] == term["pairs_after_sft"] == term["pairs_opd_after_rl"] == 8
    assert M["levels"]["mgsm-bn"]["rkl"]["r"] == 90. and M["levels"]["mgsm-de"]["start"]["evaluations"] == 16
    text = report(res)
    assert "family order-confirm (Holm 2; complete)" in text and "left out (8 cells" in text
    # RLVR after OPD loses as much as RLVR after the handoff, and OPD after RLVR adds nothing: not supported
    other = _ctx(tmp_path / "b")
    _synthetic_confirm(other, after_opd=-40., opd_after=0.)
    T = analyze(other)["tests"]
    assert T["E1"]["verdict"] == T["E2"]["verdict"] == "not supported"
    # one end point missing (an mgsm-de pair): E1 loses a pair and the family has no verdict, E2 included
    part = _ctx(tmp_path / "c")
    _synthetic_confirm(part, skip=("rl+after-rkl_sample/4b/mgsm-de/s631/eval",))
    res = analyze(part)
    assert not res["families"]["order-confirm"]["complete"]
    assert res["tests"]["E1"]["pairs"] == 31 and res["tests"]["E2"]["pairs"] == 16
    assert all(res["tests"][k]["verdict"].startswith("incomplete") and res["tests"][k]["p_holm"] is None
               for k in ("E1", "E2"))
    assert "(Holm 2; incomplete)" in report(res)


# ================================================================ the real worker path on tiny models
RU = "У Тома яблок"
EN = "Tom has apples"


def _fake_russian_sampler(monkeypatch, state):
    """While state["on"]: a student response to the Russian fixture question is written by rule, by its sampling seed
    (so a resumed run draws the same responses), with the right answer read from the question:
      0  Russian reasoning, right answer line     strict 1, language 1   reward 1
      1  English reasoning, right answer line     strict 1, language 0   reward 0 (correct, not in the language)
      2  Russian reasoning, wrong answer line     strict 0, language 1   reward 0
      3  right answer line only                   strict 1, no letters   reward 0
    state["stop_after"] = (updates file, n): the first call after that file holds n rows raises KeyboardInterrupt
    (once), which is what the worker's signal handler does on SIGINT / SIGTERM."""
    import re
    from opdgrid.runtime import Runtime
    real = Runtime.sample

    def sample(self, network, prompts, seeds, *, max_new, **kw):
        if not state["on"]:
            return real(self, network, prompts, seeds, max_new=max_new, **kw)
        stop = state.get("stop_after")
        if stop and stop[0].exists() and len(stop[0].read_text().splitlines()) >= stop[1]:
            state["stop_after"] = None
            state["stopped"] = True
            raise KeyboardInterrupt("signal 15")
        out = []
        for prompt, seed in zip(prompts, seeds):
            found = re.search(r"У Тома (\d+) яблок, и он покупает ещё (\d+)", self.tokenizer.decode(prompt))
            assert found, "the fake sampler is on only for the Russian unit"
            g = int(found.group(1)) + int(found.group(2))
            kind = int(seed) % 4
            text = [f"{RU}\n#### {g}", f"{EN}\n#### {g}", f"{RU}\n#### {g + 1}", f"#### {g}"][kind]
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            state["kinds"].append(kind)
            if len(ids) < max_new:
                out.append({"response_ids": ids + [self.eos[0]], "truncated": False})
            else:               # cut off at the limit, as a real response is
                out.append({"response_ids": ids[:max_new], "truncated": True})
        return out
    monkeypatch.setattr(Runtime, "sample", sample)
    from opdgrid import train
    real_sft = train.Unit.sft_step

    def sft_step(self, optimizer, spec):   # state["sft_stop"] = (run directory, n): the same for an SFT run
        stop = state.get("sft_stop")
        if stop and self.out == stop[0] and (self.out / "updates.jsonl").exists() and \
                len((self.out / "updates.jsonl").read_text().splitlines()) >= stop[1]:
            state["sft_stop"] = None
            state["sft_stopped"] = True
            raise KeyboardInterrupt("signal 15")
        return real_sft(self, optimizer, spec)
    monkeypatch.setattr(train.Unit, "sft_step", sft_step)


def _v16_overrides(env, runs, parts=("language_reward", "eval_limit", "code", "order")):
    from test_grid import _grid_overrides_v4_base
    m = env["models"]
    S, M, T = m["Qwen3-0.6B"], m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]
    cfg = _grid_overrides_v4_base(env, runs)
    cfg["grid"].update(students=[S, M], teachers=[M, T], units=["mgsm-ru", "mbpp"], seeds=[1, 2], t_en=None)
    cfg["eval"]["passk"] = None
    cfg["train"]["rollout_budget"] = 24      # 4 updates x 2 responses x at most 3 tries: no run stops on the budget
    cfg["lengths"] = {"rollout": 30, "eval": {"mgsm": 8, "gsm8k": 6, "math": 6, "code": 6},
                      "targets": {"mgsm": 6, "gsm8k": 6, "math": 6, "code": 6}}
    cfg["v4"] = {"design": "docs/DESIGN-v4-reverse-kl-2026-11-30.md", "cells": [[S, M], [S, T], [M, T]],
                 "objective": {"arms": ["rkl_sample"]}}
    # the design v12 relay run rl+after-rkl_sample of the small student: the control of part D
    cfg["v12"] = {"design": "docs/DESIGN-v12-relay-2026-12-15.md", "alpha": 0.05,
                  "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                  "relay": {"teacher": T, "students": [S], "seeds": [1, 2], "sequences": [["rkl_sample", "rl"]],
                            "language_units": ["mgsm-ru"], "low_resource_units": ["mgsm-ru"],
                            "margins_pp": {"acc": 1.0, "r": 10.0, "format": 5.0}}}
    v16 = {"design": "configs/prereg-v16.json", "alpha": 0.05, "teacher": T,
           "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
           "signflip": {"exact_max": 20, "draws": 2000, "seed": 1},
           "language_reward": {"reward": "strict+lang", "variant": "+lang", "min_r": 0.5, "units": ["mgsm-ru"],
                               "students": [S, M], "seeds": [1, 2], "keep_share": 0.5, "margin_pp": 1.0,
                               "min_latin_letters": 3},
           "eval_limit": {"max_new": 30, "units": ["mgsm-ru"], "students": [S, M], "seeds": [1, 2],
                          "points": ["start", "fkl", "rkl", "rl"], "margin_pp": 1.0},
           "code": {"grid": {"units": ["mbpp"], "students": [S, M], "seeds": [1, 2], "rl_variant": ""}},
           "order": {"units": ["mgsm-ru"], "students": [S], "seeds": [1, 2], "loss": {"first": "fkl"},
                     "teacher": {"teacher": M}, "more_sft": {"updates": 3}, "unit_sft": {},
                     "length": {"units": ["mgsm-ru"], "students": [S], "responses": 48, "variant": "+r48",
                                "curve_samples": 2, "curve_items": 2, "drop_pp": 5.0}}}
    if "confirm" in parts:
        # a later design (v11, last in the queue) trains the handoff of a new seed; part E starts from it
        cfg["v11"] = {"design": "docs/DESIGN-v11-reinforcement-2026-12-15.md", "alpha": 0.05,
                      "record": {"snapshot_every": 2, "max_gap_updates": 2, "curve_items": 2, "curve_samples": 2},
                      "family": {"teacher": T, "students": [S], "seeds": [3], "arms": ["fkl"]}}
        v16["confirm"] = {"units": ["mgsm-ru"], "primary": "mgsm-ru", "students": [S], "seeds": [3],
                          "optional": [{"student": S, "seeds": [1]}], "known_prior": []}
    cfg["v16"] = {k: v for k, v in v16.items()
                  if k not in ("language_reward", "eval_limit", "code", "order", "confirm") or k in parts}
    return cfg


def _worker(tmp_path, name, over, *more):
    """The entry scripts/grid/run.sh starts on every node: python -m opdgrid --config ... queue worker (leases,
    signal handlers). The handlers it installs are put back afterwards."""
    import signal
    from opdgrid.cli import main
    config = tmp_path / f"{name}.json"
    config.write_text(json.dumps(over))
    saved = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    try:
        main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "queue", "worker", "--gpus", "2",
              *more])
    finally:
        signal.signal(signal.SIGINT, saved[0])
        signal.signal(signal.SIGTERM, saved[1])
    return config


def test_v16_end_to_end_worker_path_interrupt_resume_long_eval_records_report(grid_env, tmp_path, monkeypatch, capsys):
    """Tiny models through the worker entry. The grid runs finish first and are not trained again. The long-limit
    evaluations draw the stored responses again token for token and continue the ones that were cut off. The first
    RLVR run with the language-checking reward is interrupted after two updates, releases its lease and, with the next
    worker, continues from its saved state to the run an uninterrupted worker gives. Records, analysis, report, the
    CLI and the status screen work, and no earlier run or analysis changes."""
    import shutil
    from pathlib import Path
    from opdgrid import status as st
    from opdgrid import v4
    from opdgrid.cli import main
    from opdgrid.grid import PAIR, Context, build_queue, format_status, load_config, next_task, status, \
        v16_long_evals, v16_runs
    from opdgrid.lease import Leases
    from opdgrid.records import read_rows
    from opdgrid.util import read_json, read_jsonl, sha256_file
    from opdgrid.v16 import analyze, records, report
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    runs = tmp_path / "runs"
    over = _v16_overrides(grid_env, runs)
    base_over = {k: v for k, v in over.items() if k != "v16"}
    state = {"on": False, "kinds": []}
    _fake_russian_sampler(monkeypatch, state)
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    base_tasks = build_queue(Context(load_config(overrides=base_over), root=tmp_path))
    mine = [t for t in tasks if t["block"].startswith("v16")]
    assert [t for t in tasks if not t["block"].startswith("v16")] == base_tasks
    assert len(mine) == 8 + 16 + 4 + 4 + 4 * 4 + 12
    assert [t["block"] for t in mine][:28] == ["v16-lang"] * 8 + ["v16-evallong"] * 16 + ["v16-order-sft-setup"] * 4
    g = runs / PAIR

    # ---- 1. the grid, through the worker (real sampler)
    _worker(tmp_path, "base", base_over)
    base_ctx = Context(load_config(overrides=base_over), root=tmp_path)
    assert next_task(base_ctx, build_queue(base_ctx), gpus=2) is None and all(base_ctx.done(t) for t in base_tasks)
    old_trains = [t["id"] for t in base_tasks if t["kind"] == "train"]
    snapshot = lambda: {id: (sha256_file(g / id / "adapter.pt"), (g / id / "COMPLETE.json").read_text())  # noqa: E731
                        for id in old_trains} | {t["id"]: (g / t["id"] / "COMPLETE.json").read_text()
                                                 for t in base_tasks if t["kind"] == "eval"}
    before = snapshot()
    v4_before = json.dumps(v4.analyze(base_ctx, "acc"), sort_keys=True, default=str)
    old_exps = len(st.experiments(st.task_model(base_ctx)["records"])[0])

    # ---- 2. the long-limit evaluations alone (real sampler): same draws, longer limit
    only_long = _v16_overrides(grid_env, runs, parts=("eval_limit",))
    _worker(tmp_path, "long", only_long)
    longs = v16_long_evals(ctx.cfg)
    assert len(longs) == 16
    cut = same = 0
    for x in longs:
        c, b = ctx.complete(x["id"]), ctx.complete(x["base"])
        assert c is not None and c["max_new_tokens"] == 30 and c["eval_seed"] == ctx.cfg["eval"]["eval_seed"]
        assert (c["items"], c["samples"]) == (b["items"], b["samples"]) and "language" in c
        meta, bmeta = read_json(g / x["id"] / "eval.json"), read_json(g / x["base"] / "eval.json")
        assert meta["max_new_tokens"] == 30 and bmeta["max_new_tokens"] == 8
        assert meta["eval_seed"] == bmeta["eval_seed"] and meta["policy_hash"] == bmeta["policy_hash"]
        new_rows, old_rows = read_rows(g / x["id"] / "eval.rows.jsonl.gz"), read_rows(g / x["base"] / "eval.rows.jsonl.gz")
        assert [(r["id"], r["sample"]) for r in new_rows] == [(r["id"], r["sample"]) for r in old_rows]
        for new, old in zip(new_rows, old_rows):
            if old["truncated"]:    # cut off at the grid limit: the same first tokens, then more
                assert new["text"].startswith(old["text"]) and new["tokens"] >= old["tokens"]
                cut += 1
            else:                   # ended within the grid limit: the same response
                assert (new["text"], new["tokens"], new["truncated"]) == (old["text"], old["tokens"], False)
                same += 1
    assert cut > 0
    assert before == snapshot()     # an evaluation under a finished run does not touch the run

    # ---- 3. the language-reward runs: the first is interrupted after two updates
    first = "rl+lang/0.6b/mgsm-ru/s1"
    assert mine[0]["id"] == first
    state.update(on=True, stop_after=(g / first / "updates.jsonl", 2))
    with pytest.raises(SystemExit) as stopped:
        _worker(tmp_path, "full", over)
    assert stopped.value.code == 130 and state.get("stopped")
    assert "task leases released" in capsys.readouterr().out
    assert ctx.complete(first) is None and not (g / first / "adapter.pt").exists()
    assert (g / first / "latest.pt").exists() and len(read_jsonl(g / first / "updates.jsonl")) == 2
    saved_rows = (g / first / "updates.jsonl").read_text()
    leases = Leases(runs)
    assert not leases.live() and not leases.held(mine[0])           # the lease is released, the task is free
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert next_task(ctx, build_queue(ctx), leases, gpus=2)["id"] == first   # and is the next one handed out
    assert not list((runs / ".failures").glob("*")) if (runs / ".failures").exists() else True
    # the next worker continues it; the first second-SFT stage is interrupted after one update
    sft = "handoff+sft2/0.6b/s1"
    state["sft_stop"] = (g / sft, 1)
    with pytest.raises(SystemExit) as stopped:
        _worker(tmp_path, "full", over)
    assert stopped.value.code == 130 and state.get("sft_stopped")
    assert ctx.complete(first) is not None and ctx.complete(sft) is None and (g / sft / "latest.pt").exists()
    sft_saved = (g / sft / "updates.jsonl").read_text()
    assert len(sft_saved.splitlines()) == 1 and not Leases(runs).live()
    _worker(tmp_path, "full", over)                                  # and the third worker finishes everything
    state["on"] = False
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert next_task(ctx, build_queue(ctx), gpus=2) is None and all(ctx.done(t) for t in tasks)
    assert before == snapshot()
    ups = read_jsonl(g / first / "updates.jsonl")
    assert [u["step"] for u in ups] == [0, 1, 2, 3]
    assert (g / first / "updates.jsonl").read_text().startswith(saved_rows)   # the saved updates were kept, not redone
    done = ctx.complete(first)
    assert done["updates"] == 4 and (g / first / "adapter@u2.pt").exists() and (g / first / "adapter@u4.pt").exists()

    # the same run without an interruption (a second runs directory with the same start adapter) gives the same adapter
    plan = read_json(g / first / "plan.json")
    assert plan["reward"] == "strict+lang" and plan["snapshot_every"] == 2
    control = read_json(g / "rl/0.6b/mgsm-ru/s1" / "plan.json")
    assert "reward" not in control
    for k in ("steps", "rollout", "lr", "start", "seed", "student", "rollout_budget"):
        assert plan[k] == control[k], k
    other = tmp_path / "runs2"
    shutil.copytree(g / "handoff/0.6b/s1", other / PAIR / "handoff/0.6b/s1")
    shutil.copytree(g / "targets", other / PAIR / "targets")
    ctx2 = Context(load_config(overrides=_v16_overrides(grid_env, other)), root=tmp_path)
    by2 = {t["id"]: t for t in build_queue(ctx2)}
    from opdgrid.grid import execute as run_task
    state["on"] = True
    try:
        run_task(ctx2, by2[first])
    finally:
        state["on"] = False
    run_task(ctx2, by2[sft])
    strip = lambda rows: [{k: v for k, v in r.items() if "second" not in k and k != "time"} for r in rows]  # noqa: E731
    assert strip(read_jsonl(other / PAIR / first / "updates.jsonl")) == strip(ups)
    assert ctx2.complete(first)["final_policy_hash"] == done["final_policy_hash"]
    # the second SFT stage: resumed after its first update, the same run as without the interruption
    sft_ups = read_jsonl(g / sft / "updates.jsonl")
    assert [u["step"] for u in sft_ups] == [0, 1, 2] and (g / sft / "updates.jsonl").read_text().startswith(sft_saved)
    assert strip(read_jsonl(other / PAIR / sft / "updates.jsonl")) == strip(sft_ups)
    sft_done = ctx.complete(sft)
    assert ctx2.complete(sft)["final_policy_hash"] == sft_done["final_policy_hash"]
    hand = ctx.complete("handoff/0.6b/s1")
    assert sft_done["updates"] == 3 and sft_done["start_policy_hash"] == hand["final_policy_hash"]
    assert sft_done["final_policy_hash"] != hand["final_policy_hash"] and list(sft_done["update_snapshots"]) == ["2"]
    sft_plan = read_json(g / sft / "plan.json")
    assert sft_plan["start"]["task"] == "handoff/0.6b/s1" and sft_plan["sft_stage"]["sequence_offset"] == 4
    assert read_json(g / "start+sft2/0.6b/s1/mgsm-ru" / "eval.json")["policy_hash"] == sft_done["final_policy_hash"]
    # the stage on the unit alone, run by the worker: every training row is a verified target of mgsm-ru, read from
    # the unit's first target and cycled; the same updates and start as the mixed stage
    for seed in (1, 2):
        usft = f"handoff+sft2-ru/0.6b/s{seed}"
        u_plan, u_done, u_rows = read_json(g / usft / "plan.json"), ctx.complete(usft), read_jsonl(g / usft / "updates.jsonl")
        verified = {x for x, v in read_json(g / f"targets/30b-a3b/mgsm-ru/s{seed}" / "targets.json").items() if v}
        assert [r["step"] for r in u_rows] == [0, 1, 2] and u_done["updates"] == 3
        trained = [tuple(i) for r in u_rows for i in r["items"]]
        assert len(trained) == 6 and {u for _, u in trained} == {"mgsm-ru"} and {x for x, _ in trained} <= verified
        assert trained == [(x["item"], x["unit"]) for x in u_plan["targets"]]
        stage = u_plan["sft_stage"]
        assert stage["units"] == ["mgsm-ru"] and stage["sequence_offset"] == 0 and stage["updates"] == 3
        assert stage["verified_targets"] == {"mgsm-ru": len(verified)} and stage["sequences"] == 6
        assert stage["distinct_targets"] == len(set(trained)) == min(6, len(verified))
        assert stage["passes"] == 6 / stage["distinct_targets"]
        assert u_done["start_policy_hash"] == ctx.complete(f"handoff/0.6b/s{seed}")["final_policy_hash"]
        assert u_done["final_policy_hash"] not in (u_done["start_policy_hash"],
                                                   ctx.complete(f"handoff+sft2/0.6b/s{seed}")["final_policy_hash"])
        assert read_json(g / f"start+sft2-ru/0.6b/s{seed}/mgsm-ru" / "eval.json")["policy_hash"] == u_done["final_policy_hash"]
    mixed_units = {u for r in sft_ups for _, u in r["items"]}
    assert len(mixed_units) > 1                                      # the mixed stage trains on the other units too
    # RLVR after the other checkpoints: started from them, the second pass over the items, a new optimizer
    for run, start in (("rl+after-fkl/0.6b/mgsm-ru/s1", "opd/0.6b/30b-a3b/T-def/mgsm-ru/s1"),
                       ("rl+after-rkl_sample-1.7b/0.6b/mgsm-ru/s2", "opd/0.6b/1.7b/T-def+rkl_sample/mgsm-ru/s2"),
                       ("rl+after-sft2/0.6b/mgsm-ru/s1", sft),
                       ("rl+after-sft2u/0.6b/mgsm-ru/s2", "handoff+sft2-ru/0.6b/s2"),
                       ("rl+r48+after-rkl_sample/0.6b/mgsm-ru/s1", "opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-ru/s1")):
        p2, c2 = read_json(g / run / "plan.json"), ctx.complete(run)
        assert p2["start"]["task"] == start == p2["relay"]["stage1"] and p2["steps"][0]["cycle"] == 1
        assert c2["start_policy_hash"] == ctx.complete(start)["final_policy_hash"]
        assert p2["steps"][:4] == read_json(g / "rl+after-rkl_sample/0.6b/mgsm-ru" / run.split("/")[-1] / "plan.json")["steps"]
    long_plan = read_json(g / "rl+r48/0.6b/mgsm-ru/s1" / "plan.json")
    assert long_plan["rollout_budget"] == 48 and len(long_plan["steps"]) == 24 and "relay" not in long_plan
    assert long_plan["steps"][:4] == control["steps"] and long_plan["start"] == control["start"]
    assert ctx.complete("rl+r48/0.6b/mgsm-ru/s1")["responses"] > ctx.complete("rl/0.6b/mgsm-ru/s1")["responses"]
    curve = ctx.complete("rl+r48/0.6b/mgsm-ru/s1/curve")
    assert curve["curve"] and "0" in curve["points"] and all("language" in v for v in curve["points"].values())

    # ---- 4. what the update rows record
    seen = set()
    for a in v16_runs(ctx.cfg):
        rows = read_jsonl(g / a["id"] / "updates.jsonl")
        assert len(rows) == 4
        for u in rows:
            assert u["reward"] == "strict+lang"
            for part in [u] + list(u.get("tries") or []):
                assert part["rewards"] == [int(s and ok) for s, ok in zip(part["strict_rewards"], part["language_ok"])]
                assert len(part["language_ok"]) == len(part["strict_rewards"]) == 2
                seen |= set(zip(part["strict_rewards"], part["language_ok"], part["rewards"]))
            assert u["language_ok"] == [1 - c for c in u["c"]] and len(u["r"]) == 2
    assert seen == {(1, 1, 1), (1, 0, 0), (0, 1, 0)}       # correct but not in the language earns nothing
    assert not any("language_ok" in u or "reward" in u for u in read_jsonl(g / "rl/0.6b/mgsm-ru/s1" / "updates.jsonl"))
    # the final evaluation of the new runs: grid limit, r recorded
    e = ctx.complete(f"{first}/eval")
    assert "language" in e and "max_new_tokens" not in e
    assert read_json(g / first / "eval" / "eval.json")["max_new_tokens"] == 8

    # ---- 5. records, analysis, report, CLI
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert (check["runs"], check["finished"], check["long_evals"], check["long_evals_expected"]) == (16, 16, 16, 16)
    assert (check["sft_stages"], check["sft_stages_expected"]) == (4, 4)
    unit_rows = [r for r in rows if r["run"] == "handoff+sft2-ru/0.6b/s2"]
    assert {r["arm"] for r in unit_rows} == {"order:sft2u"} and {r["unit"] for r in unit_rows} == {"mgsm-ru"}
    assert [(r["status"], r["distinct_targets"], r["passes"]) for r in unit_rows if r["series"] == "sft_start_eval"] \
        == [("measured", u_plan["sft_stage"]["distinct_targets"], u_plan["sft_stage"]["passes"])]
    # a stage that trained on another unit's targets is reported by the records check
    stolen = g / "handoff+sft2-ru/0.6b/s2" / "plan.json"
    kept = stolen.read_text()
    changed = json.loads(kept)
    changed["targets"][0]["unit"] = "mgsm-en"
    stolen.write_text(json.dumps(changed))
    assert any("registered mgsm-ru only" in x for x in records(ctx)[2]["problems"])
    stolen.write_text(kept)
    assert records(ctx)[2]["ok"]
    sft_rows = [r for r in rows if r["run"] == sft]
    assert [r["update"] for r in sft_rows if r["series"] == "train_batch"] == [1, 2, 3]
    assert all(r["train_loss"] is not None for r in sft_rows if r["series"] == "train_batch")
    assert [r["status"] for r in sft_rows if r["series"] == "sft_start_eval"] == ["measured"]
    points = [r for r in rows if r["run"] == "rl+r48/0.6b/mgsm-ru/s1" and r["series"] == "heldout_eval"]
    assert points[0]["update"] == 0 and all(r["status"] == "measured" and r["r"] is not None for r in points)
    assert all(r["status"] == "not registered" for r in rows
               if r["run"] == "rl+after-fkl/0.6b/mgsm-ru/s1" and r["series"] == "heldout_eval")
    batch = [r for r in rows if r["series"] == "train_batch" and r["run"] == first]
    assert [r["update"] for r in batch] == [1, 2, 3, 4] and all(r["status"] == "measured" for r in batch)
    for r, u in zip(batch, ups):
        assert r["reward"] == "strict+lang" and r["train_reward"] == sum(u["rewards"]) / 2
        assert r["train_strict_reward"] >= r["train_reward"] and 0 <= r["train_language_fail_share"] <= 1
        assert r["train_correct_not_language_share"] <= r["train_language_fail_share"]
        assert r["responses_sampled"] == u["responses"]
    held = [r for r in rows if r["series"] == "heldout_eval" and r["run"] == first and "update" in r]
    assert held and all(r["status"] == "not registered" and "acc" not in r for r in held)
    full = [r for r in rows if r["series"] == "heldout_eval_full" and r["run"] == first]
    assert len(full) == 1 and full[0]["status"] == "measured" and full[0]["r"] is not None
    limit = [r for r in rows if r["series"] == "eval_limit"]
    assert len(limit) == 16 and all(r["status"] == "measured" and r["max_new_tokens"] == 30 and
                                    r["grid_max_new_tokens"] == 8 and r["r"] is not None for r in limit)
    assert not ({r["series"] for r in rows} & {"train"}) and all("train_reward" not in r for r in limit + full)
    # a run trained on another reward is a problem of the records, not a silent pass
    bad = read_jsonl(g / first / "updates.jsonl")
    text = (g / first / "updates.jsonl").read_text()
    bad[1]["rewards"] = list(bad[1]["strict_rewards"])
    bad[1]["language_ok"] = [0] * 2
    (g / first / "updates.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
    assert any("strict x language" in p for p in records(Context(load_config(overrides=over), root=tmp_path))[2]["problems"])
    (g / first / "updates.jsonl").write_text(text)
    assert records(Context(load_config(overrides=over), root=tmp_path))[2]["ok"]

    ctx = Context(load_config(overrides=over), root=tmp_path)
    res = analyze(ctx)
    T, F = res["tests"], res["families"]
    assert set(F) == {"language-reward", "eval-limit", "code-properties", "order"}
    assert {k: f["complete"] for k, f in F.items()} == {"language-reward": True, "eval-limit": True, "order": True,
                                                        "code-properties": False}, {k: (r["pairs"], r["pairs_expected"]) for k, r in T.items()}
    # the tiny models write no code block: the text properties are measured, the syntax-tree ones are missing, and
    # the family stays without a verdict
    assert T["C1"]["pairs"] == T["C7"]["pairs"] == 4 and T["C2"]["pairs"] == 0 and T["C2"]["pairs_expected"] == 4
    assert T["C1"]["verdict"].startswith("incomplete") and res["measured"]["code"]["blocks"]["mbpp"]["rl"]["no_block"] == 100.
    for k in ("O1", "O2", "O3", "O4", "O5"):
        assert (T[k]["pairs"], T[k]["pairs_expected"], T[k]["clusters"]) == (2, 2, 2) and T[k]["p"] is not None
    O = res["measured"]["order"]
    assert all(v["pairs"] == v["pairs_listed"] == 2 for v in O["arms"].values()) and len(O["arms"]) == 8
    assert O["unit_sft"]["stages"]["mgsm-ru"]["stages"] == 2 and O["unit_sft"]["r_vs_rkl"]["pairs"] == 2
    assert O["unit_sft"]["stages"]["mgsm-ru"]["passes"]["min"] >= 1
    assert len(O["curves"]["runs"]) == 4 and O["curves"]["mean"]["len-sft runs"] == 2
    for k in ("R1", "R2", "R3", "V1", "V2"):
        assert (T[k]["pairs"], T[k]["pairs_expected"], T[k]["clusters"]) == (4, 4, 4) and T[k]["p"] is not None
        assert not T[k]["verdict"].startswith("incomplete")
    M = res["measured"]
    tb = M["language_reward"]["training_batch"]
    assert tb["rl+lang"]["runs"] == 4 and tb["rl"]["runs"] == 4
    assert 0 < tb["rl+lang"]["fail_share"] < 100 and 0 < tb["rl+lang"]["correct_not_language_share"] < 100
    assert tb["rl+lang"]["not_language_among_correct"] > 0
    lv = M["language_reward"]["levels"]
    assert lv["new"]["evaluations"] == 4 and lv["rl"]["evaluations"] == 4 and lv["new"]["r"] is not None
    assert M["language_reward"]["english_share"]["new"]["evaluations"] == 4
    assert M["eval_limit"]["levels"]["long limit"]["rkl"]["evaluations"] == 4
    assert M["eval_limit"]["levels"]["long limit"]["rl"]["tokens"] >= M["eval_limit"]["levels"]["grid limit"]["rl"]["tokens"]
    assert M["code"]["blocks"]["mbpp"]["rkl"]["evaluations"] == 4
    assert len(list((runs / "analysis" / "v16-code").glob("*.json"))) == 8
    assert "family language-reward (Holm 3; complete)" in report(res) and "family order (Holm 5; complete)" in report(res)
    capsys.readouterr()
    config = tmp_path / "full.json"
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v16"])
    out = capsys.readouterr().out
    assert "== design v16" in out and "v16 records: 16 runs, 16 finished, 16 of 16 long-limit evaluations, 4 of 4 second SFT stages" in out
    assert "PROBLEM" not in out and (runs / "analysis" / "v16.json").exists()
    assert read_json(runs / "analysis" / "v16.json")["records"]["ok"]
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v16", "--records"])
    assert "v16 records: 16 runs" in capsys.readouterr().out
    # earlier analyses do not read the v16 runs
    assert json.dumps(v4.analyze(ctx, "acc"), sort_keys=True, default=str) == v4_before

    # ---- 6. status: the new blocks are listed; the long-limit evaluations are their own experiments
    model = st.task_model(ctx)
    exps = st.experiments(model["records"])[0]
    # language-reward runs, long-limit evaluations, order runs; the second SFT stage is shared preparation
    assert len(exps) == old_exps + 4 + 16 + 12
    text = format_status(status(ctx, Leases(runs)), full=True)
    for label in ("v16 language reward", "v16 long eval limit", "v16 second SFT stage", "v16 RLVR after fkl",
                  "v16 RLVR after more SFT", "v16 2048-response curves"):
        assert label in text, label


def test_v16_confirm_runs_through_the_worker_after_a_later_design_trains_its_handoff(grid_env, tmp_path, monkeypatch):
    """Part E on tiny models through the worker entry: its tasks sit before the design that trains their handoff and
    start only once that handoff is finished; the start evaluation of that design is reused, the grid-seed cell with
    an RLVR run is left out, and the records and the analysis read the four new runs."""
    from pathlib import Path
    from opdgrid.grid import PAIR, Context, build_queue, load_config, next_task
    from opdgrid.util import read_json, read_jsonl
    from opdgrid.v16 import analyze, confirm_plan, records
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    runs = tmp_path / "runs"
    over = _v16_overrides(grid_env, runs, parts=("confirm",))
    ctx = Context(load_config(overrides=over), root=tmp_path)
    tasks = build_queue(ctx)
    where = {t["id"]: i for i, t in enumerate(tasks)}
    by = {t["id"]: t for t in tasks}
    mine = [t["id"] for t in tasks if t["block"].startswith("v16-confirm")]
    rl, rkl = "rl/0.6b/mgsm-ru/s3", "opd/0.6b/30b-a3b/T-def+rkl_sample/mgsm-ru/s3"
    a, b = "rl+after-rkl_sample/0.6b/mgsm-ru/s3", "opd/0.6b/30b-a3b/T-def+rkl_sample+after-rl/mgsm-ru/s3"
    assert mine == [rl, f"{rl}/eval", rkl, f"{rkl}/eval", a, f"{a}/eval", b, f"{b}/eval"]
    h = "handoff/0.6b/s3"
    assert by[h]["block"] == "v11-family-setup" and where[rl] < where[h] and by[rl]["deps"] == [h]
    P = confirm_plan(ctx)
    assert P["reused"] == ["start/0.6b/s3/mgsm-ru"] and by["start/0.6b/s3/mgsm-ru"]["block"] == "v11-family-setup"
    assert [(x["seed"], "rl/0.6b/mgsm-ru/s1" in x["reason"]) for x in P["excluded"]] == [(1, True)]
    _worker(tmp_path, "confirm", over)
    ctx = Context(load_config(overrides=over), root=tmp_path)
    assert next_task(ctx, build_queue(ctx), gpus=2) is None and all(ctx.done(t) for t in tasks)
    log = [json.loads(line)["task"] for f in sorted((runs / "queue-logs").glob("*.jsonl"))
           for line in f.read_text().splitlines()]
    assert log.index(h) < log.index(rl) < log.index(b) and log.index(rkl) < log.index(a)
    g = runs / PAIR
    hand = ctx.complete(h)
    assert ctx.complete(rl)["start_policy_hash"] == ctx.complete(rkl)["start_policy_hash"] == hand["final_policy_hash"]
    assert ctx.complete(a)["start_policy_hash"] == ctx.complete(rkl)["final_policy_hash"]
    assert ctx.complete(b)["start_policy_hash"] == ctx.complete(rl)["final_policy_hash"]
    pa, pb = read_json(g / a / "plan.json"), read_json(g / b / "plan.json")
    assert pa["relay"]["stage1"] == rkl and pa["steps"][0]["cycle"] == 1 and pa["kind"] == "rl"
    assert pb["relay"]["stage1"] == rl and pb["steps"][0]["cycle"] == 1 and pb["objective"] == "rkl_sample"
    assert read_json(g / rl / "plan.json")["steps"][0]["cycle"] == 0 and len(read_jsonl(g / rkl / "updates.jsonl")) == 4
    path, rows, check = records(ctx)
    assert check["ok"], check["problems"]
    assert (check["runs"], check["finished"]) == (4, 4)
    assert {r["v16_arm"] for r in rows} == {"confirm:rl", "confirm:rkl", "confirm:rkl>rl", "confirm:rl>rkl"}
    res = analyze(ctx)
    T = res["tests"]
    assert set(res["families"]) == {"order-confirm"} and res["families"]["order-confirm"]["complete"]
    assert (T["E1"]["pairs"], T["E1"]["pairs_expected"]) == (1, 1) == (T["E2"]["pairs"], T["E2"]["pairs_expected"])
    assert T["E1"]["mean"] is not None and res["measured"]["confirm"]["levels"]["mgsm-ru"]["rl>rkl"]["evaluations"] == 1
