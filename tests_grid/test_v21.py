"""Design v21: queue, registration, the measures on known responses, the tests on synthetic evaluations, and every kind
of task on tiny models through the worker path."""
import csv
import json
from pathlib import Path
import random

import pytest

from opdgrid import grid, v21, v21_report as R
from opdgrid.records import write_rows
from opdgrid.util import read_json, read_jsonl, sha256_file, write_json
from test_v20 import CONFIG as BEFORE

OLD = BEFORE + ",configs/v20.json"


def _ctx(tmp_path, config=OLD + ",configs/v21.json"):
    return grid.Context(grid.load_config(config, {"paths": {"runs": str(tmp_path / "r")}}), root=".")


def test_queue_adds_only_new_tasks_after_every_earlier_design(tmp_path):
    ctx = _ctx(tmp_path)
    old, tasks = grid.build_queue(_ctx(tmp_path, OLD)), grid.build_queue(ctx)
    assert tasks[:len(old)] == old
    new, reg = tasks[len(old):], json.load(open("configs/prereg-v21.json"))
    assert [t["id"] for t in new] == reg["tasks"] and len({t["id"] for t in tasks}) == len(tasks)
    assert (len(new), sum(t["kind"] == "train" for t in new)) == (reg["new_tasks"], reg["new_training_runs"]) == (1810, 536)
    before = {t["id"] for t in old}
    for t in new:
        assert set(t["deps"]) <= before and t["block"].startswith("v21-"), t["id"]
        before.add(t["id"])
    by = {t["id"]: t for t in tasks}
    # the confirmation: the plans of v16 with other seeds, none of whose order runs existed
    for s in ("1.7b", "4b"):
        for u in ("mgsm-bn", "mgsm-de"):
            for o in ("rl+after-rkl_sample/%s/%s/s661", "opd/%s/30b-a3b/T-def+rkl_sample+after-rl/%s/s661"):
                a, b = by[o % (s, u)], by[(o % (s, u)).replace("s661", "s581")]
                assert a["block"] == "v21-confirm" and b["block"].startswith(("v16", "v14"))
                drop = ("seed", "start")
                assert {k: v for k, v in a["params"].items() if k not in drop} == \
                    {k: v for k, v in b["params"].items() if k not in drop}
    new_start, old_start = by["handoff/4b/s661"], by["handoff/1.7b/s661"]      # the same teacher targets
    assert new_start["deps"] == old_start["deps"] and {**new_start["params"], "student": 0} == {**old_start["params"], "student": 0}
    # the four contents of the first stage: one start, one budget source, the same RLVR
    x = ("Qwen/Qwen3-1.7B", "mgsm-bn", 581)
    ce, fkl, ofkl = (by[v21.name(f"src-{a}", *x)] for a in v21.STAGE1)
    assert {**ce["params"], "objective": 0, "teacher": 0} == {**fkl["params"], "objective": 0, "teacher": 0}
    assert ce["params"]["token_budget"] == ofkl["params"]["token_budget"] and len({y["params"]["start"] for y in (ce, fkl, ofkl)}) == 1


def test_registration_hashes_and_default_script():
    from opdgrid.rescore import GRID_DESIGNS
    from opdgrid.status import BLOCK_LABEL
    for n, digest in json.load(open("configs/prereg-v21.json"))["sha256"].items():
        assert sha256_file(n) == digest, n
    script = Path("scripts/grid/run.sh").read_text()
    from opdgrid.report_all import STUDIES
    assert "v21" in STUDIES and "opdgrid.report_all" in script
    for text in ("CONFIG=$CONFIG,configs/v21.json", "v21 --records", "analysis/v21.json"):
        assert text in script, text
    assert "v21" in GRID_DESIGNS and all(f"v21-{b}" in BLOCK_LABEL for b in (
        "setup", "teacher", "confirm", "source", "step", "match", "long", "cost", "credit", "prompt"))


# ================================================================ measures
def _row(i, *, a=1, c=1, f=1, r=1., cut=0, tokens=100, text="x\n#### 1", where="mgsm", sample=0):
    return {"id": f"{where}:{i}", "set": where, "sample": sample, "lenient": a, "strict": c, "format": f, "r": r,
            "language_match": int(r is not None and r >= .5), "latin_letter_share": 0., "c": int(not (r or 0) >= .5),
            "truncated": cut, "tokens": tokens, "text": text}


def test_joint_success_counts_the_same_response_and_every_response():
    rows = [_row(0), _row(1, r=.5), _row(2, r=.49), _row(3, r=None), _row(4, a=0, c=0), _row(5, c=0, f=0),
            _row(6, cut=1), _row(7, tokens=513), _row(8, tokens=512), _row(9, a=0, c=0, r=.1)]
    s = R.summarize(rows, (0.3, 0.5, 0.7))
    assert (s["A"], s["C"], s["F"], s["L"], s["no_letters"], s["truncated"], s["T"]) == (80, 70, 90, 70, 10, 10, 80)
    assert (s["J"], s["J_line"], s["J@0.3"], s["J@0.7"]) == (60, 50, 70, 50)
    assert (s["cell_A1L1"], s["cell_A1L0"], s["cell_A0L1"], s["cell_A0L0"]) == (60, 20, 10, 10)
    assert s["checks_ok"] and s["lettered"] == 9 and s["marker1_cut1"] == 10 and s["marker0_cut0"] == 10
    # two sets of different size count the same
    s = R.summarize([_row(0)] + [_row(i, a=0, c=0, where="msvamp") for i in range(3)])
    assert s["J"] == s["A"] == 50 and s["J"] >= s["lower_bound"]


def test_scorer_cases_of_the_plan():
    """Only the number, a right answer without marker, two markers, Bengali digits, a German decimal comma, r exactly
    one half and a cut right answer."""
    from opdgrid.tasks import score_mgsm
    bn = lambda t, g="18", **k: score_mgsm(t, {"unit": "mgsm-bn", "gold": g}, **k)  # noqa: E731
    word = "আপেল আছে।"
    s = bn("18")
    assert (s["lenient"], s["strict"], s["format"], s["r"], s["language_match"]) == (1, 0, 0, None, 0)
    s = bn(f"{word} 18")
    assert (s["lenient"], s["strict"], s["format"], s["language_match"]) == (1, 0, 0, 1)
    assert bn(f"{word}\n#### 17\n#### 18")["strict"] == 1 and bn(f"{word}\n#### 18\n#### 17")["strict"] == 0
    assert bn(f"{word}\n#### ১৮")["strict"] == 1
    half = bn("কখগ abc\n#### 18")
    assert half["r"] == 0.5 and half["language_match"] == 1
    assert bn(f"{word}\n#### 18", truncated=True)["lenient"] in (0, 1)
    from opdgrid.tasks.mgsm_scoring import score
    assert score("Es sind 2,5 kg.\n#### 2,5", "2.5")["lenient_norm"] == 1


def test_credit_and_the_removed_language_mean():
    from opdgrid.train import grpo_advantages
    v = v21.credit([1, 1, 0, 0], [0, 0, 1, 1])
    assert (v["p"], v["c1"], v["c0"]) == (.5, 0, 1) and v["beta"] < 0
    one = v21.credit([1, 0, 0, 0], [1, 1, 1, 1])
    assert one["c0"] is None and abs(one["beta"]) < 1e-9
    m = [1, 0, 1, 0]
    a = v21.without_language_mean(grpo_advantages([1, 0, 0, 0]).tolist(), m)
    assert all(abs(sum(x for x, y in zip(a, m) if y == l)) < 1e-6 for l in (0, 1))


def test_every_group_of_four_and_the_two_completion_rules():
    c = R.rule_check()
    assert c == {"groups": 4096, "mixed_reward": 3584, "sign_kept_pooled": 3584, "sign_kept_split": 3584,
                 "differ": 1156, "split_sums_zero": 1156}


def test_sampled_groups_kept_and_thrown_away(tmp_path):
    ctx = _ctx(tmp_path)
    t = lambda rewards, c, cut=(0,) * 4, **k: {"rewards": rewards, "c": c, "truncated": list(cut),  # noqa: E731
                                               "response_tokens": [100] * 4, **k}
    rows = [{"responses": 8, "tries": [t([1] * 4, [0] * 4), t([1, 0, 1, 1], [0, 0, 1, 1], (0, 1, 0, 1))]},
            {"responses": 4, "tries": [t([1, 1, 0, 0], [1, 1, 0, 0])]}]
    ctx.__dict__["_v21_updates"] = {"x": rows}
    log = R.credit_log([rows])
    assert (log["groups"], log["discarded"], log["one_language"], log["one_reward"], log["both_mixed"]) == (3, 1, 1, 1, 2)
    assert (log["beta_negative"], log["beta_positive"]) == (2, 0) and log["mean_c0"] == (1 + 1) / 2
    g = R.rule_groups(ctx, ["x"])
    assert g["groups"] == 3 and abs(g["mixed_reward_groups"] - 200 / 3) < 1e-9
    assert R.group_rates(ctx, ["x"], 128)["updates"] == 2


def test_numbers_of_parallel_questions():
    assert R.numbers("১৬টি ডিম, $2") == R.numbers("16 eggs, $2")
    assert R.numbers("1,200 and 2.5") == R.numbers("1.200 und 2,5") == R.numbers("1 200 et 2,5")
    assert R.numbers("3 eggs, 4 more") == ["3", "4"] and R.numbers("5, 6") == ["5", "6"]


# ================================================================ synthetic evaluations
def _write(ctx, id, joint, *, r=1.):
    n = 200
    k = round(joint / 100 * n)
    out = ctx.runs / "grid" / id
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "eval.rows.jsonl.gz", [_row(i, a=int(i < k), c=int(i < k), r=r, where=w, sample=0)
                                            for w in ("mgsm", "msvamp") for i in range(n)])
    write_json(out / "COMPLETE.json", {"acc": joint / 100, "strict_acc": joint / 100})


def test_registered_tests_on_synthetic_evaluations(tmp_path):
    ctx = _ctx(tmp_path)
    res = R.analyze(ctx)
    assert not any(F["complete"] for F in res["families"].values())
    assert {k: F["holm"] for k, F in res["families"].items()} == \
        {"confirm": 1, "source": 3, "match": 1, "step": 1, "prompt": 1, "credit": 3, "long": 1}
    assert "0/16 pairs" in R.report({**res, "records": {}})
    V, T, rng = ctx.cfg["v21"], ctx.cfg["v21"]["teacher"], random.Random(1)
    for s in V["students"]:
        for seed in V["confirm_seeds"]:
            p = v21.points(s, T, "mgsm-bn", seed)
            _write(ctx, p["OR"][1], 60 + rng.choice((0, 1, 2)))
            _write(ctx, p["RO"][1], 55 + rng.choice((0, 1, 2)))
        for seed in V["seeds"]:
            x = (s, "mgsm-bn", seed)
            p = v21.points(s, T, "mgsm-bn", seed)
            _write(ctx, p["OR"][1], 60, r=.99 - rng.random() / 100)
            for a, r in (("ce", .6), ("fkl", .8), ("ofkl", .97)):
                _write(ctx, v21.name(f"src-{a}+rl", *x) + "/eval", 60, r=r + rng.random() / 100)
    res = R.analyze(_ctx(tmp_path))
    J = res["tests"]["J-final"]
    assert J["verdict"] == "higher" and 4 < J["mean"] < 6 and J["ci95"][0] < J["mean"] < J["ci95"][1]
    assert J["clusters"] == 16 and J["mde"] > 0 and J["clusters_needed"] >= 2
    S = {k: res["tests"][f"source-{k}"] for k in ("objective", "context", "direction")}
    assert all(t["verdict"] == "higher" for t in S.values()) and abs(S["objective"]["mean"] - 20) < 1
    j = res["measured"]["joint"]["mgsm-bn 661-731"]
    assert j["seeds_as_units"]["clusters"] == 8 and set(j["by_student"]) == {"1.7b", "4b"}
    (ctx.runs / "grid" / v21.points(V["students"][0], T, "mgsm-bn", 661)["RO"][1] / "COMPLETE.json").unlink()
    assert "incomplete" in R.analyze(_ctx(tmp_path))["tests"]["J-final"]["verdict"]


def test_clusters_needed_is_the_first_number_that_reaches_the_effect():
    """The bisection gives the value of the plain search, quickly also for a large spread, and None above 2000."""
    import time
    for sd in (.4, 1.3, 3.):
        k = R._clusters_needed(sd, .8, 1.)
        assert R.stats.mde(sd, k, alternative="two-sided") <= 1 and (
            k == 2 or R.stats.mde(sd, k - 1, alternative="two-sided") > 1)
    began = time.monotonic()
    assert R._clusters_needed(100., .8, 1.) is None and 700 < R._clusters_needed(10., .8, 1.) < 900
    assert time.monotonic() - began < 30
    xs = [(("1.7b", "mgsm-bn", s), d) for s, d in enumerate((1., 3., 2., 6.))]
    e = R.estimate(xs, 4)
    assert abs(e["mde"] - R.stats.mde(e["sd"], 4, alternative="two-sided")) < 1e-9


def test_no_matched_cell_closes_the_family_without_a_test(tmp_path):
    ctx = _ctx(tmp_path)
    for s in ctx.cfg["v21"]["students"]:
        for seed in ctx.cfg["v21"]["seeds"]:
            write_json(ctx.runs / "grid" / v21.name("match", s, "mgsm-bn", seed) / "COMPLETE.json",
                       {"passed": False, "nearest_pp": 3.})
    res = R.analyze(ctx)
    assert res["families"]["match"]["complete"] and res["tests"]["match-r"]["verdict"] == "no test"
    assert res["measured"]["match"]["no_match"] == 16 and not res["families"]["step"]["complete"]


def test_verified_targets_compare_runs_with_the_same_number_of_samples(tmp_path):
    ctx = _ctx(tmp_path)
    T = ctx.cfg["v21"]["teacher"]
    rows = [t for t in grid.build_queue(ctx) if t["kind"] == "teacher_targets" and t["params"]["teacher"] == T
            and t["params"]["unit"] == "mgsm-bn"]
    for t in rows:
        write_json(ctx.runs / "grid" / t["id"] / "COMPLETE.json",
                   {"items": 10, "verified": 10 if t["params"].get("samples") else 5})
    got = R.target_rates(ctx, T)["mgsm-bn"]
    assert got["verified_percent"] == 50 and 0 < got["runs"] < len(rows)


def test_the_second_scoring_reads_the_same_tests(tmp_path):
    from opdgrid.rescore import compare_tests, tests_of
    res = R.analyze(_ctx(tmp_path))
    found = tests_of(res)
    assert {("tests", k) for k in res["tests"]} <= set(found)
    assert all(not x["flip"] for x in compare_tests(res, res))


def test_matching_picks_the_nearest_pair_and_never_widens_the_range(tmp_path):
    ctx = _ctx(tmp_path)
    state = lambda u, r, a, kept=True: {"update": u, "r": r, "acc": a, "kept": kept}  # noqa: E731
    ctx.complete = lambda id: {"states": {str(s["update"]): s for s in data[id]}}
    t = {"params": {"match": {"opd": "o", "sft": "s"}, "tolerance_pp": 1.0}}
    data = {"o": [state(0, 90, 50, False), state(16, 95, 52), state(32, 99, 60)],
            "s": [state(0, 90, 50, False), state(16, 95.9, 52.5), state(32, 95.2, 52.1)]}
    m = v21.run_match(ctx, t, tmp_path)
    assert m["passed"] and (m["pair"]["opd"]["update"], m["pair"]["sft"]["update"], m["within"]) == (16, 32, 2)
    data["s"] = [state(16, 97, 52)]
    m = v21.run_match(ctx, t, tmp_path)
    assert not m["passed"] and m["within"] == 0 and m["nearest_pp"] == 2


def test_judgement_sheets_are_blinded_and_never_replaced(tmp_path):
    ctx = _ctx(tmp_path)
    assert R.write_sheets(ctx).startswith("waiting") and R.judged(ctx)["status"] == "no sheet yet"
    V = ctx.cfg["v21"]
    for u in V["units"]:
        for s in V["students"]:
            for seed in V["seeds"]:
                for o in ("OR", "RO"):
                    out = ctx.runs / "grid" / v21.points(s, V["teacher"], u, seed)[o][1]
                    out.mkdir(parents=True, exist_ok=True)
                    write_rows(out / "eval.rows.jsonl.gz", [_row(i, r=(None, .5, .2, 1.)[i % 4], text="some words here")
                                                            for i in range(20)])
    assert R.write_sheets(ctx) == "written"
    d = R.judge_dir(ctx)
    rows = list(csv.DictReader(open(d / "sheet-1.csv")))
    key = read_json(d / "key.json")["key"]
    assert len(rows) == len(key) == 400 and sum(k["part"] == "random" for k in key) == 240
    head = open(d / "sheet-1.csv").readline()
    assert not any(w in head for w in ("student", "order", "evaluation")) and "1.7b" not in open(d / "sheet-2.csv").read()
    assert R.judged(ctx)["status"] == "not judged yet"
    for j in (1, 2):
        for n, (r, k) in enumerate(zip(rows, key)):
            r.update({q: "1" for q in R.QUESTIONS}, **{R.QUESTIONS[0]: str(int((k["r"] or 0) >= .5) if n or j == 1 else
                                                                          1 - int((k["r"] or 0) >= .5))})
        with open(d / f"sheet-{j}.csv", "w", newline="") as h:
            w = csv.DictWriter(h, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    assert R.write_sheets(ctx) == "written"
    # Excel saves the byte order mark; a reader who answered only the first question has not finished
    body = (d / "sheet-1.csv").read_text(encoding="utf-8-sig")
    (d / "sheet-1.csv").write_text(body, encoding="utf-8-sig")
    half = [dict(r, **{R.QUESTIONS[2]: ""}) for r in rows]
    with open(d / "sheet-2.csv", "w", newline="") as h:
        w = csv.DictWriter(h, rows[0].keys())
        w.writeheader()
        w.writerows(half[:-1])
    assert R.judged(ctx)["status"] == "partly judged"
    with open(d / "sheet-2.csv", "w", newline="") as h:
        w = csv.DictWriter(h, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    res = R.judged(ctx)
    q = res[R.QUESTIONS[0]]
    assert res["status"] == "judged" and q["agreement"] == 99.75 and .9 < q["kappa"] < 1 and q["random"]["error"] == 0


# ================================================================ tiny models
def test_worker_queue_runs_every_kind_of_task(grid_env, olmo_env, tmp_path, capsys, monkeypatch):
    from opdgrid.cli import main
    from test_grid import _v9_overrides
    m = grid_env["models"]
    over = _v9_overrides(grid_env, olmo_env, tmp_path / "runs")
    s, T = m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]
    over["v20"] = {"design": "x", "record": {"snapshot_every": 2, "max_gap_updates": 2}, "students": [s], "teacher": T,
                   "tested_units": ["mgsm-ru"], "measured_units": [], "seeds": [1]}   # the finished order runs
    over["v21"] = {**json.load(open("configs/v21.json"))["v21"], "students": [s], "teacher": T, "seeds": [1],
                   "confirm_seeds": [2], "units": ["mgsm-ru"], "main_unit": "mgsm-ru", "teacher_units": [],
                   "record": {"snapshot_every": 2, "max_gap_updates": 2}, "solutions": {"split": "U", "samples": 2, "keep": 2},
                   "source": {"max_updates": 40, "group": 2},
                   "match": {"snapshot_every": 2, "items": 2, "samples": 1, "tolerance_pp": 200., "points": [2, 4]},
                   "step": {"groups": 1, "scan": 4, "items": 2, "samples": 2},
                   "prompt": {"lines": ["control_language", "solve_native"], "limits": [768, 9]},
                   "credit": {"rules": [], "rollout_max_new": 2048, "limits": [768]},
                   "long": {"budget": 12, "updates": 6, "points": [4, 8], "recover_points": [2, 4]}}
    ctx = grid.Context(grid.load_config(overrides=over), root=tmp_path)
    # a tiny random model answers nothing right in one language: give the probe both labels and both rewards
    from opdgrid.train import Unit
    real = Unit.rollouts

    def rollouts(self, spec):
        problem, prompt, samples = real(self, spec)
        for k, x in enumerate(samples):
            x["score"].update(strict=k % 2, language_match=1 - k % 2)
        return problem, prompt, samples
    monkeypatch.setattr(Unit, "rollouts", rollouts)
    by, need = {t["id"]: t for t in grid.build_queue(ctx)}, []

    def want(id):
        if id not in need:
            for d in by[id]["deps"]:
                want(d)
            need.append(id)
    for t in by.values():
        if t["block"].startswith(("v20-", "v21-")):
            want(t["id"])
    for id in need:
        grid.execute(ctx, by[id])
        assert ctx.done(by[id]), id
    x, d = (s, "mgsm-ru", 1), ctx.runs / "grid"
    name = lambda a: v21.name(a, *x)  # noqa: E731
    start = ctx.complete("handoff/1.7b/s1")["final_policy_hash"]
    want_tokens = v21.token_target(ctx, {"source": v21.points(s, T, "mgsm-ru", 1)["O"][0]})["target_tokens"]
    for arm in v21.STAGE1:
        c = ctx.complete(name(f"src-{arm}"))
        assert c["start_policy_hash"] == start != c["final_policy_hash"]
        assert c["token_budget"]["reached"] and c["token_budget"]["target_tokens"] == want_tokens
        assert ctx.complete(name(f"src-{arm}+rl"))["start_policy_hash"] == c["final_policy_hash"]
    rows = read_jsonl(d / name("src-ce") / "updates.jsonl")
    assert all(r["responses"] == 0 and r["sequences"] == 2 and r["prompt_tokens"] > 0 for r in rows)
    assert [r["item"] for r in rows] == [r["item"] for r in read_jsonl(d / name("src-fkl") / "updates.jsonl")][:len(rows)]
    m_ = ctx.complete(name("match"))
    assert m_["passed"]
    for side in ("opd", "sft"):
        at = {"opd": name("track-opd"), "sft": name("src-ce")}[side]
        k = str(m_["pair"][side]["update"])
        assert ctx.complete(name(f"match-{side}+rl"))["start_policy_hash"] == \
            ctx.complete(at)["update_snapshots"][k]["policy_hash"]
    for kind, n in (("credit", 2), ("source", 4)):
        c = ctx.complete(name(f"step-{kind}"))
        assert c["groups_used"] == 1 and len(c["steps"]) == n
        # two responses with different languages: without the mean per language nothing is left to learn from
        still = [y for y in c["steps"] if y["branch"] == "no-language-mean"]
        assert all(y["update_norm"] == 0 and set(y["resampled"].values()) == {0} for y in still)
        assert all(y["update_norm"] > 0 and y["ess"] > 0 for y in c["steps"] if y not in still)
    p = read_json(d / v21.prompt_eval_id(v21.points(s, T, "mgsm-ru", 1)["OR"][0], "solve_native", 9) / "eval.json")
    assert "Russian" in json.dumps(p, ensure_ascii=False)
    config = tmp_path / "c.json"
    # the reward rules need 2048 tokens and four samples (their training: test_v17.py); here their runs are missing
    over["v21"]["credit"]["rules"] = ["bounded-lang", "pooled-time", "matched-time"]
    config.write_text(json.dumps({**over, "queue": {**over.get("queue", {})}}))
    capsys.readouterr()
    main(["--config", f"configs/grid.json,{config}", "--root", str(tmp_path), "v21"])
    out = capsys.readouterr().out
    assert not [x for x in out.splitlines() if x.startswith("PROBLEM")]
    assert "matched starts: 1 matched" in out and "human judgement: sheets written" in out
    res = read_json(ctx.runs / "analysis" / "v21.json")
    spent = res["measured"]["cost"]["spent"]["1.7b mgsm-ru"]
    assert set(spent) == {"O->R", "R->O", "R->R", "O->O", "SFT->R"}
    assert spent["O->O"]["teacher_tokens"] > 0 == spent["R->R"]["teacher_tokens"] and spent["R->R"]["input_tokens"] > 0
    assert all(v["evaluation_seconds"] > 0 for v in spent.values())
    assert res["measured"]["cost"]["same_gpu_seconds"]["1.7b mgsm-ru"]["cells"] == 1
    for f in ("v21-scores.csv.gz", "v21-paired.csv", "v21-tests.csv", "v21-records.jsonl"):
        assert (ctx.runs / "analysis" / f).stat().st_size > 0
