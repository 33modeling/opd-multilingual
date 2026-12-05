"""The whole run grid on tiny models: scorer, stage 0, gates A/B, G, G-ref, G-x, I, K, W (pilot gate, then RL), A
and B (their conditional gates are forced in this test only), X (second pair), and the analysis verdicts."""
import json

import pytest

from conftest import make_dataset, smoke_overrides


@pytest.fixture(scope="module")
def finished(tiny, tmp_path_factory):
    from mcopd.experiment import Context, load_config, run_queue
    root = tmp_path_factory.mktemp("queue")
    make_dataset(root / "data" / "p.json")
    cfg = load_config(overrides=smoke_overrides(tiny, root / "data" / "p.json"))
    ctx = Context(cfg, root=root)
    logs = []
    run_queue(ctx, log=logs.append)
    # The conditional blocks A (M5) and B (M2b) need M3a / M1b to be supported, which random models do not give.
    # Force both decisions here to exercise those blocks end to end.
    for name in ("m5", "m2b"):
        path = ctx.runs / "main" / "gates" / name / "COMPLETE.json"
        assert path.exists(), name
        decision = json.loads(path.read_text())
        decision["go"] = True
        path.write_text(json.dumps(decision))
    run_queue(ctx, log=logs.append)
    return ctx, logs


def test_every_block_ran(finished):
    ctx, logs = finished
    runs = ctx.runs
    expect = ["main/s0/scorer", "main/s0a/student/kc-leetcode", "main/s0a/teacher-T-priv/mbpp",
              "main/s0a/teacher-T-conv/algebra", "main/s0b/control_format/gsm8k", "main/s0b/math_boxed/algebra",
              "main/s0b/code_no_doc/mbpp", "main/handoff/s1-u2", "main/start/s2-u2/humaneval", "main/p/s1-u2/algebra",
              "main/shift/s1-u2/mbpp", "main/gates/a-u2", "main/s0d/rl-gsm8k-r1", "main/s0d/opd-mbpp-r0/eval-mbpp",
              "main/gates/b", "main/g/opd-mbpp-s2/eval-mbpp", "main/g/opd-mbpp-s2/eval-humaneval",
              "main/g/rl-algebra-s1/eval-mbpp", "main/g/rl-algebra-s1/eval-humaneval",
              "main/g/rl-kc-leetcode-s1/eval-gsm8k", "main/gref/sft-algebra-s1/eval-algebra", "main/gates/m6",
              "main/w/rl-W-s8/eval-kc-leetcode", "main/w/rl-N-s7/eval-gsm8k", "main/w/sft-N-s7/eval-b-mbpp",
              "main/a/swapped-s6", "x/handoff/s1-u2", "x/g/rl-gsm8k-s2/eval-gsm8k", "x/g/opd-mbpp-s1/eval-mbpp"]
    for path in expect:
        assert (runs / path / "COMPLETE.json").exists(), path
    a = json.loads((runs / "main/gates/a-u2/COMPLETE.json").read_text())
    assert a["imprint"]["outcome"] == "go" and a["gap"]["outcome"] == "go" and "input_files" in a
    assert a["scorer"]["pass"] and set(a["scorer"]["rates"]) >= {"gsm8k", "algebra", "mbpp", "kc-leetcode", "humaneval"}
    for u in a["selection"]["M1"]:
        assert (runs / f"main/i/opd-tconv-{u}-s1/eval-{u}/COMPLETE.json").exists()
        assert (runs / f"main/i/sft-tconv-{u}-s2/COMPLETE.json").exists()
    for u in a["selection"]["M4"]:
        assert (runs / f"main/k/opd-tpriv-{u}-s1/eval-{u}/COMPLETE.json").exists()
    for u in a["selection"]["B"]:
        assert (runs / f"main/b/opdmask-tconv-{u}-s1/eval-{u}/COMPLETE.json").exists()
    for u in a["selection"]["M5"]["A"] + a["selection"]["M5"]["B"]:
        assert (runs / f"main/a/matched-s5/eval-{u}/COMPLETE.json").exists()
    handoff = json.loads((runs / "main/handoff/s1-u2/plan.json").read_text())
    assert set(handoff["composition"]) == {"gsm8k", "algebra", "mbpp", "kc-leetcode"}
    n = json.loads((runs / "main/w/sft-N-s7/plan.json").read_text())
    assert set(n["composition"]) == {"gsm8k", "algebra"}
    targets = json.loads((runs / "main/targets/T-def/F-s1/mbpp/COMPLETE.json").read_text())
    assert targets["verified"] == targets["items"] == 6     # reference solutions pass the executor
    shift = json.loads((runs / "main/shift/s1-u2/mbpp/COMPLETE.json").read_text())
    assert shift["responses"] == 2 and set(shift["marker_mass"]) == {"T-def", "T-conv"}


def test_records_present(finished):
    ctx, _ = finished
    opd = json.loads((ctx.runs / "main/g/opd-mbpp-s1/COMPLETE.json").read_text())["records"]
    assert set(opd["opd"]["kl_share"]) == {"first", "answer", "boxed", "fence", "doc", "body", "eos"}
    assert "kl_share_convention" in opd["opd"] and "teacher_marker_mass_mean" in opd["opd"]
    rl = json.loads((ctx.runs / "main/g/rl-algebra-s1/COMPLETE.json").read_text())["records"]
    assert "group_shares" in rl["rl"] and "zero_advantage_updates" in rl["rl"]
    assert "rollout_c_rate" in rl and "rollout_truncation_rate" in rl
    ev = json.loads((ctx.runs / "main/g/rl-mbpp-s1/eval-mbpp/COMPLETE.json").read_text())
    assert set(ev["per_set"]) == {"mbpp"} and ev["collapse"] in (0, 1) and "start_acc" in ev
    for key in ("acc", "strict_acc", "c_acc", "format_acc", "lenient_pass_at_k", "truncated"):
        assert key in ev["combined"]
    mixed = json.loads((ctx.runs / "main/a/matched-s5/plan.json").read_text())
    methods = {(s["group"], s["method"]) for s in mixed["steps"]}
    assert methods == {("A", "opd"), ("B", "rl")}
    swapped = json.loads((ctx.runs / "main/a/swapped-s5/plan.json").read_text())
    assert [(s["item"], s["unit"]) for s in swapped["steps"]] == [(s["item"], s["unit"]) for s in mixed["steps"]]


def test_queue_is_resumable_and_idle(finished):
    from mcopd.experiment import dry_run, run_queue
    ctx, _ = finished
    assert run_queue(ctx, log=lambda m: None) == 0
    result = dry_run(ctx)
    assert all(line.startswith("done") for line in result["lines"])


def test_verdicts(finished):
    from mcopd.analysis import write_verdicts
    ctx, _ = finished
    path, verdicts = write_verdicts(ctx)
    for h in ("M1a", "M1b", "M2a", "M3a", "M3b", "M3c", "M3d", "M4", "M5", "M6a", "M6b", "M2b", "G-x"):
        assert h in verdicts and "status" in verdicts[h], h
        assert verdicts[h]["status"] != "incomplete", (h, verdicts[h])
    # random models: every accuracy is 0, so the contrasts are degenerate; the plumbing is what is checked here
    assert verdicts["M3a"]["test"]["n"] == 4 and "mixed_model_slope" in verdicts["M3a"]
    assert verdicts["M1b"]["test"]["n"] == 2 * 2 and verdicts["M4"]["test"]["n"] == 2 * 2
    assert verdicts["M5"]["test"]["n"] == 2 and verdicts["M6a"]["test"]["n"] == 2
    assert verdicts["M2b"]["status"] == "not run (condition not met)"  # M1b is not supported
    assert set(verdicts["holm_family"]) <= {"M1b", "M2b", "M3a", "M3a-p", "M4", "M5", "M6a", "M6b"}


def test_dry_run_before_any_run(tiny, tmp_path):
    from mcopd.experiment import Context, dry_run, load_config
    make_dataset(tmp_path / "p.json")
    cfg = load_config(overrides=smoke_overrides(tiny, tmp_path / "p.json"))
    result = dry_run(Context(cfg, root=tmp_path))
    assert result["lines"] and any(name == "G" for name, _, _ in result["pending_blocks"])
    real = load_config()
    real_result = dry_run(Context(real, root=tmp_path))
    blocks = real_result["blocks"]
    assert blocks["S0-a"][0] == 1 + 10 + 30 and blocks["S0-b"][0] == 10 + 6 + 4


def test_parallel_blocks_run_despite_no_go_gates(tiny, tmp_path_factory):
    """queue.parallel_blocks: with every hypothesis gate failing, blocks I, K, A, W and B still run, and their
    results come back labelled as records instead of verdicts."""
    from mcopd.analysis import verdicts
    from mcopd.experiment import Context, build_queue, load_config, run_queue
    root = tmp_path_factory.mktemp("parallel")
    make_dataset(root / "data" / "p.json")
    overrides = smoke_overrides(tiny, root / "data" / "p.json")
    overrides["gates"].update({"teacher_c_gap": 10.0, "gap_manipulation": 10.0,
                               "washout_sft_gap_pp": 1000.0, "m3_pilot_spread_pp": 1000.0})
    overrides["queue"] = {"min_free_gb": 0, "parallel_blocks": True}
    cfg = load_config(overrides=overrides)
    ctx = Context(cfg, root=root)
    run_queue(ctx, log=lambda m: None)
    assert all(ctx.done(t) for t in build_queue(ctx))
    runs = ctx.runs / "main"
    a = json.loads((runs / "gates/a-u2/COMPLETE.json").read_text())
    assert a["imprint"]["outcome"] != "go" and a["gap"]["outcome"] != "go"
    assert not json.loads((runs / "gates/m6/COMPLETE.json").read_text())["go"]
    assert not json.loads((runs / "gates/m3-pilot/COMPLETE.json").read_text())["go"]
    u = a["selection"]["M1"][0]
    for path in (f"i/opd-tconv-{u}-s1/eval-{u}", f"k/opd-tpriv-{a['selection']['M4'][0]}-s1",
                 "a/matched-s5", "w/rl-W-s8", f"b/opdmask-tconv-{a['selection']['B'][0]}-s1",
                 "g/rl-gsm8k-s3", "g/opd-kc-leetcode-s4"):
        assert (runs / path / "COMPLETE.json").exists(), path
    v = verdicts(ctx)
    for h in ("M1b", "M4", "M6a", "M5"):
        assert v[h]["status"] == "record (gate no-go)", (h, v[h].get("status"))
    assert "M3a-p" in v and v["M3a-p"]["alternative"] == "less"


def test_status_after_the_run(finished, tmp_path):
    from mcopd.experiment import format_status, status
    from mcopd.lease import Leases
    ctx, _ = finished
    result = status(ctx, Leases(ctx.runs))
    assert result["totals"]["done"] == result["tasks"] and result["tasks"] > 0
    text = format_status(result, full=True)
    short = format_status(result)
    assert short.splitlines()[-2:] == text.splitlines()[-2:] and "next:" not in short
    lines = text.splitlines()
    n = f"{result['tasks']:,}"
    assert lines[0].startswith("opd-multilingual-acl2027/") and " status · code " in lines[0] and lines[0].endswith("KST")
    assert lines[-2] == f"┃ LEFT 0 of {n}   RUNNING 0   DONE {n}   FAILED 0   WAITING 0", lines[-2]
    assert lines[-1].startswith(f"┃ ALL DONE {n} of {n} · last task finished ") and "results: bash scripts/h100/run.sh report" in lines[-1]
    assert lines[-3].startswith(" total ")
    assert any(l.split() == ["stage", "done/total", "running", "left", "failed", "finish", "(KST)"] for l in lines)
    total = next(l for l in lines if l.startswith(" total "))
    assert total.split()[:5] == ["total", f"{n}/{n}", "0", "0", "0"] and "self-check" not in text
    assert f"done {result['tasks']}/{result['tasks']} (100%)" in text   # the old detail line, below the table
    assert "next: all tasks done" in text and "main/G " in text
    # A running train task shows its update count; a failed one shows its last error line.
    t = next(t for t in __import__("mcopd.experiment", fromlist=["build_queue"]).build_queue(ctx) if t["kind"] == "train")
    leases = Leases(ctx.runs)
    out = ctx.dir(t)
    (out / "COMPLETE.json").rename(out / "COMPLETE.bak")
    try:
        (out / "latest.json").write_text(json.dumps({"step": 3}))
        with leases.acquire(t):
            r = status(ctx, leases)
            row = next(x for x in r["running"] if x["task"] == f"{t['pair']}/{t['id']}")
            assert row["progress"][0] == 3 and "update 3/" in format_status(r, full=True)
            assert "update 3/" not in format_status(r)
            top = format_status(r).splitlines()
            assert " nodes 1 working" in top and top[-2] == f"┃ LEFT 1 of {n}   RUNNING 1   DONE {r['tasks'] - 1:,}   FAILED 0   WAITING 0", top[-2]
            assert top[-1].startswith("┃ finish ") and "1 node, 1 GPU working" in top[-1], top[-1]
        leases.record_failure(t, RuntimeError("boom"))
        leases.record_failure(t, RuntimeError("boom"))
        r = status(ctx, leases)
        assert r["totals"]["failed"] == 1 and "RuntimeError: boom" in format_status(r)
        assert "needs attention (1 task)" in format_status(r)
        box = format_status(r).splitlines()[-2]
        assert box == f"┃ LEFT 1 of {n}   RUNNING 0   DONE {r['tasks'] - 1:,}   FAILED 1   WAITING 0", box
    finally:
        leases.clear_failures()
        (out / "latest.json").unlink(missing_ok=True)
        (out / "COMPLETE.bak").rename(out / "COMPLETE.json")
