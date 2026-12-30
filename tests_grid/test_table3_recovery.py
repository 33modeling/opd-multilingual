"""Synthetic fixtures for the read-only Table 3 extractor. No cluster access."""
import json

import pytest

from scripts import table3_recovery as audit
from opdgrid.records import write_rows
from opdgrid.util import sha256_file, sha256_json


def rows(r=.5):
    return [dict(unit="mgsm-bn", set=part, id=item, sample=j, tokens=11, r=r,
                 lenient=int(j != 1), strict=int(j == 0), truncated=int(j == 0),
                 finish_reason="length" if j == 0 else "stop")
            for part, items in audit.ITEMS.items() for item in items for j in range(4)]


def test_same_response_and_denominators():
    raw = rows()
    for row in raw:
        if row["set"] == "msvamp":
            row["r"] = .1 if row["sample"] else None
    v = audit.metrics(raw)
    assert v["r"] == pytest.approx(30)
    assert v["valid_letters"] == {"mgsm": 128, "msvamp": 96}
    assert (v["responses"], v["S"], v["A"], v["M"]) == (256, 25, 75, 12.5)
    assert (v["J"], v["T"], v["J_strict"], v["mean_tokens"]) == (37.5, 25, 0, 11)
    raw[0]["finish_reason"] = "stop"
    with pytest.raises(ValueError, match="contradictory"):
        audit.metrics(raw)
    raw[0]["truncated"] = 0
    assert audit.metrics(raw)["J_strict"] == 100 / 256


def test_missing_scores_and_finish_reason_are_not_inferred():
    raw = rows()
    for row in raw:
        del row["finish_reason"]
    assert audit.metrics(raw)["T"] == 25
    assert audit.metrics(raw)["J_strict"] == 0
    del raw[0]["truncated"]
    del raw[0]["lenient"]
    v = audit.metrics(raw)
    assert all(v[k] is None for k in ("J_strict", "J", "A", "T"))
    assert v["r"] == 50 and v["S"] == 25
    del raw[0]["strict"]
    assert audit.metrics(raw)["S"] is None
    assert audit.metrics(rows(None))["r"] is None


def test_ids_and_duplicates():
    raw = rows()
    with pytest.raises(ValueError, match="duplicate"):
        audit.metrics(raw[:-1] + raw[:1])
    with pytest.raises(ValueError, match="incomplete"):
        audit.metrics(raw[:-1])
    raw[0]["id"] = "mgsm:32"
    with pytest.raises(ValueError, match="item"):
        audit.metrics(raw)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def setup_run(root, spec, end, mismatch=False):
    base = root / "grid"
    run = audit.v12_run_id(spec)
    folder = base / run
    cv = folder / "curve"
    plan = dict(seed=spec["seed"], student=spec["student"], teacher=spec["teacher"],
                kind=spec["method"], objective=spec["objective"],
                start=dict(task=spec["start"], sha256="start"),
                steps=[dict(item=i, unit="mgsm-bn") for i in range(128)])
    save(folder / "plan.json", plan)
    for name in (spec["start"], run):
        (base / name).mkdir(parents=True, exist_ok=True)
        (base / name / "adapter.pt").write_bytes(b"fixture")
    save(base / spec["start"] / "COMPLETE.json",
         dict(task=spec["start"], adapter_sha256="start", final_policy_hash="p0"))
    opd = spec["method"] == "opd"
    steps = [dict(unit="mgsm-bn", item=i, step=i, responses=4) for i in range(end)]
    steps[-1]["responses"] += 512 - 4 * end
    (folder / "updates.jsonl").write_text("".join(json.dumps(x)+"\n" for x in steps))
    points = {}
    snaps = {}
    for k in sorted({0, end} | {x for x in (25, 50) if x < end}):
        policy = f"p{k}"
        snaps[str(k)] = dict(policy_hash=policy)
        r = .643 if not k else ({25: .980, 50: .994, 128: .996}[k] if opd else .649 if k == 25 else .595)
        raw = rows(r)
        if k == 0 and mismatch:
            raw[0]["text"] = "different sample"
        path = cv / f"curve-u{k}.rows.jsonl.gz"
        write_rows(path, raw)
        points[str(k)] = dict(update=k, items=64, responses=256, rows_sha256=sha256_file(path),
                              language=dict(r=r), acc=.75, strict_acc=.25)
        # Original v12 had the rows digest in COMPLETE only.
        save(cv / f"curve-u{k}.json", dict(task=run + "/curve", unit="mgsm-bn", adapter_task=run,
                                           update=k, policy_hash=policy, samples=4, eval_seed=20261201,
                                           max_new_tokens=768))
    save(folder / "COMPLETE.json", dict(task=run, plan_hash=sha256_json(plan), updates=end,
         responses=512, start_policy_hash="p0", final_policy_hash=f"p{end}",
         update_snapshots=snaps, adapter_sha256="end"))
    save(cv / "COMPLETE.json", dict(task=run + "/curve", series="heldout_eval", items=64,
                                     samples=4, updates=end, points=points))
    return folder


def specs():
    cfg = audit.read_json(audit.ROOT / "configs/grid.json")
    cfg.update(audit.read_json(audit.ROOT / "configs/v12.json"))
    return [s for s in audit.v12_runs(cfg) if s["unit"] == audit.UNIT and s["first"] == "rl"]


def test_complete_and_available_pairs(tmp_path):
    for s in specs():
        end = 128 if s["method"] == "opd" else 24 if s["seed"] == 87 and "0.6" in s["student"] else 42
        setup_run(tmp_path, s, end)
    result = audit.extract(tmp_path)
    assert len(result["common25"]) == 7 and list(result["excluded"]) == ["0.6b/s87"]
    assert all(d["matches"] for d in result["published_checks"].values())
    stats = result["cohorts"]
    assert stats["available/all"]["rl>rkl/25"]["n"] == 8
    assert stats["common25/all"]["rl>rkl/0"]["n"] == 7
    assert stats["common25/0.6b"]["opd_minus_rlvr_25"]["n"] == 3
    assert stats["common25/all"]["opd_minus_rlvr_25"]["r"] == pytest.approx(33.1)
    assert stats["available/all"]["rl>rl/50"]["n"] == 0
    assert stats["available/all"]["rl>rl/end"]["n"] == 8
    assert result["runs"][0]["rl>rkl"]["points"]["25"]["distinct_problems"] == 25


def test_tampering_and_start_mismatch(tmp_path):
    op, rl = specs()[:2]
    folder = setup_run(tmp_path, op, 128)
    setup_run(tmp_path, rl, 42, mismatch=True)
    assert audit.extract(tmp_path)["excluded"]["0.6b/s87"] == "different starts"
    (folder / "curve/curve-u25.rows.jsonl.gz").write_bytes(b"changed")
    result = audit.inspect(tmp_path / "grid", op)
    assert "digest" in result["missing"]["25"]
    (folder / "curve/COMPLETE.json").unlink()
    with pytest.raises(ValueError, match="COMPLETE"):
        audit.inspect(tmp_path / "grid", op)


def test_no_data(tmp_path):
    assert not audit.extract(tmp_path)["common25"]
    assert not list(tmp_path.iterdir())


def test_mismatched_training_split_cannot_pair(tmp_path):
    op, rl = specs()[:2]
    setup_run(tmp_path, op, 128)
    folder = setup_run(tmp_path, rl, 42)
    plan = audit.read_json(folder / "plan.json")
    plan["steps"][0]["item"] = 129
    save(folder / "plan.json", plan)
    c = audit.read_json(folder / "COMPLETE.json")
    save(folder / "COMPLETE.json", dict(c, plan_hash=sha256_json(plan)))
    assert audit.extract(tmp_path)["excluded"]["0.6b/s87"] == "different parent or training split"


def test_invalid_plan_and_seed(tmp_path):
    spec = specs()[0]
    folder = setup_run(tmp_path, spec, 128)
    meta = folder / "curve/curve-u25.json"
    save(meta, dict(audit.read_json(meta), eval_seed=1234))
    result = audit.inspect(tmp_path / "grid", spec)
    assert "evaluation settings" in result["missing"]["25"]
    plan = folder / "plan.json"
    save(plan, dict(audit.read_json(plan), seed=117))
    with pytest.raises(ValueError, match="plan"):
        audit.inspect(tmp_path / "grid", spec)
