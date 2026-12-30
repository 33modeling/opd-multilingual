"""The recovery plan consumes IDs and scores only, never live models."""
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts.prepare_recovery import SEEDS, blind_key, eligible, schedules, raw_inputs
from scripts.recovery_contrasts import contrast, primary, table3


def test_schedules():
    data = [str(i) for i in range(210)]
    plans = dict(schedules(data, SEEDS))
    assert plans == dict(schedules(data[::-1], SEEDS))
    used = set()
    for arms in plans.values():
        order = arms["e1_sft"]
        assert arms["e1_opd"] == order
        assert len(set(order)) == 25 and not used.intersection(order)
        used.update(order)
        assert arms["e3_one"] == [order[0]] * 25
        assert all(set(arms["e3_five"][k:k+5]) == set(order[:5]) for k in range(0, 25, 5))
    with pytest.raises(ValueError):
        list(schedules(data[:199], SEEDS))


def test_excludes_prior_ids_translations_and_eval():
    def item(k, en, bn):
        return {"complete": True, "gsm8k_index": k, "english_question": en, "questions": {"bn": bn}}
    rows = [item(0, "Old", "নাম"), item(1, "OTHER", "তুমি"), item(2, " old ", "খেলা"),
            item(3, "a", "নাম"), item(4, "Test", "দিন"), item(5, "bad", "জল"),
            item(6, "fresh", "নতুন"), item(7, "also new", "নতুন")]
    d = SimpleNamespace(mgsm={"pool": ["train:0"], "eval": {"bn": [{"question": "দিন", "english_question": "test"}]}},
                        mc={"units": {"gsm8k": {"pool": ["gsm8k:train:1"]}},
                            "items": {"gsm8k:train:1": {"question": "other"}}, "eval": {"gsm8k": []}})
    assert eligible({f"train:{k}": r for k, r in enumerate(rows)}, {5}, d) == ["train:6"]


def test_missing_cache_does_not_download(tmp_path):
    with pytest.raises(FileNotFoundError):
        raw_inputs(tmp_path, False)


def test_blinded_key():
    rows = blind_key()
    assert rows == blind_key() and len({r["blind_id"] for r in rows}) == 180
    assert all(r["source"] != s["source"] for r, s in zip(rows, rows[1:]))
    assert Counter(r["source"].split(":")[0] for r in rows) == {"mgsm": 90, "msvamp": 90}
    assert Counter(r["seed"] for r in rows).keys() == set(SEEDS)
    assert set(Counter(r["seed"] for r in rows).values()) == {21, 24}
    groups = {(r["source"], r["seed"], r["sample"]) for r in rows}
    assert len(groups) == 60
    for q, seed, sample in groups:
        assert {r["arm"] for r in rows if r["source"] == q} == {"rl", "e1_opd", "e1_sft"}


def test_small_sample_margin():
    assert contrast([0] * 4, 1)["p_max"] == 1 / 16
    assert contrast([0] * 8, 1)["p_max"] == 1 / 256
    assert contrast([-1] * 8, 1)["p_max"] == 1
    assert contrast([-1, 1])["ci95"][1] == pytest.approx(12.7062047)
    with pytest.raises(ValueError):
        contrast([float("nan"), 1])


def test_table3_by_size_no_imputation():
    runs = [{"seed": seed, "size": size, "rl>rkl": {"points": {"0": {"S": 50}, "25": {"S": 51}}}}
            for seed in (87, 97, 117, 127) for size in ("0.6b", "4b")]
    runs[0]["rl>rkl"]["points"]["25"]["S"] = None
    result = table3({"runs": runs})["by_size"]
    assert result["0.6b"]["test"] is None
    assert result["4b"]["test"]["mean_pp"] == 1


def e1():
    def arm(j, s):
        return dict(S=s, J_strict=j, r=94, eval_sha256="shared", responses=800, order=list(range(25)),
                    parent="parent", checkpoint="parent")
    rows = [dict(seed=k, unit="mgsm-bn", initial=arm(43, 45), rl=arm(20, 51),
                 e1_opd=arm(49, 51), e1_sft=arm(47, 50)) for k in SEEDS]
    design = dict(parents_verified=True, seed_plans={}, evaluation={"items_sha256": {"mgsm-bn": "shared"}})
    for row in rows:
        seed = str(row["seed"])
        start, end = "start" + seed, "end" + seed
        order = [f"{seed}-{k}" for k in range(25)]
        row["initial"].update(checkpoint=start, adapter_sha256="a"+seed)
        row["rl"].update(checkpoint=end, adapter_sha256="b"+seed)
        for arm_name in ("e1_sft", "e1_opd"):
            row[arm_name].update(order=order.copy(), parent=end)
        design["seed_plans"][seed] = dict(parent=end, reference=start, reference_hash="a"+seed,
                                          parent_hash="b"+seed, orders=dict(e1_opd=order, e1_sft=order))
    return rows, design


def test_recovery_needs_both_endpoints():
    rows, design = e1()
    assert primary(rows, design)["both_criteria_met"]
    for row in rows:
        row["e1_opd"]["S"] = 50
    assert not primary(rows, design)["both_criteria_met"]
    for row in rows:
        row["e1_opd"].update(S=51, J_strict=47)
    assert not primary(rows, design)["both_criteria_met"]


@pytest.mark.parametrize("bad", [dict(order=[]), dict(parent="x"), dict(r=None), dict(responses=799),
                                 dict(eval_sha256="x"), dict(J_strict=52)])
def test_invalid_panel(bad):
    rows, design = e1()
    rows[0]["e1_opd"].update(bad)
    with pytest.raises(ValueError):
        primary(rows, design)
    with pytest.raises(ValueError):
        primary(rows[:-1], design)

def test_frozen_design_is_required():
    rows, design = e1()
    for arm in ("e1_opd", "e1_sft"):
        rows[1][arm]["order"] = rows[0][arm]["order"]
    with pytest.raises(ValueError):
        primary(rows, design)
    rows, design = e1()
    design["parents_verified"] = False
    with pytest.raises(ValueError):
        primary(rows, design)


def test_shared_endpoints():
    from scripts.recovery_contrasts import decompose, table2
    assert decompose(0, 80, 0, 40) is None
    rows = []
    for seed in SEEDS:
        for unit in ("en", "es", "zh", "bn", "de", "fr", "ja", "th"):
            for arm in ("sft", "rl"):
                change = int(arm == "rl")
                j = 50 if not change else 60 if unit == "en" else 48
                rows.append(dict(student="Qwen/Qwen3-1.7B", series="endpoint", scale="percent",
                                 seed=seed, arm=arm, unit=f"mgsm-{unit}", status="measured", responses=800,
                                 rows_sha256="test", j50=j, numeric_joint=j, acc=60+change, r=80, joint=j-1))
    macro = table2(rows)["changes"]["non_english"]
    assert macro["J"]["mean_pp"] == -2 and macro["A"]["mean_pp"] == 1
    assert macro["language_term"]["mean_pp"] + macro["accuracy_term"]["mean_pp"] == pytest.approx(-2)
    with pytest.raises(ValueError):
        table2(rows[:-1])
    with pytest.raises(ValueError):
        table2(rows + rows[:1])


def test_parent_hash_chain(tmp_path):
    import json
    from scripts.prepare_recovery import STUDENT, sha256_json, sha256_file, verify_parents
    base = tmp_path / "grid"
    ref, parent = "handoff/1.7b/s581", "v22/rl/1.7b/s581"
    records = {}
    for name in [ref, parent]:
        folder = base / name
        folder.mkdir(parents=True)
        (folder / "adapter.pt").write_text(name)
        records[name] = dict(task=name, final_policy_hash=name, adapter_sha256=sha256_file(folder / "adapter.pt"))
    train = dict(student=STUDENT, seed=581, kind="rl", start=dict(task=ref, sha256=records[ref]["adapter_sha256"]))
    records[parent].update(start_policy_hash=ref, plan_hash=sha256_json(train))
    (base / parent / "plan.json").write_text(json.dumps(train))
    for name, record in records.items():
        (base / name / "COMPLETE.json").write_text(json.dumps(record))
    check = dict(seed_plans={"581": dict(reference=ref, parent=parent)})
    verify_parents(check, tmp_path)
    assert check["parents_verified"] is True
    (base / parent / "adapter.pt").write_text("changed")
    with pytest.raises(ValueError, match="unverified"):
        verify_parents(check, tmp_path)
    assert check["parents_verified"] is False


def test_bootstrap_checks_item_denominator_and_paired_means():
    pytest.importorskip("numpy")
    from scripts.recovery_contrasts import bootstrap
    one = {f"{part}:{i}": int(part == "mgsm") for part in ("mgsm", "msvamp") for i in range(100)}
    assert bootstrap([one] * 8, [12.5] * 8) == [12.5, 12.5]
    with pytest.raises(ValueError, match="disagree"):
        bootstrap([one] * 8, [0] * 8)
    with pytest.raises(ValueError, match="200"):
        bootstrap([one] * 7 + [{}], [12.5] * 8)
