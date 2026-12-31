"""CPU-only synthetic endpoints for opd-v36. No model, downloads or experiment data."""
from itertools import product
import json
import math

import pytest

from opdgrid.v36_stats import summarize, summary_lines

SEEDS = list(range(581, 652, 10))
UNITS = ["mgsm-" + u for u in ("en", "es", "zh", "ja", "de", "fr", "th", "bn")]


def point(arm, seed=581, unit="mgsm-bn", r=50, acc=40, numeric_joint=30):
    return dict(series="endpoint", status="measured", arm=arm, unit=unit, seed=seed, r=r, acc=acc,
                numeric_joint=numeric_joint)


def test_pairing_units_and_partial_seeds():
    rows = []
    for i, seed in enumerate(SEEDS[:3]):
        for u in UNITS:
            delta = {"mgsm-en": 40, "mgsm-es": 30, "mgsm-bn": 4, "mgsm-zh": 8}.get(u, 0)
            rows.append(point("en-8", seed, u, 50 + 2*i))
            if (i, u) not in ((1, "mgsm-zh"), (2, "mgsm-de")):
                rows.append(point("es-8", seed, u, 50 + 3*i + delta, 38, 31))
    result = summarize(rows[::-1], SEEDS, UNITS)
    d = result["differences"]["es-8 minus en-8"]
    assert d["mgsm-bn"]["r"]["by_seed"] == {"581": 4, "591": 5, "601": 6}
    assert d["common4"]["r"]["by_seed"] == {"581": 1, "591": 2}
    assert d["common4"]["r"]["mean"] == 1.5
    assert d["common4"]["r"]["ci95"] == pytest.approx([1.5 - 6.353102368, 1.5 + 6.353102368])
    assert d["common4"]["r"]["p_signflip"] == .5
    assert d["common4"]["acc"]["mean"] == -2 and d["common4"]["numeric_joint"]["mean"] == 1
    assert d["unexposed6"]["r"]["by_seed"] == {"581": 2}
    assert d["unexposed6"]["r"]["ci95"] is None and d["unexposed6"]["r"]["p_signflip"] == 1
    assert result["levels"]["es-8"]["common4"]["seeds"] == 2
    assert "unexposed6" not in result["differences"]["ja-8 minus en-8"]
    assert "unexposed6" not in result["levels"]["ja-8"]
    assert not result["family"]["complete"]


def test_resumption_against_matched_start_and_continued_rlvr():
    rows = [point("rl", r=30), point("sft", r=60), point("ja-32", r=55), point("matched-ja-32", r=51)]
    for step in (25, 50, 75, 100):
        rows.extend(point(f"resume-{lang}-{step}", r=base + step / 5)
                    for lang, base in (("rl", 23), ("en", 40), ("ja", 48)))
    d = summarize(rows, SEEDS, UNITS)["differences"]

    def mean(name):
        return d[name]["mgsm-bn"]["r"]["mean"]

    assert mean("rl minus sft") == -30 and mean("ja-32 minus rl") == 25
    assert mean("matched-ja-32 minus ja-32") == -4 and mean("matched-ja-32 minus rl") == 21
    for step in (25, 50, 75, 100):
        arm = f"resume-ja-{step}"
        assert mean(f"{arm} minus rl") == 18 + step / 5
        assert mean(f"{arm} minus matched-ja-32") == -3 + step / 5
        assert mean(f"{arm} minus resume-en-{step}") == 8
        assert mean(f"{arm} minus resume-rl-{step}") == 25
        assert mean(f"resume-rl-{step} minus rl") == -7 + step / 5


def family_rows():
    # The bn and common4 differences are +/-3. Vary the number of negative signs independently.
    for pattern, n_bn, n_common in (("{}-32", 2, 1), ("matched-{}-32", 0, 3), ("resume-{}-100", 4, 0)):
        for i, seed in enumerate(SEEDS):
            bn, common = (-3 if i < n_bn else 3), (-3 if i < n_common else 3)
            for u in UNITS[4:]:
                delta = bn if u == "mgsm-bn" else (4*common - bn) / 3
                yield point(pattern.format("es"), seed, u, 50 + delta)
                yield point(pattern.format("en"), seed, u)


def test_six_two_sided_exact_tests_and_holm():
    r = summarize(family_rows(), SEEDS, UNITS)
    assert r["family"]["complete"]
    tests = [r["differences"][t["contrast"]][t["scope"]]["r"] for t in r["family"]["tests"]]
    # Binomial tail counts, including ties and both tails, out of 256 assignments.
    assert [t["p_signflip"] * 256 for t in tests] == [74, 18, 2, 186, 256, 2]
    assert [t["p_holm"] * 256 for t in tests] == [222, 72, 12, 256, 256, 12]
    assert tests[2]["ci95"] == [3, 3]
    assert tests[4]["ci95"] == pytest.approx([-2.364624252 * 3 / math.sqrt(7), 2.364624252 * 3 / math.sqrt(7)])
    acc = r["differences"]["es-32 minus en-32"]["common4"]["acc"]
    assert acc["p_holm"] is None and acc["p_signflip"] == 1
    lines = summary_lines(json.loads(json.dumps(r, allow_nan=False)))
    assert len(lines) == 7 and "Post hoc" in lines[0] and "pairs 8/8" in lines[1]
    assert "Holm 0.0469" in lines[-1] and max(map(len, lines)) < 400


def test_incomplete_family_withholds_every_adjustment():
    rows = list(family_rows())
    rows[-1]["status"] = "missing"
    r = summarize(rows, SEEDS, UNITS)
    assert not r["family"]["complete"]
    assert r["differences"]["resume-es-100 minus resume-en-100"]["common4"]["r"]["pairs"] == 7
    assert r["differences"]["matched-es-32 minus matched-en-32"]["mgsm-bn"]["r"]["p_holm"] is None
    assert "pending" in summary_lines(r)[0]
    small = summarize([x for x in family_rows() if x["seed"] != SEEDS[-1]], SEEDS[:-1], UNITS)
    assert not small["family"]["complete"]


def test_duplicate_bad_and_non_endpoint_rows_do_not_enter_the_pairs():
    rows = [point("rl", s, u) for s, u in product(SEEDS, UNITS)]
    measured = [point("es-32", s) for s in SEEDS]
    # The duplicate is unusable regardless of row order. Training records with the same key do not count.
    rows += [point("es-32", 581, r=20), dict(point("es-32", 651), series="train_batch")]
    for i, bad in enumerate(({"r": True}, {"acc": float("nan")}, {"numeric_joint": 41}, {"r": -1},
                             {"scale": "fraction"}, {"status": "invalid"}), 1):
        measured[i].update(bad)
    rows += measured
    r = summarize(rows, SEEDS, UNITS)
    assert len(r["problems"]) == 7
    assert r["differences"]["es-32 minus rl"]["mgsm-bn"]["r"]["by_seed"] == {"651": 0}
    assert r["differences"] == summarize(reversed(rows), SEEDS, UNITS)["differences"]
    assert "WARNING" in summary_lines(r)[1]
    json.dumps(r, allow_nan=False)


def test_every_endpoint_and_all_contrasts():
    arms = ["sft", "rl"]
    arms += [f"{p}{lang}-{n}" for p, lang, n in product(("", "matched-"), ("en", "es", "zh", "ja"), (8, 32))]
    arms += [f"resume-{lang}-{n}" for lang, n in product(("en", "es", "zh", "ja", "rl"), (25, 50, 75, 100))]
    rows = [point(arm, seed, unit) for arm, seed, unit in product(arms, SEEDS, UNITS)]
    r = summarize(rows, SEEDS, UNITS)
    assert len(rows) == 2432 and set(r["levels"]) == set(arms) and not r["problems"]
    assert len(r["differences"]) == 101 and r["family"]["complete"]
    for d in r["differences"].values():
        assert set(UNITS + ["common4"]) <= d.keys()
        for scores in d.values():
            assert all(m["pairs"] == 8 and m["mean"] == 0 and m["p_signflip"] == 1 for m in scores.values())


def test_empty_and_miniature_design():
    r = summarize([], [1], ["mgsm-en", "mgsm-ru"])
    d = r["differences"]["es-32 minus en-32"]["common4"]["r"]
    assert d["pairs"] == 0 and d["mean"] is d["ci95"] is d["p_signflip"] is None
    assert not r["family"]["complete"] and len(summary_lines(r)) == 1
    for seeds in ([1, 1], [], [1.0], list(range(9))):
        with pytest.raises(ValueError):
            summarize([], seeds, UNITS)
    with pytest.raises(ValueError):
        summarize([], SEEDS, UNITS + ["mgsm-de"])
