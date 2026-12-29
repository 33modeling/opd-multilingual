"""CPU-only regression tests on the actual held-out evaluation row format."""
import json

import pytest

from opdgrid import v28_analysis as analysis
from opdgrid.records import response_rows, write_rows


def _question(n=0, unit="mgsm-ru"):
    return {"id": f"mgsm:{n}", "unit": unit, "set": "mgsm", "lang": unit.split("-")[1],
            "question": "У неё 5 яблок. Сколько яблок?", "gold": "5"}


def _rows(item, texts, truncated=()):
    return response_rows(texts, [item] * 4, response_ids=[[0]] * 4,
                         truncated=[i in truncated for i in range(4)],
                         extras=[{"sample": j} for j in range(4)], identifier=_Detector())


class _Detector:
    def predict(self, sentence):
        return "en" if sentence.isascii() else "ru"


RIGHT = "Ответ. #### 5"
WRONG = "Ответ. #### 4"
ENGLISH = "Five. #### 5"


def _stages(items):
    a, b = items
    # Item a drops in the selection samples. Item b drops only in the held-out samples.
    return {
        "sft": _rows(a, [WRONG, WRONG, RIGHT, RIGHT]) + _rows(b, [RIGHT] * 4),
        "rl": _rows(a, [ENGLISH, ENGLISH, WRONG, ENGLISH]) + _rows(b, [RIGHT, RIGHT, ENGLISH, ENGLISH]),
        "opd": _rows(a, [ENGLISH, ENGLISH, RIGHT, RIGHT], truncated=(2,)) + _rows(b, [RIGHT] * 4),
    }


def test_sample_split_and_trajectories():
    items = [_question(), _question(1)]
    stages = _stages(items)
    stages["opd"].reverse()
    stages["resume"] = stages["rl"]
    result = analysis.analyze(stages, items)
    assert "examples" not in result and "Ответ" not in json.dumps(result, ensure_ascii=False)
    drop = result["drop"]
    assert drop["items"] == 1
    assert drop["stages"]["sft"]["acc"] == 100
    assert drop["stages"]["rl"]["counts"] == {
        "correct_match": 0, "correct_mismatch": 1, "wrong_match": 1, "wrong_mismatch": 0}
    assert drop["change_from_rl_pp"]["opd"]["numeric_joint"] == 100
    assert drop["change_from_rl_pp"]["opd"]["joint"] == 50  # one truncated
    assert drop["change_from_rl_pp"]["resume"]["numeric_joint"] == 0
    assert drop["numeric_joint_counts"] == [{"sft": 2, "rl": 0, "opd": 2, "items": 1}]
    bins = result["by_sft_correct"]
    assert [bins[str(i)]["items"] for i in range(3)] == [1, 0, 1]
    assert bins["1"]["stages"]["opd"]["acc"] is None
    assert bins["1"]["change_from_rl_pp"]["opd"]["match"] is None
    assert bins["2"]["stages"]["rl"]["match"] == 0
    # Changing held-out samples changes estimates but cannot change selection.
    stages["rl"][2:4] = stages["sft"][2:4]
    updated = analysis.analyze(stages, items, examples=1)
    assert updated["drop"]["items"] == 1
    assert updated["drop"]["change_from_rl_pp"]["opd"]["numeric_joint"] == 0
    assert updated["examples"][0]["id"] == items[0]["id"]
    assert updated["examples"][0]["stages"]["opd"]["text"] == RIGHT


def test_boundaries_copy_truncation_and_no_letters():
    item = _question()
    rows = _rows(item, ["У неё 5 яблок. Сколько яблок? Correct. #### 5",
                        "123 + 42. #### 5", "Enough. #### 6", "У неё 7 яблок. #### 5"], truncated=(3,))
    stages = {s: rows for s in ("sft", "rl", "opd")}
    result = analysis.analyze(stages, [item], _Detector())
    test = result["stages"]["opd"]
    assert test["first_mismatch"] == test["first_english"] == {
        "no_letters": 1, "first": 1, "later": 1, "never": 1, "positions": {"1": 1, "3": 1}}
    original = test["thresholds"]["0.5"]
    assert original["match"] == 50
    assert original["no_letters"] == 25
    assert original["numeric_joint"] == 50 and original["joint"] == 25
    stripped = test["question_copy"]
    assert (stripped["responses"], stripped["sentences"]) == (1, 2)
    assert stripped["after_removal"]["match"] == 25
    assert stripped["after_removal"]["acc"] == original["acc"]
    assert result["drop"]["items"] == 0
    assert analysis.analyze(stages, [item])["stages"]["opd"]["first_english"] is None


def test_inclusive_thresholds_and_copy_only():
    item = _question()
    samples = ["яAAA", "яяAA", "яяяA", item["question"]]
    rows = _rows(item, [text + " #### 5" for text in samples])
    stage = analysis.analyze({s: rows for s in ("sft", "rl", "opd")}, [item])["stages"]["sft"]
    assert [stage["thresholds"][key]["match"] for key in ("0.25", "0.5", "0.75", "0.9")] == [100, 75, 50, 25]
    assert stage["question_copy"]["after_removal"]["no_letters"] == 25


@pytest.mark.parametrize("mutation", [
    {"sample": 2}, {"sample": -1}, {"set": "msvamp"}, {"unit": "mgsm-bn"}, {"lenient": None},
    {"strict": 3}, {"truncated": None}, {"language_match": 1}, {"r": float("nan")}, {"text": None},
    {"text": "#### 5"}, {"thinking": 1},
])
def test_invalid_rows(mutation):
    items = [_question(), _question(1)]
    stages = _stages(items)
    stages["opd"][0].update(mutation)
    with pytest.raises(ValueError):
        analysis.analyze(stages, items)


def test_missing_duplicate_or_empty_inputs():
    items = [_question(), _question(1)]
    stages = _stages(items)
    with pytest.raises(ValueError):
        analysis.analyze(stages, [items[0], items[0]])
    with pytest.raises(ValueError):
        analysis.analyze(stages, [], examples=-1)
    del stages["opd"][-1]
    with pytest.raises(ValueError, match="four responses"):
        analysis.analyze(stages, items)
    del stages["opd"]
    with pytest.raises(ValueError, match="SFT"):
        analysis.analyze(stages, items)


def test_cli_reads_gzip_and_keeps_text_private_by_default(tmp_path, capsys):
    items = [_question(), _question(1)]
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"eval": {"ru": items}}))
    args = ["--data", str(data)]
    for stage, rows in _stages(items).items():
        path = tmp_path / stage / "eval.rows.jsonl.gz"
        write_rows(path, rows)
        args.extend(["--" + stage, str(path)])
    analysis.main(args)
    assert "examples" not in json.loads(capsys.readouterr().out)
    analysis.main([*args, "--examples", "1"])
    assert json.loads(capsys.readouterr().out)["examples"][0]["stages"]["rl"]["text"] == WRONG


def test_bengali_sentences_and_no_assumption_about_other_scripts():
    item = dict(_question(unit="mgsm-bn"), question="কত টাকা?")
    rows = _rows(item, ["পাঁচ। Five. #### 5", "কত টাকা? #### 5", "Пять. #### 5", "৫ #### 5"])
    result = analysis.analyze({s: rows for s in ("sft", "rl", "opd")}, [item], _Detector(), examples=1)
    assert not result["examples"][0]["drop_selected"]
    test = result["stages"]["opd"]
    assert test["first_mismatch"]["first"] == 1
    assert test["first_english"]["first"] == 0
    assert test["first_english"]["later"] == 1
    assert test["first_english"]["no_letters"] == 1
    assert test["question_copy"]["after_removal"]["no_letters"] == 50


def test_latin_language_identifier():
    class Detector:
        def predict(self, sentence):
            return "de" if "Fünf" in sentence else "en"

    item = dict(_question(unit="mgsm-de"), question="Fünf?")
    texts = ["Fünf? Then five. #### 5"] * 4
    rows = response_rows(texts, [item] * 4, response_ids=[[0]] * 4, truncated=[0] * 4,
                         extras=[{"sample": j} for j in range(4)], identifier=Detector())
    result = analysis.analyze({s: rows for s in ("sft", "rl", "opd")}, [item], Detector())
    position = result["stages"]["sft"]["first_english"]
    assert position["later"] == 4
    assert position["positions"] == {"2": 4}
    assert result["stages"]["sft"]["question_copy"]["after_removal"]["response_mean_r"] == 0


def test_external_analysis_is_separate():
    item = dict(_question(unit="mgsm-bn"), question="কত টাকা?", set="indic-math-500", id="indic:1")
    rows = _rows(item, ["পাঁচ। #### 5"] * 4)
    stages = {s: rows for s in ("sft", "rl", "opd")}
    assert analysis.analyze(stages, [item])["by_set"] == {"indic-math-500": 1}
    with pytest.raises(ValueError, match="separate"):
        analysis.analyze(stages, [item, _question(unit="mgsm-bn")])
