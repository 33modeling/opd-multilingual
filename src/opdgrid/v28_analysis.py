"""Paired held-out analyses for opd-v28. No training or response generation.

Pass one model, seed and language at a time to analyze(). The caller checks the
adapter and evaluation metadata. Here we check that all stages cover the same
questions, with four independently seeded responses per question. Rates are
percentages over responses. response_mean_r excludes letterless responses
and pools the two datasets. It is distinct from the equal-dataset average.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter

from .tasks import langid
from .util import language_of, read_json

THRESHOLDS = (.25, .5, .75, .9)
# Split the visible explanation before cleaning so a copied number must match
# too. Keep decimal points inside numbers and include the Bengali danda.
BOUNDARY = re.compile(r"(?<!\d)\.|\.(?!\d)|[!?।॥。！？\n]")


def _sentences(text):
    start = 0
    for match in BOUNDARY.finditer(text):
        yield text[start:match.end()]
        start = match.end()
    if text[start:]:
        yield text[start:]


def _key(sentence):
    return " ".join(unicodedata.normalize("NFC", sentence).casefold().split()).rstrip(".!?।॥。！？")


def _position(first, has_letters):
    if not has_letters:
        return "no_letters"
    if first is None:
        return "never"
    return "first" if first == 1 else "later"


def _inspect(row, question, language, identifier):
    """Locate sentence boundaries and exclude exact question copies for a sensitivity check."""
    body = langid.body_text(row["text"])
    kept, copied, n = [], 0, 0
    first_mismatch = first_english = None
    for sentence in _sentences(body):
        cleaned = langid.clean(sentence)
        if not langid._letters(cleaned):
            kept.append(sentence)
            continue
        n += 1
        if _key(sentence) in question:
            copied += 1
            kept.append("\n")
        else:
            kept.append(sentence)
        # A mismatch with the question is insufficient to infer a switch to English.
        code = identifier.predict(cleaned.strip()) if identifier is not None else None
        if first_english is None and code == "en":
            first_english = n
        if first_mismatch is None and langid.ratio_of(cleaned, language, identifier) < .5:
            first_mismatch = n
    if (row["r"] is None) != (n == 0):
        raise ValueError("missing or unexpected language share for explanation")
    stripped = langid.ratio_of(langid.clean("".join(kept)), language, identifier) if copied else row["r"]
    return {"copied": copied, "stripped": stripped,
            "mismatch": _position(first_mismatch, n), "english": _position(first_english, n),
            "first_mismatch": first_mismatch, "first_english": first_english}


def _matches(ratio, threshold=.5):
    return ratio is not None and ratio >= threshold


def _pct(n, total):
    return 100 * n / total if total else None


def _scores(rows, threshold=.5):
    """Match the paper's last-number metric and opd-v27's completed answer-line metric separately."""
    groups = Counter()
    strict_joint = 0
    for r in rows:
        matched = _matches(r["r"], threshold)
        groups[r["lenient"], matched] += 1
        strict_joint += int(r["strict"] and matched and not r["truncated"])
    counts = {"correct_match": groups[1, True], "correct_mismatch": groups[1, False],
              "wrong_match": groups[0, True], "wrong_mismatch": groups[0, False]}
    n = len(rows)
    ratios = [r["r"] for r in rows if r["r"] is not None]
    return {"responses": n, "response_mean_r": _pct(sum(ratios), len(ratios)),
            "counts": counts, "match": _pct(groups[1, True] + groups[0, True], n),
            "numeric_joint": _pct(groups[1, True], n), "joint": _pct(strict_joint, n),
            "acc": _pct(groups[1, True] + groups[1, False], n),
            "strict_acc": _pct(sum(r["strict"] for r in rows), n),
            "truncated": _pct(sum(r["truncated"] for r in rows), n),
            "no_letters": _pct(sum(r["r"] is None for r in rows), n)}


def _stage(rows, questions, language, identifier):
    diagnostics = [_inspect(r, questions[r["id"]], language, identifier) for r in rows]

    def position(key):
        # First text-bearing sentence is 1. Rows without text have no switch position.
        bins = Counter(d[key] for d in diagnostics)
        first = Counter(str(d["first_" + key]) for d in diagnostics if d["first_" + key] is not None)
        return {**{k: bins[k] for k in ("first", "later", "never", "no_letters")}, "positions": dict(first)}

    stripped = [dict(r, r=d["stripped"]) for r, d in zip(rows, diagnostics)]
    return {"thresholds": {str(t): _scores(rows, t) for t in THRESHOLDS},
            "first_mismatch": position("mismatch"),
            "first_english": position("english") if identifier is not None else None,
            "question_copy": {"responses": sum(d["copied"] > 0 for d in diagnostics),
                              "sentences": sum(d["copied"] for d in diagnostics),
                              "after_removal": _scores(stripped)}}


def _index(rows, questions, unit, stage):
    result = {}
    for row in rows:
        i, j = row.get("id"), row.get("sample")
        if (row.get("unit") != unit or i not in questions or row.get("set") != questions[i]["set"]
                or type(j) is not int or not 0 <= j < 4 or (i, j) in result or row.get("thinking")):
            raise ValueError(f"{stage}: unexpected or duplicate evaluation row")
        ratio = row.get("r")
        if ("r" not in row or not isinstance(row.get("text"), str)
                or any(not isinstance(row.get(k), int) or row[k] not in (0, 1)
                       for k in ("strict", "lenient", "truncated", "language_match"))
                or (ratio is not None and (type(ratio) not in (float, int) or not 0 <= ratio <= 1))
                or row.get("language_match") != _matches(ratio)):
            raise ValueError(f"{stage}: missing or invalid score")
        result[i, j] = row
    if len(result) != 4 * len(questions):
        raise ValueError(f"{stage}: expected four responses for every question")
    return result


def _paired(stages, ids):
    """Assess held-out sample indices 2 and 3 only, with the same problem IDs at every stage."""
    scores = {s: _scores([rows[i, j] for i in ids for j in (2, 3)]) for s, rows in stages.items()}
    change = {s: {k: values[k] - scores["rl"][k] if ids else None
                  for k in ("match", "acc", "numeric_joint", "joint", "strict_acc", "truncated", "no_letters")}
              for s, values in scores.items() if s not in ("sft", "rl")}
    # Each count is in {0, 1, 2}. Preserve whole per-item trajectories, including losses.
    trajectories = Counter()
    for i in ids:
        sequence = []
        for stage in ("sft", "rl", "opd"):
            pair = [stages[stage][i, j] for j in (2, 3)]
            sequence.append(sum(r["lenient"] and r["language_match"] for r in pair))
        trajectories[tuple(sequence)] += 1
    return {"items": len(ids), "stages": scores, "change_from_rl_pp": change,
            "numeric_joint_counts": [{"sft": s, "rl": r, "opd": o, "items": n}
                                     for (s, r, o), n in sorted(trajectories.items())]}


def analyze(stages, items, identifier=None, *, examples=0):
    """Analyze one complete cell. Raw question/response text requires explicit local opt-in.

    Selection and difficulty use samples 0 and 1 only. A drop means fewer
    language matches after RLVR. Difficulty is a descriptive proxy (0, 1 or 2
    correct SFT last numbers), independent of the two samples used for outcomes.
    The pair is the question, not two identical trajectories across stages.
    """
    if not {"sft", "rl", "opd"} <= stages.keys() or not items:
        raise ValueError("need SFT, RLVR, OPD and a non-empty held-out question set")
    if type(examples) is not int or examples < 0:
        raise ValueError("examples must be a nonnegative integer")
    unit = items[0]["unit"]
    language = language_of(unit)
    sets = {p.get("set") for p in items}
    if not (sets <= {"mgsm", "msvamp"} or (sets == {"indic-math-500"} and language == "bn")):
        raise ValueError("keep external test questions separate from MGSM/MSVAMP")
    questions = {p["id"]: p for p in items}
    if len(questions) != len(items) or any(p["unit"] != unit or not isinstance(p.get("question"), str)
                                          or not p["question"].strip() for p in items):
        raise ValueError("need distinct evaluation questions from one unit")
    if identifier is None and language in langid.LATIN:
        identifier = langid.default_identifier()
    keys = {i: {_key(t) for t in _sentences(p["question"])} for i, p in questions.items()}
    indexed = {name: _index(rows, questions, unit, name) for name, rows in stages.items()}
    ids = sorted(questions)
    losses, difficulty = [], {k: [] for k in range(3)}
    for i in ids:
        before = [indexed["sft"][i, j] for j in (0, 1)]
        after = [indexed["rl"][i, j] for j in (0, 1)]
        difficulty[sum(r["lenient"] for r in before)].append(i)
        if sum(r["language_match"] for r in before) > sum(r["language_match"] for r in after):
            losses.append(i)
    result = {"unit": unit, "items": len(ids), "samples_per_item": 4,
              "by_set": dict(Counter(p["set"] for p in items)),
              "stages": {name: _stage(list(rows.values()), keys, language, identifier)
                         for name, rows in indexed.items()},
              "drop": _paired(indexed, losses),
              "by_sft_correct": {str(k): _paired(indexed, group) for k, group in difficulty.items()}}
    if examples:
        fields = ("text", "r", "strict", "lenient", "truncated")
        selected = set(losses)
        order = losses + [i for i in ids if i not in selected]
        result["examples"] = [{"id": i, "question": questions[i]["question"], "sample": 2,
                               "drop_selected": i in selected,
                               "stages": {name: {k: rows[i, 2][k] for k in fields}
                                          for name, rows in indexed.items()}}
                              for i in order[:examples]]
    return result


def main(argv=None):
    """Read a single cell of completed evaluation files. Output goes only to stdout."""
    from .data import Dataset
    from .records import read_rows
    parser = argparse.ArgumentParser(description=__doc__)
    for stage in ("sft", "rl", "opd"):
        parser.add_argument("--" + stage, required=True, help="eval.rows.jsonl.gz for the same unit, model and seed")
    parser.add_argument("--data", default="data/processed/processed.json")
    parser.add_argument("--lid", help="Local lid.176 model for English detection, including non-Latin scripts")
    parser.add_argument("--examples", type=int, default=0, help="Include raw examples for local inspection only")
    args = parser.parse_args(argv)
    stages = {stage: read_rows(getattr(args, stage)) for stage in ("sft", "rl", "opd")}
    if not stages["sft"]:
        parser.error("empty SFT input")
    data = read_json(args.data)
    if isinstance(data, list):
        from .v28_indic import INDEX, manifest
        if manifest(data) != read_json(INDEX):
            parser.error("unverified external test data")
        items = data
    else:
        items = Dataset(mgsm=data).eval_problems(stages["sft"][0]["unit"])
    detector = langid.default_identifier(args.lid) if args.lid else None
    result = analyze(stages, items, detector, examples=args.examples)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
