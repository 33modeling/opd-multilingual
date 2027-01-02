"""Data of design v40: Belebele reading questions (unit "belebele-<lang>") and nine more Global-MGSM languages
("gmath-<lang>"). Text is downloaded on the node at a pinned revision and checked against configs/v40-data.json."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from . import global_mgsm
from .util import READING, MORE_MATH, draw, read_json, sha256_json, write_json

DATASET, REVISION = "facebook/belebele", "c8e56b6fb6e58e7000e648ffb8828375ac7c059b"
ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "configs" / "v40-data.json"
CODES = {"en": "eng_Latn", "de": "deu_Latn", "es": "spa_Latn", "fr": "fra_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan",
         "bn": "ben_Beng", "th": "tha_Thai", "ar": "arb_Arab", "ko": "kor_Hang", "el": "ell_Grek", "am": "amh_Ethi",
         "km": "khm_Khmr", "my": "mya_Mymr", "si": "sin_Sinh", "vi": "vie_Latn", "hu": "hun_Latn"}
MAX_BYTES = 3000   # passage, question and options in every language: tokens of a byte-level BPE <= bytes
INSTRUCTION = ("Explain your reasoning briefly. End your response with #### followed by the number of the correct "
               "option.")


def parse(text):
    """{(link, question number): [passage, question, four options, answer number]} of one language file."""
    out = {}
    for line in text.splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["link"], int(r["question_number"])] = [
                r["flores_passage"].strip(), r["question"].strip(),
                [str(r[f"mc_answer{k}"]).strip() for k in range(1, 5)], str(r["correct_answer_num"]).strip()]
    return out


def ordered(rows):
    """Questions in the order of their key, the same in every language."""
    return [[*key, *rows[key]] for key in sorted(rows)]


def download(lang):
    host = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    body, _ = global_mgsm._get(f"{host}/datasets/{DATASET}/resolve/{REVISION}/data/{CODES[lang]}.jsonl")
    return ordered(parse(body.decode("utf-8")))


def _cached(path, digest, get):
    if path.is_file():
        try:
            got = read_json(path)
            if sha256_json(got) == digest:
                return got
        except ValueError:   # a damaged cache file is downloaded again
            pass
    got = get()
    if sha256_json(got) != digest:
        raise RuntimeError(f"{path.parent.name} {path.stem}: the downloaded text differs from the registered digest")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, got)
    return got


@lru_cache(maxsize=None)
def index():
    return read_json(INDEX)


@lru_cache(maxsize=None)
def reading(lang):
    path = ROOT / "data" / "cache" / f"belebele-{REVISION[:12]}" / f"{lang}.json"
    return _cached(path, index()["reading"][lang], lambda: download(lang))


@lru_cache(maxsize=None)
def math(lang):
    digest = index()["math"][lang]
    return _cached(global_mgsm.cache_file(lang), digest, lambda: global_mgsm.download(lang, digest))


def test_ids():
    return [f"belebele:{k}" for k in index()["test"]]


def train_ids():
    return [f"belebele:{k}" for k in index()["train"]]


def problem(item, unit):
    lang, k = unit.split("-", 1)[1], int(item.split(":")[1])
    if unit.startswith(MORE_MATH):
        question, gold = math(lang)[k]
        return {"id": item, "unit": unit, "domain": "mgsm", "lang": lang, "set": "mgsm" if item in global_mgsm.TEST else None,
                "question": question, "gold": gold, "english_question": None}
    _, _, passage, question, options, gold = reading(lang)[k]
    text = f"{passage}\n\n{question}\n" + "\n".join(f"{i}. {x}" for i, x in enumerate(options, 1))
    return {"id": item, "unit": unit, "domain": "mgsm", "lang": lang, "set": "belebele" if k in index()["test"] else None,
            "question": text, "gold": gold, "english_question": None, "user_message": f"{text}\n{INSTRUCTION}"}


def evaluation(unit, limit=None):
    ids = global_mgsm.TEST if unit.startswith(MORE_MATH) else test_ids()
    return [problem(x, unit) for x in ids[:limit]]


def splits(seed, unit):
    """RLVR draws U per seed, the same questions in every language. OPD takes training questions outside U."""
    if not unit.startswith(READING):
        raise ValueError(f"{unit} is an evaluation set")
    return {"S0": [], "F": [], "U": draw(train_ids(), index()["rl_questions"], seed, "belebele-U")}


if __name__ == "__main__":
    print({lang: len(reading(lang)) for lang in CODES}, {lang: len(math(lang)) for lang in index()["math"]})
