"""Global-MGSM (design v34): the 250 MGSM problems in 15 languages, in the same order with the same answers.

Problems 0-99 are the test questions, as in every earlier MGSM evaluation with limit 200. Problems 100-249 supply OPD.
The text is downloaded on the node at a pinned revision and checked against configs/v34-data.json. The card names no
single license for the translations, so the text is not part of this repository."""
from __future__ import annotations

import io
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from urllib.request import Request, urlopen

from .util import GLOBAL, read_json, sha256_json, write_json

DATASET, REVISION = "CohereLabs/global-mgsm", "29087245a1a9788d4e0413f4927e994d49633bbb"
ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "configs" / "v34-data.json"
TEST = tuple(f"mgsm:{k}" for k in range(100))
TRAIN = tuple(f"mgsm:{k}" for k in range(100, 250))


def _get(url):
    for wait in (2, 5, 10, None):
        try:
            with urlopen(Request(url, headers={"User-Agent": "opdgrid-data/0.1"}), timeout=60) as response:
                return response.read(), response.headers.get("x-revision")
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def _viewer(lang):
    """The dataset viewer returns JSON, so no parquet reader is needed."""
    rows = []
    for offset in (0, 100, 200):
        body, revision = _get("https://datasets-server.huggingface.co/rows?dataset=CohereLabs%2Fglobal-mgsm"
                              f"&config={lang}&split=test&offset={offset}&length=100")
        if revision != REVISION:
            raise ValueError("Global-MGSM changed on the Hub")
        rows += [r["row"] for r in json.loads(body)["rows"]]
    return rows


def _parquet(lang):
    """The pinned file from $HF_ENDPOINT, for nodes that reach only the mirror."""
    import pyarrow.parquet as pq
    host = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    body, _ = _get(f"{host}/datasets/{DATASET}/resolve/{REVISION}/{lang}/test.parquet")
    return pq.read_table(io.BytesIO(body)).to_pylist()


def pairs(rows):
    return [[r["question"].strip(), str(r["answer"]).strip()] for r in rows]


def download(lang, digest):
    errors = []
    for source in (_viewer, _parquet):
        try:
            got = pairs(source(lang))
            if sha256_json(got) == digest:
                return got
            errors.append(f"{source.__name__}: digest differs")
        except (OSError, ValueError, KeyError, ImportError) as exc:
            errors.append(f"{source.__name__}: {exc}")
    raise RuntimeError(f"Global-MGSM {lang}: {'; '.join(errors)}")


def cache_file(lang):
    return ROOT / "data" / "cache" / f"global-mgsm-{REVISION[:12]}" / f"{lang}.json"


@lru_cache(maxsize=None)
def table(lang):
    """[[question, answer]] of the 250 problems, checked on every first read."""
    digest = read_json(INDEX)["sha256"][lang]
    path = cache_file(lang)
    if path.is_file():
        got = read_json(path)
        if sha256_json(got) == digest:
            return got
    got = download(lang, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, got)
    return got


def problem(item, unit):
    lang, k = unit.removeprefix(GLOBAL), int(item.split(":")[1])
    question, gold = table(lang)[k]
    english, answer = table("en")[k]
    if gold != answer:
        raise ValueError(f"Global-MGSM {lang} {item}: the answer differs from English")
    return {"id": item, "unit": unit, "domain": "mgsm", "lang": lang, "set": "mgsm" if item in TEST else None,
            "question": question, "gold": gold, "english_question": english}


def evaluation(unit, limit=None):
    return [problem(x, unit) for x in TEST[:limit]]


if __name__ == "__main__":
    print({lang: len(table(lang)) for lang in read_json(INDEX)["sha256"]})
