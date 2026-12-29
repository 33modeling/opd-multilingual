"""Pinned external evaluation. Public data only, no Hub token or model access."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

from .util import read_json, sha256_json, write_json

DATASET = "ai4bharat/indic-math-500"
REVISION = "882efcde890bdd5e0d73575c6eb9b8413da11de8"
SPLIT = "indic-math-500"
INDEX = Path(__file__).resolve().parents[2] / "configs" / "v28-indic.json"


def select(rows):
    """Use new subjects, self-contained text and answers the existing numeric verifier can score."""
    if len(rows) != 500 or len({r["unique_id"] for r in rows}) != 500:
        raise ValueError("expected all 500 distinct Indic-MATH test items")
    result = []
    for row in rows:
        if row["subject"] not in ("Intermediate Algebra", "Precalculus"):
            continue
        text = row["problem_Bengali_translation"]
        if (not re.fullmatch(r"-?[0-9]+", row["answer"]) or "[asy]" in row["problem"] or
                not re.search("[\u0980-\u09ff]", text) or len(text) > 400):
            continue
        result.append({"id": "indic:" + row["unique_id"], "set": SPLIT, "lang": "bn", "unit": "mgsm-bn",
                       "domain": "mgsm", "question": text, "english_question": row["problem"], "gold": row["answer"]})
    return result


def download():
    rows = []
    for offset in range(0, 500, 100):
        url = ("https://datasets-server.huggingface.co/rows?dataset=ai4bharat%2Findic-math-500"
               f"&config=default&split=test&offset={offset}&length=100")
        with urlopen(url, timeout=45) as response:
            if response.headers.get("x-revision") != REVISION:
                raise ValueError("Indic-MATH revision changed; use the pinned cache")
            page = json.load(response)
        for item in page["rows"]:
            if item["row_idx"] != len(rows) or item["truncated_cells"]:
                raise ValueError("partial or unordered Indic-MATH input")
            rows.append(item["row"])
    return select(rows)


def manifest(items):
    return {"dataset": DATASET, "revision": REVISION, "sha256": sha256_json(items),
            "answers": {item["id"]: item["gold"] for item in items}}


@lru_cache(maxsize=1)
def problems(root):
    path = Path(root) / "data" / "cache" / f"indic-{REVISION}.json"
    rows = read_json(path) if path.is_file() else download()
    if manifest(rows) != read_json(INDEX):
        raise ValueError("Indic-MATH input does not match its registered digest")
    if not path.is_file():
        write_json(path, rows)
    return rows


if __name__ == "__main__":
    print(f"{len(problems(Path.cwd()))} held-out items verified at {REVISION}")
