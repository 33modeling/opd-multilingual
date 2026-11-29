"""Per-response scoring rows and their summaries.

Accuracy = lenient pass@1 (mean over all responses of the set); strict pass@1 alongside. pass@k uses the unbiased
estimator 1 - C(n - c, k) / C(n, k) per item (n samples, c lenient-correct), averaged over items.
"""
from __future__ import annotations

import gzip
import json
from math import comb
import os
from pathlib import Path

from .tasks import score_responses
from .util import domain_of, mean

KEYS = ("strict", "lenient", "c", "format", "truncated")


def response_rows(texts, problems, *, response_ids, truncated, executor=None, identifier=None, extras=None):
    """One row per response; code responses are executed in parallel."""
    scores = score_responses(texts, problems, executor=executor, truncated=truncated, identifier=identifier)
    rows = []
    for k, (text, problem, sc) in enumerate(zip(texts, problems, scores)):
        row = {"id": problem["id"], "unit": problem["unit"], "set": problem.get("set"),
               "domain": domain_of(problem["unit"]), "text": text, "tokens": len(response_ids[k]),
               "truncated": int(truncated[k]), **sc}
        if extras:
            row.update(extras[k])
        rows.append(row)
    return rows


def pass_at_k(n, c, k):
    if n < k:
        return None
    if n - c < k:
        return 1.
    return 1. - comb(n - c, k) / comb(n, k)


def summarize(rows, ks=(1,)):
    if not rows:
        return {"responses": 0}
    out = {"responses": len(rows), "items": len({r["id"] for r in rows})}
    for key in KEYS:
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key] = sum(values) / len(values) if values else None
    out["mean_tokens"] = mean([r["tokens"] for r in rows])
    by_item = {}
    for r in rows:
        by_item.setdefault(r["id"], []).append(r["lenient"])
    n = min(len(v) for v in by_item.values())
    out["samples_per_item"] = round(len(rows) / len(by_item), 3)
    for k in sorted(set(ks) | {n}):
        values = [pass_at_k(len(v), sum(v), k) for v in by_item.values()]
        if all(v is not None for v in values):
            out[f"lenient_pass@{k}"] = mean(values)
    for key in ("language_match", "latin_letter_share", "language_consistent"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            out[key] = sum(values) / len(values)
    status = {}
    for r in rows:
        if "exec_status" in r:
            status[r["exec_status"]] = status.get(r["exec_status"], 0) + 1
    if status:
        out["exec_status"] = status
    return out


def summarize_eval(rows, ks=(1,)):
    """Acc = lenient pass@1 over the whole evaluation set; per subset (MGSM / MSVAMP) kept as a record."""
    combined = summarize(rows, ks)
    combined["acc"] = combined["lenient"]
    combined["strict_acc"] = combined["strict"]
    sets = sorted({str(r["set"]) for r in rows})
    per_set = {s: summarize([r for r in rows if str(r["set"]) == s], ks) for s in sets} if len(sets) > 1 else {}
    return {"combined": combined, "per_set": per_set}


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
