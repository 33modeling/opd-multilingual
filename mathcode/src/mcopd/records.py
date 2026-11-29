"""Per-response scoring rows and their summaries (design §2.2, per-run records)."""
from __future__ import annotations

import gzip
import os
import json
from pathlib import Path

from .scoring import score_responses
from .util import domain_of, mean

KEYS = ("strict", "lenient", "c", "format", "truncated")


def response_rows(texts, problems, *, response_ids, truncated, executor=None, extras=None):
    """One row per response; code responses are executed in parallel."""
    scores = score_responses(texts, problems, executor)
    rows = []
    for k, (text, problem, sc) in enumerate(zip(texts, problems, scores)):
        unit = problem.get("set") or problem["unit"]
        row = {"id": problem["id"], "unit": problem["unit"], "set": problem.get("set"), "domain": domain_of(unit),
               "text": text, "tokens": len(response_ids[k]), "truncated": int(truncated[k]), **sc}
        if extras:
            row.update(extras[k])
        rows.append(row)
    return rows


def summarize(rows):
    """Response-level means (pass@1 with 4 samples = mean over responses), pass@4 per item, convention rates."""
    if not rows:
        return {"responses": 0}
    out = {"responses": len(rows), "items": len({r["id"] for r in rows})}
    for key in KEYS:
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key] = sum(values) / len(values) if values else None
    out["mean_tokens"] = mean([r["tokens"] for r in rows])
    out["c_among_correct"] = mean([r["c"] for r in rows if r["lenient"]])
    sources = {}
    for r in rows:
        sources[r.get("lenient_source")] = sources.get(r.get("lenient_source"), 0) + 1
    out["lenient_sources"] = sources
    status = {}
    for r in rows:
        if "exec_status" in r:
            status[r["exec_status"]] = status.get(r["exec_status"], 0) + 1
    if status:
        out["exec_status"] = status
    by_item = {}
    for r in rows:
        by_item.setdefault(r["id"], []).append(r["lenient"])
    out["lenient_pass_at_k"] = mean([float(any(v)) for v in by_item.values()])
    out["samples_per_item"] = round(len(rows) / len(by_item), 3)
    out["strict_over_lenient"] = (out["strict"] / out["lenient"]) if out["lenient"] else None
    return out


def summarize_eval(rows):
    """One evaluation set per eval task; Acc = lenient pass@1 on it (kept as a per-set mean for several sets)."""
    sets = sorted({r["set"] for r in rows})
    per_set = {s: summarize([r for r in rows if r["set"] == s]) for s in sets}
    combined = summarize(rows)
    combined["acc"] = mean([per_set[s]["lenient"] for s in sets])
    combined["strict_acc"] = mean([per_set[s]["strict"] for s in sets])
    combined["c_acc"] = mean([per_set[s]["c"] for s in sets])
    combined["format_acc"] = mean([per_set[s]["format"] for s in sets])
    return {"combined": combined, "per_set": per_set}


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")  # workers may write one cache file at once
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
