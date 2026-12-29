"""Deep completion checks for the operations snapshot, outside the worker's hot path."""
import math
import os

from . import h100_ops, receipt
from .util import read_json, read_jsonl, sha256_file, sha256_json


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _check_digest(path, expected):
    if not expected or sha256_file(path) != expected:
        raise ValueError(f"missing or mismatched digest for {path.name}")


def _train_steps(rows):
    steps = []
    for k, row in enumerate(rows, 1):
        method = row.get("method")
        if method not in ("sft", "fixed", "rl", "opd"):
            raise ValueError(f"unknown update method at {k}")
        values = row.get("rewards") if method == "rl" else row.get("strict_rewards")
        if isinstance(values, list) and values and all(_number(v) for v in values):
            steps.append(k)
        elif method in ("rl", "opd"):
            raise ValueError(f"train: missing measured reward at {k}")
    return steps


def check_curve(folder, record, source):
    """Source updates are zero indexed. Held-out files use completed update counts."""
    final = record["updates"]
    plan = read_json(source / "plan.json")
    every = int(plan.get("snapshot_every") or 0)
    rows = read_jsonl(source / "updates.jsonl")
    if len(rows) != final or not final:
        raise ValueError("update count differs from curve horizon")
    train = _train_steps(rows)
    held = []
    for k, point in record["points"].items():
        if point.get("update") != int(k) or not _number(point.get("strict_acc")):
            raise ValueError(f"heldout: missing measurement at {k}")
        _check_digest(folder / f"curve-u{int(k)}.rows.jsonl.gz", point["rows_sha256"])
        held.append(int(k))
    if 0 not in held:
        raise ValueError("heldout: missing baseline")
    # SFT and fixed-target training do not sample a reward. Keep that explicitly unmeasured.
    required = any(row.get("method") in ("opd", "rl") for row in rows)
    errors = h100_ops.audit_curve(train, held, final)
    if every:
        expected = set(range(0, final, every)) | {final}
        if set(held) != expected:
            errors.append(f"heldout: wrong snapshot steps {sorted(expected ^ set(held))}")
    return [e for e in errors if required or not e.startswith("train:")]


def audit(ctx, task):
    folder = ctx.dir(task)
    record = receipt.read_complete(folder, task["id"])
    if not record:
        raise ValueError("invalid completion record")
    if record.get("skipped"):
        return []  # explicit registered gate decision
    if task["kind"] == "teacher_targets":
        name = "solutions" if task["params"].get("keep") else "targets"
        _check_digest(folder / (name + ".json"), record[name + "_sha256"])
    elif task["kind"] == "train":
        _check_digest(folder / "adapter.pt", record["adapter_sha256"])
        updates = read_jsonl(folder / "updates.jsonl")
        if not updates or len(updates) != record["updates"]:
            raise ValueError("training history incomplete")
        plan = h100_ops.read(folder / "plan.json")
        if not plan or sha256_json(plan) != record["plan_hash"]:
            raise ValueError("plan changed")
        indices = [r["step"] for r in updates]
        if (indices != sorted(set(indices)) or indices[-1] >= len(plan["steps"])
                or (plan.get("rollout_budget_per_unit") is None and indices != list(range(len(updates))))):
            raise ValueError("missing, duplicate or out-of-order updates")
        if len(updates) != len(plan["steps"]):
            budget = plan.get("rollout_budget")
            used = sum(r.get("responses", 0) for r in updates)
            exhausted = budget is not None and budget - used < plan["rollout"]["samples"]
            if not (exhausted or plan.get("rollout_budget_per_unit") is not None
                    or (plan.get("gpu_budget") and record.get("gpu_budget", {}).get("reached"))
                    or (plan.get("token_budget") and record.get("token_budget", {}).get("reached"))):
                raise ValueError("training ended before scheduled updates")
        _train_steps(updates)
        if record.get("history_sha256") and sha256_json(updates) != record["history_sha256"]:
            raise ValueError("update content changed")
        every = int(plan.get("snapshot_every") or 0)
        expected = set(range(every, len(updates) + 1, every)) if every else set()
        if set(map(int, record.get("update_snapshots", {}))) != expected:
            raise ValueError("scheduled update snapshot missing or unexpected")
        if set(map(int, record.get("snapshots", {}))) != set(map(int, plan.get("snapshot_responses") or ())):
            raise ValueError("scheduled response snapshot missing or unexpected")
        for k, info in record.get("update_snapshots", {}).items():
            _check_digest(folder / f"adapter@u{int(k)}.pt", info["adapter_sha256"])
        for k, info in record.get("snapshots", {}).items():
            _check_digest(folder / f"adapter@{int(k)}.pt", info["adapter_sha256"])
    elif task["params"].get("curve"):
        return check_curve(folder, record, ctx.runs / task["pair"] / task["params"]["adapter"])
    elif task["params"].get("probe"):
        if not record["passes"]:
            raise ValueError("empty probe")
        for name, p in record["passes"].items():
            _check_digest(folder / f"probe-{name}.rows.jsonl.gz", p["rows_sha256"])
    elif task["params"].get("states"):
        if not record["states"]:
            raise ValueError("empty states")
        for k in record["states"]:
            if not (folder / f"states-u{int(k)}.rows.jsonl.gz").stat().st_size:
                raise ValueError("empty state file")
    elif task["params"].get("step_probe"):
        if read_json(folder / "groups.json") != record["groups"]:
            raise ValueError("step probe mismatch")
    elif task["params"].get("completion"):
        for split in ("eval", "U"):
            if len(read_json(folder / f"completion-{split}.json")) != record["splits"][split]["items"]:
                raise ValueError("completion count mismatch")
    elif task["kind"] == "eval":
        _check_digest(folder / "eval.rows.jsonl.gz", record["rows_sha256"])
    for name, digest in record.get("digests", {}).items():
        if "arm" in record:
            _check_digest(folder / "verified" / name, digest)
    return []


def publish(work, ctx, records):
    left = [r for r in records if r["state"] != "done"]
    issues = []
    report = os.environ.get("OPDGRID_STATUS_RESULTS") == "1"
    for r in records:
        # During a live run, a short status must stay cheap. Reports audit completed
        # reward curves. Only a fully finished queue can earn a completion verdict.
        if r["state"] != "done" or (left and not (report and r["task"]["params"].get("curve"))):
            continue
        try:
            issues.extend(f"{r['id']}: {msg}" for msg in audit(ctx, r["task"]))
        except (ValueError, TypeError, KeyError, OSError, AttributeError, OverflowError) as e:
            issues.append(f"{r['id']}: {e}")
    remaining = sum((r["left_s"] if r["left_s"] is not None else r["dur_low"]) * r["gpus"] for r in left)
    h100_ops.publish(work, "opd-multilingual", len(records), len(records) - len(left),
                     failed=sum(r["state"] == "person" for r in left),
                     running=sum(r["state"] == "running" for r in left),
                     remaining_gpu_hours=remaining / 3600, issues=issues)
