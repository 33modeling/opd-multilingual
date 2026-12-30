"""Deep completion checks for the operations snapshot, outside the worker's hot path."""
from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path

from . import h100_ops, h100_recovery, receipt, replay
from .util import read_json, read_jsonl, sha256_file, sha256_json


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def fresh_queue(runs, legacy):
    """A status-only directory has no model outputs to analyse. Fail closed on unreadable mounts."""
    try:
        names = {p.name for p in Path(runs).iterdir()}
        if names - {".leases", ".failures", ".workers", "progress"}:
            return False
        for name in names - {"progress"}:
            if any((Path(runs) / name).iterdir()):
                return False
        try:
            Path(legacy).stat()
        except FileNotFoundError:
            return not Path(legacy).is_symlink()
    except OSError:
        pass
    return False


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
        if (indices != sorted(set(indices)) or indices[-1] >= len(plan["steps"]) or not replay.matches(updates, plan)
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


def evidence(ctx, task):
    """Keep measured training rewards and fixed-set scores in distinct series."""
    params = task["params"]
    folder = ctx.dir(task)
    result = receipt.read_complete(folder, task["id"])
    if not result:
        raise ValueError("invalid completion record")
    base = dict(id=task["id"], done=True, seed=params.get("seed"), model=params.get("student"),
                arm=params.get("plan", task["kind"]), config=params)
    if result.get("skipped"):
        return dict(base, arm="skipped", outputs={"gate": result["skipped"]})
    base["outputs"] = {k: v for k, v in result.items() if k.endswith("_sha256") or k == "final_policy_hash"}
    if task["kind"] == "v18":
        from .v18_grid import design
        points = result["heldout_curve"]
        last = points[-1]
        table = ["strict", "language_match", "joint"]
        base.update(arm=result["arm"], seed=result["seed"], outputs=result["digests"],
                    config=[params, result.get("source")], group=["v18-updates", base["model"], result["seed"]],
                    budget=design()["updates"], used=len(result["training_batches"]),
                    train={r["update"]: r["strict_batch"] for r in result["training_batches"]},
                    heldout={int(r["update"]): float(r["strict"]) for r in points},
                    required=table, metrics={name: float(last[name]) for name in table if last.get(name) not in ("", None)})
    elif task["kind"] == "train":
        plan = read_json(folder / "plan.json")
        base["config"] = [params, result["plan_hash"]]
        rows = read_jsonl(folder / "updates.jsonl")
        _train_steps(rows)
        values = {}
        for k, row in enumerate(rows, 1):
            if row["method"] in ("rl", "opd"):
                rewards = row["rewards" if row["method"] == "rl" else "strict_rewards"]
                values[k] = sum(rewards) / len(rewards)
        if values:
            base["train"] = values
        # Variable-length token/time stops and per-language caps are validated by audit().
        if plan.get("rollout_budget") is not None:
            base.update(budget=plan["rollout_budget"], used=sum(row.get("responses", 0) for row in rows))
            # Only compare matched response arms. Other blocks deliberately vary their budgets.
            if plan.get("snapshot_responses") and not any(k in params for k in ("rollout_budget", "updates")):
                base["group"] = [task["block"], base["model"], params.get("unit"), base["seed"], "responses"]
        elif not any(plan.get(k) for k in ("rollout_budget_per_unit", "gpu_budget", "token_budget")):
            base.update(budget=len(plan["steps"]), used=len(rows))
    elif params.get("curve"):
        base["heldout"] = {k: point.get("strict_acc") for k, point in result["points"].items()}
        base["outputs"].update({k: point["rows_sha256"] for k, point in result["points"].items()})
    elif task["kind"] == "eval" and not any(params.get(k) for k in (
            "probe", "states", "step_probe", "completion")):
        base.update(required=["strict_acc", "acc"], metrics=result.get("combined") or {})
    return base


def publish(work, ctx, records):
    """OPDGRID_AUDIT=1 (run.sh report, in the background after its files are written): read the records and curves of
    every finished task. Until 2026-12-30 each report did this before the short copy, one task after the other: several
    files for each of 30,000 tasks on the shared disk. Otherwise the findings of the last such pass are shown."""
    left = [r for r in records if r["state"] != "done"]
    mode = os.environ.get("OPDGRID_AUDIT")
    report = mode == "1"
    last = Path(work) / ".h100-ops" / "audit.json"
    if not report and (left or mode == "0"):
        return _publish(work, records, left, (h100_ops.read(last) or {}).get("issues") or [])
    issues = []
    entries = []
    found = {}
    if report:
        with ThreadPoolExecutor(16) as pool:
            done = [r for r in records if r["state"] == "done"]
            found = dict(zip((r["id"] for r in done), pool.map(lambda r: _evidence(ctx, r["task"]), done)))
    for r in records:
        if not left or report:
            entry = {"id": r["id"], "done": False}
            if r["state"] == "done":
                got = found[r["id"]] if r["id"] in found else _evidence(ctx, r["task"])
                if isinstance(got, Exception):
                    issues.append(f"{r['id']}: missing evidence: {got}")
                else:
                    entry = got
            entries.append(entry)
        # During a live run, status must stay cheap. The pass after a report audits completed
        # reward curves. Only a fully finished queue can earn a completion verdict.
        if r["state"] != "done" or (left and not (report and r["task"]["params"].get("curve"))):
            continue
        try:
            issues.extend(f"{r['id']}: {msg}" for msg in audit(ctx, r["task"]))
        except (ValueError, TypeError, KeyError, OSError, AttributeError, OverflowError) as e:
            issues.append(f"{r['id']}: {e}")
    if entries:
        issues.extend(h100_recovery.audit(work, "opd-multilingual", entries))
    if report:
        h100_ops._write(last, {"issues": issues})
    _publish(work, records, left, issues)


def _evidence(ctx, task):
    try:
        return evidence(ctx, task)
    except (ValueError, TypeError, KeyError, OSError, AttributeError, OverflowError) as error:
        return error


def _publish(work, records, left, issues):
    remaining = sum((r["left_s"] if r["left_s"] is not None else r["dur_low"]) * r["gpus"] for r in left)
    h100_ops.publish(work, "opd-multilingual", len(records), len(records) - len(left),
                     failed=sum(r["state"] == "person" for r in left),
                     running=sum(r["state"] == "running" for r in left),
                     remaining_gpu_hours=remaining / 3600, issues=issues, calibrated=True)
