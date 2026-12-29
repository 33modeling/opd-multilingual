"""Validate queue completion markers without reading all model weights on each queue scan."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import json
import os
import stat
import uuid

from .lease import LeaseLost


def artifacts(folder, record):
    # Old runs may have moved to another mount. Only open the output files of this very task.
    for field, filename in (("adapter", "adapter.pt"), ("rows", "eval.rows.jsonl.gz")):
        # Legacy handoffs and measure.evaluate can store only the digest for the default output.
        value = record.get(field, filename if field + "_sha256" in record else None)
        if field + "_sha256" in record or (isinstance(value, str) and Path(value).name == filename):
            if not isinstance(value, str) or Path(value).name != filename:
                raise ValueError("invalid " + field)
            info = (folder / filename).stat()
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                raise ValueError("missing or empty " + field)
            if record.get(field + "_bytes", info.st_size) != info.st_size:
                raise ValueError("size changed for " + field)
            yield field + "_bytes", info.st_size
    if "digests" in record and "arm" in record:
        from .v18_grid import OUTPUTS, design, verify_series
        digests = record["digests"]
        if not isinstance(digests, dict) or not set(OUTPUTS) <= digests.keys():
            raise ValueError("incomplete v18 manifest")
        verify_series(record["training_batches"], record["heldout_curve"], design())
        sizes = {}
        for name in digests:
            if not name or Path(name).name != name:
                raise ValueError("invalid v18 filename")
            info = (folder / "verified" / name).stat()
            if not stat.S_ISREG(info.st_mode) or not info.st_size:
                raise ValueError("missing v18 output")
            sizes[name] = info.st_size
        if record.get("verified_bytes", sizes) != sizes:
            raise ValueError("truncated v18 output")
        yield "verified_bytes", sizes


def read_complete(folder, task=None):
    try:
        record = json.loads((folder / "COMPLETE.json").read_bytes())
        if not isinstance(record, dict) or not record:
            return None
        if task is not None and record.get("task", task) != task:
            return None
        if record.keys() <= {"task", "finished"} and (folder / "task.json").is_file():
            return None
        if task and task.startswith("v18/") and not record.get("skipped"):
            if not {"digests", "arm", "seed", "summary", "training_batches", "heldout_curve"} <= record.keys():
                return None
        dict(artifacts(folder, record))
        return record
    except (ValueError, KeyError, TypeError, FileNotFoundError, IsADirectoryError):
        return None  # propagate I/O failures instead of moving unreadable results


def prepare(folder, task, lost, lease=None):
    """Only the worker about to execute may move a corrupt marker. Leave all checkpoints intact."""
    path = folder / "COMPLETE.json"
    if lost():
        raise LeaseLost(f"{task}: lost lease before starting")
    try:
        before = path.stat()
    except FileNotFoundError:
        return None
    record = read_complete(folder, task)
    if record is not None:
        return record
    with lease.publishing() if lease is not None else nullcontext():
        if lost() or not os.path.samestat(before, path.stat()):
            raise LeaseLost(f"{task}: owner or result changed during recovery")
        path.rename(folder / f"COMPLETE.invalid.{uuid.uuid4().hex}.json")
    return None


@contextmanager
def publish(folder, record, writer, lease):
    path = folder / "COMPLETE.json"
    if lease is None:
        writer(path, record)
        yield
        return
    staged = folder / f".complete-{lease.token}.tmp"
    try:
        writer(staged, record)
        with lease.publishing():
            os.replace(staged, path)
            yield
    finally:
        staged.unlink(missing_ok=True)
