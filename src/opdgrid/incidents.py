"""Diagnostic evidence outlives the retry counter. Never copy prompts, exception text or locals here."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import traceback

from . import h100_ops


def _chain(error):
    """Innermost visible cause first. Keep the throwing frame even on a long call stack."""
    parts, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        frames = [{"file": Path(frame.f_code.co_filename).name, "line": line, "function": frame.f_code.co_name}
                  for frame, line in traceback.walk_tb(error.__traceback__)]
        parts.append({"type": type(error).__name__, "errno": getattr(error, "errno", None),
                      "hint": h100_ops.cause(error), "frames": frames[-12:]})
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return parts[::-1]


def write(path, rec, error, monitor=None):
    """Best effort only. A watchdog must never wait for the stalled training thread's monitor lock."""
    try:
        row = {k: rec[k] for k in ("event_id", "worker", "pair", "task", "code", "time", "resets")}
        row.update(recorded_at=datetime.now(timezone.utc).isoformat(), exceptions=_chain(error),
                   gpu_fault_reported=bool(rec.get("node_fault")), count=rec["count"],
                   stalled=rec["event_id"] in rec["pending_stalls"])
        if monitor is not None:
            snapshot = monitor.row.copy()
            row["attempt"] = monitor.path.stem
            if getattr(monitor, "work", None) and monitor.path.is_relative_to(monitor.work):
                row["attempt_path"] = str(monitor.path.relative_to(monitor.work))
            row["progress"] = {k: snapshot[k] for k in (
                "started", "progress_at", "stage", "step", "saved_stage", "saved_step", "saved_at",
                "free_bytes", "gpu_util_max", "heartbeat", "config") if k in snapshot}
        return h100_ops._write(path, row)
    except Exception:  # diagnostics cannot change a retry decision
        return False


def correction(path, worker, *, applied):
    target = path.with_suffix(".gpu.json")
    if not applied:
        # Counters reset by a new run must stay reset. Preserve a late observation only
        # if its original stalled worker can still be identified, once.
        source = h100_ops.read(path)
        if (source.get("worker") != worker or source.get("event_id") != path.stem
                or not source.get("stalled") or target.exists()):
            return True
    return h100_ops._write(target, {
        "counter_corrected": applied,
        "event_id": path.stem, "worker": worker, "gpu_fault_reported": True,
        "recorded_at": datetime.now(timezone.utc).isoformat()})


def location(monitor):
    """Identifiers and progress for the worker log even if the incident directory is unwritable."""
    if monitor is None:
        return "attempt=unknown"
    row = getattr(monitor, "row", {}).copy()
    attempt = getattr(getattr(monitor, "path", None), "stem", "unknown")
    return (f"attempt={attempt} stage={row.get('stage', '?')} step={row.get('step', '?')} "
            f"saved_stage={row.get('saved_stage', '?')} saved_step={row.get('saved_step', '?')}")
