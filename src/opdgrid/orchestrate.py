"""Gate newly assigned GPU sets before taking a task. Existing workers are never signalled."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import socket
import traceback

from . import h100_ops
from .util import sha256_json


@lru_cache(maxsize=1)
def probe():
    path = Path(__file__).resolve().parents[2] / "scripts/h100/gpu_check.py"
    spec = importlib.util.spec_from_file_location("opd_worker_gpu_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_worker(gpus, log):
    gpu_check = probe()
    ids = gpu_check.visible()
    if len(set(ids)) != gpus or len(ids) != gpus or gpus < 1:
        log(f"GPU allocation mismatch: {ids}, expected {gpus}")
        raise SystemExit(gpu_check.NODE_FAULT_EXIT)
    result = gpu_check.check(ids, idle=True, group="copy" if gpus > 1 else False, log=log)
    if (result["bad"] or result["group"] or result["notes"] or result["good"] != ids):
        log(f"GPU preflight could not verify this allocation: {result}")
        raise SystemExit(gpu_check.NODE_FAULT_EXIT)


def check_failure(ctx, leases, lease, task, error, log, *, event_id=None):
    """Require evidence across independent hosts before blaming a task for hardware faults."""
    gpu_check = probe()
    traceback.clear_frames(error.__traceback__)
    ctx._runtime.clear()
    ctx._gc()
    reason = gpu_check.node_fault(str(error), getattr(ctx, "own_gpus", None), group="copy", log=log)
    if not reason:
        return
    log(f"GPU fault while running {task['id']}: {reason}")
    if not lease.check():
        key = sha256_json([task["pair"], task["id"], getattr(leases, "code", None)])
        folder = ctx.runs / ".node-faults" / key
        host = socket.gethostname()
        event = {"host": host, "event_id": event_id, "node_fault": str(reason)[:600]}
        if h100_ops._write(folder / (sha256_json(host) + ".json"), event):
            faults = [h100_ops.read(p) for p in folder.glob("*.json")]
            if gpu_check.counted([f for f in faults if f.get("host")]) and not lease.check():
                leases.record_failure(task, error, event_id=event_id, monitor=getattr(ctx, "monitor", None))
    raise SystemExit(gpu_check.NODE_FAULT_EXIT)
