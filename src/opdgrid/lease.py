"""Task leases for several workers (one per GPU, on one or more nodes) sharing one runs/ directory.

A lease is a directory runs/.leases/<pair>__<task id with / as ~>/ made with mkdir, which is atomic on local and
network file systems. Its owner.json names the worker (host, GPU, pid); a heartbeat thread touches its inode every
`beat` seconds. A lease whose owner.json is older than `stale` seconds belongs to a worker that died; another worker
removes it and may take the task (the task then resumes from its latest.pt where the executor supports it).

Failures: runs/.failures/<key>.json counts the exceptions of a task. After `max_failures` the task is skipped by
every worker (STOPPED) until it may be tried again: every start of run.sh does that by itself, within the limits of
Leases.restart_failures. A failure caused by a broken GPU is recorded but not counted (record_failure). `opdgrid queue retry-failed` deletes the counters. Diagnostic records in runs/.incidents/ survive resets.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import threading
import time
import traceback
import uuid

from . import incidents
from .gpu_check import counted


def key_of(t):
    return f"{t['pair']}__{t['id'].replace('/', '~')}"


def worker_name():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "cpu")
    return f"{socket.gethostname()}:gpu{gpu}:pid{os.getpid()}"


class LeaseLost(RuntimeError):
    """Another worker took the task over (this one was silent for longer than `stale`). Not a failure of the task."""


class Leases:
    def __init__(self, runs, *, worker=None, beat=60., stale=900., max_failures=2):
        self.root = Path(runs) / ".leases"
        self.failures = Path(runs) / ".failures"
        self.root.mkdir(parents=True, exist_ok=True)
        self.failures.mkdir(parents=True, exist_ok=True)
        self.worker = worker or worker_name()
        self.beat, self.stale, self.max_failures = beat, stale, max_failures

    # ------------------------------------------------------------ leases
    def _owner(self, path):
        try:
            obj = json.loads((path / "owner.json").read_text())
            return obj if isinstance(obj, dict) else None
        except (OSError, ValueError):
            return None

    def _age(self, path):
        for name in ("owner.json", "."):
            try:
                return time.time() - (path / name).stat().st_mtime
            except FileNotFoundError:
                continue
            except OSError:
                return None
        return None

    def _dead_local(self, path):
        """The lease's owner ran on this host and its process is gone (killed run, closed terminal)."""
        owner = self._owner(path) or {}
        parts = str(owner.get("worker", "")).split(":")
        if len(parts) < 3 or parts[0] != socket.gethostname() or not parts[-1].startswith("pid"):
            return False
        pid = parts[-1][3:]
        return pid.isdigit() and int(pid) != os.getpid() and not os.path.exists(f"/proc/{pid}")

    def held(self, t):
        """True when a live worker (other than this one) holds the task."""
        path = self.root / key_of(t)
        if not path.exists():
            return False
        age = self._age(path)
        if (age is not None and age > self.stale) or self._dead_local(path):
            return False
        owner = self._owner(path)
        return not (owner and owner.get("worker") == self.worker)

    def live(self):
        out = []
        for path in sorted(self.root.iterdir()) if self.root.exists() else []:
            if path.name.startswith("."):
                continue
            age = self._age(path)
            if age is not None and age <= self.stale:
                out.append({"key": path.name, "age_s": round(age), **(self._owner(path) or {})})
        return out

    def acquire(self, t):
        path = self.root / key_of(t)
        if path.exists():
            age = self._age(path)
            if (age is None or age <= self.stale) and not self._dead_local(path):
                return None
            # Dead owner. Only the worker holding the takeover lock may remove the lease, and it checks the age
            # again under that lock, so two workers cannot both remove and recreate it.
            guard = self.root / f".takeover-{key_of(t)}"
            try:
                guard.mkdir()
            except FileExistsError:
                try:
                    if time.time() - guard.stat().st_mtime > 120:
                        guard.rmdir()  # left by a worker that died during a takeover
                except OSError:
                    pass
                return None
            try:
                age = self._age(path)
                if path.exists() and (age is None or age <= self.stale) and not self._dead_local(path):
                    return None
                if age is not None:
                    shutil.rmtree(path)
                try:
                    path.mkdir()
                except FileExistsError:
                    return None
                return self._claim(path, t)
            finally:
                guard.rmdir()
        try:
            path.mkdir()
        except FileExistsError:
            return None
        return self._claim(path, t)

    def _claim(self, path, t):
        try:
            return Lease(self, path, t)
        except FileExistsError:
            return None

    # ------------------------------------------------------------ workers (for status only)
    def beat_worker(self, state, *, gpus=None, task=None, reason=None):
        """runs/.workers/<worker>.json: what this worker does now (starting / running / idle / stopped), rewritten
        every `worker_beat` seconds by a daemon thread so `opdgrid queue status` can tell live workers from gone ones."""
        previous = getattr(self, "_wstate", None) or {}
        since = previous.get("since") if previous.get("state") == state and previous.get("task") == task else time.time()
        self._wstate = {"state": state, "gpus": gpus if gpus is not None else previous.get("gpus"), "task": task,
                        "reason": reason, "since": since}
        self._write_worker()
        if state != "stopped" and getattr(self, "_wthread", None) is None:
            self._wstop = threading.Event()
            self._wthread = threading.Thread(target=self._worker_loop, daemon=True)
            self._wthread.start()
        if state == "stopped" and getattr(self, "_wthread", None) is not None:
            self._wstop.set()
            self._wthread = None

    def _worker_loop(self):
        while not self._wstop.wait(getattr(self, "worker_beat", 15.)):
            self._write_worker()

    def _write_worker(self):
        folder = self.root.parent / ".workers"
        try:
            folder.mkdir(exist_ok=True)
            path = folder / (self.worker.replace("/", "_").replace(":", "_") + ".json")
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"worker": self.worker, "host": self.worker.split(":")[0], "pid": os.getpid(),
                                       "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                       "code": getattr(self, "code", None), **self._wstate,
                                       "time": time.time()}))
            os.replace(tmp, path)
        except OSError:
            pass

    def workers(self):
        out = []
        for path in sorted((self.root.parent / ".workers").glob("*.json")):
            try:
                out.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
        return out

    # ------------------------------------------------------------ failures
    def failure_path(self, t):
        return self.failures / f"{key_of(t)}.json"

    def failure_count(self, t):
        path = self.failure_path(t)
        try:
            return int(json.loads(path.read_text()).get("count", 0))
        except (OSError, ValueError):
            return 0

    @staticmethod
    def failure_limit(rec, default):
        from .h100_recovery import retry_limit
        lines = str(rec.get("error") or "").strip().splitlines()
        return retry_limit(lines[-1] if lines and not rec.get("node_fault") else "", default)

    def failed(self, t):
        try:
            rec = json.loads(self.failure_path(t).read_text())
            return int(rec.get("count", 0)) >= self.failure_limit(rec, self.max_failures)
        except (OSError, ValueError):
            return False

    @contextmanager
    def _failure_lock(self, path):
        # Lock a stable inode, never the counter that os.replace swaps out.
        import fcntl
        folder = self.failures.parent / ".failure-locks"
        folder.mkdir(exist_ok=True)
        with (folder / path.stem).open("a") as guard:
            deadline = time.monotonic() + 10
            while True:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"busy failure record: {path.name}")
                    time.sleep(.05)
            yield

    @staticmethod
    def _current_failure(path):
        try:
            return json.loads(path.read_text())
        except (FileNotFoundError, ValueError):
            return {}

    @staticmethod
    def _event_id_ok(event_id):
        return isinstance(event_id, str) and len(event_id) == 32 and all(c in "0123456789abcdef" for c in event_id)

    def _incident_path(self, path, event_id):
        return self.failures.parent / ".incidents" / path.stem / (event_id + ".json")

    def record_failure(self, t, error, node_fault=None, *, event_id=None, stalled=False, monitor=None):
        """A delayed GPU result may correct only the stall that requested the probe."""
        path = self.failure_path(t)
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        event_id = event_id or uuid.uuid4().hex
        if not self._event_id_ok(event_id):
            raise ValueError("invalid event ID")
        with self._failure_lock(path):
            old = self._current_failure(path)
            if old.get("code") and getattr(self, "code", None) and self._older(old["code"]):
                old = {}
            own = int(old.get("task_failures", old.get("count", 0)))
            pending = old.get("pending_stalls", {})
            rec = {"task": t["id"], "pair": t["pair"], "worker": self.worker,
                   "code": getattr(self, "code", None), "resets": int(old.get("resets", 0)),
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "error": text[-4000:],
                   "task_failures": own + (not node_fault), "event_id": event_id,
                   "pending_stalls": pending, "node_faults": old.get("node_faults", []),
                   "node_fault": node_fault}
            source = {"worker": rec["worker"], "time": rec["time"], "event_id": event_id}
            if node_fault:
                rec["node_faults"].append(dict(source, node_fault=str(node_fault)[:600]))
            elif stalled:
                pending[event_id] = source
            self._store_failure(path, rec)
        if not incidents.write(self._incident_path(path, event_id), rec, error, monitor):
            print(f"could not write incident {event_id} for {path.stem}", flush=True)
        return rec["count"]

    @staticmethod
    def _store_failure(path, rec):
        rec["count"] = rec["task_failures"] + len(counted(rec["node_faults"]))
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        os.replace(tmp, path)

    def blame_node(self, t, node_fault):
        """A new owner may have recorded its own failure while this worker was restarting."""
        path, event_id = self.failure_path(t), t.get("stall_id")
        if not node_fault or not self._event_id_ok(event_id):
            return self.failure_count(t)
        with self._failure_lock(path):
            rec = self._current_failure(path)
            pending = rec.get("pending_stalls", {})
            source = pending.get(event_id)
            applied = bool(source and source["worker"] == self.worker and rec.get("task_failures"))
            if applied:
                del pending[event_id]
                rec["task_failures"] -= 1
                rec["node_faults"].append(dict(source, node_fault=str(node_fault)[:600]))
                if rec.get("event_id") == event_id:
                    rec["node_fault"] = node_fault
                self._store_failure(path, rec)
            if not incidents.correction(self._incident_path(path, event_id), self.worker, applied=applied):
                print(f"could not write GPU correction for {event_id}", flush=True)
        return rec.get("count", 0)

    def _stopped(self):
        for path in sorted(self.failures.glob("*.json")):
            try:
                rec = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if int(rec.get("count", 0)) >= self.failure_limit(rec, self.max_failures):
                yield path, rec

    def restart_failures(self, root=None, max_resets=2):
        """What run.sh does when it starts, so that nobody has to run `retry-failed`. A STOPPED task is tried again when
          - other code than this checkout's newer commits recorded the failure (a fix may be in), or no code version is
            in the record (written before 2026-12-29): record deleted, or
          - it was restarted fewer than `max_resets` times under the same code: count back to 0, history kept.
        Otherwise it stays STOPPED until the code changes: nodes start all the time, and an unlimited restart would
        repeat a task with a code bug forever. Returns the three counts."""
        out = {"new_code": self.drop_older_failures(root), "retried": 0, "kept": 0}
        for path, rec in self._stopped():
            with self._failure_lock(path):
                if self._current_failure(path) != rec:
                    continue
                if int(rec.get("resets", 0)) >= max_resets:
                    out["kept"] += 1
                    continue
                rec.update(count=0, task_failures=0, node_faults=[], pending_stalls={},
                           resets=int(rec.get("resets", 0)) + 1, reset_time=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
                self._store_failure(path, rec)
                out["retried"] += 1
        return out

    def drop_older_failures(self, root=None, start=True):
        """Delete the records of STOPPED tasks that older code wrote. Workers call it at every poll too (start=False): a
        worker that still runs the code from before an update can stop a task again after the updated node started. A
        poll needs proof that the record is older (no code version, or an ancestor commit) and clears one task at most
        twice, so two code versions cannot clear each other's records forever."""
        if not getattr(self, "code", None):   # a worker that does not know its own code clears nothing
            return 0
        removed, polls = 0, self.__dict__.setdefault("_poll_drops", {})
        for path, rec in self._stopped():
            if not self._older(rec.get("code"), root, unplaced=start) or (not start and polls.get(path.name, 0) >= 2):
                continue
            with self._failure_lock(path):
                if self._current_failure(path) != rec:
                    continue
                path.unlink(missing_ok=True)
            removed += 1
            if not start:
                polls[path.name] = polls.get(path.name, 0) + 1
        return removed

    def _older(self, code, root=None, unplaced=False):
        """True when the record has no code version or its commit is an ancestor of this one. unplaced: the answer for a
        commit that git cannot place (shallow clone, another checkout)."""
        current, root = self.code, root or getattr(self, "repo", None)
        if code is None:
            return True
        if " " in current or code.startswith(current) or current.startswith(code):   # "unknown code"; same commit
            return False
        cache = self.__dict__.setdefault("_older_cache", {})
        if code not in cache:
            cache[code] = True if self._is_ancestor(root, code, current) else \
                False if self._is_ancestor(root, current, code) else None
        return unplaced if cache[code] is None else cache[code]

    @staticmethod
    def _is_ancestor(root, code, of):
        if not root or " " in code or " " in of:
            return False
        try:
            return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), "merge-base", "--is-ancestor",
                                   code, of], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def clear_failures(self):
        removed = 0
        for path in self.failures.glob("*.json"):
            with self._failure_lock(path):
                path.unlink(missing_ok=True)
            removed += 1
        return removed

    def failed_list(self):
        out = []
        for path in sorted(self.failures.glob("*.json")):
            try:
                out.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
        return out


class Lease:
    def __init__(self, leases, path, t):
        self.leases, self.path, self.task = leases, path, t
        self.lost = False
        self.token = uuid.uuid4().hex
        self._stop = threading.Event()
        self._publish()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _lose(self):
        self.lost = True
        self._stop.set()

    def check(self):
        """True when this worker no longer holds the task. A worker that was frozen for longer than `stale` finds the
        new owner's name, or, when the new owner has already finished and removed the lease, no owner.json at all."""
        if not self.lost:
            current = self.leases._owner(self.path)
            if not current or current.get("worker") != self.leases.worker or current.get("token") != self.token:
                self._lose()  # an unreadable owner is not permission to write
        return self.lost

    def _write(self):
        if self.check():
            return
        try:
            # A takeover between check() and utime must never refresh or replace the successor's file.
            with (self.path / "owner.json").open("rb") as f:
                if not os.path.samestat(os.fstat(f.fileno()), self.identity):
                    self._lose()
                    return
                os.utime(f.fileno())
        except OSError:
            self._lose()

    def _publish(self):
        info = {"worker": self.leases.worker, "token": self.token, "task": self.task["id"], "pair": self.task["pair"],
                "kind": self.task["kind"], "block": self.task["block"], "est_hours": self.task.get("hours"),
                "started": getattr(self, "started", None) or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "started_epoch": getattr(self, "started_epoch", None) or time.time(),
                "beat": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        self.started = info["started"]
        self.started_epoch = info["started_epoch"]
        # mkdir grants the claim. An interrupted first write leaves an invalid file that expires by age.
        with (self.path / "owner.json").open("x") as f:
            json.dump(info, f)
            self.identity = os.fstat(f.fileno())

    def _loop(self):
        while not self._stop.wait(self.leases.beat):
            self._write()

    @contextmanager
    def publishing(self):
        """Fence only the final rename / cleanup against takeover. Stage larger files outside."""
        guard = self.leases.root / f".takeover-{key_of(self.task)}"
        try:
            guard.mkdir()
        except FileExistsError as error:
            raise LeaseLost(f"{self.task['id']}: takeover in progress") from error
        try:
            if self.check():
                raise LeaseLost(f"{self.task['id']}: lease lost before publication")
            yield
        finally:
            guard.rmdir()

    def release(self):
        self._stop.set()
        self._thread.join(timeout=5)
        if self.check():
            return
        try:
            with self.publishing():
                (self.path / "owner.json").unlink()
                self.path.rmdir()
        except (OSError, LeaseLost):
            pass  # a failed cleanup expires just like a killed worker

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False
