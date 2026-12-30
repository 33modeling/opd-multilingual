"""Task leases for several workers (one per GPU, on one or more nodes) sharing one runs/ directory.

A lease is a directory runs/.leases/<pair>__<task id with / as ~>/ made with mkdir, which is atomic on local and
network file systems. Its owner.json names the worker (host, GPU, pid); a heartbeat thread touches its inode every
`beat` seconds. A lease whose owner.json is older than `stale` seconds belongs to a worker that died; another worker
removes it and may take the task (the task then resumes from its latest.pt where the executor supports it). The age
is measured with the clock of the file server, not of this node. A lease whose process is gone from this node is free at
once; "this node" is the boot id and the pid namespace, because two containers can report the same host name.
A worker that died without being asked to stop (crash, out of memory) costs its task one failure (worker_ended, acquire).

Starts: runs/.starts/<key>.jsonl has one line per start of a task with what was saved by then (note_start); status names a
task that starts again and again without saving more.

Failures: runs/.failures/<key>.json counts the exceptions of a task. After `max_failures` the task is skipped by
every worker (STOPPED) until it may be tried again: every start of run.sh does that by itself, within the limits of
Leases.restart_failures. A failure caused by a broken GPU is recorded but not counted (record_failure). `opdgrid queue retry-failed` deletes the counters. Diagnostic records in runs/.incidents/ survive resets.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import signal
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


@lru_cache(maxsize=1)
def node_id():
    """This node (container): boot id + pid namespace. Only with the same value can a pid be looked up. "" = unknown."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() + "/" + os.readlink("/proc/self/ns/pid")
    except OSError:
        return ""


def pid_start(pid):
    """Start time of a process (clock ticks since boot); None when it is gone or a zombie."""
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, ValueError, TypeError, IndexError):
        return None
    return None if fields[0] in "ZX" else int(fields[19])


def myself():
    return {"node": node_id(), "pid": os.getpid(), "start": pid_start(os.getpid())}


def gone(record):
    """The process that wrote this record is dead on this node. False when that cannot be known: another node, or a
    record of older code without an identity (then only its age decides)."""
    if not isinstance(record, dict) or not record.get("node") or record["node"] != node_id():
        return False
    return pid_start(record.get("pid")) != record.get("start")


def server_time(folder):
    """Now by the clock of the file server that holds `folder`: the mtime of a file just made there."""
    probe = Path(folder) / f".clock-{uuid.uuid4().hex}"
    try:
        probe.touch()
        return probe.stat().st_mtime
    finally:
        probe.unlink(missing_ok=True)


class LeaseLost(RuntimeError):
    """Another worker took the task over (this one was silent for longer than `stale`). Not a failure of the task."""


class WorkerKilled(RuntimeError):
    """The worker died while it ran the task, without being asked to stop."""

    def __init__(self, signum=None):
        what = f"by signal {signum} ({signal.Signals(signum).name})" if signum else "during this task (signal not seen)"
        super().__init__(f"worker killed {what}; see the end of its log")


class Leases:
    def __init__(self, runs, *, worker=None, beat=60., stale=900., max_failures=2):
        self.root = Path(runs) / ".leases"
        self.failures = Path(runs) / ".failures"
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.failures.mkdir(parents=True, exist_ok=True)
        except PermissionError:       # status by an account that may only read; a worker fails at its first lease
            pass
        self.worker = worker or worker_name()
        self.beat, self.stale, self.max_failures = beat, stale, max_failures
        self.mine, self.asked = set(), False    # leases of this process; whether it was asked to stop

    def now(self):
        """The file server's clock. The offset to this node's monotonic clock is measured again every minute."""
        tick = time.monotonic()
        measured, offset = getattr(self, "_clock", (None, None))
        if measured is None or tick - measured > 60:
            try:
                offset = server_time(self.root) - time.monotonic()
            except OSError:       # not writable (status of another account) or a storage error: the last known offset
                offset = time.time() - time.monotonic() if offset is None else offset
            self._clock = (tick, offset)
        return time.monotonic() + offset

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
                return self.now() - (path / name).stat().st_mtime
            except FileNotFoundError:
                continue
            except OSError:
                return None
        return None

    def _dead_local(self, path):
        """The lease's owner ran on this node and its process is gone (killed run, closed terminal)."""
        return gone(self._owner(path))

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
                    if self.now() - guard.stat().st_mtime > 120:
                        guard.rmdir()  # left by a worker that died during a takeover
                except OSError:
                    pass
                return None
            try:
                age = self._age(path)
                if path.exists() and (age is None or age <= self.stale) and not self._dead_local(path):
                    return None
                if age is not None:
                    died = self._count_death(path)
                    shutil.rmtree(path)
                    if died and self.failed(t):
                        return None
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

    # ------------------------------------------------------------ workers that died
    def stop_asked(self):
        """This worker was asked to stop. Written into its leases: a death after that is not a failure of the task."""
        self.asked = True
        for lease in list(self.mine):
            lease.mark()
        if getattr(self, "second", None):
            self.mark_worker(self.second)

    def mark_worker(self, pid):
        """The same for the leases of the second worker of this one (opdgrid.second), which stops with it."""
        for path in self.root.iterdir():
            if not path.name.startswith(".") and (self._owner(path) or {}).get("pid") == pid:
                try:
                    (path / "stopping").touch()
                except OSError:
                    pass

    def _count_death(self, path, signum=None):
        """One failure for the task of a lease whose owner died on this node without being asked to stop. Once per
        death, whoever sees it first; the caller holds the takeover lock. True for such a death."""
        owner = self._owner(path)
        if not gone(owner) or (path / "stopping").exists() or not owner.get("task"):
            return False
        t = {"id": owner["task"], "pair": owner.get("pair")}
        death = f"{owner['node']}:{owner['pid']}:{owner['start']}"
        try:
            known = json.loads(self.failure_path(t).read_text()).get("death")
        except (OSError, ValueError, AttributeError):
            known = None
        if known != death:
            self.record_failure(t, WorkerKilled(signum), worker=owner.get("worker"), death=death)
        return True

    def worker_ended(self, pid, signum=None, asked=False):
        """run.sh saw the end of worker `pid`: free the lease it left. asked: it was told to stop, nothing is counted.
        True when it died by itself during a task."""
        died = False
        for path in sorted(self.root.iterdir()):
            owner = {} if path.name.startswith(".") else self._owner(path) or {}
            if owner.get("pid") != pid or not gone(owner):
                continue
            guard = self.root / f".takeover-{path.name}"
            try:
                guard.mkdir()
            except FileExistsError:       # another worker is taking it over: that one counts
                continue
            try:
                owner = self._owner(path) or {}
                if owner.get("pid") == pid and gone(owner):
                    if not asked:
                        died |= self._count_death(path, signum)
                    shutil.rmtree(path)
            finally:
                guard.rmdir()
        if signum and not asked:          # another worker of this node was faster and counted it: add the signal
            for path in self.failures.glob("*.json"):
                try:
                    with self._failure_lock(path):
                        rec = self._current_failure(path)
                        if str(rec.get("death", "")).startswith(f"{node_id()}:{pid}:") and "(signal not seen)" in rec.get("error", ""):
                            rec["error"], died = self._text(WorkerKilled(signum)), True
                            self._replace(path, rec)
                except OSError:
                    continue
        return died

    # ------------------------------------------------------------ starts (for status only)
    def starts_path(self, t):
        return self.root.parent / ".starts" / f"{key_of(t)}.jsonl"

    def note_start(self, t, saved):
        """One line per start, written by the holder of the lease. An aid: a storage error here stops nothing."""
        path = self.starts_path(t)
        try:
            path.parent.mkdir(exist_ok=True)
            lines = path.read_text().splitlines()[-49:] if path.exists() else []
            lines.append(json.dumps({"time": time.time(), "worker": self.worker, "saved": saved}))
            self._replace(path, "\n".join(lines) + "\n")
        except (OSError, ValueError):
            pass

    def forget_start(self, t):
        """The task did not begin after all (its model is not there yet, too little disk): not a start."""
        path = self.starts_path(t)
        try:
            self._replace(path, "".join(path.read_text().splitlines(True)[:-1]))
        except (OSError, ValueError):
            pass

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
            tmp.write_text(json.dumps({"worker": self.worker, "host": self.worker.split(":")[0], **myself(),
                                       "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                       "code": getattr(self, "code", None), **self._wstate,
                                       **({"gpus": 1, "max_gpus": 2} if getattr(self, "split", False) else {}),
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

    @staticmethod
    def _text(error):
        return "".join(traceback.format_exception(type(error), error, error.__traceback__))

    @staticmethod
    def _replace(path, value):
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(value if isinstance(value, str) else json.dumps(value, indent=1))
        os.replace(tmp, path)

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

    def record_failure(self, t, error, node_fault=None, *, event_id=None, stalled=False, monitor=None,
                       worker=None, death=None):
        """A delayed GPU result may correct only the stall that requested the probe.
        worker, death: the dead worker this failure is recorded for (_count_death)."""
        path = self.failure_path(t)
        text = self._text(error)
        event_id = event_id or uuid.uuid4().hex
        if not self._event_id_ok(event_id):
            raise ValueError("invalid event ID")
        with self._failure_lock(path):
            old = self._current_failure(path)
            if old.get("code") and getattr(self, "code", None) and self._older(old["code"]):
                old = {}
            own = int(old.get("task_failures", old.get("count", 0)))
            pending = old.get("pending_stalls", {})
            rec = {"task": t["id"], "pair": t["pair"], "worker": worker or self.worker,
                   **({"death": death} if death else {}),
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
        leases.mine.add(self)
        if leases.asked:
            self.mark()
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

    def mark(self):
        """A file of its own: an owner.json rewritten in place could be read half written, as a lost lease."""
        try:
            if not self._stop.is_set() and not self.check():
                (self.path / "stopping").touch()
        except OSError:
            pass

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
        info = {"worker": self.leases.worker, **myself(), "token": self.token, "task": self.task["id"], "pair": self.task["pair"],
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
        self.leases.mine.discard(self)
        self._stop.set()
        self._thread.join(timeout=5)
        if self.check():
            return
        try:
            with self.publishing():
                (self.path / "stopping").unlink(missing_ok=True)
                (self.path / "owner.json").unlink()
                self.path.rmdir()
        except (OSError, LeaseLost):
            pass  # a failed cleanup expires just like a killed worker

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
        return False
