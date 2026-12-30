"""The second GPU of a 2-GPU worker. run.sh gives each node one worker with two GPUs for the few tasks that need two.
While that worker ran a task for one GPU, its other GPU did nothing (measured 2026-12-30: 21 tasks on 28 GPUs, 6 on 8).
Now it starts a second worker process on the other GPU, which takes ordinary one-GPU tasks from the same queue. Before a
2-GPU task the second worker finishes its task and ends; afterwards a new one is started. It ends with its parent."""
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .gpu_check import NODE_FAULT_EXIT

DRAIN = "OPDGRID_SECOND_DRAIN"      # file whose existence tells the second worker to end after its task
PARENT = "OPDGRID_SECOND_PARENT"    # pid of the 2-GPU worker
MAX_STARTS = 3                      # unexpected ends before the second GPU is left alone


def follow_parent():
    """In the second worker: get a TERM when the 2-GPU worker is gone, however it ended. True in a second worker."""
    parent = os.environ.get(PARENT)
    if not parent:
        return False
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0)   # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass
    if os.getppid() != int(parent):      # it ended before the line above
        raise SystemExit(130)
    return True


def told_to_drain():
    path = os.environ.get(DRAIN)
    return bool(path) and os.path.exists(path)


class SecondWorker:
    def __init__(self, leases, log=print, argv=None, visible=None):
        ids = os.environ.get("CUDA_VISIBLE_DEVICES", "") if visible is None else visible
        ids = [x.strip() for x in ids.split(",") if x.strip()]
        self.first, self.gpu = ids if len(ids) == 2 else (None, None)
        self.leases, self.log = leases, log
        self.argv = argv or [sys.executable, *(getattr(sys, "orig_argv", None)
                                               or [sys.executable, "-m", "opdgrid", *sys.argv[1:]])[1:]]
        self.process, self.failures, self.broken = None, 0, False
        self.drain = Path(tempfile.gettempdir()) / f"opdgrid-drain-{os.getuid()}-{os.getpid()}"
        self.draining = False

    def alive(self):
        """Also takes note of an end: a task it left is counted as run.sh counts it for its own workers."""
        p = self.process
        if p is None:
            return False
        code = p.poll()
        if code is None:
            return True
        self.process = None
        self.leases.split, self.leases.second = False, None
        if code == NODE_FAULT_EXIT:
            self.broken = True
            self.log(f"GPU {self.gpu} is broken: no second worker and no 2-GPU task here any more")
        elif code != 0 or not self.draining:
            self.failures += 1
            self.log(f"second worker on GPU {self.gpu} ended with code {code} ({self.failures} of {MAX_STARTS})")
        if code < 0:
            try:
                self.leases.worker_ended(p.pid, -code, asked=self.draining and code == -signal.SIGKILL)
            except OSError as error:
                self.log(f"could not record the end of the second worker: {error}")
        return False

    def start(self):
        if self.gpu is None or self.alive() or self.broken or self.failures >= MAX_STARTS:
            return
        self.drain.unlink(missing_ok=True)
        self.draining = False
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": self.gpu, DRAIN: str(self.drain), PARENT: str(os.getpid())}
        env.pop("OPDGRID_WORKER_HEALTH", None)
        env.pop("OPDGRID_WORKER_PROBE", None)    # both GPUs were tested before this worker took its first task
        try:
            self.process = subprocess.Popen(self.argv, env=env, stdin=subprocess.DEVNULL)
        except OSError as error:
            self.failures += 1
            self.log(f"no second worker on GPU {self.gpu}: {error}")
            return
        self.leases.second = self.process.pid
        self.leases.split = True         # the heartbeat of this worker then counts one GPU, not two
        self.log(f"second worker {self.process.pid} started on GPU {self.gpu} for one-GPU tasks")

    def ask_to_end(self, reason=""):
        """It ends after its present task. True when it is gone already."""
        if not self.alive():
            return True
        if not self.draining:
            self.draining = True
            self.drain.touch()
            self.log(f"{reason}: waiting for GPU {self.gpu} to finish its present task")
        return False

    def terminate(self):
        """TERM only (safe in a signal handler): it saves its task and gives it back."""
        p = self.process
        if p is not None and p.returncode is None:
            try:
                p.send_signal(signal.SIGTERM)
            except OSError:
                pass

    def stop(self, seconds=100.):
        """TERM, then KILL after `seconds` (run.sh waits 120 s for this worker)."""
        p = self.process
        if p is not None and p.poll() is None:
            self.draining = True
            self.leases.mark_worker(p.pid)
            self.terminate()
            end = time.monotonic() + seconds
            while p.poll() is None and time.monotonic() < end:
                time.sleep(.2)
            if p.poll() is None:
                p.kill()
                p.wait()
            self.alive()
        self.leases.split = False
        self.drain.unlink(missing_ok=True)

    def wait(self, poll=5.):
        """This worker is done or its own GPU broke: the second one goes on until it has no work."""
        while self.alive():
            time.sleep(poll)
        self.drain.unlink(missing_ok=True)
