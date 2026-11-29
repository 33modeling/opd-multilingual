"""Sandboxed execution of Python code against tests (design §2.2).

Every program runs in its own temporary folder with `python -I` (isolated mode: no user site-packages, no PYTHON*
variables, the script folder is not put on sys.path; folders named in code.pythonpath are put in front), a wall-clock limit (default 10 s; the whole process group is
killed), RLIMIT_AS (default 1 GB), RLIMIT_FSIZE (16 MB) and no core files. When bubblewrap (`bwrap`) works on the
machine, the program also runs without network, with a read-only view of the file system except its own folder
and a private /tmp; otherwise it runs as a plain subprocess (the result records which). Programs run in parallel on
a thread pool (each thread waits on its own child process).

Test kinds (data.py writes them into every code item):
  assert     MBPP: imports + candidate code + test_setup_code + the assert lines, in one program.
  humaneval  HumanEval: the import lines of the prompt + candidate code + the dataset's `check` + `check(entry_point)`.
  pytest     KodCode: solution.py = candidate code, test_solution.py = the pytest-style test file
             (`from solution import f`). With pytest importable by the interpreter: `python -I -m pytest`;
             otherwise a small runner imports the test file and calls every `test_*` function in file order.
A program passes when it exits with status 0 (pytest: every collected test passed; "no tests" fails).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading

DEFAULTS = {"timeout": 10.0, "memory_mb": 1024, "workers": None, "python": None, "pythonpath": None,
            "sandbox": "auto", "runner": "auto", "cache_size": 20000}

RUNNER = '''import os, sys, traceback, types
sys.path.insert(0, os.getcwd())
import test_solution as module
names = [n for n, v in vars(module).items() if n.startswith("test") and isinstance(v, types.FunctionType)]
if not names:
    print("no tests", file=sys.stderr)
    sys.exit(5)
failed = 0
for name in names:
    try:
        getattr(module, name)()
    except Exception:
        failed += 1
        traceback.print_exc()
sys.exit(1 if failed else 0)
'''


# The limits are set by a small launcher that then execs the interpreter (preexec_fn is not safe with the thread
# pool): RLIMIT_AS, RLIMIT_CPU, RLIMIT_FSIZE 16 MB, no core files. The exec'd interpreter runs BOOT, which puts the
# configured extra folders (code.pythonpath, e.g. a pytest installed next to a shared venv; `-I` ignores PYTHONPATH)
# in front of sys.path and then runs the program file or module.
LAUNCHER = ("import os, resource, sys\n"
            "m, c = int(sys.argv[1]), int(sys.argv[2])\n"
            "resource.setrlimit(resource.RLIMIT_AS, (m, m))\n"
            "resource.setrlimit(resource.RLIMIT_CPU, (c, c + 1))\n"
            "resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))\n"
            "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
            "os.execv(sys.executable, [sys.executable, '-I', '-B', '-c', sys.argv[3]] + sys.argv[4:])\n")
BOOT = ("import runpy, sys\n"
        "sys.path[:0] = [p for p in sys.argv[1].split(':') if p]\n"
        "args = sys.argv[2:]\n"
        "if args[0] == '-m':\n"
        "    sys.argv = [args[1]] + args[2:]\n"
        "    runpy.run_module(args[1], run_name='__main__', alter_sys=True)\n"
        "else:\n"
        "    sys.argv = args\n"
        "    runpy.run_path(args[0], run_name='__main__')\n")


def program_files(code, tests, runner):
    """(files {name: text}, argv after the interpreter) for one candidate."""
    kind = tests["kind"]
    if kind == "assert":
        parts = [tests.get("imports") or "", code, tests.get("setup") or "", "\n".join(tests["asserts"])]
        return {"program.py": "\n\n".join(p for p in parts if p) + "\n"}, ["program.py"]
    if kind == "humaneval":
        parts = [tests.get("imports") or "", code, tests["test"], f"check({tests['entry_point']})"]
        return {"program.py": "\n\n".join(p for p in parts if p) + "\n"}, ["program.py"]
    if kind == "pytest":
        files = {"solution.py": code + "\n", "test_solution.py": tests["test"] + "\n"}
        if runner == "pytest":
            return files, ["-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "--no-header", "-o",
                           "addopts=", "test_solution.py"]
        files["runner.py"] = RUNNER
        return files, ["runner.py"]
    raise ValueError(f"unknown test kind {kind}")


class Executor:
    def __init__(self, settings=None):
        s = {**DEFAULTS, **(settings or {})}
        self.timeout = float(s["timeout"])
        self.memory = int(s["memory_mb"]) << 20
        self.workers = int(s["workers"] or min(8, os.cpu_count() or 1))
        self.python = s["python"] or os.environ.get("MCOPD_CODE_PYTHON") or sys.executable
        self.pythonpath = s["pythonpath"] or os.environ.get("MCOPD_CODE_PYTHONPATH") or ""
        self._sandbox_setting, self._runner_setting = s["sandbox"], s["runner"]
        self._sandbox = self._runner = None
        self._cache, self._cache_size = {}, int(s["cache_size"])
        self._lock = threading.Lock()

    # ------------------------------------------------------------ environment probes (once)
    @property
    def runner(self):
        if self._runner is None:
            if self._runner_setting in ("pytest", "runner"):
                self._runner = self._runner_setting
            else:
                probe = "import sys; sys.path[:0] = [p for p in sys.argv[1].split(':') if p]; import pytest"
                ok = subprocess.run([self.python, "-I", "-c", probe, self.pythonpath],
                                    capture_output=True).returncode == 0
                self._runner = "pytest" if ok else "runner"
        return self._runner

    @property
    def sandbox(self):
        if self._sandbox is None:
            self._sandbox = "subprocess"
            if self._sandbox_setting in ("auto", "bwrap") and shutil.which("bwrap"):
                with tempfile.TemporaryDirectory(prefix="mcopd-probe-") as folder:
                    try:
                        probe = subprocess.run(self._bwrap(folder) + [self.python, "-I", "-c", "pass"],
                                               capture_output=True, timeout=30)
                        if probe.returncode == 0:
                            self._sandbox = "bwrap"
                    except (OSError, subprocess.TimeoutExpired):
                        pass
            if self._sandbox_setting == "bwrap" and self._sandbox != "bwrap":
                raise RuntimeError("code.sandbox is 'bwrap' but bwrap does not work on this machine")
        return self._sandbox

    def _bwrap(self, folder):
        extra = []
        for path in (p for p in self.pythonpath.split(":") if p):
            if os.path.isdir(path):  # visible again under the private /tmp
                extra += ["--ro-bind", path, path]
        return ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"] + extra + \
            ["--bind", folder, folder, "--chdir", folder, "--unshare-net", "--unshare-pid", "--unshare-ipc",
             "--die-with-parent", "--new-session"]

    def describe(self, public=False):
        """Settings and the probed sandbox / runner. public=True (the committed data manifest) gives the interpreter's
        version instead of its path."""
        out = {"python": self.python, "pythonpath": self.pythonpath, "sandbox": self.sandbox, "runner": self.runner,
               "timeout_s": self.timeout, "memory_mb": self.memory >> 20, "workers": self.workers}
        if public:
            version = subprocess.run([self.python, "-I", "-c", "import sys; print(sys.version.split()[0])"],
                                     capture_output=True, text=True).stdout.strip()
            out["python"] = f"CPython {version}"
            out["pythonpath"] = bool(self.pythonpath)
        return out

    # ------------------------------------------------------------ one program
    def _key(self, code, tests):
        return hashlib.sha256(json.dumps([code, tests, self.runner], sort_keys=True).encode()).hexdigest()

    def run(self, code, tests):
        """{"passed": 0/1, "status": pass/fail/timeout/memory/error, "detail": last stderr line}."""
        if code is None or not code.strip():
            return {"passed": 0, "status": "no_code", "detail": ""}
        key = self._key(code, tests)
        with self._lock:
            if key in self._cache:
                return dict(self._cache[key])
        result = self._execute(code, tests)
        with self._lock:
            if len(self._cache) >= self._cache_size:
                self._cache.clear()
            self._cache[key] = result
        return dict(result)

    def _execute(self, code, tests):
        files, argv = program_files(code, tests, self.runner)
        folder = tempfile.mkdtemp(prefix="mcopd-run-")
        try:
            for name, text in files.items():
                Path(folder, name).write_text(text)
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": folder, "TMPDIR": folder,
                   "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "PYTHONHASHSEED": "0"}
            command = [self.python, "-I", "-B", "-c", LAUNCHER, str(self.memory), str(int(self.timeout) + 1), BOOT,
                       self.pythonpath] + argv
            if self.sandbox == "bwrap":
                command = self._bwrap(folder) + command
            with open(Path(folder, ".stdout"), "wb") as out, open(Path(folder, ".stderr"), "wb") as err:
                process = subprocess.Popen(command, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                           stderr=err, start_new_session=True)
                try:
                    code_ = process.wait(timeout=self.timeout)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    timed_out = True
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    code_ = None
            text = (Path(folder, ".stderr").read_bytes()[-4000:] + Path(folder, ".stdout").read_bytes()[-2000:]
                    ).decode("utf-8", "replace")
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        detail = lines[-1][:300] if lines else ""
        if timed_out or code_ in (-signal.SIGXCPU, -signal.SIGKILL):
            return {"passed": 0, "status": "timeout", "detail": detail}
        if code_ == 0:
            return {"passed": 1, "status": "pass", "detail": ""}
        if "MemoryError" in text or "Cannot allocate memory" in text:
            return {"passed": 0, "status": "memory", "detail": detail}
        return {"passed": 0, "status": "fail" if "Error" in text or "assert" in text.lower() else "error",
                "detail": detail}

    # ------------------------------------------------------------ many programs
    def run_many(self, jobs):
        """jobs: [(code, tests)] -> results in the same order (parallel over self.workers threads)."""
        if not jobs:
            return []
        if len(jobs) == 1 or self.workers == 1:
            return [self.run(c, t) for c, t in jobs]
        self.sandbox, self.runner  # probe once before the threads start
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda job: self.run(*job), jobs))


_DEFAULT = {"settings": None, "executor": None}


def configure(settings=None):
    """Set the process-wide executor from the config's "code" section (experiment.Context calls this)."""
    _DEFAULT["settings"], _DEFAULT["executor"] = settings, Executor(settings)
    return _DEFAULT["executor"]


def default_executor():
    if _DEFAULT["executor"] is None:
        configure(None)
    return _DEFAULT["executor"]
