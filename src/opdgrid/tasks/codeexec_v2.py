"""Corrected execution of code against tests, version 2 (2026-12-25), for scoring saved responses again
(opdgrid.rescore). It never replaces codeexec, which keeps the training reward and every registered result.

codeexec joins the candidate and its tests into one program run as __main__ and reads exit status 0 as "passed", so a
candidate that ends the program first (`if __name__ == "__main__": sys.exit()`) passes without a test, and a correct
function followed by a main block that reads input fails. Here
  - the candidate runs as a module named "candidate", so its main block does not run (assert and humaneval kinds; the
    pytest kind imports it as "solution", as before). Code outside a main block still runs: a candidate that calls
    exit() or input() at its top level fails.
  - the tests run in a child process that writes a random token to a file after the last test returned (pytest: at
    least one passed test and no failure). Only that token makes the outer program exit with status 0.
The outer program goes through codeexec's own executor: same sandbox, limits, time limit and interpreter.
"""
from __future__ import annotations

import ast

from . import codeexec as v1

VERSION = 2

OUTER = '''import os, secrets, signal, subprocess, sys
files, extra = %r
for name, text in files.items():
    with open(name, "w") as handle:
        handle.write(text)
token = secrets.token_hex(16)
boot = "import runpy, sys; sys.path[:0] = [p for p in sys.argv.pop(1).split(':') if p]; " \\
       "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
status = subprocess.call([sys.executable, "-I", "-B", "-c", boot, extra, "driver.py", token])
if status in (-signal.SIGXCPU, -signal.SIGKILL):
    os.kill(os.getpid(), signal.SIGKILL)
confirmed = os.path.isfile("confirmed.txt") and open("confirmed.txt", errors="replace").read() == token
if status == 0 and not confirmed:
    print("EndedEarlyError: the program ended before its last test", file=sys.stderr)
sys.exit(0 if status == 0 and confirmed else 1)
'''
CONFIRM = '''    with open("confirmed.txt", "w") as handle:
        handle.write(token)
main()
'''
JOINED = '''import sys, types
def main():
    token = sys.argv.pop()
    module = types.ModuleType("candidate")
    module.__file__ = "candidate.py"
    sys.modules["candidate"] = module
    for name in ("candidate.py", "tests.py"):
        with open(name) as handle:
            source = handle.read()
        exec(compile(source, name, "exec"), module.__dict__)
''' + CONFIRM
RUNNER = '''import os, sys, traceback, types
def main():
    token = sys.argv.pop()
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
        except BaseException:
            failed += 1
            traceback.print_exc()
    if failed:
        sys.exit(1)
''' + CONFIRM
PYTEST = '''import sys
def main():
    token = sys.argv.pop()
    import pytest
    seen = {"passed": 0, "failed": 0}
    class Count:
        def pytest_runtest_logreport(self, report):
            if report.failed:
                seen["failed"] += 1
            elif report.when == "call" and report.passed:
                seen["passed"] += 1
    status = int(pytest.main(["-q", "-x", "-p", "no:cacheprovider", "--no-header", "-o", "addopts=",
                              "test_solution.py"], plugins=[Count()]))
    if status or seen["failed"] or not seen["passed"]:
        sys.exit(status or 1)
''' + CONFIRM

# Modules that cannot end the program or read the module name; a program that imports anything else is run again.
QUIET_MODULES = {"math", "re", "collections", "itertools", "functools", "typing", "heapq", "bisect", "string",
                 "operator", "random", "datetime", "copy", "json", "decimal", "fractions", "statistics", "cmath", "time",
                 "numpy", "dataclasses", "abc", "enum", "array", "textwrap", "unicodedata", "calendar", "numbers"}
LOUD_NAMES = {"__name__", "exit", "quit", "SystemExit", "exec", "eval", "compile", "__import__", "getattr", "globals",
              "locals", "vars", "__builtins__", "__dict__", "__loader__", "__spec__", "__file__"}


def may_differ(code):
    """False when version 2 cannot score the program differently from version 1: it does not parse (both fail), or it
    has no way to end the interpreter and never looks at the module's name. Such a program keeps its registered
    score, so a run on another machine (time limit, load) cannot change it."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in QUIET_MODULES for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] not in QUIET_MODULES | {"__future__"}:
            return True
        name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        if name in LOUD_NAMES:
            return True
    return False


def program_files(code, tests, runner):
    kind = tests["kind"]
    if kind in ("assert", "humaneval"):
        after = [tests.get("setup") or "", "\n".join(tests["asserts"])] if kind == "assert" else \
            [tests["test"], f"check({tests['entry_point']})"]
        return {"candidate.py": "\n\n".join(p for p in (tests.get("imports") or "", code) if p) + "\n",
                "tests.py": "\n\n".join(p for p in after if p) + "\n", "driver.py": JOINED}
    if kind == "pytest":
        return {"solution.py": code + "\n", "test_solution.py": tests["test"] + "\n",
                "driver.py": PYTEST if runner == "pytest" else RUNNER}
    raise ValueError(f"unknown test kind {kind}")


class Executor(v1.Executor):
    def _execute(self, code, tests):
        outer = OUTER % ((program_files(code, tests, self.runner), self.pythonpath),)
        return super()._execute(outer, {"kind": "assert", "asserts": []})


_DEFAULT = {}


def default_executor(settings=None):
    if "executor" not in _DEFAULT or settings is not None:
        _DEFAULT["executor"] = Executor(settings)
    return _DEFAULT["executor"]
