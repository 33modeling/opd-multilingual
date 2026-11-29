"""The sandboxed executor (design §2.2): pass, fail, timeout, memory limit, the three test kinds, no network."""
import time

import pytest

from mcopd.codeexec import Executor

ASSERT = {"kind": "assert", "setup": "", "asserts": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"]}
PYTEST = {"kind": "pytest", "test": "from solution import add\n\ndef test_a():\n    assert add(1, 2) == 3\n\n"
                                    "def test_b():\n    assert add(2, 2) == 4\n"}
HUMANEVAL = {"kind": "humaneval", "imports": "from typing import List", "entry_point": "total",
             "test": "def check(candidate):\n    assert candidate([1, 2]) == 3\n"}


@pytest.fixture(scope="module")
def ex():
    return Executor({"workers": 4, "timeout": 2.0, "memory_mb": 512})


def test_pass_and_fail(ex):
    assert ex.run("def add(a, b):\n    return a + b", ASSERT)["status"] == "pass"
    bad = ex.run("def add(a, b):\n    return a * b", ASSERT)
    assert bad["passed"] == 0 and bad["status"] == "fail" and "AssertionError" in bad["detail"]
    assert ex.run("def add(a, b):\n  return a +", ASSERT)["passed"] == 0
    assert ex.run("", ASSERT)["status"] == "no_code"


def test_timeout(ex):
    began = time.monotonic()
    out = Executor({"timeout": 1.0}).run("def add(a, b):\n    while True:\n        pass", ASSERT)
    assert out["status"] == "timeout" and time.monotonic() - began < 6


def test_memory_limit(ex):
    out = ex.run("def add(a, b):\n    x = bytearray(2 * 1024 ** 3)\n    return a + b", ASSERT)
    assert out["passed"] == 0 and out["status"] == "memory"


def test_test_kinds_and_runner_fallback():
    for runner in ("runner", "auto"):
        e = Executor({"runner": runner, "workers": 2})
        assert e.run("def add(a, b):\n    return a + b", PYTEST)["passed"] == 1
        assert e.run("def add(a, b):\n    return 4", PYTEST)["passed"] == 0
    e = Executor({"runner": "runner"})
    assert e.run("def total(xs: List[int]) -> int:\n    return sum(xs)", HUMANEVAL)["passed"] == 1
    assert e.run("def add(a, b):\n    return a + b", {"kind": "pytest", "test": "x = 1\n"})["passed"] == 0  # no tests


def test_isolation(ex, tmp_path):
    out = ex.run("import os\ndef add(a, b):\n    open(os.path.expanduser('~/probe'), 'w').write('x')\n    return a + b",
                 ASSERT)
    assert out["passed"] == 1  # HOME is the temporary folder, deleted afterwards
    if ex.sandbox == "bwrap":
        net = ex.run("import socket\ndef add(a, b):\n    socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
                     "    return a + b", ASSERT)
        assert net["passed"] == 0


def test_run_many_keeps_order_and_caches(ex):
    jobs = [("def add(a, b):\n    return a + b", ASSERT), ("def add(a, b):\n    return 0", ASSERT)] * 4
    out = ex.run_many(jobs)
    assert [r["passed"] for r in out] == [1, 0] * 4
    assert ex.describe()["sandbox"] in ("bwrap", "subprocess")


def test_extra_pythonpath(tmp_path):
    """code.pythonpath reaches the isolated child (e.g. pytest installed next to a shared interpreter)."""
    (tmp_path / "extra_mod.py").write_text("VALUE = 3\n")
    code = "from extra_mod import VALUE\ndef add(a, b):\n    return a + b + VALUE - 3"
    assert Executor({"pythonpath": str(tmp_path), "runner": "runner"}).run(code, ASSERT)["passed"] == 1
    assert Executor({"runner": "runner"}).run(code, ASSERT)["passed"] == 0
