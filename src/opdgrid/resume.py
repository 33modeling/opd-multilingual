"""Sampling that continues after a kill (nodes live about 3 to 9 hours).

An evaluation or a teacher-target sampling call (with thinking on: hours) runs batch by batch in the runtime's own
order (prompts by length) and saves the finished batches about once an hour; a restarted task generates only the rows that
are not there. Every row draws with its own generator, so its draw does not depend on when the other rows were
generated. A stored row is used only when prompt, seed, sampler settings, network and policy are the same.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from . import h100_ops
from .util import sha256_json


def save_seconds():
    """Least time between two saves (one hour; a stop signal saves at once)."""
    return h100_ops.interval(float(os.environ.get("OPDGRID_SAVE_SECONDS", "3600")))


def read_lines(path):
    rows = []
    try:
        text = Path(path).read_bytes()
    except FileNotFoundError:
        return rows
    for line in text.splitlines():
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
        except ValueError:
            continue      # a line cut by a kill
    return rows


def append(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            torn = handle.read(1) != b"\n"
    with open(path, "a") as handle:
        handle.write(("\n" if torn else "") + "".join(json.dumps(r) + "\n" for r in rows))
        handle.flush()
        os.fsync(handle.fileno())


class Saver:
    """Keeps finished rows in memory and appends them to `path` once save_seconds() have passed; close() writes the
    rest (called when the sampling is interrupted)."""

    def __init__(self, path, guard=None):
        self.path, self.rows, self.last = path, [], time.monotonic()
        self.guard = guard

    def add(self, rows):
        self.rows += rows
        if time.monotonic() - self.last >= save_seconds():
            self.close()

    def close(self):
        if self.rows:
            if self.guard is not None:
                self.guard()
            append(self.path, self.rows)
            self.rows = []
        self.last = time.monotonic()


def policy(runtime):
    f = getattr(runtime, "policy_hash", None)
    return f() if f is not None else None


def saved_sample(runtime, network, prompts, seeds, *, path, role, batch_seqs, **settings):
    """runtime.sample(network, prompts, seeds, batch_seqs=..., **settings), saved in `path` about once an hour. The caller
    removes the file once its own result is written."""
    base = sha256_json({"settings": settings, "role": role, "policy": policy(runtime) if role == "student" else None})
    keys = [sha256_json([base, list(map(int, p)), int(s)]) for p, s in zip(prompts, seeds)]
    stored = {r["key"]: r["out"] for r in read_lines(path) if "key" in r and "out" in r}
    out = [stored.get(k) for k in keys]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    parts = [order[s:s + batch_seqs] for s in range(0, len(order), batch_seqs)]
    done = sum(o is not None for o in out)
    if done:
        print(f"sampling continues: {done} of {len(out)} responses were saved before the restart", flush=True)
    report = getattr(runtime, "on_batch", None)
    saver = Saver(path, getattr(runtime, "guard", None))
    try:
        for part in parts:
            left = sorted(i for i in part if out[i] is None)      # input order, as one call has it
            if not left:
                continue
            if report is not None:
                runtime.on_batch = lambda d, total, done=done: report(done + d, len(out))
            got = runtime.sample(network, [prompts[i] for i in left], [seeds[i] for i in left], batch_seqs=batch_seqs,
                                 **settings)
            if len(got) != len(left) or any(o is None for o in got):
                raise ValueError(f"incomplete sampling batch: expected {len(left)} outputs")
            saver.add([{"key": keys[i], "out": o} for i, o in zip(left, got)])
            for i, o in zip(left, got):
                out[i] = o
            done += len(left)
    finally:
        if report is not None:
            runtime.on_batch = report
        # Decoding and grading can take longer than generation. Persist the final
        # batch before returning to the grader, including on a graceful stop.
        saver.close()
    return out
