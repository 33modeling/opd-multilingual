"""run.sh report on a slow shared disk: the short copy must not wait for a pass over every finished task (2026-12-30:
one record after the other for 30,000 tasks; the command ran into the 15 minute limit of the tool that started it)."""
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

from opdgrid import h100_ops, ops_audit, report_all

RUN = (Path(__file__).resolve().parents[1] / "scripts/grid/run.sh").read_text()


def test_only_the_pass_after_the_report_reads_every_record(tmp_path, monkeypatch):
    read = []
    monkeypatch.setattr(ops_audit, "evidence", lambda ctx, t: read.append(t["id"]) or {"id": t["id"], "done": True})
    monkeypatch.setattr(ops_audit, "audit", lambda ctx, t: ["bad curve"])
    monkeypatch.setattr(ops_audit.h100_recovery, "audit", lambda *a: [])
    records = [{"id": f"t{i}", "state": "done" if i else "ready", "left_s": None, "dur_low": 1., "gpus": 1,
                "task": {"id": f"t{i}", "params": {"curve": True}}} for i in range(40)]
    monkeypatch.setenv("OPDGRID_STATUS_RESULTS", "1")
    for mode in (None, "0"):
        monkeypatch.delenv("OPDGRID_AUDIT", raising=False) if mode is None else monkeypatch.setenv("OPDGRID_AUDIT", mode)
        ops_audit.publish(tmp_path, None, records)
        assert not read
    monkeypatch.setenv("OPDGRID_AUDIT", "1")
    ops_audit.publish(tmp_path, None, records)
    assert sorted(read) == sorted(f"t{i}" for i in range(1, 40))
    read.clear()
    monkeypatch.setenv("OPDGRID_AUDIT", "0")
    ops_audit.publish(tmp_path, None, records)          # its findings stay on the screen
    assert not read and h100_ops.read(tmp_path / ".h100-ops/summary.json")["issue_count"] == 39


def test_a_slow_study_does_not_hold_the_others_back(tmp_path, monkeypatch):
    runs = tmp_path / "runs-grid"
    ctx = SimpleNamespace(runs=runs)
    ctx.report_mode = ctx.read_all = lambda: ctx
    monkeypatch.setattr(report_all.cli, "SHARED", None)   # main() sets it; put it back for the next tests
    monkeypatch.setattr(report_all, "Context", lambda cfg, root: ctx)
    monkeypatch.setattr(report_all, "load_config", lambda c: {"v30": 1, "v31": 1, "v32": 1, "v36": 1})
    slow = {"v30": 1.5, "v32": 1.5}

    def main(argv):
        time.sleep(slow.get(argv[-1], 0))
        print(f"\n== design {argv[-1]}\nvalue {os.environ['ROUND']}")
    monkeypatch.setattr(report_all.cli, "main", main)
    (runs / "analysis/last-text").mkdir(parents=True)
    (runs / "analysis/last-text/v30.txt").write_text("\n== design v30\nvalue old\n")
    monkeypatch.setenv("ROUND", "new")
    out, seen, real = tmp_path / "out", [], os.replace

    def replace(a, b):
        real(a, b)
        if Path(b).name == "analysis.txt":
            seen.append(Path(b).read_text())
    monkeypatch.setattr(os, "replace", replace)
    assert report_all.main(["--config", "c", "--dir", str(out), "--within", "0.5", "--records"]) == 0
    first, last = seen
    assert "== design v31\nvalue new" in first and "== design v30\n(NOT NEW" in first and "value old" in first
    assert "NOT READY: v32" in first
    assert "== design v36\nvalue new" in first and "== design v36\nvalue new" in last
    assert "value new" in (out / "v36-records.txt").read_text()
    assert last.count("value new") == 5 and "NOT " not in last  # analyze and the four configured studies
    assert "value new" in (runs / "analysis/last-text/v32.txt").read_text()


def test_the_command_ends_with_the_short_copy():
    part = RUN[RUN.index("\n  report)"):RUN.index("\n  smoke|workers|all)")]
    assert part.index("SHORT REPORT READY") < part.index("full_report ) >>") and "OPDGRID_AUDIT=0" in part
    assert "--within" in part and "trap '' HUP INT" in part
