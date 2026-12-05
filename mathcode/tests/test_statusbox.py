"""The common summary box and stage table (statusbox): LEFT = RUNNING + FAILED + WAITING, total row = box."""
from __future__ import annotations

import pytest

from mcopd import statusbox as sb

NOW = 1_764_900_000.   # fixed clock

# a fixture queue: (stage, done, total, running, failed)
STAGES = [("x1 cohorts", 120, 160, 8, 0), ("main/G", 1200, 1400, 16, 2), ("main/C", 32, 104, 0, 0)]


def _rows():
    return [sb.stage_row(n, d, t, r, f, "unknown") for n, d, t, r, f in STAGES]


def test_counts_add_up():
    c = sb.counts(1664, 1352, 24, 2)
    assert c == {"total": 1664, "done": 1352, "left": 312, "running": 24, "failed": 2, "waiting": 286}
    assert c["left"] == c["running"] + c["failed"] + c["waiting"]
    with pytest.raises(ValueError):
        sb.counts(10, 8, 2, 1)   # more running + failed than left


def test_box_lines_and_words():
    c = sb.counts(1664, 1352, 24, 2)
    lines = sb.box(c, now=NOW, finish=(18 * 3600, 20 * 3600), nodes=3, gpus=24, start_cmd="bash run.sh",
                   report_cmd="bash run.sh report")
    assert lines[0] == "┃ LEFT 312 of 1,664   RUNNING 24   DONE 1,352   FAILED 2   WAITING 286"
    assert lines[1].startswith("┃ finish ") and "KST (in 18–20 h) · 3 nodes, 24 GPUs working" in lines[1], lines[1]
    idle = sb.box(sb.counts(5, 1, 0, 0), now=NOW, start_cmd="bash run.sh", report_cmd="r")
    assert idle[1] == "┃ no node is working · start: bash run.sh"
    unknown = sb.box(sb.counts(5, 1, 1, 0), now=NOW, nodes=1, gpus=1, start_cmd="s", report_cmd="r")
    assert unknown[1] == "┃ finish unknown (no measured run yet) · 1 node, 1 GPU working"
    done = sb.box(sb.counts(7, 7, 0, 0), now=NOW, last_finished=NOW, start_cmd="s", report_cmd="bash run.sh report")
    assert done[1].startswith("┃ ALL DONE 7 of 7 · last task finished ") and done[1].endswith("results: bash run.sh report")


def test_colors_only_when_asked():
    c = sb.counts(10, 5, 1, 1)
    plain = sb.box(c, now=NOW, start_cmd="s", report_cmd="r", nodes=1)
    colored = sb.box(c, now=NOW, start_cmd="s", report_cmd="r", nodes=1, color=True)
    assert all("\033[" not in line for line in plain)
    assert "\033[1;33mLEFT 5 of 10" in colored[0] and "\033[1;31mFAILED 1" in colored[0]
    assert [sb.strip(x) for x in colored] == plain
    zero = sb.box(sb.counts(10, 5, 1, 0), now=NOW, start_cmd="s", report_cmd="r", nodes=1, color=True)
    assert "\033[2mFAILED 0" in zero[0]


def test_stage_table_total_row_equals_box():
    rows = _rows()
    c = sb.counts(sum(s[2] for s in STAGES), sum(s[1] for s in STAGES), sum(s[3] for s in STAGES),
                  sum(s[4] for s in STAGES))
    assert sb.check(c, rows) == []
    table = sb.stage_table(rows, "unknown")
    assert table[0].split() == ["stage", "done/total", "running", "left", "failed", "finish", "(KST)"]
    total = table[-1].split()
    assert total[:5] == ["total", "1,352/1,664", "24", "312", "2"]
    # a box that disagrees with the table is reported in red, above the box
    wrong = sb.counts(1664, 1351, 24, 2)
    assert any("done" in p for p in sb.check(wrong, rows))
    screen = sb.screen("repo", "abc1234", NOW, wrong, rows, finish=None, total_finish="unknown", start_cmd="s",
                       report_cmd="r", nodes=1)
    assert any("self-check" in line for line in screen) and screen[-2].startswith("┃ LEFT 313")
    screen = sb.screen("repo", "abc1234", NOW, c, rows, finish=None, total_finish="unknown", start_cmd="s",
                       report_cmd="r", nodes=1, details=["detail 1"], attention_lines=["att"], nodes_text=" nodes 1 working")
    assert screen[0] == "repo status · code abc1234 · " + sb.kst_stamp(NOW)
    # order: title, details, attention, nodes, stage table, box last
    order = [screen.index(x) for x in ("detail 1", "att", " nodes 1 working")]
    assert order == sorted(order) and screen.index(" nodes 1 working") < screen.index(table[0])
    assert screen[-3].startswith(" total ") and screen[-2].startswith("┃ LEFT 312 of 1,664") and screen[-1].startswith("┃ ")
    assert not any("self-check" in line for line in screen)


def test_compact_keeps_sums():
    rows = [sb.stage_row(f"s{i}", 10 if i < 20 else 3, 10, 1 if i == 25 else 0, 1 if i == 30 else 0, "unknown")
            for i in range(32)]
    small = sb.compact(rows, 10)
    assert len(small) == 12 and small[-2]["name"] == "20 stages done" and small[-1]["name"].endswith("more stages")
    assert {r["name"] for r in small} >= {"s25", "s30"}
    for k in ("done", "total", "running", "left", "failed"):
        assert sum(r[k] for r in small) == sum(r[k] for r in rows)


def test_attention_groups_errors_and_nodes_line_caps_names():
    items = [(f"t{i}", f"n{i % 7:02d}", "RuntimeError: CUDA out of memory") for i in range(40)]
    items += [(f"u{i}", "n50", f"error {i}") for i in range(15)]
    lines = sb.attention(items)
    assert lines[0] == " needs attention (55 tasks)" and lines[1].startswith("   40× RuntimeError: CUDA out of memory · n00")
    assert len(lines) == 10 and lines[-1] == "   +8 more (status --full)"
    line = sb.nodes_line(50, [f"n{i}" for i in range(12)], ["n08"])
    assert line == " nodes 50 working · 12 idle (n0, n1, n2, n3, n4, n5, n6, n7, +4) · 1 silent >30 min (n08)"


def _result_50_nodes():
    """A queue status with 50 nodes x 8 workers = 400 running tasks, 60 failed, 24 blocks."""
    blocks, running, failed = {}, [], []
    for b in range(24):
        blocks[f"main/B{b:02d}"] = {"done": 100, "running": 400 // 24 + (b < 400 % 24), "ready": 30, "waiting": 20,
                                    "failed": 60 // 24 + (b < 60 % 24)}
    for row in blocks.values():
        row["total"] = sum(row[k] for k in ("done", "running", "ready", "waiting", "failed"))
    for i in range(400):
        running.append({"task": f"main/x/{i}", "kind": "train", "worker": f"n{i // 8:02d}:gpu{i % 8}:pid{i}",
                        "stage": f"main/B{i % 3:02d}", "progress": (3, 10), "for_s": 600, "left_h": 1.0})
    for i in range(60):
        failed.append({"task": f"main/f/{i}", "count": 2, "time": "", "skipped": True, "node": f"n{i % 50:02d}",
                       "error": "RuntimeError: CUDA out of memory" if i % 3 else f"ValueError: bad item {i}"})
    totals = {k: sum(r[k] for r in blocks.values()) for k in ("done", "running", "ready", "waiting", "failed")}
    return {"blocks": blocks, "totals": totals, "tasks": sum(r["total"] for r in blocks.values()), "running": running,
            "failed": failed, "waiting_on": {}, "hours_left_gpu": 800., "workers": 400, "hours_left_wall": 2.,
            "hours_left_wall_high": 3., "live_workers": 400, "nodes": 50, "gpus": 400, "last_finished": NOW - 60,
            "block_end_wall": {k: (1. + i / 24, 2. + i / 24) for i, k in enumerate(blocks)},
            "estimate_from_cluster": 100, "estimate_from_plan": 0, "parallel_blocks": True}


def test_default_screen_stays_short_with_50_nodes():
    from mcopd.experiment import format_status
    result = _result_50_nodes()
    text = format_status(result, now=NOW, code="abc1234")
    lines = text.splitlines()
    print(text)
    cells = [l for l in lines if l.startswith("   n") and " ×" in l]   # what each node holds: the only part that grows
    assert len(lines) - len(cells) <= 30 and len(cells) <= 25, (len(lines), len(cells))
    T = result["totals"]
    assert lines[-2] == (f"┃ LEFT {result['tasks'] - T['done']:,} of {result['tasks']:,}   RUNNING 400   "
                         f"DONE {T['done']:,}   FAILED 60   WAITING {T['ready'] + T['waiting']:,}")
    assert "· 50 nodes, 400 GPUs working" in lines[-1] and " nodes 50 working" in lines
    assert lines[-3].split()[:5] == ["total", f"{T['done']:,}/{result['tasks']:,}", "400",
                                     f"{result['tasks'] - T['done']:,}", "60"]
    assert any(l.startswith("   40× RuntimeError: CUDA out of memory") for l in lines)
    assert "main/x/" not in text and "self-check" not in text
    assert any(l.startswith("   n00 main/B00 ×3, main/B01 ×3, main/B02 ×2") for l in lines)   # what each node holds
    assert any("n49 main/B" in l for l in lines)
    full = format_status(result, now=NOW, code="abc1234", full=True).splitlines()
    assert len(full) > 400 and full[-2:] == lines[-2:]


def test_finish_text():
    assert sb.finish_in(3600, 3600) == "in 1.0 h" and sb.finish_in(18 * 3600, 20 * 3600) == "in 18–20 h"
    same_day = sb.finish_range(0, 60, 1_764_900_000.)
    assert "–" in same_day and len(same_day.split("–")[1]) == 5   # 'MM-DD HH:MM–HH:MM'
    row = sb.stage_row("s", 3, 3, 0, 0, None)
    assert row["finish"] == "done" and row["left"] == 0
