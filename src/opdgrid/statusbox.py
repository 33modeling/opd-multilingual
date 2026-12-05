"""The common `status` screen of every experiment repo (same layout, words and order). The core is at the BOTTOM,
because a terminal shows the end of the output:

  title         <repo> status · code <hash> · <YYYY-MM-DD HH:MM KST>
  details       only with `status --full`
  attention     failed/stopped/hung tasks, identical errors grouped (at most 8 lines + `+N more`)
  nodes         one line: working, idle and silent nodes (names only for idle/silent, at most 8)
  stage table   stage  done/total  running  left  failed  finish (KST); a total row that must equal the box
  summary box   ┃ LEFT n of N   RUNNING r   DONE d   FAILED f   WAITING w
                ┃ finish <KST range> (in <hours>) · <nodes>, <GPUs> working   (or: no node is working / ALL DONE)

LEFT = total - done; WAITING = LEFT - RUNNING - FAILED, so LEFT = RUNNING + FAILED + WAITING exactly. Pure functions
(no file or queue access); the queue's status code gives the counts. Colors only when `color` is true (a terminal).
"""
from __future__ import annotations

import re
import subprocess
import time

BAR = "┃"
CODES = {"left": "1;33", "running": "1;32", "done": "32", "failed": "1;31", "dim": "2", "bad": "1;31", "ok": "32",
         "bold": "1"}


def paint(text, style, color):
    return f"\033[{CODES[style]}m{text}\033[0m" if color and style else text


def strip(text):
    return re.sub(r"\033\[[0-9;]*m", "", text)


def num(n):
    return f"{int(n):,}"


def kst_clock(t):
    return time.strftime("%m-%d %H:%M", time.gmtime(t + 9 * 3600))


def kst_stamp(t):
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(t + 9 * 3600)) + " KST"


def code_hash(root):
    try:
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(root), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def title(repo, code, now):
    return f"{repo} status · code {code} · {kst_stamp(now)}"


def counts(total, done, running, failed):
    """The five box numbers. Raises if the queue counts cannot add up (more running/failed than left)."""
    left = total - done
    waiting = left - running - failed
    if min(left, running, failed, waiting) < 0:
        raise ValueError(f"inconsistent counts: total {total} done {done} running {running} failed {failed}")
    return {"total": total, "done": done, "left": left, "running": running, "failed": failed, "waiting": waiting}


def _hours(seconds):
    h = seconds / 3600
    return f"{h:.1f}" if h < 10 else f"{h:.0f}"


def finish_range(lo, hi, now):
    """'12-06 03:10–05:40' (date dropped on the right when it is the same day) for seconds from now."""
    a, b = kst_clock(now + lo), kst_clock(now + max(lo, hi))
    if a == b:
        return a
    return f"{a}–{b[6:] if a[:5] == b[:5] else b}"


def finish_in(lo, hi):
    a, b = _hours(lo), _hours(max(lo, hi))
    return f"in {a} h" if a == b else f"in {a}–{b} h"


def box(c, *, now, finish=None, unknown_why="no measured run yet", nodes=0, gpus=None, start_cmd, report_cmd,
        last_finished=None, color=False):
    """Two lines. `finish` is (low, high) seconds from now, None when unknown, or a string (e.g. never ...)."""
    failed_style = "failed" if c["failed"] else "dim"
    first = (paint(f"LEFT {num(c['left'])} of {num(c['total'])}", "left", color) + "   " +
             paint(f"RUNNING {num(c['running'])}", "running", color) + "   " +
             paint(f"DONE {num(c['done'])}", "done", color) + "   " +
             paint(f"FAILED {num(c['failed'])}", failed_style, color) + "   " +
             f"WAITING {num(c['waiting'])}")
    lines = [paint(BAR + " ", "bold", color) + first]
    if c["total"] and c["left"] == 0:
        when = kst_clock(last_finished) + " KST" if last_finished else "unknown"
        second = paint(f"ALL DONE {num(c['done'])} of {num(c['total'])} · last task finished {when} · "
                       f"results: {report_cmd}", "ok", color)
    elif not c["running"] and not nodes:
        second = paint(f"no node is working · start: {start_cmd}", "bad", color)
    else:
        if isinstance(finish, str):
            head = f"finish {finish}"
        elif finish is None:
            head = f"finish unknown ({unknown_why})"
        else:
            head = f"finish {finish_range(finish[0], finish[1], now)} KST ({finish_in(*finish)})"
        work = f"{nodes} node{'s' if nodes != 1 else ''}"
        if gpus is not None:
            work += f", {gpus} GPU{'s' if gpus != 1 else ''}"
        second = head + f" · {work} working"
    lines.append(paint(BAR + " ", "bold", color) + second)
    if color:
        lines = [f"\033[1m{line}\033[0m" for line in lines]
    return lines


HEADER = f" {'stage':<24} {'done/total':>11} {'running':>8} {'left':>6} {'failed':>7}   finish (KST)"


def stage_row(name, done, total, running, failed, finish):
    """finish: (low, high, now) tuple, 'done', 'unknown' or another short text."""
    if isinstance(finish, tuple):
        finish = finish_range(finish[0], finish[1], finish[2])
    elif total and done == total and finish is None:
        finish = "done"
    return {"name": name, "done": done, "total": total, "running": running, "left": total - done, "failed": failed,
            "finish": finish or "unknown"}


def stage_table(rows, total_finish, color=False):
    """The table lines; the last row is the sum of the rows above it."""
    def line(r):
        return (f" {r['name'][:24]:<24} {num(r['done']) + '/' + num(r['total']):>11} {num(r['running']):>8} "
                f"{num(r['left']):>6} {num(r['failed']):>7}   {r['finish']}")
    out = [paint(HEADER, "dim", color)]
    for r in rows:
        text = line(r)
        out.append(paint(text, "failed" if r["failed"] else "ok" if r["left"] == 0 else None, color))
    tot = total_row(rows, total_finish)
    out.append(paint(line(tot), "bold", color))
    return out


def total_row(rows, finish):
    t = {k: sum(r[k] for r in rows) for k in ("done", "total", "running", "left", "failed")}
    if isinstance(finish, tuple):
        finish = finish_range(finish[0], finish[1], finish[2])
    elif t["total"] and t["left"] == 0 and finish is None:
        finish = "done"
    return {"name": "total", **t, "finish": finish or "unknown"}


def check(c, rows):
    """Self-check: LEFT = RUNNING + FAILED + WAITING and the table's total row equals the box. [] when it holds."""
    out = []
    if c["left"] != c["running"] + c["failed"] + c["waiting"]:
        out.append(f"LEFT {c['left']} != RUNNING {c['running']} + FAILED {c['failed']} + WAITING {c['waiting']}")
    t = total_row(rows, None)
    for k in ("total", "done", "running", "left", "failed"):
        if t[k] != c[k]:
            out.append(f"stage table total {k} {t[k]} but box {c[k]}")
    return out



def screen(repo, code, now, c, rows, *, finish, total_finish, start_cmd, report_cmd, nodes=0, gpus=None,
           last_finished=None, unknown_why="no measured run yet", details=(), attention_lines=(), nodes_text=None,
           max_rows=10, color=False):
    """The whole screen, core at the BOTTOM (the terminal shows the end): title → details (--full only) → needs
    attention → nodes line → stage table → red self-check lines → summary box as the last two lines."""
    out = [paint(title(repo, code, now), "bold", color)]
    if details:
        out += [""] + list(details)
    if attention_lines or nodes_text:
        out.append("")
    out += list(attention_lines)
    if nodes_text:
        out.append(nodes_text)
    out.append("")
    out += stage_table(rows if max_rows is None else compact(rows, max_rows), total_finish, color)
    for problem in check(c, rows):
        out.append(paint(f" ✗ self-check: {problem} (report this; the queue itself is not changed)", "bad", color))
    out += box(c, now=now, finish=finish, unknown_why=unknown_why, nodes=nodes, gpus=gpus, start_cmd=start_cmd,
               report_cmd=report_cmd, last_finished=last_finished, color=color)
    return out

def names(items, limit=8):
    items = sorted(set(items), key=lambda x: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(x))])
    return ", ".join(items[:limit]) + (f", +{len(items) - limit}" if len(items) > limit else "")


def nodes_line(working, idle=(), silent=(), color=False):
    """One line for any number of nodes: `nodes 50 working · 3 idle (n12, n31, n47) · 1 silent >30 min (n08)`."""
    text = f" nodes {num(working)} working"
    if idle:
        text += f" · {num(len(set(idle)))} idle ({names(idle)})"
    if silent:
        text += " · " + paint(f"{num(len(set(silent)))} silent >30 min ({names(silent)})", "bad", color)
    return text


def node_cells(pairs, idle=(), width=None, color=False):
    """What each node holds, packed into columns: `n03 math/sft ×4, math/opd ×2   n04 idle`.
    pairs: (node, stage) for every running task; idle: nodes with a live worker but no task."""
    import shutil
    from collections import Counter
    width = width or max(80, min(shutil.get_terminal_size((120, 40)).columns, 200))
    held = {}
    for node, stage in pairs:
        held.setdefault(str(node or "?"), Counter())[stage] += 1
    key = lambda x: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", x)]   # noqa: E731
    cells = [(f"{n} " + ", ".join(f"{s} ×{k}" for s, k in sorted(held[n].items(), key=lambda x: (-x[1], key(x[0])))), None) for n in sorted(held, key=key)]
    cells += [(f"{n} idle", "warn") for n in sorted(set(map(str, idle)) - set(held), key=key)]
    if not cells:
        return []
    cw = max(len(c) for c, _ in cells) + 3
    per = max(1, (width - 3) // cw)
    out = []
    for i in range(0, len(cells), per):
        row = cells[i:i + per]
        out.append("   " + "".join(paint(c if j == len(row) - 1 else f"{c:<{cw}}", st, color) if st else
                                   (c if j == len(row) - 1 else f"{c:<{cw}}") for j, (c, st) in enumerate(row)))
    return out


def attention(items, color=False, limit=8):
    """`needs attention`: failed/stopped and hung tasks, items (id, node, problem). The same problem text is one line
    with a count and its nodes (`12× CUDA out of memory · n03 n05 …`); at most `limit` (8) lines, then `+N more`."""
    if not items:
        return []
    groups = {}
    for task, node, error in items:
        key = " ".join(str(error or "?").split())[:100]
        groups.setdefault(key, []).append((task, node))
    out = [paint(f" needs attention ({num(len(items))} task{'s' if len(items) != 1 else ''})", "bad", color)]
    ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    for error, tasks in ordered[:limit]:
        if len(tasks) == 1:
            line = f"   {tasks[0][0]} · {tasks[0][1] or '?'} · {error}"
        else:
            nodes = sorted({str(n or "?") for _, n in tasks})
            line = f"   {len(tasks)}× {error} · {' '.join(nodes[:6])}{' …' if len(nodes) > 6 else ''}"
        out.append(paint(line[:160], "failed", color))
    if len(ordered) > limit:
        out.append(f"   +{num(sum(len(t) for _, t in ordered[limit:]))} more (status --full)")
    return out


def compact(rows, max_rows=10):
    """At most `max_rows` stage rows (stages with running or failed tasks first, then the earliest unfinished ones);
    the rest fold into `N stages done` and `N more stages` rows, so the sums (and the total row) do not change."""
    if len(rows) <= max_rows:
        return rows
    keep = [i for i, r in enumerate(rows) if r["left"] and (r["running"] or r["failed"])][:max_rows]
    for i, r in enumerate(rows):
        if len(keep) >= max_rows:
            break
        if r["left"] and i not in keep:
            keep.append(i)
    keep = set(keep)
    out = [r for i, r in enumerate(rows) if i in keep]
    done = [r for i, r in enumerate(rows) if i not in keep and not r["left"]]
    rest = [r for i, r in enumerate(rows) if i not in keep and r["left"]]

    def fold(name, group, finish):
        return {"name": name, **{k: sum(r[k] for r in group) for k in ("done", "total", "running", "left", "failed")},
                "finish": finish}
    if done:
        out.append(fold(f"{len(done)} stages done", done, "done"))
    if rest:
        out.append(fold(f"{len(rest)} more stages", rest, "(status --full)"))
    return out
