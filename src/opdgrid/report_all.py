"""Every registered analysis for `run.sh report` and `run.sh analyze`, side by side.

  python -m opdgrid.report_all --config <configs> --dir <folder> [--records] [--jobs 8]

The queue is built once and each COMPLETE.json is read once (32 reads at a time: they are on a network disk); the
analyses are then forked from that process. <folder>/<study>.txt holds the output of a study and <folder>/analysis.txt
all of them in the fixed order; <folder>/analysis.done is written when that file is complete. With --records the
`--records` checks, the diagnosis and the table by task and domain follow (<folder>/<study>-records.txt, ...).
The exit code is the first non-zero code of an analysis.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

from . import cli
from .grid import PAIR, Context, build_queue, load_config

STUDIES = ("analyze", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
           "v19", "v20", "v21", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v22", "v23")
AFTER = {"v10": "v9"}          # v10 reads v9.json
NO_RECORDS = ("analyze", "v4", "v5", "v17")


def _child(path, argv):
    out = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o664)
    os.dup2(out, 1)
    os.dup2(out, 2)
    sys.stdout = open(1, "w", closefd=False)
    sys.stderr = open(2, "w", closefd=False)
    code = 0
    try:
        cli.main(argv)
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else int(e.code is not None)
        if isinstance(e.code, str):
            print(e.code)
    except BaseException:  # noqa: BLE001 - the text goes into the report, the other studies go on
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def run(jobs, limit):
    """jobs: {name: (path, argv, name it waits for or None)}. Returns {name: exit code}."""
    fork, left, live, codes = multiprocessing.get_context("fork"), dict(jobs), {}, {}
    while left or live:
        for name in list(left):
            path, argv, after = left[name]
            if len(live) < limit and (after not in jobs or after in codes):
                live[name] = fork.Process(target=_child, args=(str(path), argv))
                live[name].start()
                del left[name]
        for name, process in list(live.items()):
            if not process.is_alive():
                process.join()
                codes[name] = process.exitcode
                del live[name]
        time.sleep(0.02)
    return codes


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--records", action="store_true")
    parser.add_argument("--jobs", type=int, default=min(12, max(2, len(os.sched_getaffinity(0)) // 2)))
    args = parser.parse_args(argv)
    folder, cfg = Path(args.dir), load_config(args.config)
    folder.mkdir(parents=True, exist_ok=True)
    ctx = cli.SHARED = Context(cfg, root=args.root).report_mode()
    ids = {t["id"] for t in build_queue(ctx) if t["pair"] == PAIR}
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(ctx.complete, ids))
    base = ["--config", args.config, "--root", args.root]
    names = [s for s in STUDIES if s == "analyze" or cfg.get(s)]
    codes = run({s: (folder / f"{s}.txt", [*base, s], AFTER.get(s)) for s in names}, args.jobs)
    text = []
    for s in names:
        text.append((folder / f"{s}.txt").read_text(errors="replace"))
        if codes[s]:
            text.append(f"({s} analysis failed, rc {codes[s]})\n")
    (folder / "analysis.txt").write_text("\n".join(text))
    (folder / "analysis.done").write_text("")
    if args.records:
        rest = {f"{s}-records": (folder / f"{s}-records.txt", [*base, s, "--records"], None)
                for s in names if s not in NO_RECORDS}
        rest.update({s: (folder / f"{s}.txt", [*base, s], None) for s in ("diagnose", "domains")})
        run(rest, args.jobs)
    return next((codes[s] for s in names if codes[s]), 0)


if __name__ == "__main__":
    raise SystemExit(main())
