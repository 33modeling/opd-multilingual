"""Every registered analysis for `run.sh report` and `run.sh analyze`, side by side.

  python -m opdgrid.report_all --config <configs> --dir <folder> [--records] [--jobs 8]

The queue is built once and each COMPLETE.json is read once (32 reads at a time: they are on a network disk); the
analyses are then forked from that process. <folder>/<study>.txt holds the output of a study and <folder>/analysis.txt
all of them in the fixed order; <folder>/analysis.done is written when that file is complete. With --records the
`--records` checks, the diagnosis and the table by task and domain follow (<folder>/<study>-records.txt, ...).
--within S (run.sh report): after S seconds <folder>/analysis.txt is written with the studies that are ready; for the
others it has their text of the last report (runs-grid/analysis/last-text/), marked with its time. The newest studies
start first. The complete analysis.txt replaces it when all are done. Every study prints how long it took.
The exit code is the first non-zero code of an analysis.
"""
import argparse
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback

from . import cli
from .grid import Context, load_config

STUDIES = ("analyze", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
           "v19", "v20", "v21", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40", "v22", "v23")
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


def run(jobs, limit, tick=lambda codes: None):
    """jobs: {name: (path, argv, name it waits for or None)}. Returns {name: exit code}. tick(codes so far) runs in
    every round."""
    fork, left, live, codes = multiprocessing.get_context("fork"), dict(jobs), {}, {}
    began = {}
    while left or live:
        tick(codes)
        for name in list(left):
            path, argv, after = left[name]
            if len(live) < limit and (after not in jobs or after in codes):
                live[name] = fork.Process(target=_child, args=(str(path), argv))
                live[name].start()
                began[name] = time.monotonic()
                del left[name]
        for name, process in list(live.items()):
            if not process.is_alive():
                process.join()
                codes[name] = process.exitcode
                print(f"report time: {name} {time.monotonic() - began[name]:.0f}s", flush=True)
                del live[name]
        time.sleep(0.02)
    return codes


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dir", required=True)
    parser.add_argument("--root", default=".")
    parser.add_argument("--records", action="store_true")
    parser.add_argument("--within", type=float, default=None, metavar="S")
    parser.add_argument("--jobs", type=int, default=min(12, max(2, len(os.sched_getaffinity(0)) // 2)))
    args = parser.parse_args(argv)
    folder, cfg = Path(args.dir), load_config(args.config)
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    ctx = cli.SHARED = Context(cfg, root=args.root).report_mode().read_all()
    print(f"report time: completion records {time.monotonic() - start:.0f}s", flush=True)
    base = ["--config", args.config, "--root", args.root]
    names = [s for s in STUDIES if s == "analyze" or cfg.get(s)]
    last = ctx.runs / "analysis" / "last-text"

    def write(codes):
        text = []
        for s in names:
            if s in codes:
                text.append((folder / f"{s}.txt").read_text(errors="replace"))
                if codes[s]:
                    text.append(f"({s} analysis failed, rc {codes[s]})\n")
                continue
            try:
                old = (last / f"{s}.txt").read_text(errors="replace")
                when = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime((last / f"{s}.txt").stat().st_mtime))
                title, _, rest = old.lstrip("\n").partition("\n")
                text.append(f"{title}\n(NOT NEW: {s} as computed at {when}; it was not ready in time)\n{rest}")
            except OSError:
                text.append(f"== design {s}\n(NOT READY: {s} is still being computed; it will be in the full report)\n")
        part = folder / "analysis.part"
        part.write_text("\n".join(text))
        os.replace(part, folder / "analysis.txt")
        (folder / "analysis.done").write_text(" ".join(s for s in names if s not in codes))

    def early(codes):
        if args.within is not None and time.monotonic() - start > args.within and not (folder / "analysis.done").exists():
            write(codes)
    newest = sorted(names, key=lambda s: -int(s[1:]) if s[1:].isdigit() else 0)
    codes = run({s: (folder / f"{s}.txt", [*base, s], AFTER.get(s)) for s in newest}, args.jobs, early)
    write(codes)
    try:
        last.mkdir(parents=True, exist_ok=True)
        for s in names:
            if not codes[s]:
                part = last / f".{s}.{os.getpid()}"
                part.write_text((folder / f"{s}.txt").read_text(errors="replace"))
                os.replace(part, last / f"{s}.txt")
    except OSError as error:
        print(f"texts not kept for the next report: {error}", flush=True)
    (folder / "analysis.all").write_text("")
    if args.records:
        rest = {f"{s}-records": (folder / f"{s}-records.txt", [*base, s, "--records"], None)
                for s in names if s not in NO_RECORDS}
        rest.update({s: (folder / f"{s}.txt", [*base, s], None) for s in ("diagnose", "domains")})
        run(rest, args.jobs)
    return next((codes[s] for s in names if codes[s]), 0)


if __name__ == "__main__":
    raise SystemExit(main())
