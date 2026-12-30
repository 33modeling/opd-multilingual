"""Command line: python -m mcopd <command>.

  data build            download the pinned datasets (needs pyarrow), check every code reference solution with the
                        executor, and write data/processed/{processed,manifest}.json
  queue dry-run         list every task of the run grid with its state and estimated hours
  queue run             run tasks one at a time (finished tasks are skipped; safe to restart)
  gates                 print the stage-0 decision files that exist
  analyze               write runs/analysis/verdicts.json from finished runs
  prompts               print every prompt text (for the paper appendix)
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mcopd")
    parser.add_argument("--config", default=None, help="config JSON merged over configs/default.json")
    parser.add_argument("--root", default=".", help="repository root (paths in the config are relative to it)")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data")
    data.add_argument("action", choices=["build"])
    data.add_argument("--cache", default=None)
    data.add_argument("--out", default="data/processed")
    queue = sub.add_parser("queue")
    queue.add_argument("action", choices=["dry-run", "run", "worker", "status", "retry-failed", "restart-failed"],
                       help="run: one process, stops at the first error; worker: leased tasks shared with other "
                            "workers (one per GPU), failures recorded and retried; status; retry-failed; "
                            "restart-failed: what run.sh does when it starts")
    queue.add_argument("--wait", action="store_true", help="worker: keep polling while other workers run tasks")
    queue.add_argument("--max-failures", type=int, default=2)
    queue.add_argument("--max-tasks", type=int, default=None)
    queue.add_argument("--stop-file", default="runs/STOP")
    queue.add_argument("--all", action="store_true", help="dry run: print every task line")
    queue.add_argument("--full", action="store_true", help="status: also the details (time-left basis, blocks, "
                                                           "failure history, what waiting tasks wait on)")
    sub.add_parser("gates")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--out", default=None)
    sub.add_parser("prompts")
    args = parser.parse_args(argv)

    from .experiment import Context, load_config
    cfg = load_config(args.config)
    if args.command == "prompts":
        from .prompts import all_prompt_texts
        print(json.dumps(all_prompt_texts(), indent=1, ensure_ascii=False))
        return
    if args.command == "data":
        from pathlib import Path
        from .data import build
        root = Path(args.root)
        _, manifest = build(root / (args.cache or cfg["paths"]["cache"]), root / args.out,
                            pool_size=cfg["splits"]["pool_size"], executor_settings=cfg.get("code"))
        print(json.dumps({k: manifest[k] for k in ("pool", "eval", "reference_failures_per_unit", "executor",
                                                    "processed_sha256")}, indent=1))
        return
    ctx = Context(cfg, root=args.root)
    if args.command == "queue":
        from .experiment import dry_run, run_queue
        if args.action == "dry-run":
            result = dry_run(ctx)
            lines = result["lines"]
            shown = lines if args.all else [l for l in lines if not l.startswith("done")][:60]
            print("\n".join(shown))
            if not args.all and len(lines) > len(shown):
                print(f"... {len(lines) - len(shown)} more lines (use --all)")
            print("\nblock   tasks   hours")
            for block, (count, hours) in result["blocks"].items():
                print(f"{block:7s} {count:5d} {hours:7.1f}")
            for name, what, hours in result["pending_blocks"]:
                print(f"{name:7s} pending gates: {what}, about {hours:.1f}h")
            print(f"\nlisted {len(result['tasks'])} tasks, {result['total_hours']:.1f}h, "
                  f"remaining {result['remaining_hours']:.1f}h (planning estimates; calendar 1.5-2x)")
        elif args.action == "run":
            run_queue(ctx, max_tasks=args.max_tasks, stop_file=args.stop_file,
                      log=lambda m: print(m, flush=True))
        else:
            import time
            from .experiment import status
            from .lease import Leases
            leases = Leases(ctx.runs, max_failures=args.max_failures)
            if args.action == "worker":
                import signal

                def interrupt(signum, frame):  # SIGTERM -> KeyboardInterrupt, so the lease is released
                    raise KeyboardInterrupt(f"signal {signum}")
                signal.signal(signal.SIGTERM, interrupt)
                tag = leases.worker
                run_queue(ctx, max_tasks=args.max_tasks, stop_file=args.stop_file, leases=leases, wait=args.wait,
                          log=lambda m: print(f"{time.strftime('%H:%M:%S')} [{tag}] {m}", flush=True))
                if ctx.node_fault:   # at once: freeing the CUDA context of a broken GPU can hang
                    sys.stdout.flush()
                    from os import _exit
                    _exit(5)
            elif args.action == "restart-failed":
                retried, kept = leases.restart_failures()
                print(f"stopped tasks at this start: {retried} tried again (at most 2 times under the same code), {kept} left stopped")
            elif args.action == "retry-failed":
                print(f"cleared {leases.clear_failures()} failure record(s)")
            else:
                from .experiment import format_status
                import os
                color = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"
                print(format_status(status(ctx, leases), color=color, full=args.full))
        return
    if args.command == "gates":
        from pathlib import Path
        for path in sorted(Path(ctx.runs).glob("*/gates/*/COMPLETE.json")):
            print(path)
            print(json.dumps(json.loads(path.read_text()), indent=1, ensure_ascii=False)[:4000])
        return
    if args.command == "analyze":
        from .analysis import write_verdicts
        path, result = write_verdicts(ctx, args.out)
        print(path)
        for key, value in result.items():
            if isinstance(value, dict) and "status" in value:
                p = value.get("test", {}).get("p") if isinstance(value.get("test"), dict) else None
                print(f"{key:5s} {value['status']}" + (f"  p={p:.4g}" if p is not None else ""))
        return


if __name__ == "__main__":
    main(sys.argv[1:])
