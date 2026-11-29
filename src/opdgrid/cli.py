"""Command line: python -m opdgrid <command>.

  queue dry-run         list every task with its state, GPU count and estimated hours; totals per block
  queue run             run tasks one at a time in this process (stops at the first error)
  queue worker          leased tasks shared with other workers; --gpus = devices this worker sees (1 or 2)
  queue status          per block: done / ready / waiting / failed, running tasks
  queue retry-failed    clear failure records
  analyze               write runs-grid/analysis/grid.json (cells, Q1-Q3, Holm, records)
  prompts               print every prompt text
Data: the processed files of both studies are read as they are (python -m mlopd data build; in mathcode/:
python -m mcopd data build).
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def visible_gpus():
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is not None:
        return len([x for x in value.split(",") if x.strip()])
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:  # noqa: BLE001
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="opdgrid")
    parser.add_argument("--config", default=None, help="config JSON(s) merged over configs/grid.json, comma-separated")
    parser.add_argument("--root", default=".", help="repository root (paths in the config are relative to it)")
    sub = parser.add_subparsers(dest="command", required=True)
    queue = sub.add_parser("queue")
    queue.add_argument("action", choices=["dry-run", "run", "worker", "status", "retry-failed"])
    queue.add_argument("--wait", action="store_true")
    queue.add_argument("--gpus", type=int, default=None)
    queue.add_argument("--max-failures", type=int, default=2)
    queue.add_argument("--max-tasks", type=int, default=None)
    queue.add_argument("--stop-file", default=None)
    queue.add_argument("--all", action="store_true")
    queue.add_argument("--watch", nargs="?", const=60., type=float, default=None, metavar="SECONDS",
                       help="status: refresh every SECONDS (default 60) until Ctrl-C")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--out", default=None)
    sub.add_parser("prompts")
    args = parser.parse_args(argv)

    from .grid import Context, load_config
    cfg = load_config(args.config)
    if args.command == "prompts":
        from .tasks.mc_prompts import all_prompt_texts as mc
        from .tasks.mgsm_prompts import all_prompt_texts as mgsm
        print(json.dumps({"mgsm": mgsm(), "math_code": mc(),
                          "teacher_conditions": "T-def = student prompt; T-en = MGSM only"}, indent=1,
                         ensure_ascii=False))
        return
    ctx = Context(cfg, root=args.root)
    stop = args.stop_file if getattr(args, "stop_file", None) else str(ctx.runs / "STOP")
    if args.command == "queue":
        from .grid import dry_run, format_status, run_queue, status
        gpus = args.gpus or visible_gpus()
        if args.action == "dry-run":
            result = dry_run(ctx)
            lines = result["lines"]
            shown = lines if args.all else [l for l in lines if not l.startswith("done")][:60]
            print("\n".join(shown))
            if len(lines) > len(shown):
                print(f"... {len(lines) - len(shown)} more lines (use --all)")
            print("\nblock     tasks  GPU-hours")
            for block, (count, hours) in result["blocks"].items():
                print(f"{block:9s} {count:5d} {hours:9.1f}")
            print(f"\n{len(result['tasks'])} tasks, {result['total_gpu_hours']:.1f} GPU-hours, remaining "
                  f"{result['remaining_gpu_hours']:.1f} (planning estimates; calendar 1.5-2x)")
            return
        if args.action == "run":
            run_queue(ctx, max_tasks=args.max_tasks, stop_file=stop, gpus=gpus, log=lambda m: print(m, flush=True))
            return
        import time
        from .lease import Leases
        leases = Leases(ctx.runs, max_failures=args.max_failures)
        if args.action == "worker":
            import signal

            def interrupt(signum, frame):  # SIGTERM -> KeyboardInterrupt, so the lease is released
                raise KeyboardInterrupt(f"signal {signum}")
            signal.signal(signal.SIGTERM, interrupt)
            name = leases.worker
            run_queue(ctx, max_tasks=args.max_tasks, stop_file=stop, leases=leases, wait=args.wait, gpus=gpus,
                      log=lambda m: print(f"{time.strftime('%H:%M:%S')} [{name} {gpus}gpu] {m}", flush=True))
        elif args.action == "retry-failed":
            print(f"cleared {leases.clear_failures()} failure record(s)")
        else:
            import os
            show = lambda: format_status(status(ctx, leases, log_dir=os.environ.get("OPDGRID_LOG_DIR")))  # noqa: E731
            if args.watch is None:
                print(show())
                return
            try:
                while True:
                    text = show()
                    print("\033[H\033[2J" + text + f"\n\n({int(args.watch)}초마다 새로 고침 · Ctrl-C 로 끝)", flush=True)
                    time.sleep(max(5., args.watch))
            except KeyboardInterrupt:
                pass
        return
    if args.command == "analyze":
        from .analysis import write_analysis
        path, result = write_analysis(ctx, args.out)
        print(path)
        for key in ("Q1", "Q2", "Q3"):
            q = result[key]
            print(f"{key} {q.get('status')} estimate={q.get('estimate')} p={q.get('p')} p_holm={q.get('p_holm')}")
        return


if __name__ == "__main__":
    main(sys.argv[1:])
