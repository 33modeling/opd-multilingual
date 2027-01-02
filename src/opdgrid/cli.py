"""Command line: python -m opdgrid <command>.

  queue dry-run         list every task with its state, GPU count and estimated hours; totals per block
  queue run             run tasks one at a time in this process (stops at the first error)
  queue worker          leased tasks shared with other workers; --gpus = devices this worker sees (1 or 2)
  queue status          per block: done / ready / waiting / failed, running tasks
  queue retry-failed    clear failure records
  queue restart-failed  what run.sh does when it starts (Leases.restart_failures)
  queue ended           what run.sh does when a worker is gone (Leases.worker_ended); prints "again" when it died by
                        itself and work is left
  analyze               write runs-grid/analysis/grid.json (cells, Q1-Q3, Holm, records)
  v4 | v5 | ... | v15 | v16   registered analyses of designs v4-v16 (v6-v16 --records:
                        intermediate records export + check; v8 --existing: exploratory r of runs that already exist)
  v19 [--records]       registered analysis of design v19 (both training orders: zh, es; OLMo 3 on bn)
  v20 [--records]       registered analysis of design v20 (both training orders: ja, th, ru, fr, sw)
  v21 [--records]       registered analysis of design v21 (docs/v21.md)
  v24 [--records]       registered analysis of design v24 (docs/v24.md)
  v25 [--records]       registered analysis of design v25 (docs/v25.md)
  v26 [--records]       registered analysis of design v26 (docs/v26.md)
  v27 [--records]       registered analysis of design v27 (docs/v27.md)
  v28 [--records]       registered analysis of design v28 (docs/v28.md)
  v29 [--records]       paired language instructions before and after RLVR (docs/v29.md)
  v38 [--records]       measure Bengali language use at every update from 0 to 25 (docs/v38.md)
  v40 [--records]       reading, nine more languages, other recovery methods and prompts (docs/v40.md)
  v39 [--records]       shared RLVR of Gemma, Granite and Qwen2.5, Python tests of every shared student (docs/v39.md)
  v37 [--records]       rank five anchors per target, with direct OPD as a control (docs/v37.md)
  v36 [--records]       OPD with matched loss token counts and 100 more RLVR updates (docs/v36.md)
  v35 [--records]       OPD on 1, 2 and 4 problems, and one problem repeated (docs/v35.md)
  v34 [--records]       one OPD anchor per language group, four students (docs/v34.md)
  v33 [--records]       shared eight-language RLVR across models (docs/v33.md)
  v32 [--records]       opd-v30 on French, Japanese and Thai (docs/v32.md)
  v31 [--records]       OPD in anchor languages after RLVR on eight languages (docs/v31.md)
  v30 [--records]       OPD problems, English-only OPD and resumed RLVR on Chinese and Spanish (docs/v30.md)
  v22 [--records]       registered analysis of design v22 (docs/v22.md)
  v23 [--records]       registered analysis of design v23 (docs/v23.md)
  v17                   registered order stage of design v17 (both training orders at 768 and 2048 tokens)
  diagnose              exploratory: why OPD falls below the start and RL (runs-grid/analysis/diagnose.json + text)
  domains               exploratory: paired differences by task and by domain, what is passed on besides accuracy,
                        OPD loss by response segment (runs-grid/analysis/domains.json + text)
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


SHARED = None   # the context of opdgrid.report_all, read once and used by every analysis


def main(argv=None):
    parser = argparse.ArgumentParser(prog="opdgrid")
    parser.add_argument("--config", default=None, help="config JSON(s) merged over configs/grid.json, comma-separated")
    parser.add_argument("--root", default=".", help="repository root (paths in the config are relative to it)")
    sub = parser.add_subparsers(dest="command", required=True)
    queue = sub.add_parser("queue")
    queue.add_argument("action", choices=["dry-run", "run", "worker", "status", "retry-failed", "restart-failed",
                                          "ended"])
    queue.add_argument("--pid", type=int, help="ended: the worker")
    queue.add_argument("--signal", type=int, help="ended: the signal that killed it")
    queue.add_argument("--asked", action="store_true", help="ended: it was told to stop, nothing is counted")
    queue.add_argument("--wait", action="store_true")
    queue.add_argument("--gpus", type=int, default=None)
    queue.add_argument("--max-failures", type=int, default=2)
    queue.add_argument("--max-tasks", type=int, default=None)
    queue.add_argument("--stop-file", default=None)
    queue.add_argument("--all", action="store_true")
    queue.add_argument("--watch", nargs="?", const=5., type=float, default=None, metavar="SECONDS",
                       help="status: refresh every SECONDS (default 5) until Ctrl-C")
    queue.add_argument("--all-nodes", action="store_true", help="status: also list gone and finished workers")
    queue.add_argument("--full", action="store_true", help="status: every detail section (time-left basis, every "
                                                           "unfinished task, grid cells, nodes, health, recent tasks)")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--out", default=None)
    diag = sub.add_parser("diagnose")
    diag.add_argument("--out", default=None)
    dom = sub.add_parser("domains", help="exploratory: the finished size grid by task and by domain (paired)")
    dom.add_argument("--out", default=None)
    v4 = sub.add_parser("v4", help="registered analysis of design v4 (reverse KL, capacity, lr, curve)")
    v4.add_argument("--out", default=None)
    v5 = sub.add_parser("v5", help="registered analysis of design v5 (reverse KL in every T-def cell)")
    v5.add_argument("--out", default=None)
    v6 = sub.add_parser("v6", help="design v6: registered analysis, intermediate records export and check")
    v6.add_argument("--out", default=None)
    v6.add_argument("--records", action="store_true",
                    help="only export runs-grid/analysis/v6-records.jsonl and verify it (exit 1 on a problem)")
    v7 = sub.add_parser("v7", help="design v7: registered analysis (K1-K8), intermediate records export and check")
    v7.add_argument("--out", default=None)
    v7.add_argument("--records", action="store_true",
                    help="only export runs-grid/analysis/v7-records.jsonl and verify it (exit 1 on a problem)")
    v8 = sub.add_parser("v8", help="design v8: registered analysis (V1-V6, reasoning language by stage), records, "
                                   "existing-run record")
    v8.add_argument("--out", default=None)
    v8.add_argument("--records", action="store_true",
                    help="only export runs-grid/analysis/v8-records.jsonl and verify it (exit 1 on a problem)")
    v8.add_argument("--existing", action="store_true",
                    help="only the exploratory record of r in runs that already exist (runs-grid/analysis/"
                         "v8-existing.json)")
    v8.add_argument("--mlopd-runs", default=None,
                    help="runs/ of the multilingual study (src/mlopd) for --existing; default $OPD_MLOPD_RUNS")
    v9 = sub.add_parser("v9", help="design v9: registered analysis (OLMo family, new lr seeds, size trend, "
                                   "English-only SFT, th/sw, matched GPU-hours), records, GlotLID check")
    v9.add_argument("--out", default=None)
    v9.add_argument("--records", action="store_true",
                    help="only export runs-grid/analysis/v9-records.jsonl and verify it (exit 1 on a problem)")
    v10 = sub.add_parser("v10", help="design v10: registered analysis (reverse-KL OPD vs RLVR at equal training "
                                     "GPU-seconds, full evaluation set), records")
    v10.add_argument("--out", default=None)
    v10.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v10-records.jsonl and verify it (exit 1 on a problem)")
    v11 = sub.add_parser("v11", help="design v11: registered analysis (thinking mode with long responses, the 0.6B "
                                     "student on new seeds, Qwen2.5 small students), records")
    v11.add_argument("--out", default=None)
    v11.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v11-records.jsonl and verify it (exit 1 on a problem)")
    v12 = sub.add_parser("v12", help="design v12: registered analysis (relay of two training stages: OPD then RLVR, "
                                     "RLVR then OPD, recipe criterion), records")
    v12.add_argument("--out", default=None)
    v12.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v12-records.jsonl and verify it (exit 1 on a problem)")
    v13 = sub.add_parser("v13", help="design v13: registered analysis (teacher-only evaluations, decoding probes, "
                                     "last-number reward, long rollout cap, relay with one more student, stored "
                                     "responses), records")
    v13.add_argument("--out", default=None)
    v13.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v13-records.jsonl and verify it (exit 1 on a problem)")
    v14 = sub.add_parser("v14", help="design v14: registered analysis (out-of-sample test of the prescription: "
                                     "reverse-KL OPD and RLVR at equal training GPU time on nine new units, OPD then "
                                     "RLVR on the low-resource units, the teacher on the new units), records")
    v14.add_argument("--out", default=None)
    v14.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v14-records.jsonl and verify it (exit 1 on a problem)")
    v15 = sub.add_parser("v15", help="design v15: registered analysis (domain teacher: reverse-KL OPD from the teacher "
                                     "trained by RLVR on the unit against the base teacher and against RLVR at the "
                                     "student's and at the total GPU time), records")
    v15.add_argument("--out", default=None)
    v15.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v15-records.jsonl and verify it (exit 1 on a problem)")
    v16 = sub.add_parser("v16", help="design v16: registered analysis (RLVR with the language-checking reward, the "
                                     "grid end points of mgsm-bn at a 2048-token evaluation limit, code properties "
                                     "of stored responses, RLVR after another stage, confirmation on new seeds), "
                                     "records")
    v16.add_argument("--out", default=None)
    v16.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v16-records.jsonl and verify it (exit 1 on a problem)")
    v17 = sub.add_parser("v17", help="design v17: registered order stage (both training orders on mgsm-bn at 768 and "
                                     "2048 evaluation tokens)")
    v17.add_argument("--out", default=None)
    v18 = sub.add_parser("v18", help="v18 language selection results and verified intermediate records")
    v18.add_argument("--records", action="store_true")
    v19 = sub.add_parser("v19", help="design v19: registered analysis (both training orders on zh and es with Qwen3 "
                                     "and on bn with OLMo 3)")
    v19.add_argument("--out", default=None)
    v19.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v19-records.jsonl and verify it (exit 1 on a problem)")
    v20 = sub.add_parser("v20", help="design v20: registered analysis (both training orders on ja, th, ru, fr and sw)")
    v20.add_argument("--out", default=None)
    v20.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v20-records.jsonl and verify it (exit 1 on a problem)")
    v21 = sub.add_parser("v21", help="design v21: registered analysis (joint success, first stage, matched starts, one "
                                     "update, instructions, reward rules, 2048 responses, cost)")
    v21.add_argument("--out", default=None)
    v21.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v21-records*.jsonl and verify them (exit 1 on a problem)")
    v24 = sub.add_parser("v24", help="design v24: registered analysis (RLVR reward for answer and question language)")
    v24.add_argument("--out", default=None)
    v24.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v24-records.jsonl and verify it (exit 1 on a problem)")
    v25 = sub.add_parser("v25", help="design v25: registered analysis (supplement of v24)")
    v25.add_argument("--out", default=None)
    v25.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v25-records.jsonl and verify it (exit 1 on a problem)")
    v26 = sub.add_parser("v26", help="design v26: registered analysis (Bengali and German reward attribution)")
    v26.add_argument("--out", default=None)
    v26.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v26-records.jsonl and verify it (exit 1 on a problem)")
    v27 = sub.add_parser("v27", help="design v27: registered analysis (low-data OPD strength and language recovery)")
    v27.add_argument("--out", default=None)
    v27.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v27-records.jsonl and verify it (exit 1 on a problem)")
    v28 = sub.add_parser("v28", help="design v28: registered analysis (persistence and transfer)")
    v28.add_argument("--out", default=None)
    v28.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v28-records.jsonl and verify it (exit 1 on a problem)")
    v29 = sub.add_parser("v29", help="design v29: explicit language instruction before and after RLVR")
    v29.add_argument("--out", default=None)
    v29.add_argument("--records", action="store_true", help="export and verify the four held-out conditions")
    v40 = sub.add_parser("v40", help="reading, nine more languages, other recovery methods and prompts")
    v40.add_argument("--out", default=None)
    v40.add_argument("--records", action="store_true", help="verify training and evaluation records")
    v39 = sub.add_parser("v39", help="shared RLVR of three more families and Python tests of every shared student")
    v39.add_argument("--out", default=None)
    v39.add_argument("--records", action="store_true", help="verify training and evaluation records")
    v38 = sub.add_parser("v38", help="Bengali held-out scores after each OPD problem up to 25")
    v38.add_argument("--out", default=None)
    v38.add_argument("--records", action="store_true", help="verify training and evaluation records")
    v37 = sub.add_parser("v37", help="compare five anchors and direct OPD per target")
    v37.add_argument("--out", default=None)
    v37.add_argument("--records", action="store_true", help="verify training and evaluation records")
    v36 = sub.add_parser("v36", help="design v36: OPD in en, es, zh, ja with matched loss token counts and 100 more RLVR updates")
    v36.add_argument("--out", default=None)
    v36.add_argument("--records", action="store_true", help="export and verify the training and evaluation records")
    v35 = sub.add_parser("v35", help="design v35: OPD on 1, 2 and 4 English problems, and on one problem repeated")
    v35.add_argument("--out", default=None)
    v35.add_argument("--records", action="store_true", help="export and verify the training and evaluation records")
    v34 = sub.add_parser("v34", help="design v34: one OPD anchor per language group, tested on the rest of the group")
    v34.add_argument("--out", default=None)
    v34.add_argument("--records", action="store_true", help="export and verify the training and evaluation records")
    v33 = sub.add_parser("v33", help="design v33: shared RLVR and language thresholds across models")
    v33.add_argument("--out", default=None)
    v33.add_argument("--records", action="store_true", help="export and verify the training and evaluation records")
    v32 = sub.add_parser("v32", help="design v32: opd-v30 on French, Japanese and Thai")
    v32.add_argument("--out", default=None)
    v32.add_argument("--records", action="store_true", help="export and verify the training and evaluation records")
    v31 = sub.add_parser("v31", help="design v31: OPD in one, four or eight languages, read on the languages without OPD")
    v31.add_argument("--out", default=None)
    v31.add_argument("--records", action="store_true", help="export and verify the training and evaluation records")
    v30 = sub.add_parser("v30", help="design v30: Chinese and Spanish after RLVR, OPD problems and English-only OPD")
    v30.add_argument("--out", default=None)
    v30.add_argument("--records", action="store_true", help="export and verify the training and evaluation records")
    v22 = sub.add_parser("v22", help="design v22: registered analysis (one student, eight languages: teachers, policy "
                                     "gradient, adapters)")
    v22.add_argument("--out", default=None)
    v22.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v22-records.jsonl and verify it (exit 1 on a problem)")
    v23 = sub.add_parser("v23", help="design v23: registered analysis (both training orders, eight model pairs x nine "
                                     "languages)")
    v23.add_argument("--out", default=None)
    v23.add_argument("--records", action="store_true",
                     help="only export runs-grid/analysis/v23-records.jsonl and verify it (exit 1 on a problem)")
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
    ctx = SHARED if SHARED is not None else Context(cfg, root=args.root)
    if args.command != "queue":
        ctx.report_mode() if SHARED is None else None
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
        from .status import code_version
        from pathlib import Path as _Path
        leases.repo = _Path(__file__).resolve().parents[2]
        leases.code = code_version(leases.repo)
        if args.action == "worker":
            import faulthandler
            import signal

            try:
                faulthandler.enable()      # a crash in native code leaves the stack of every thread in the log
            except (OSError, ValueError, AttributeError):   # stderr is not a file: an aid must not end the worker
                pass
            signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
            second = None

            def interrupt(signum, frame):
                # Further signals must not interrupt the last save or lease release.
                for sig in signals:
                    signal.signal(sig, signal.SIG_IGN)
                if second is not None:
                    second.terminate()      # both save at the same time
                raise KeyboardInterrupt(f"signal {signum}")
            from .grid import note_signals
            from .second import SecondWorker, follow_parent
            helper = follow_parent()        # this process is the second worker of a 2-GPU worker
            note_signals(leases.stop_asked)
            for sig in signals:
                signal.signal(sig, interrupt)
            name = leases.worker
            say = lambda m: print(f"{time.strftime('%H:%M:%S')} [{name} {gpus}gpu] {m}", flush=True)  # noqa: E731
            if gpus == 2 and args.wait and args.max_tasks is None and not helper:
                second = SecondWorker(leases, log=say)
            try:
                run_queue(ctx, max_tasks=args.max_tasks, stop_file=stop, leases=leases, wait=args.wait, gpus=gpus,
                          log=say, second=second)
            except KeyboardInterrupt as stopped:   # leases were released in run_queue's finally blocks
                say(f"stopped ({stopped}); task leases released")
                raise SystemExit(130)
            if ctx.node_fault:
                from .gpu_check import NODE_FAULT_EXIT
                from .grid import leave
                leave(NODE_FAULT_EXIT)
        elif args.action == "retry-failed":
            print(f"cleared {leases.clear_failures()} failure record(s)")
        elif args.action == "restart-failed":
            n = leases.restart_failures()
            print(f"STOPPED tasks at this start: {n['new_code']} tried again (code changed), {n['retried']} tried again "
                  f"(same code, at most 2 times), {n['kept']} left STOPPED until the code changes")
        elif args.action == "ended":
            died = leases.worker_ended(args.pid, args.signal, args.asked) or bool(args.signal and not args.asked)
            if died:
                from .grid import build_queue, stopped_closure
                left = [t for t in build_queue(ctx) if not ctx.done(t)]
                if len(stopped_closure(left, leases)) < len(left):
                    print("again")
        else:
            import os
            import sys
            from . import status as screen
            screen.COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"

            def show():
                from .rescore import progress_line
                if args.watch is None:          # one screen: read every record once, side by side
                    ctx.report_mode().read_all()
                model = status(ctx, leases, log_dir=os.environ.get("OPDGRID_LOG_DIR"))
                text = format_status(model, all_nodes=args.all_nodes, full=args.full or args.all_nodes)
                screen.write_progress(model)
                second = progress_line(ctx.runs)   # after the title line; the box stays last
                if os.getenv("OPDGRID_OPS_WORK") and ctx.runs.name == "runs-grid":
                    from .h100_ops import summary
                    second = "\n".join(filter(None, (second, summary(os.environ["OPDGRID_OPS_WORK"]))))
                return text.replace("\n", f"\n{second}\n", 1) if second else text
            if args.watch is None:
                sys.stdout.write(show())
                if os.environ.get("OPDGRID_STATUS_RESULTS") == "1":   # run.sh report only: scripts/progress.py import
                    sys.stdout.write("\n== progress\n" + screen.progress_lines(ctx.runs))
                return
            try:
                while True:
                    text = show()
                    sys.stdout.write("\033[H\033[2J\033[3J" + f"(refresh every {int(args.watch)}s · Ctrl-C to stop)\n"
                                     + text)
                    sys.stdout.flush()
                    time.sleep(max(1., args.watch))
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

    if args.command == "v4":
        from .v4 import report, write_v4
        if not cfg.get("v4"):
            raise SystemExit("this config has no v4 block (add configs/v4.json)")
        path, result = write_v4(ctx, args.out)
        print(report(result["acc"]))
        print()
        print(report(result["strict_acc"]))
        print(path)
        return

    if args.command == "v5":
        from .v5 import report, write_v5
        if not cfg.get("v5"):
            raise SystemExit("this config has no v5 block (add configs/v5.json)")
        path, result = write_v5(ctx, args.out)
        print(report(result["acc"]))
        print()
        print(report(result["strict_acc"]))
        print(path)
        return

    if args.command == "v6":
        if not cfg.get("v6"):
            raise SystemExit("this config has no v6 block (add configs/v6.json)")
        from .v6 import check_records, export_records, report, write_v6
        if args.records:
            path, rows = export_records(ctx)
            check = check_records(ctx, path)
        else:
            path, result = write_v6(ctx, args.out)
            print(report(result["acc"]))
            print()
            print(report(result["strict_acc"]))
            print(path)
            check = result["records"]
        print(f"v6 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['missing']} not finished (status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "v7":
        if not cfg.get("v7"):
            raise SystemExit("this config has no v7 block (add configs/v7.json)")
        from .v7 import records, report, write_v7
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v7(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v7 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['missing']} not finished (status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "v8":
        if not cfg.get("v8"):
            raise SystemExit("this config has no v8 block (add configs/v8.json)")
        from .util import write_json
        from .v8 import existing, records, report, report_existing, write_v8
        from os import environ
        args.mlopd_runs = args.mlopd_runs or environ.get("OPD_MLOPD_RUNS")
        if args.existing:
            ex = existing(ctx, args.mlopd_runs)
            path = ctx.runs / "analysis" / "v8-existing.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, ex)
            print(report_existing(ex))
            print(path)
            return
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v8(ctx, args.out, args.mlopd_runs)
            print(report(result))
            print()
            print(report_existing(result["existing"]))
            print(path)
            check = result["records"]
        print(f"v8 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['missing']} not finished (status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "v9":
        if not cfg.get("v9"):
            raise SystemExit("this config has no v9 block (add configs/v9.json)")
        from .v9 import records, report, write_v9
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v9(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v9 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['missing']} not finished (status missing), {check.get('skipped', 0)} skipped by the gate; "
              f"file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "v10":
        if not cfg.get("v10"):
            raise SystemExit("this config has no v10 block (add configs/v10.json)")
        from .v10 import records, report, write_v10
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v10(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v10 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['missing']} not finished (status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "v11":
        if not cfg.get("v11"):
            raise SystemExit("this config has no v11 block (add configs/v11.json)")
        from .v11 import records, report, write_v11
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v11(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v11 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['missing']} not finished (status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "v12":
        if not cfg.get("v12"):
            raise SystemExit("this config has no v12 block (add configs/v12.json)")
        from .v12 import records, report, write_v12
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v12(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v12 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['tails']} tail evaluations, {check['missing']} not finished (status missing); "
              f"file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "v13":
        if not cfg.get("v13"):
            raise SystemExit("this config has no v13 block (add configs/v13.json)")
        from .v13 import records, report, write_v13
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v13(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v13 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['teacher_evals']} teacher evaluations, {check['probes']} probes, "
              f"{check['missing']} not finished (status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "v19":
        if not cfg.get("v19"):
            raise SystemExit("this config has no v19 block (add configs/v19.json)")
        from .v19 import records, report, write_v19
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v19(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v19 records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v20":
        if not cfg.get("v20"):
            raise SystemExit("this config has no v20 block (add configs/v20.json)")
        from .v20 import records, report, write_v20
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v20(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v20 records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v21":
        if not cfg.get("v21"):
            raise SystemExit("this config has no v21 block (add configs/v21.json)")
        from .v21_report import records, report, write_v21
        if args.records:
            path, _, check = records(ctx)
        elif not (ctx.root / cfg["paths"]["mgsm_data"]).is_file():
            # Report the queue even on a fresh node, without writing a partial
            # analysis over the registered report or the human judgement sheets.
            print("v21 analysis pending: processed MGSM questions unavailable")
            path, _, check = records(ctx)
            if args.out or check["finished"]:
                raise SystemExit("v21 needs the processed MGSM questions to finish analysis")
        else:
            path, result = write_v21(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v21 records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v24":
        if not cfg.get("v24"):
            raise SystemExit("this config has no v24 block (add configs/v24.json)")
        from .v24 import records, report, write_v24
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v24(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v24 records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v25":
        if not cfg.get("v25"):
            raise SystemExit("this config has no v25 block (add configs/v25.json)")
        from .v25 import records, report, write_v25
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v25(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v25 records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v26":
        if not cfg.get("v26"):
            raise SystemExit("this config has no v26 block (add configs/v26.json)")
        from .v26 import records, report, write_v26
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v26(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v26 records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command in ("v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40"):
        if not cfg.get(args.command):
            raise SystemExit(f"add configs/{args.command}.json")
        if args.command == "v40":
            from .v40 import records, report, write_v40 as write_design
        elif args.command == "v39":
            from .v39 import records, report, write_v39 as write_design
        elif args.command == "v38":
            from .v38 import records, report, write_v38 as write_design
        elif args.command == "v37":
            from .v37 import records, report, write_v37 as write_design
        elif args.command == "v36":
            from .v36 import records, report, write_v36 as write_design
        elif args.command == "v35":
            from .v35 import records, report, write_v35 as write_design
        elif args.command == "v34":
            from .v34 import records, report, write_v34 as write_design
        elif args.command == "v33":
            from .v33 import records, report, write_v33 as write_design
        elif args.command == "v32":
            from .v32 import records, report, write_v32 as write_design
        elif args.command == "v31":
            from .v31 import records, report, write_v31 as write_design
        elif args.command == "v30":
            from .v30 import records, report, write_v30 as write_design
        elif args.command == "v29":
            from .v29 import records, report, write_v29 as write_design
        elif args.command == "v28":
            from .v28 import records, report, write_v28 as write_design
        else:
            from .v27 import records, report, write_v27 as write_design
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_design(ctx, args.out)
            print(report(result))
            if args.command == "v27":
                from .v27_table import table
                print(table(result))
            print(path)
            check = result["records"]
        print(f"{args.command} records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v22":
        if not cfg.get("v22"):
            raise SystemExit("this config has no v22 block (add configs/v22.json)")
        from .v22 import records, report, write_v22
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v22(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v22 records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v23":
        if not cfg.get("v23"):
            raise SystemExit("this config has no v23 block (add configs/v23.json)")
        from .v23 import records, report, write_v23
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v23(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v23 records: {check['runs']} runs, {check['finished']} finished, {check['missing']} not finished "
              f"(status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v18":
        from .v18_grid import report
        report(ctx, records=args.records)
        return
    if args.command == "v17":
        if not cfg.get("v17"):
            raise SystemExit("this config has no v17 block (add configs/v17.json)")
        from .v17_report import report, write_v17
        path, result = write_v17(ctx, args.out)
        print(report(result))
        print(path)
        return
    if args.command == "v16":
        if not cfg.get("v16"):
            raise SystemExit("this config has no v16 block (add configs/v16.json)")
        from .v16 import records, report, write_v16
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v16(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v16 records: {check['runs']} runs, {check['finished']} finished, "
              f"{check['long_evals']} of {check['long_evals_expected']} long-limit evaluations, "
              f"{check['sft_stages']} of {check['sft_stages_expected']} second SFT stages, "
              f"{check['missing']} not finished (status missing); file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v15":
        if not cfg.get("v15"):
            raise SystemExit("this config has no v15 block (add configs/v15.json)")
        from .v15 import records, report, write_v15
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v15(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v15 records: {check['runs']} runs, {check['finished']} finished, "
              f"{check['teacher_evals']} teacher evaluations, {check['missing']} not finished (status missing); "
              f"file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return
    if args.command == "v14":
        if not cfg.get("v14"):
            raise SystemExit("this config has no v14 block (add configs/v14.json)")
        from .v14 import records, report, write_v14
        if args.records:
            path, _, check = records(ctx)
        else:
            path, result = write_v14(ctx, args.out)
            print(report(result))
            print(path)
            check = result["records"]
        print(f"v14 records: {check['runs']} runs, {check['finished']} finished, {check['curves']} held-out curves, "
              f"{check['teacher_evals']} teacher evaluations, {check['missing']} not finished (status missing); "
              f"file {check['file']}")
        for problem in check["problems"][:50]:
            print("PROBLEM", problem)
        if not check["ok"]:
            raise SystemExit(1)
        return

    if args.command == "diagnose":
        from .diagnose import report, write_diagnosis
        path, result = write_diagnosis(ctx, args.out)
        print(report(result))
        print(path)
        return

    if args.command == "domains":
        from .domains import report, write_domains
        path, result = write_domains(ctx, args.out)
        print(report(result))
        print(path)
        return


if __name__ == "__main__":
    main(sys.argv[1:])
