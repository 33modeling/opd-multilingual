"""Second scoring of the saved responses with the corrected scorers (version 2: tasks/mc_scoring_v2.py,
tasks/mgsm_scoring_v2.py, tasks/codeexec_v2.py), next to the registered results. CPU only; started by the run.sh of each
study (start: in the background at the lowest priority; report: for a limited time), never by a new argument.

  python -m opdgrid.rescore --study grid|mlopd|mcopd --config <configs> run [--minutes M] [--workers N]
  python -m opdgrid.rescore --study ...                                 compare

run      every saved response of every finished evaluation is scored again. One file per rows file,
         runs/analysis/rescore-v2/<pair>/<task id>/<name>.json, written when that file is finished: a stopped run
         continues with the files that are missing, several nodes may run at once.
compare  accuracies side by side, and the registered analyses run a second time on the corrected scores
         (runs/analysis/rescore-v2.json + text). A test whose verdict changes is marked FLIP. The analysis code, the
         margins and the Holm families are the registered ones; training and the choices made from development
         evaluations (learning rate) stay as they were: they used the registered scorer.

Nothing registered is written: not COMPLETE.json, not the rows files, not runs/analysis/<design>.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import contextmanager
import copy
import importlib
import json
import os
from pathlib import Path
import random
import re
import socket
import sys
import time

from .records import read_rows
from .util import mean, read_json, sha256_file, write_json

VERSION = 2
NAME = "rescore-v2"
GRID_DESIGNS = ("v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40")
PATCHED = ("analysis", "records", "domains", "models", "v17_report", "v21_report") + GRID_DESIGNS
OPEN = re.compile(r"partial|incomplete|insufficient|no verdict|no test|no data|not finished")


class Study:
    """What differs between the size grid (opdgrid) and the two earlier studies (mlopd, mcopd)."""

    def __init__(self, name, config, root="."):
        self.name, self.package = name, "opdgrid" if name == "grid" else name
        module = importlib.import_module(f"{self.package}.{'grid' if name == 'grid' else 'experiment'}")
        self.module, self.config, self.root = module, config, root
        self.ctx = module.Context(module.load_config(config), root=root)
        self.runs = Path(self.ctx.runs)
        self.store = self.runs / "analysis" / NAME
        self.records = importlib.import_module(f"{self.package}.records")
        self._problems, self._saved = {}, {}

    def saved(self, rows_path):
        """The version-2 record of a rows file, None when it is not scored again yet (kept for the comparison)."""
        key = str(rows_path)
        if self._saved.get(key) is None:
            path = self.record_path(rows_path)
            self._saved[key] = read_json(path) if path.exists() else None
        return self._saved[key]

    def complete(self, task):
        return self.ctx.complete(task["id"]) if self.name == "grid" else self.ctx.complete(task["pair"], task["id"])

    def evaluations(self):
        """Finished evaluation tasks with their rows files; [] = finished without saved responses."""
        tasks = [t for t in self.module.build_queue(self.ctx)
                 if t["kind"] == "eval" and not t["params"].get("completion")]

        def look(t):
            c = self.complete(t)
            return None if c is None or c.get("skipped") else (t, sorted(self.ctx.dir(t).glob("*.rows.jsonl.gz")))
        with ThreadPoolExecutor(16) as pool:
            return [x for x in pool.map(look, tasks) if x]

    def record_path(self, rows_path):
        rows_path = Path(rows_path)
        try:
            relative = rows_path.relative_to(self.runs)
        except ValueError:
            relative = rows_path.resolve().relative_to(self.runs.resolve())
        return self.store / relative.parent / (relative.name.split(".rows.")[0] + ".json")

    def problem(self, row):
        """The problem (gold answer or tests) a saved row answers: the evaluation set, else the training pool (the
        development evaluations)."""
        unit = row["lang"] if self.name == "mlopd" else row["unit"]
        if self.name == "grid" and row.get("set") == "indic-math-500":
            from .v28_indic import INDEX, SPLIT
            if SPLIT not in self._problems:
                self._problems[SPLIT] = read_json(INDEX)["answers"]
            return {"gold": self._problems[SPLIT][row["id"]]}
        group = (row.get("set") or unit) if self.name == "mcopd" else unit
        if group not in self._problems:
            try:
                rows = self.ctx.dataset.eval_problems(group)
            except KeyError:
                rows = []
            self._problems[group] = {(p.get("set"), p["id"]): p for p in rows}
        found = self._problems[group].get((row.get("set"), row["id"]))
        return found or self.ctx.dataset.problem(row["id"], unit)


# ================================================================ scoring one rows file
def corrected_columns(row, problem, study):
    """({column: value under version 2}, {the same under version 1, None for code}) of a number or math answer."""
    from .tasks import answer_part, mc_scoring, mc_scoring_v2, mgsm_scoring, mgsm_scoring_v2
    text = answer_part(row["text"]) if row.get("thinking") else row["text"]
    if "lang" in row or row.get("domain") == "mgsm":
        lenient = "lenient_norm" if study.name == "mlopd" else "lenient"
        names = {"strict": "strict", lenient: "lenient_norm", "lenient_ascii": "lenient_ascii",
                 "lenient_trim": "lenient_trim"}
        old, new = (m.score(text, problem["gold"], truncated=bool(row["truncated"]))
                    for m in (mgsm_scoring, mgsm_scoring_v2))
        new = {k: new[v] for k, v in names.items()}
        if row.get("language_consistent") is not None:
            new["language_consistent"] = int(bool(new[lenient]) and bool(row["language_match"]))
        return new, {"strict": old["strict"], lenient: old["lenient_norm"]}
    unit = problem.get("set") or problem["unit"]
    return tuple({k: m.score_math(text, problem["gold"], unit)[k] for k in ("strict", "lenient")}
                 for m in (mc_scoring_v2, mc_scoring))


def corrected_code(row, problem, executor, counts):
    """Only programs whose result can differ are run again. A program that passed and now runs out of time or memory
    keeps its registered score: that is this machine, not the scorer."""
    from .tasks import answer_part
    from .tasks.codeexec_v2 import may_differ
    from .tasks.mc_scoring import lenient_code, strict_code
    text = answer_part(row["text"]) if row.get("thinking") else row["text"]
    out = {}
    for column, code in (("lenient", lenient_code(text)[0]), ("strict", strict_code(text))):
        if code is None or not may_differ(code):
            continue
        got = executor.run(code, problem["tests"])
        counts["programs_run"] += 1
        if row[column] and got["status"] in ("timeout", "memory"):
            counts["kept_after_timeout"] += 1
            continue
        out[column] = got["passed"]
    return out


def rescore_file(study, path, executor):
    rows = read_rows(path)
    counts = {"programs_run": 0, "kept_after_timeout": 0, "not_reproduced": 0}
    changed, flips = {}, {}
    for k, row in enumerate(rows):
        problem = study.problem(row)
        if problem.get("tests"):
            new = corrected_code(row, problem, executor, counts)
        else:
            new, old = corrected_columns(row, problem, study)
            counts["not_reproduced"] += any(row[c] != v for c, v in old.items())
        diff = {c: v for c, v in new.items() if row.get(c) != v}
        if diff:
            changed[str(k)] = diff
        for c, v in diff.items():
            key = f"{c} {row.get(c)}->{v}"
            flips[key] = flips.get(key, 0) + 1
    registered = summary(study, rows)
    for k, diff in changed.items():
        rows[int(k)].update(diff)
    write_json(study.record_path(path), {
        "scorer": VERSION, "rows_sha256": sha256_file(path), "responses": len(rows), "flips": flips, **counts,
        "registered": {k: registered["combined"].get(k) for k in ("acc", "strict_acc")},
        "corrected": summary(study, rows) if changed else registered, "changed": changed})


def summary(study, rows):
    if study.name != "grid":
        return study.records.summarize_eval(rows)
    per = {}
    for r in rows:
        per[r["id"]] = per.get(r["id"], 0) + 1
    n = min(per.values()) if per else 1
    return study.records.summarize_eval(rows, tuple(k for k in (1, 4, 16) if k <= n))


# ================================================================ run
_WORKER = {}


def _start_worker(name, config, root):
    from .tasks.codeexec_v2 import Executor
    study = Study(name, config, root)
    _WORKER.update(study=study, executor=Executor(dict(study.ctx.cfg.get("code") or {}, workers=1)))


def _work(path):
    try:
        rescore_file(_WORKER["study"], path, _WORKER["executor"])
        return path, None
    except Exception as error:   # noqa: BLE001 - one unreadable file must not stop the others; it is reported
        return path, f"{type(error).__name__}: {error}"


def run(study, *, workers, minutes=None, log=print):
    """Score every rows file that has no version-2 record yet. Returns the number of files left."""
    evaluations = study.evaluations()
    files = [str(p) for _, paths in evaluations for p in paths]
    with ThreadPoolExecutor(16) as pool:
        have = list(pool.map(lambda p: study.record_path(p).exists(), files))
    todo = [p for p, ok in zip(files, have) if not ok]
    code = {str(p) for t, paths in evaluations for p in paths
            if re.search(r"(^|/)(mbpp|kc-|humaneval)", t["id"]) or str(t["params"].get("unit", "")).startswith(("mbpp", "kc-"))}
    random.Random(f"{socket.gethostname()}{os.getpid()}").shuffle(todo)   # two nodes rarely take the same file
    todo.sort(key=lambda p: p in code)                                    # answers first, then programs
    done, errors, end = sum(have), {}, None if minutes is None else time.monotonic() + 60 * minutes

    def progress():
        write_json(study.store / "progress.json", {"done": done, "total": len(files), "errors": len(errors),
                                                   "first_error": next(iter(errors.items()), None),
                                                   "host": socket.gethostname(), "time": time.time()})
    progress()
    log(f"corrected scorer v{VERSION}: {done} of {len(files)} saved evaluation files scored; {workers} CPU processes")
    if not todo:
        return 0
    last, queue = time.monotonic(), iter(todo)
    with ProcessPoolExecutor(workers, initializer=_start_worker, initargs=(study.name, study.config, study.root)) as pool:
        pending = {pool.submit(_work, p) for _, p in zip(range(2 * workers), queue)}
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                path, error = future.result()
                if error:
                    errors[path] = error
                    log(f"corrected scorer: {path}: {error}")
                else:
                    done += 1
                if end is None or time.monotonic() < end:
                    path = next(queue, None)
                    # another node may have written it since
                    while path is not None and study.record_path(path).exists():
                        done += 1
                        path = next(queue, None)
                    if path is not None:
                        pending.add(pool.submit(_work, path))
            if time.monotonic() - last > 30:
                last = time.monotonic()
                progress()
                log(f"corrected scorer v{VERSION}: {done} of {len(files)} files")
    progress()
    left = len(files) - done
    log(f"corrected scorer v{VERSION}: {done} of {len(files)} files"
        + (f"; {left} left, the next start or report continues" if left else "; finished"))
    return left


def progress_line(runs):
    """One line for the status screen, None before the first run."""
    try:
        p = read_json(Path(runs) / "analysis" / NAME / "progress.json")
        return (f"corrected scorer v{VERSION} (CPU, saved responses): {p['done']} of {p['total']} evaluation files"
                + (f" · {p['errors']} unreadable" if p["errors"] else ""))
    except (OSError, ValueError, KeyError):
        return None


# ================================================================ the corrected view of the runs
def corrected_view(study):
    """A context whose finished evaluations carry the corrected accuracies. An evaluation that is not scored again yet
    counts as not finished, so no test mixes the two scorers."""
    evaluations = {(t["pair"], t["id"]): paths for t, paths in study.evaluations()}
    base = type(study.ctx)

    class Corrected(base):
        def complete(self, *address):
            c = super().complete(*address)
            key = address if len(address) == 2 else ("grid", address[0])
            if c is None or key not in evaluations:
                return c
            cache = self.__dict__.setdefault("_corrected", {})
            if key not in cache:
                cache[key] = correct(study, c, evaluations[key])
            return cache[key]
    view = Corrected(study.ctx.cfg, root=study.root)
    return view, evaluations


def correct(study, complete, paths):
    got = {}
    for path in paths:
        record = study.saved(path)
        if record is None:
            return None
        got[Path(path).name.split(".rows.")[0]] = record["corrected"]
    if not got:
        return None
    c = copy.deepcopy(complete)
    if "eval" in got:
        c.update(combined=got["eval"]["combined"], per_set=got["eval"]["per_set"])
        for key in ("acc", "strict_acc"):
            if key in c:
                c[key] = got["eval"]["combined"][key]
    for part, prefix in (("points", "curve-u"), ("passes", "probe-")):
        for name, point in (c.get(part) or {}).items():
            point.update({k: got[prefix + name]["combined"][k] for k in ("acc", "strict_acc")})
    return c


@contextmanager
def corrected_rows(study):
    """While open, the analysis modules read corrected rows, write no file and download nothing."""
    def rows_of(path):
        rows = read_rows(path)
        for k, diff in study.saved(path)["changed"].items():
            rows[int(k)].update(diff)
        return rows
    def no_download(*args, **kwargs):
        raise FileNotFoundError("not on this node (the comparison downloads nothing)")
    saved = []
    for name in PATCHED:
        try:
            module = importlib.import_module(f"{study.package}.{name}")
        except ModuleNotFoundError:
            continue
        for attribute, value in (("read_rows", rows_of), ("write_json", lambda path, value: path),
                                 ("download", no_download)):
            if hasattr(module, attribute):
                saved.append((module, attribute, getattr(module, attribute)))
                setattr(module, attribute, value)
    try:
        yield
    finally:
        for module, attribute, value in saved:
            setattr(module, attribute, value)


def analyses(study):
    """{design: function(ctx) -> the result the registered command writes}, in the order of the report."""
    def of(name):
        return importlib.import_module(f"{study.package}.{name}")
    if study.name != "grid":
        return {"verdicts": of("analysis").verdicts}
    out = {"grid": of("analysis").analyze}
    for v in GRID_DESIGNS:
        if not study.ctx.cfg.get(v):
            continue
        module = of({"v17": "v17_report", "v21": "v21_report"}.get(v, v))
        if v in ("v4", "v5", "v6"):
            out[v] = lambda ctx, m=module: {metric: m.analyze(ctx, metric) for metric in ("acc", "strict_acc")}
        elif v == "v9":
            out[v] = lambda ctx, m=module: m.analyze(ctx, with_lid=False)
        else:
            out[v] = module.analyze
    return out


# ================================================================ comparison
def number(d, names):
    for scope in (d, d.get("test") if isinstance(d.get("test"), dict) else {}):
        for k in names:
            if isinstance(scope.get(k), (int, float)) and not isinstance(scope.get(k), bool):
                return float(scope[k])
    return None


def tests_of(tree, path=()):
    """{path: test} of every tested or estimated contrast in an analysis result."""
    out = {}
    if isinstance(tree, dict):
        names = tree.get("tests")
        if isinstance(names, list) and names and all(isinstance(x, str) for x in names) and "verdict" not in tree:
            return out   # a Holm family: its "holm" is the number of tests, not a p value
        test = isinstance(tree.get("verdict"), str) or number(tree, ("p_holm", "holm")) is not None or \
            (isinstance(tree.get("status"), str) and ("test" in tree or "estimate" in tree)) or \
            ("D" in tree and "test" in tree)
        if test and path:
            return {path: tree}
        items = tree.items()
    elif isinstance(tree, list):
        items = enumerate(tree)
    else:
        return out
    for k, v in items:
        if isinstance(v, dict) and "student" in v and "teacher" in v and "condition" in v:
            k = f"{v['student']} x {v['teacher']} {v['condition']}"
        out.update(tests_of(v, (*path, str(k))))
    return out


def decision(d):
    if isinstance(d.get("verdict"), str):
        return d["verdict"]
    p = number(d, ("p_holm", "holm"))
    if p is not None and not (isinstance(d.get("status"), str) and "test" in d):
        sign = (number(d, ("mean", "estimate")) or 0) > 0
        return f"differs, {'positive' if sign else 'negative'}" if p < 0.05 else "no difference shown"
    return d.get("status")


def compare_tests(registered, corrected):
    rows = []
    new = tests_of(corrected)
    for path, old in tests_of(registered).items():
        now = new.get(path, {})
        a, b = decision(old), decision(now)
        size = ("n", "pairs")
        waits = not now or number(old, size) != number(now, size) or \
            (bool(OPEN.search(b or "")) and not OPEN.search(a or ""))   # evaluations not scored again yet
        rows.append({"test": "/".join(path), "flip": not waits and a != b, "waits": waits,
                     **{f"{side}_{k}": v for side, d, word in (("registered", old, a), ("corrected", now, b))
                        for k, v in (("estimate", number(d, ("mean", "estimate", "D"))),
                                     ("p", number(d, ("p_holm", "holm", "p"))), ("verdict", word))}})
    return rows


def method_of(task_id):
    """The method and variant in a task id: seeds, units, model sizes and the evaluation's own name left out."""
    skip = re.compile(r"^(eval.*|curve.*|probe.*|s\d+(-u\d+)?|[\d.]+b(-a3b|-instruct)?|(qwen|olmo|gemma|llama|granite).*|mgsm-.*|gsm8k|algebra|"
                      r"prealgebra|number_theory|counting_and_probability|geometry|mbpp|kc-.*|humaneval|(?!rl)[a-z]{2}|max\d+|"
                      r"u?\d+)$")
    parts = [re.sub(r"-(gsm8k|algebra|prealgebra|number_theory|counting_and_probability|geometry|mbpp|kc-[a-z]+|[a-z]{2})"
                    r"-s\d+$", "", x) for x in task_id.split("/")]
    return "/".join(x for x in parts if not skip.match(x)) or task_id


def accuracy_table(study, evaluations):
    """One row per evaluation file, and the means per method and domain (final evaluations only)."""
    rows = []
    for (pair, id), paths in evaluations.items():
        for path in paths:
            r = study.saved(path)
            if r is None:
                continue
            c = r["corrected"]["combined"]
            unit = next((x for x in re.split(r"[/]", id) if re.match(r"mgsm-|gsm8k|algebra|prealgebra|number_theory|"
                                                                      r"counting|geometry|mbpp|kc-", x)), None)
            unit = unit or re.sub(r"^eval-", "", id.split("/")[-1])
            rows.append({"task": f"{pair}/{id}", "file": Path(path).name.split(".rows.")[0], "unit": unit,
                         "method": method_of(id), "responses": r["responses"], "flips": r["flips"],
                         "not_reproduced": r["not_reproduced"], "programs_run": r["programs_run"],
                         "kept_after_timeout": r["kept_after_timeout"],
                         **{f"{m}_{side}": 100 * v for m in ("acc", "strict_acc")
                            for side, v in (("registered", r["registered"][m]), ("corrected", c[m])) if v is not None}})
    groups = {}
    for r in rows:
        if r["file"] == "eval" and "acc_registered" in r:
            groups.setdefault((r["method"], r["unit"]), []).append(r)
    table = [{"method": m, "unit": u, "evaluations": len(v),
              **{k: mean([r.get(k) for r in v]) for k in ("acc_registered", "acc_corrected", "strict_acc_registered",
                                                          "strict_acc_corrected")}} for (m, u), v in sorted(groups.items())]
    return rows, table


def compare(study):
    view, evaluations = corrected_view(study)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(study.saved, [p for paths in evaluations.values() for p in paths]))
    rows, table = accuracy_table(study, evaluations)
    files = sum(len(p) for p in evaluations.values())
    result = {"scorer": VERSION, "study": study.name, "files": files, "scored": len(rows),
              "without_saved_responses": [f"{a}/{b}" for (a, b), p in evaluations.items() if not p],
              "responses": sum(r["responses"] for r in rows), "flips": {},
              **{k: sum(r[k] for r in rows) for k in ("not_reproduced", "programs_run", "kept_after_timeout")},
              "accuracy": table, "tests": {}, "errors": {}, "evaluations": rows}
    for r in rows:
        for k, n in r["flips"].items():
            result["flips"][k] = result["flips"].get(k, 0) + n
    if rows:
        with corrected_rows(study):
            for design, analyze in analyses(study).items():
                try:
                    saved = study.runs / "analysis" / f"{design}.json"
                    if not saved.exists():
                        result["errors"][design] = f"no {saved.name} yet (the registered analysis writes it)"
                        continue
                    corrected = analyze(view)
                    registered = {k: v for k, v in read_json(saved).items() if k in corrected}
                    result["tests"][design] = compare_tests(registered, corrected)
                except Exception as error:   # noqa: BLE001 - the other designs are still compared
                    result["errors"][design] = f"{type(error).__name__}: {error}"
    write_json(study.runs / "analysis" / f"{NAME}.json", result)
    return result


def report(result):
    f = lambda x, d=2: "-" if x is None else f"{x:.{d}f}"    # noqa: E731
    s = lambda x: "-" if x is None else f"{x:+.2f}"          # noqa: E731
    out = [f"== corrected scorer v{result['scorer']}, {result['study']}: {result['scored']} of {result['files']} "
           "evaluation files scored again; registered and corrected side by side (not a registered analysis; the "
           "registered results above stay as they are)",
           f"responses {result['responses']}, "
           f"programs run again {result['programs_run']}, passed programs kept after a timeout "
           f"{result['kept_after_timeout']}, finished evaluations without saved responses "
           f"{len(result['without_saved_responses'])}",
           f"responses whose registered score this code does not reproduce: {result['not_reproduced']}",
           "changed scores: " + (", ".join(f"{k}: {n}" for k, n in sorted(result["flips"].items())) or "none")]
    tests = [(d, t) for d, rows in result["tests"].items() for t in rows]
    flips = [x for x in tests if x[1]["flip"]]
    waits = sum(t["waits"] for _, t in tests)
    out.append(f"tests compared {len(tests) - waits}, verdict changes {len(flips)}, waiting for evaluations not scored "
               f"again yet {waits}")

    def line(d, t):
        mark = "FLIP " if t["flip"] else "wait " if t["waits"] else "same "
        return (f"  {mark}{d} {t['test']}: registered {s(t['registered_estimate'])} p {f(t['registered_p'], 4)} "
                f"[{t['registered_verdict']}] | corrected {s(t['corrected_estimate'])} p {f(t['corrected_p'], 4)} "
                f"[{t['corrected_verdict']}]")
    out += [line(*x) for x in flips]
    out.append("-- every comparison: estimate in pp, p (Holm where the design has it), verdict")
    out += [line(*x) for x in tests if not x[1]["flip"] and (x[1]["registered_estimate"] is not None or
                                                             x[1]["corrected_estimate"] is not None)]
    out.append("-- mean accuracy in percent by method and unit (last number / answer line): registered -> corrected")
    for r in result["accuracy"]:
        out.append(f"  {r['method']:<34s} {r['unit']:<24s} n {r['evaluations']:<3d} acc {f(r['acc_registered'])} -> "
                   f"{f(r['acc_corrected'])}   strict {f(r['strict_acc_registered'])} -> {f(r['strict_acc_corrected'])}")
    out += [f"  not compared: {d}: {e}" for d, e in result["errors"].items()]
    return "\n".join(out)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="opdgrid.rescore", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", choices=["grid", "mlopd", "mcopd"], default="grid")
    parser.add_argument("--config", default=None)
    parser.add_argument("--root", default=".")
    parser.add_argument("action", choices=["run", "compare"])
    parser.add_argument("--minutes", type=float, default=None)
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 4) // 8)))
    args = parser.parse_args(argv)
    study = Study(args.study, args.config, args.root)
    if args.action == "run":
        run(study, workers=args.workers, minutes=args.minutes,
            log=lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True))
        return
    print(report(compare(study)))
    print(study.runs / "analysis" / f"{NAME}.json")


if __name__ == "__main__":
    main(sys.argv[1:])
