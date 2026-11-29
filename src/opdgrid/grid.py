"""The size grid of docs/DESIGN-v3-size-grid-2026-11-29.md as a resumable, GPU-aware task queue.

No gates: every task is listed from the config alone, and a task runs once its inputs exist. A task is finished when
runs/grid/<task id>/COMPLETE.json exists and is skipped afterwards.

Tasks (S = student tag, T = teacher tag, u = unit, s = seed)
  targets/T/u/s<seed>          handoff teacher (30B-A3B) samples on the F items of u, and the verified SFT targets
  handoff/S/s<seed>            handoff SFT of student S: 32 updates x 8 over the targets of all units (one start
                               checkpoint per student and seed, shared by every OPD and RL arm of that student)
  start/S/s<seed>/u            evaluation of the handoff checkpoint on E_u (start accuracy, recorded)
  opd/S/T/<cond>/u/s<seed>     OPD on the U items of u (T-def for every teacher > student; T-en for the T-en block)
  rl/S/u/s<seed>               GRPO on the U items of u
  .../eval                     the trained checkpoint on E_u (4 samples per item: lenient and strict pass@1)
  .../passk                    the trained checkpoint on the first items of E_u with 16 samples (pass@16, secondary)

GPUs: a task needs 2 GPUs when 2 bytes x (student + teacher parameters) exceeds runtime.one_gpu_limit_gb (training
only); its worker must see two devices (student on the first, teacher on the second). A worker takes tasks that fit
its GPU count and prefers tasks that need exactly that many.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import shutil
import time

from .data import Dataset
from .util import length_group, model_size, read_json, sha256_file, shuffled, stable_seed, write_json

PAIR = "grid"


def deep_update(base, extra):
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path=None, overrides=None):
    default = Path(__file__).resolve().parents[2] / "configs" / "grid.json"
    cfg = read_json(default)
    for part in (str(path).split(",") if path else []):  # "a.json,b.json": merged left to right
        if part and Path(part).resolve() != default.resolve():
            cfg = deep_update(cfg, read_json(part))
    return deep_update(cfg, overrides)


def tag(model):
    """Short directory tag of a model: "Qwen/Qwen3-30B-A3B" -> "30b-a3b", "Qwen/Qwen3-0.6B" -> "0.6b"."""
    return model.split("/")[-1].split("-", 1)[1].lower()


def task(id, block, kind, deps=(), hours=0., gpus=1, **params):
    return {"id": id, "block": block, "kind": kind, "pair": PAIR, "deps": list(deps), "hours": hours, "gpus": gpus,
            "params": params}


def max_new(cfg, which, unit):
    value = cfg["lengths"][which]
    return int(value[length_group(unit)] if isinstance(value, dict) else value)


class Context:
    def __init__(self, cfg, *, root=None):
        self.cfg = cfg
        self.root = Path(root or ".")
        self.runs = self.root / cfg["paths"]["runs"]
        self._dataset = None
        self._runtime = {}
        self._executor = None
        self._identifier = None
        self.progress = None  # progress.json of the running eval / teacher-sampling task

    def report(self, **info):
        if self.progress is not None:
            try:
                write_json(self.progress, {**info, "time": time.time()})
            except OSError:
                pass

    @property
    def dataset(self):
        if self._dataset is None:
            p = self.cfg["paths"]
            self._dataset = Dataset.load(self.root / p["mgsm_data"], self.root / p["mathcode_data"],
                                         splits=self.cfg["splits"])
        return self._dataset

    @property
    def executor(self):
        if self._executor is None:
            from .tasks.codeexec import configure
            self._executor = configure(self.cfg.get("code"))
        return self._executor

    @property
    def identifier(self):
        if self._identifier is None:
            from .tasks import LazyIdentifier
            self._identifier = LazyIdentifier(self.cfg.get("langid"))
        return self._identifier

    def splits(self, seed, unit):
        return self.dataset.splits(seed, unit)

    def stage2_order(self, seed, unit):
        return shuffled(self.splits(seed, unit)["U"], seed, "stage2-order", unit)

    def dir(self, t):
        return self.runs / t["pair"] / t["id"]

    def done(self, t):
        return (self.dir(t) / "COMPLETE.json").exists()

    def complete(self, id):
        path = self.runs / PAIR / id / "COMPLETE.json"
        return read_json(path) if path.exists() else None

    def runtime(self, *, student=None, teacher=None, gpus=1):
        key = (student, teacher, gpus)
        if key not in self._runtime:
            from .runtime import Runtime
            self._runtime.clear()
            self._gc()
            models = {"student": student, "teacher": teacher, "revisions": self.cfg.get("model_revisions") or {}}
            self._runtime[key] = Runtime(models, self.cfg["runtime"], adapter_seed=stable_seed(0, "adapter"),
                                         load_student=student is not None, load_teacher=teacher is not None, gpus=gpus)
        self._runtime[key].on_batch = lambda done, total: self.report(stage="sampling", done=done, total=total)
        return self._runtime[key]

    @staticmethod
    def _gc():
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ================================================================ cells and costs
def opd_cells(cfg):
    """(student, teacher, condition, units): T-def for every teacher larger than the student; T-en with the T-en
    teacher on the T-en units."""
    g = cfg["grid"]
    out = []
    for s in g["students"]:
        for t in g["teachers"]:
            if model_size(t) > model_size(s):
                out.append((s, t, "T-def", list(g["units"])))
        if g.get("t_en"):
            missing = set(g["t_en"]["units"]) - set(g["units"])
            if missing:
                raise ValueError(f"T-en units {sorted(missing)} have no T-def pair (not in grid.units)")
            if model_size(g["t_en"]["teacher"]) > model_size(s):
                out.append((s, g["t_en"]["teacher"], "T-en", list(g["t_en"]["units"])))
    return out


def gpus_for(cfg, student=None, teacher=None):
    gb = 2 * sum(model_size(m) for m in (student, teacher) if m)
    return 2 if student and teacher and gb > cfg["runtime"]["one_gpu_limit_gb"] else 1


def size_factor(cfg, model):
    e = cfg["estimates_hours"]
    return (active_size(cfg, model) / e["reference_size"]) ** e["size_exponent"]


def active_size(cfg, model):
    return float(cfg["grid"].get("active_params", {}).get(model, model_size(model)))


def eval_hours(cfg, student, unit, samples, items):
    e = cfg["estimates_hours"]
    return e["eval_per_1000_responses"][length_group(unit)] * samples * items / 1000 * size_factor(cfg, student)


def eval_items(ctx, unit, limit=None):
    try:
        return len(ctx.dataset.eval_problems(unit, limit=limit))
    except (RuntimeError, KeyError):
        return limit or 500


# ================================================================ queue
def build_queue(ctx):
    cfg = ctx.cfg
    g, E, T = cfg["grid"], cfg["eval"], cfg["teacher_targets"]
    e = cfg["estimates_hours"]
    seeds, units = g["seeds"], g["units"]
    handoff_teacher = g["handoff_teacher"]
    out = []
    for seed in seeds:
        for u in units:
            items = cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]
            out.append(task(f"targets/{tag(handoff_teacher)}/{u}/s{seed}", "targets", "teacher_targets",
                            hours=e["teacher_per_1000_responses"] * items * T["samples"] / 1000
                            * size_factor(cfg, handoff_teacher),
                            teacher=handoff_teacher, unit=u, seed=seed))
    passk = E.get("passk") or {}
    for s in g["students"]:
        for seed in seeds:
            h = f"handoff/{tag(s)}/s{seed}"
            out.append(task(h, "handoff", "train", deps=[f"targets/{tag(handoff_teacher)}/{u}/s{seed}" for u in units],
                            hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32, plan="handoff", student=s, seed=seed,
                            units=units))
            for u in units:
                out.append(task(f"start/{tag(s)}/s{seed}/{u}", "start", "eval", deps=[h],
                                hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))), student=s, adapter=h,
                                unit=u, samples=E["samples"]))
    runs = []
    for s, t, cond, cell_units in opd_cells(cfg):
        block = "opd" if cond == "T-def" else "t-en"
        for u in cell_units:
            for seed in seeds:
                runs.append((block, f"opd/{tag(s)}/{tag(t)}/{cond}/{u}/s{seed}", "opd", s, t, cond, u, seed))
    for s in g["students"]:
        for u in units:
            for seed in seeds:
                runs.append(("rl", f"rl/{tag(s)}/{u}/s{seed}", "rl", s, None, None, u, seed))
    for block, id, method, s, t, cond, u, seed in runs:
        h = f"handoff/{tag(s)}/s{seed}"
        tr = cfg["train"]
        hours = ((e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t))
                 * tr["opd"]["updates"] / 128 if method == "opd"
                 else e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128)
        out.append(task(id, block, "train", deps=[h], hours=hours, gpus=gpus_for(cfg, s, t), plan=method, student=s,
                        teacher=t, condition=cond, unit=u, seed=seed, start=h))
        out.append(task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))))
        if passk.get("samples"):
            out.append(task(f"{id}/passk", block + "-passk", "eval", deps=[id], student=s, adapter=id, unit=u,
                            samples=passk["samples"], limit=passk["items"],
                            hours=eval_hours(cfg, s, u, passk["samples"], eval_items(ctx, u, passk["items"]))))
    return out


def dry_run(ctx):
    tasks = build_queue(ctx)
    lines, blocks, total, left = [], {}, 0., 0.
    for t in tasks:
        state = "done" if ctx.done(t) else ("ready" if all(ctx.complete(d) for d in t["deps"]) else "waiting")
        lines.append(f"{state:7s} {t['block']:9s} {t['kind']:15s} {t['gpus']}gpu {t['hours']:6.2f}h  {t['id']}")
        gpu_hours = t["hours"] * t["gpus"]
        total += gpu_hours
        left += 0 if state == "done" else gpu_hours
        b = blocks.setdefault(t["block"], [0, 0.])
        b[0] += 1
        b[1] += gpu_hours
    return {"tasks": tasks, "lines": lines, "blocks": blocks, "total_gpu_hours": total, "remaining_gpu_hours": left}


def next_task(ctx, tasks, leases=None, skip=(), gpus=1):
    """First ready task that fits `gpus`; tasks that need exactly `gpus` come first."""
    fallback = None
    for t in tasks:
        if t["gpus"] > gpus or ctx.done(t) or (t["pair"], t["id"]) in skip:
            continue
        if leases is not None and (leases.failed(t) or leases.held(t)):
            continue
        if all(ctx.complete(d) is not None for d in t["deps"]):
            if t["gpus"] == gpus:
                return t
            fallback = fallback or t
    return fallback


def run_queue(ctx, *, max_tasks=None, log=print, stop_file=None, leases=None, wait=False, poll=60., gpus=1,
              max_streak=3):
    """Run ready tasks until none is left (with leases: shared with other workers on the same runs/ directory)."""
    finished, streak, skip = 0, 0, set()
    while max_tasks is None or finished < max_tasks:
        if stop_file and Path(stop_file).exists():
            log(f"stop file {stop_file} found; stopping")
            break
        tasks = build_queue(ctx)
        t = next_task(ctx, tasks, leases, skip, gpus=gpus)
        if leases is not None and t is None:
            leases.beat_worker("waiting" if wait else "idle", gpus=gpus)
        lease = None
        if t is not None and leases is not None:
            try:
                lease = leases.acquire(t)
            except OSError as error:
                log(f"lease error on {t['id']}: {error}")
            if lease is None:
                skip.add((t["pair"], t["id"]))
                continue
            if ctx.done(t):
                lease.release()
                continue
        if t is None:
            waiting = [x for x in tasks if not ctx.done(x)]
            running = leases.live() if leases is not None else []
            if wait and (running or skip or any(x["gpus"] <= gpus for x in waiting)):
                log(f"waiting: {len(running)} task(s) running elsewhere, {len(waiting)} unfinished")
                skip.clear()
                time.sleep(poll)
                continue
            failed = [x["id"] for x in waiting if leases is not None and leases.failed(x)]
            log(f"queue idle: {len(waiting)} unfinished task(s)"
                + (f"; {len(failed)} stopped after repeated failures: {', '.join(failed[:10])}" if failed else ""))
            break
        began = time.monotonic()
        _reset_peak()
        log(f"start {t['id']} ({t['kind']}, {t['gpus']} GPU, est {t['hours']:.2f}h)")
        if leases is not None:
            leases.beat_worker("running", gpus=gpus, task=t["id"])
        try:
            execute(ctx, t)
        except Exception as error:  # noqa: BLE001 - recorded, then the worker moves on
            if leases is None:
                raise
            count = leases.record_failure(t, error)
            log(f"FAIL  {t['id']} ({count}/{leases.max_failures}): {type(error).__name__}: {error}")
            ctx._runtime.clear()
            ctx._gc()
            streak += 1
            if streak >= max_streak:
                log(f"stopping this worker: {streak} failures in a row (details: runs/.failures/)")
                break
            continue
        finally:
            if lease is not None:
                lease.release()
        streak = 0
        skip.clear()
        hours = (time.monotonic() - began) / 3600
        log(f"done  {t['id']} in {hours:.3f}h")
        with open(ctx.runs / "queue.log", "a") as handle:
            handle.write(json.dumps({"task": t["id"], "hours": hours, "gpus": t["gpus"], "est_hours": t["hours"],
                                     "block": t["block"],
                                     "worker": leases.worker if leases is not None else None,
                                     "peak_gpu_gb": _peak_gpu_gb(),
                                     "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
        finished += 1
    if leases is not None:
        leases.beat_worker("stopped", gpus=gpus)
    return finished


def _reset_peak():
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
    except Exception:  # noqa: BLE001
        pass


def _peak_gpu_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return [round(torch.cuda.max_memory_allocated(i) / 2 ** 30, 2) for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    return None


BLOCK_NAMES = {"targets": "30B 선생 정답 샘플", "handoff": "핸드오프 SFT", "start": "시작점 평가",
               "opd": "OPD (T-def)", "opd-passk": "OPD pass@16", "t-en": "OPD (T-en, MGSM)",
               "t-en-passk": "T-en pass@16", "rl": "RL (GRPO)", "rl-passk": "RL pass@16"}
STATE_NAMES = {"done": "완료", "running": "실행", "ready": "바로 가능", "waiting": "선행 대기", "retry": "재시도 대기",
               "failed": "실패로 멈춤", "lost": "응답 없음"}


def _parse_time(text):
    try:
        return time.mktime(time.strptime(str(text)[:19], "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, ValueError):
        return None


def _short_host(name):
    return str(name or "?").split(":")[0].split(".")[0]


def _arm(t):
    """(student tag, column) of a task for the remaining-work table."""
    parts = t["id"].split("/")
    if parts[0] == "targets":
        return None, "targets"
    if parts[0] == "handoff":
        return parts[1], "SFT"
    if parts[0] == "start":
        return parts[1], "시작평가"
    if parts[0] == "rl":
        return parts[1], "RL"
    return parts[1], ("T-en" if parts[3] == "T-en" else parts[2])


def _read(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _tail(path, size=8192):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell() - size))
            return handle.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def _results_preview(ctx, tasks):
    """Mean lenient pass@1 of the finished evaluations: per student, start / RL / OPD per teacher."""
    table = {}
    for t in tasks:
        if t["kind"] != "eval" or t["id"].endswith("/passk") or not ctx.done(t):
            continue
        c = ctx.complete(t["id"]) or {}
        if c.get("acc") is None:
            continue
        student, arm = _arm(t)
        table.setdefault(student, {}).setdefault(arm, []).append(float(c["acc"]))
    return {s: {arm: (sum(v) / len(v), len(v)) for arm, v in arms.items()} for s, arms in table.items()}


def status(ctx, leases=None, *, now=None, stale=900., log_dir=None):
    """Everything `opdgrid queue status` prints, as data (read-only: no lease or queue writes)."""
    now = now or time.time()
    log_dir = Path(log_dir) if log_dir else None
    tasks = build_queue(ctx)
    by_id = {t["id"]: t for t in tasks}
    leases_dir = ctx.runs / ".leases"
    held = {}
    for path in sorted(leases_dir.iterdir()) if leases_dir.exists() else []:
        if path.name.startswith("."):
            continue
        owner = _read(path / "owner.json") or {}
        try:
            age = now - (path / "owner.json").stat().st_mtime
        except OSError:
            age = None
        if owner.get("task"):
            held[owner["task"]] = {**owner, "beat_age_s": age, "lost": age is None or age > stale}
    failures = {}
    for path in sorted((ctx.runs / ".failures").glob("*.json")):
        f = _read(path)
        if f and f.get("task"):
            failures[f["task"]] = {**f, "path": str(path)}
    max_failures = leases.max_failures if leases is not None else 2

    states, blocks, total = {}, {}, {"tasks": 0, "done": 0, "est": 0., "est_done": 0.}
    for t in tasks:
        gh = t["hours"] * t["gpus"]
        if ctx.done(t):
            state = "done"
        elif t["id"] in held:
            state = "lost" if held[t["id"]]["lost"] else "running"
        elif failures.get(t["id"], {}).get("count", 0) >= max_failures:
            state = "failed"
        elif all(ctx.complete(d) for d in t["deps"]):
            state = "retry" if t["id"] in failures else "ready"
        else:
            state = "waiting"
        states[t["id"]] = state
        b = blocks.setdefault(t["block"], {"tasks": 0, "est": 0., "est_left": 0., **{k: 0 for k in STATE_NAMES}})
        b["tasks"] += 1
        b[state] += 1
        b["est"] += gh
        total["tasks"] += 1
        total["est"] += gh
        if state == "done":
            total["done"] += 1
            total["est_done"] += gh
        else:
            b["est_left"] += gh

    # remaining-work table: student x arm, done / total tasks (training + evaluations)
    grid = {}
    for t in tasks:
        student, arm = _arm(t)
        cell = grid.setdefault(student or "-", {}).setdefault(arm, {"done": 0, "total": 0, "running": 0, "bad": 0})
        cell["total"] += 1
        cell["done"] += states[t["id"]] == "done"
        cell["running"] += states[t["id"]] == "running"
        cell["bad"] += states[t["id"]] in ("failed", "lost", "retry")

    measured = []
    for line in (ctx.runs / "queue.log").read_text().splitlines() if (ctx.runs / "queue.log").exists() else []:
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get("est_hours") is None and m.get("task") in by_id:
            m["est_hours"] = by_id[m["task"]]["hours"]
        m["t"] = _parse_time(m.get("finished"))
        m["host"] = _short_host(m.get("worker"))
        measured.append(m)
    paired = [m for m in measured if m.get("est_hours")]
    est_sum = sum(m["est_hours"] for m in paired)
    ratio = sum(m["hours"] for m in paired) / est_sum if len(paired) >= 5 and est_sum > 0 else None

    # workers (heartbeat files) joined with the leases they hold
    workers = []
    for w in sorted((ctx.runs / ".workers").glob("*.json")):
        w = _read(w)
        if not w:
            continue
        holding = [(tid, h) for tid, h in held.items() if h.get("worker") == w.get("worker") and not h["lost"]]
        age = now - float(w.get("time", 0))
        if holding:
            state, task_id = "running", holding[0][0]
        elif w.get("state") == "stopped":
            state, task_id = "stopped", None
        elif age > stale:
            state, task_id = "lost", None
        elif w.get("state") == "running":
            state, task_id = "between", None  # its task just finished; looking for the next one
        else:
            state, task_id = w.get("state", "?"), None
        if state in ("stopped", "lost") and age > 24 * 3600:
            continue
        workers.append({**w, "host": _short_host(w.get("host") or w.get("worker")), "state": state, "task": task_id,
                        "age_s": age, "alive": state not in ("stopped", "lost")})

    running = []
    for tid, h in held.items():
        t = by_id.get(tid)
        if t is None:
            continue
        progress = _read(ctx.dir(t) / "progress.json") or {}
        started = _parse_time(h.get("started"))
        item = {"task": tid, "kind": t["kind"], "gpus": t["gpus"], "host": _short_host(h.get("worker")),
                "worker": h.get("worker"), "lost": h["lost"], "beat_age_s": h["beat_age_s"],
                "elapsed_h": (now - started) / 3600 if started else None, "est_h": t["hours"] * (ratio or 1.),
                "progress": progress, "progress_age_s": now - progress["time"] if progress.get("time") else None}
        if log_dir is not None:
            w = next((x for x in workers if x.get("worker") == h.get("worker")), {})
            visible = str(w.get("visible") or "").replace(",", "-")
            lines = [l for path in sorted(log_dir.glob(f"queue-{item['host']}*-gpu{visible}.log"))
                     for l in _tail(path) if l.strip()] if visible else []
            item["log_line"] = lines[-1].strip()[:160] if lines else None
        running.append(item)
    running.sort(key=lambda r: (r["host"], r["task"]))

    hosts = {}
    for m in measured:
        h = hosts.setdefault(m["host"], {"finished": 0, "gpu_hours": 0., "kinds": {}, "first": None, "last": None,
                                         "workers": 0, "alive": 0, "gpus": 0, "running": 0})
        h["finished"] += 1
        h["gpu_hours"] += m["hours"] * m.get("gpus", 1)
        kind = by_id[m["task"]]["block"] if m.get("task") in by_id else m.get("block", "?")
        h["kinds"][kind] = h["kinds"].get(kind, 0) + 1
        if m["t"]:
            h["first"] = min(h["first"] or m["t"], m["t"])
            h["last"] = max(h["last"] or m["t"], m["t"])
    for w in workers:
        h = hosts.setdefault(w["host"], {"finished": 0, "gpu_hours": 0., "kinds": {}, "first": None, "last": None,
                                         "workers": 0, "alive": 0, "gpus": 0, "running": 0})
        h["workers"] += 1
        if w["alive"]:
            h["alive"] += 1
            h["gpus"] += int(w.get("gpus") or 1)
            h["running"] += w["state"] == "running"

    alive = [w for w in workers if w["alive"]]
    gpus_alive = sum(int(w.get("gpus") or 1) for w in alive)
    ready = [t for t in tasks if states[t["id"]] in ("ready", "retry")]
    left = total["est"] - total["est_done"]
    recent = [m for m in measured if m["t"] and now - m["t"] <= 6 * 3600]
    return {"time": now, "runs": str(ctx.runs.resolve()), "blocks": blocks, "total": total, "grid": grid,
            "running": running, "workers": workers, "hosts": hosts, "gpus_alive": gpus_alive, "ratio": ratio,
            "eta_hours": left * (ratio or 1.) / gpus_alive if gpus_alive else None,
            "ready_by_gpus": {g: sum(t["gpus"] == g for t in ready) for g in (1, 2)},
            "idle_workers": sum(w["state"] in ("waiting", "idle") for w in alive),
            "pair_workers": sum(int(w.get("gpus") or 1) >= 2 for w in alive),
            "finished_tasks": len(measured), "measured_gpu_hours": sum(m["hours"] * m.get("gpus", 1) for m in measured),
            "rate_6h": sum(m["hours"] * m.get("gpus", 1) for m in recent) / 6 if recent else 0.,
            "recent": sorted([m for m in measured if m["t"]], key=lambda m: m["t"])[-8:],
            "failures": [{**f, "state": states.get(f["task"])} for f in failures.values() if states.get(f["task"]) != "done"],
            "lost": [r for r in running if r["lost"]], "max_failures": max_failures,
            "results": _results_preview(ctx, tasks)}


def _bar(fraction, width=20):
    fraction = max(0., min(1., fraction))
    full = int(round(fraction * width))
    return "#" * full + "." * (width - full)


def _hours(h):
    if h is None:
        return "-"
    if h < 1 / 60:
        return f"{h * 3600:.0f}초"
    if h < 1:
        return f"{h * 60:.0f}분"
    if h < 48:
        return f"{h:.1f}시간"
    return f"{h / 24:.1f}일"


def _width(text):
    return sum(2 if ord(c) > 0x2e80 else 1 for c in str(text))


def _pad(text, width):
    return str(text) + " " * max(1, width - _width(text))


def _progress_text(p):
    if not p:
        return "준비 중"
    if p.get("stage") == "train":
        text = f"학습 {p['done']}/{p['total']} 업데이트"
        if p.get("budget"):
            text += f", 응답 {p.get('responses', 0)}/{p['budget']}"
        return text
    if p.get("stage") == "sampling":
        return f"생성 {p['done']}/{p['total']} 응답"
    return {"loading": "모델 올리는 중"}.get(p.get("stage"), str(p.get("stage")))


def format_status(r):
    T = r["total"]
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["time"]))
    frac = T["est_done"] / T["est"] if T["est"] else 0.
    out = [f"== 크기 교차 실험 현황 · {stamp}", f"   결과 폴더 {r['runs']}", "",
           f"전체  [{_bar(frac, 30)}] {frac * 100:5.1f}%  (예상 GPU-시간 기준)   "
           f"작업 {T['done']}/{T['tasks']} 완료   GPU-시간 {T['est_done']:.0f}/{T['est']:.0f}"]
    if r["eta_hours"] is not None:
        basis = f"실측이 예상의 {r['ratio']:.2f}배라 반영" if r["ratio"] else "실측 5개 미만이라 예상치 그대로"
        done_at = time.strftime("%m-%d %H시", time.localtime(r["time"] + r["eta_hours"] * 3600))
        out.append(f"남은 시간  약 {_hours(r['eta_hours'])} -> {done_at} 전후   (지금 GPU {r['gpus_alive']}장 기준, {basis};"
                   " 선행 작업 기다림이 있으면 더 걸림)")
    else:
        out.append("남은 시간  계산 불가: 살아 있는 작업자가 없음 (노드에서 bash scripts/grid/run.sh 실행)")
    out.append(f"속도      최근 6시간 {r['rate_6h']:.1f} GPU-시간/시간 · 누적 실측 {r['measured_gpu_hours']:.0f} GPU-시간 "
               f"({r['finished_tasks']}개 작업)")

    # nodes
    out += ["", f"노드 {len(r['hosts'])}개 · 살아 있는 작업자 {sum(w['alive'] for w in r['workers'])}개 · "
                f"GPU {r['gpus_alive']}장"]
    if not r["hosts"]:
        out.append("  아직 기록 없음")
    names = {"running": "실행", "between": "다음 작업 찾는 중", "waiting": "할 일 기다림", "idle": "끝남", "stopped": "멈춤", "lost": "응답 없음"}
    run_by_task = {x["task"]: x for x in r["running"]}
    for host, h in sorted(r["hosts"].items()):
        span = (f", {time.strftime('%m-%d %H:%M', time.localtime(h['first']))}~"
                f"{time.strftime('%m-%d %H:%M', time.localtime(h['last']))}") if h["first"] else ""
        kinds = " ".join(f"{BLOCK_NAMES.get(k, k)} {n}" for k, n in sorted(h["kinds"].items(), key=lambda x: -x[1]))
        out.append(f"  [{host}] 작업자 {h['alive']}/{h['workers']} 살아 있음, GPU {h['gpus']}장, 실행 {h['running']}개 · "
                   f"지금까지 {h['finished']}개 끝냄 ({h['gpu_hours']:.1f} GPU-시간{span})")
        if kinds:
            out.append(f"      끝낸 것: {kinds}")
        for w in sorted((w for w in r["workers"] if w["host"] == host), key=lambda w: str(w.get("visible"))):
            line = f"      gpu{w.get('visible') or '?':<4} {names.get(w['state'], w['state'])}"
            if w["state"] == "running":
                x = run_by_task.get(w["task"], {})
                line += f"  {w['task']}  ·  {_progress_text(x.get('progress'))}  ·  {_hours(x.get('elapsed_h'))} 경과"
            elif not w["alive"]:
                line += f"  (마지막 신호 {_hours(w['age_s'] / 3600)} 전)"
            out.append(line)

    # running detail
    live = [x for x in r["running"] if not x["lost"]]
    if live:
        out += ["", f"실행 중 {len(live)}개"]
        for x in live:
            act = min([a for a in (x["progress_age_s"], x["beat_age_s"]) if a is not None], default=None)
            line = (f"  {x['task']}  [{x['host']}, GPU {x['gpus']}장]  {_progress_text(x['progress'])} · "
                    f"{_hours(x['elapsed_h'])} 경과 / 예상 {_hours(x['est_h'])} · 마지막 활동 "
                    f"{_hours(act / 3600) if act is not None else '-'} 전")
            if x["elapsed_h"] and x["elapsed_h"] > 2 * x["est_h"] + 0.25:
                line += "  <- 예상의 2배 넘음"
            out.append(line)
            if x.get("log_line"):
                out.append(f"      로그: {x['log_line']}")

    # attention
    stopped = [f for f in r["failures"] if f["state"] == "failed"]
    retry = [f for f in r["failures"] if f["state"] != "failed"]
    if r["lost"] or r["failures"]:
        out += ["", "확인 필요"]
        for x in r["lost"]:
            out.append(f"  응답 없음  {x['task']}  [{x['host']}] 신호 {_hours((x['beat_age_s'] or 0) / 3600)} 전 끊김 "
                       "-> 15분 지나면 다른 작업자가 이어받음")
        for f in stopped + retry:
            lines = [l.strip() for l in str(f.get("error", "")).splitlines() if l.strip()]
            what = ("실패로 멈춤 (retry-failed 로 다시)" if f["state"] == "failed"
                    else f"실패 {f.get('count')}회, 다시 시도 예정")
            out.append(f"  {what}  {f['task']}  [{_short_host(f.get('worker'))}] {f.get('time', '')}")
            if lines:
                out.append(f"      오류: {lines[-1][:170]}")
            out.append(f"      기록: {f['path']}")

    # blocks
    head = _pad("블록", 22) + _pad("진행", 23) + "완료/전체  실행 바로가능 선행대기 실패  남은 GPU-h"
    out += ["", head]
    for name, b in r["blocks"].items():
        frac = b["done"] / b["tasks"] if b["tasks"] else 0.
        bad = b["failed"] + b["lost"] + b["retry"]
        out.append(f"{_pad(BLOCK_NAMES.get(name, name), 22)}[{_bar(frac)}] {b['done']:5d}/{b['tasks']:<5d} "
                   f"{b['running']:4d} {b['ready']:8d} {b['waiting']:8d} {bad:4d} {b['est_left']:10.1f}")

    # remaining table
    grid = r["grid"]
    students = sorted((s for s in grid if s != "-"), key=lambda x: float(x.split("b")[0]))
    columns = []
    for s in students:
        for c in grid[s]:
            if c not in columns:
                columns.append(c)
    fixed = ["SFT", "시작평가", "RL"]
    teachers = sorted((c for c in columns if c not in fixed + ["T-en"]), key=lambda x: float(x.split("b")[0]))
    columns = fixed + teachers + (["T-en"] if "T-en" in columns else [])
    out += ["", "남은 일  학생 x 방법 (완료/전체 작업, 학습+평가+pass@16 · *실행 중 · !문제)"]
    tg = grid.get("-", {}).get("targets")
    if tg:
        out.append(f"  30B 선생 정답 샘플 {tg['done']}/{tg['total']}" + (" *" if tg["running"] else "")
                   + (" !" if tg["bad"] else ""))
    width = 11
    out.append("  " + _pad("학생", 8) + "".join(_pad(c if c in fixed + ["T-en"] else f"선생{c}", width) for c in columns))
    for s in students:
        cells = []
        for c in columns:
            x = grid[s].get(c)
            if not x:
                cells.append(_pad("·", width))
                continue
            text = "완료" if x["done"] == x["total"] else f"{x['done']}/{x['total']}"
            text += ("*" if x["running"] else "") + ("!" if x["bad"] else "")
            cells.append(_pad(text, width))
        out.append("  " + _pad(s, 8) + "".join(cells))

    # demand
    ready1, ready2 = r["ready_by_gpus"][1], r["ready_by_gpus"][2]
    line = (f"\n지금 바로 시작할 수 있는 일: GPU 1장짜리 {ready1}개, 2장짜리(30B 선생) {ready2}개 · "
            f"놀고 있는 작업자 {r['idle_workers']}개")
    if ready1 + ready2 > r["idle_workers"] and r["gpus_alive"]:
        line += " -> 노드를 더 붙이면 바로 일을 받음"
    elif r["idle_workers"] and not ready1 + ready2:
        line += " -> 선행 작업을 기다리는 중 (정상)"
    if ready2 and not r["pair_workers"] and r["gpus_alive"]:
        line += "\n주의: 2장짜리 일을 받을 GPU 쌍 작업자가 없음 (PAIRS=1 이상으로 실행)"
    out.append(line)

    if r["recent"]:
        out += ["", "최근 끝난 작업  (실측 / 예상)"]
        for m in reversed(r["recent"]):
            out.append(f"  {time.strftime('%m-%d %H:%M', time.localtime(m['t']))}  [{m['host']}]  {m['task']}  "
                       f"{_hours(m['hours'])} / {_hours(m.get('est_hours'))}")
    if r["results"]:
        out += ["", "중간 결과  lenient pass@1 평균 (n = 끝난 평가 수, 단위·seed 섞임: 미리보기일 뿐 결론 아님)"]
        for s in sorted(r["results"], key=lambda x: float(x.split("b")[0])):
            arms = r["results"][s]
            order = sorted(arms, key=lambda a: (a != "시작평가", a != "RL", a == "T-en",
                                                float(a.split("b")[0]) if a[0].isdigit() else 0))
            out.append(f"  학생 {_pad(s, 6)}" + "  ".join(
                f"{a if a in ('시작평가', 'RL', 'T-en') else '선생' + a} {arms[a][0] * 100:.1f}%(n{arms[a][1]})"
                for a in order))
    return "\n".join(out)


# ================================================================ executors
def execute(ctx, t):
    out = ctx.dir(t)
    out.mkdir(parents=True, exist_ok=True)
    need = ctx.cfg.get("queue", {}).get("min_free_gb", 30)
    free = shutil.disk_usage(out).free / 2 ** 30
    if free < need:
        raise RuntimeError(f"only {free:.1f} GB free under {out}; need {need} GB")
    write_json(out / "task.json", t)
    ctx.progress = None if t["kind"] == "train" else out / "progress.json"
    ctx.report(stage="loading")
    result = {"teacher_targets": run_teacher_targets, "train": run_train, "eval": run_eval}[t["kind"]](ctx, t, out)
    write_json(out / "COMPLETE.json", {**result, "task": t["id"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    return result


def reference_text(problem):
    """The reference solution as a response (test/smoke mode teacher_targets.source = "reference")."""
    if problem["domain"] == "mgsm":
        return f"#### {problem['gold']}"
    if problem["domain"] == "math":
        return problem["solution"]
    return "```python\n" + problem["solution"] + "\n```"


def run_teacher_targets(ctx, t, out):
    from .measure import sample_teacher
    from .records import response_rows, summarize, write_rows
    from .tasks import verified_target
    p, cfg = t["params"], ctx.cfg
    T = cfg["teacher_targets"]
    problems = ctx.dataset.problems(ctx.splits(p["seed"], p["unit"])["F"], p["unit"])
    runtime = ctx.runtime(teacher=p["teacher"])
    if T["source"] == "reference":  # smoke and tests only
        texts = [reference_text(x) for x in problems]
        ids = [runtime.tokenizer.encode(x, add_special_tokens=False) + [runtime.eos[0]] for x in texts]
        rows = response_rows(texts, problems, response_ids=ids, truncated=[False] * len(texts), executor=ctx.executor,
                             identifier=ctx.identifier, extras=[{"sample": 0, "response_ids": i} for i in ids])
        write_rows(out / "teacher.rows.jsonl.gz", rows)
    else:
        rows = sample_teacher(runtime, problems, condition="T-def", samples=T["samples"],
                              max_new=max_new(cfg, "targets", p["unit"]), label=T["label"], out_dir=out,
                              name="teacher", executor=ctx.executor, identifier=ctx.identifier,
                              batch_seqs=cfg["runtime"]["teacher_sample_batch"])
    by_item = {}
    for r in rows:
        by_item.setdefault(r["id"], []).append(r)
    targets, statuses = {}, {}
    for problem in problems:
        samples = sorted(by_item.get(problem["id"], []), key=lambda r: r["sample"])
        samples = [{"response_ids": r["response_ids"], "truncated": bool(r["truncated"]), "text": r["text"]}
                   for r in samples]
        target = verified_target(runtime.tokenizer, samples, problem, runtime.eos, executor=ctx.executor)
        targets[problem["id"]] = target
        if target:
            statuses[target["status"]] = statuses.get(target["status"], 0) + 1
    write_json(out / "targets.json", targets)
    return {"verified": sum(v is not None for v in targets.values()), "items": len(problems), "statuses": statuses,
            "source": T["source"], "summary": summarize(rows), "targets_sha256": sha256_file(out / "targets.json")}


def rl_candidates(cfg, order, k):
    d = cfg["train"]["rl"].get("dynamic_sampling") or {}
    tries, stride, n = int(d.get("max_tries", 1)), int(d.get("stride", 1)), len(order)
    return [order[(k + j * stride) % n] for j in range(max(1, min(tries, n)))]


def build_plan(ctx, t):
    p, cfg = t["params"], ctx.cfg
    tr = cfg["train"]
    seed = p["seed"]
    plan = {"kind": p["plan"], "seed": seed, "lr": tr["lr"], "clip": tr["clip"],
            "checkpoint_every": tr["checkpoint_every"], "adapter_seed": stable_seed(seed, "adapter"),
            "segment_first": tr["opd"]["segment_first"], "student": p["student"], "teacher": p.get("teacher"),
            "sample_batch": cfg["runtime"]["sample_batch"]}
    if p["plan"] == "handoff":
        h = tr["handoff"]
        teacher = tag(cfg["grid"]["handoff_teacher"])
        cache = {u: read_json(ctx.runs / PAIR / f"targets/{teacher}/{u}/s{seed}" / "targets.json") for u in p["units"]}
        per_unit = {u: shuffled([x for x, v in cache[u].items() if v], seed, "handoff", u) for u in p["units"]}
        sequence, counters = [], {u: 0 for u in p["units"]}
        while len(sequence) < h["updates"] * h["batch"] and any(per_unit.values()):
            for u in p["units"]:
                if per_unit[u]:
                    sequence.append((per_unit[u][counters[u] % len(per_unit[u])], u))
                    counters[u] += 1
        sequence = sequence[:h["updates"] * h["batch"]]
        plan["kind"] = "sft"
        plan["targets"] = [{"item": x, "unit": u, "response_ids": cache[u][x]["response_ids"]} for x, u in sequence]
        plan["steps"] = [{"method": "sft", "targets": list(range(k * h["batch"], (k + 1) * h["batch"]))}
                         for k in range(len(sequence) // h["batch"])]
        plan["composition"] = {u: sum(1 for _, m in sequence if m == u) for u in p["units"]}
        return plan
    start = ctx.complete(p["start"])
    plan["start"] = {"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]}
    method = p["plan"]
    m = tr[method]
    plan["rollout"] = {"samples": m["samples"], "max_new": cfg["lengths"]["rollout"], "tag": "r0"}
    plan["rollout_budget"] = tr["rollout_budget"]
    order = ctx.stage2_order(seed, p["unit"])
    plan["steps"] = [{"method": method, "item": order[k % len(order)], "unit": p["unit"], "cycle": k // len(order),
                      "condition": p.get("condition") or "T-def"} for k in range(m["updates"])]
    if method == "rl":
        for k, s in enumerate(plan["steps"]):
            s["candidates"] = rl_candidates(cfg, order, k)
    return plan


def run_train(ctx, t, out):
    from .train import Unit
    plan = build_plan(ctx, t)
    if not plan["steps"]:
        raise RuntimeError(f"{t['id']}: no steps (no verified targets?)")
    p = t["params"]
    runtime = ctx.runtime(student=p["student"], teacher=p.get("teacher") if p["plan"] == "opd" else None,
                          gpus=t["gpus"])
    return Unit(runtime, ctx.dataset, plan, out, executor=ctx.executor, identifier=ctx.identifier).run()


def run_eval(ctx, t, out):
    from .measure import evaluate
    from .train import load_adapter
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(student=p["student"])
    complete = ctx.complete(p["adapter"])
    if complete is None:
        raise RuntimeError(f"{p['adapter']} is not complete")
    load_adapter(complete["adapter"], runtime, sha256=complete["adapter_sha256"])
    problems = ctx.dataset.eval_problems(p["unit"], limit=p.get("limit") or cfg["eval"].get("limit_per_set"))
    samples = p["samples"]
    summary = evaluate(runtime, problems, role="student", eval_seed=cfg["eval"]["eval_seed"], samples=samples,
                       max_new=max_new(cfg, "eval", p["unit"]), out_dir=out, name="eval", executor=ctx.executor,
                       identifier=ctx.identifier, batch_seqs=cfg["runtime"]["sample_batch"],
                       ks=tuple(k for k in (1, 4, 16) if k <= samples),
                       meta={"task": t["id"], "unit": p["unit"], "adapter_task": p["adapter"],
                             "policy_hash": complete["final_policy_hash"]})
    c = summary["combined"]
    return {"acc": c["acc"], "strict_acc": c["strict_acc"], "combined": c, "per_set": summary["per_set"],
            "samples": samples, "items": c["items"], "rows": str(out / "eval.rows.jsonl.gz"),
            "rows_sha256": sha256_file(out / "eval.rows.jsonl.gz")}
