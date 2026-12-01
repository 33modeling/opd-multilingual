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

    # A finished task stays finished, so a positive answer is kept per process: every queue pass used to stat each
    # COMPLETE.json again (about 3,600 finished v3/v4 tasks before the first v5 task, on NFS, in every worker of
    # every node), which kept workers in their first scan for minutes.
    def done(self, t):
        key = (t["pair"], t["id"])
        cache = self.__dict__.setdefault("_done", set())
        if key in cache:
            return True
        if (self.dir(t) / "COMPLETE.json").exists():
            cache.add(key)
            return True
        return False

    def complete(self, id):
        cache = self.__dict__.setdefault("_complete", {})
        if id in cache:
            return cache[id]
        path = self.runs / PAIR / id / "COMPLETE.json"
        if not path.exists():
            return None
        cache[id] = read_json(path)
        return cache[id]

    def runtime(self, *, student=None, teacher=None, gpus=1, lora=None, frozen=None):
        """lora: adapter settings replacing runtime.lora (design v4 capacity arms); frozen: id of a finished train
        task whose adapter (runtime.lora shape) stays frozen under the new adapter."""
        key = (student, teacher, gpus, json.dumps(lora, sort_keys=True), frozen)
        if key not in self._runtime:
            from .runtime import Runtime
            self._runtime.clear()
            self._gc()
            from .models import ensure
            revisions = dict(self.cfg.get("model_revisions") or {})
            for repo in (student, teacher):     # downloads a missing model first (run.sh: OPDGRID_FETCH=1)
                if repo is not None:
                    self.report(stage=f"model {repo}")
                    rev = ensure(repo, revisions.get(repo), log=getattr(self, "log", print))
                    if rev:
                        revisions[repo] = rev
            models = {"student": student, "teacher": teacher, "revisions": revisions}
            settings = dict(self.cfg["runtime"], lora=lora) if lora else self.cfg["runtime"]
            frozen_state = None
            if frozen is not None:
                import torch
                done = self.complete(frozen)
                if done is None:
                    raise RuntimeError(f"{frozen} is not complete")
                if sha256_file(done["adapter"]) != done["adapter_sha256"]:
                    raise ValueError(f"{done['adapter']}: sha256 differs from the recorded value")
                base = self.cfg["runtime"]["lora"]
                frozen_state = {"state": torch.load(done["adapter"], map_location="cpu", weights_only=False)["adapter"],
                                "rank": base["rank"], "alpha": base["alpha"]}
            self._runtime[key] = Runtime(models, settings, adapter_seed=stable_seed(0, "adapter"),
                                         load_student=student is not None, load_teacher=teacher is not None, gpus=gpus,
                                         frozen=frozen_state)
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
    return out + v4_tasks(ctx)


# ================================================================ design v4 (docs/DESIGN-v4-reverse-kl-2026-11-30.md)
OBJECTIVES = ("fkl", "rkl_full", "rkl_sample")


def v4_arm_id(method, student, teacher, unit, seed, *, objective=None, variant=""):
    """opd/S/T/T-def+<objective><variant>/u/s<seed> and rl<variant>/S/u/s<seed>; variant "" (v3 adapter, lr),
    "+r32" (capacity) or "+lr<value>"."""
    if method == "rl":
        return f"rl{variant}/{tag(student)}/{unit}/s{seed}"
    return f"opd/{tag(student)}/{tag(teacher)}/T-def+{objective}{variant}/{unit}/s{seed}"


def v4_arms(cfg):
    """Every new arm as a dict (block, method, objective, student, teacher, unit, seed, variant, lr, lora,
    snapshot_responses). Arms identical to a v3 run (fkl and rl at the v3 adapter and lr) are not listed: the
    v3 runs are the controls. Design v5 (docs/DESIGN-v5-reverse-kl-all-cells-2026-12-01.md) adds the sampled-token
    reverse KL to the remaining T-def cells (block v5-objective), same plan as the v4 objective arms."""
    v4 = cfg.get("v4") or {}
    g = cfg["grid"]
    out = []

    def add(block, method, s, t, u, seed, objective=None, variant="", **extra):
        out.append({"block": block, "method": method, "objective": objective, "student": s, "teacher": t,
                    "unit": u, "seed": seed, "variant": variant, "lr": extra.get("lr"), "lora": extra.get("lora"),
                    "snapshot_responses": extra.get("snapshot_responses")})

    for s, t in v4.get("cells", []):
        for u in g["units"]:
            for seed in g["seeds"]:
                for obj in v4["objective"]["arms"]:
                    if obj not in OBJECTIVES or obj == "fkl":
                        raise ValueError(f"v4.objective.arms: {obj!r} (fkl is the v3 control)")
                    add("v4-objective", "opd", s, t, u, seed, obj)
                cap = v4.get("capacity")
                if cap:
                    for arm in cap["arms"]:
                        add("v4-capacity", "rl" if arm == "rl" else "opd", s, t, u, seed,
                            None if arm == "rl" else arm, cap["variant"], lora=cap["lora"],
                            snapshot_responses=cap.get("snapshot_responses"))
    v5 = cfg.get("v5")
    if v5:
        done = {(s, t) for s, t in v4.get("cells", [])}
        for s, t in v5["cells"]:
            if (s, t) in done:
                raise ValueError(f"v5.cells: {s} x {t} is already a v4 cell")
            if model_size(t) <= model_size(s):
                raise ValueError(f"v5.cells: {t} is not larger than {s}")
            for u in g["units"]:
                for seed in g["seeds"]:
                    for obj in v5["arms"]:
                        if obj not in OBJECTIVES or obj == "fkl":
                            raise ValueError(f"v5.arms: {obj!r}")
                        add("v5-objective", "opd", s, t, u, seed, obj)
    lr = v4.get("lr")
    if lr:
        for s, t in v4["cells"]:
            if s not in lr["students"]:
                continue
            for u in lr["units"]:
                for seed in lr["seeds"]:
                    for value in lr["values"]:
                        for arm in lr["arms"]:
                            add("v4-lr", "rl" if arm == "rl" else "opd", s, t, u, seed,
                                None if arm == "rl" else arm, f"+lr{value:g}", lr=value)
    return out


def v4_tasks(ctx):
    cfg = ctx.cfg
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    out = []
    for a in v4_arms(cfg):
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        id = v4_arm_id(a["method"], s, t, u, seed, objective=a["objective"], variant=a["variant"])
        h = f"handoff/{tag(s)}/s{seed}"
        opd = a["method"] == "opd"
        hours = ((e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t))
                 * tr["opd"]["updates"] / 128 if opd else e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128)
        extra = {k: a[k] for k in ("objective", "lr", "lora", "snapshot_responses") if a[k] is not None}
        if a["lora"]:
            extra["frozen"] = h          # the handoff adapter stays frozen under the new adapter
        out.append(task(id, a["block"], "train", deps=[h], hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                        plan=a["method"], student=s, teacher=t if opd else None,
                        condition="T-def" if opd else None, unit=u, seed=seed, start=h, **extra))
        ev = {k: extra[k] for k in ("lora", "frozen") if k in extra}
        hours_eval = eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
        out.append(task(f"{id}/eval", a["block"], "eval", deps=[id], student=s, adapter=id, unit=u,
                        samples=E["samples"], hours=hours_eval, **ev))
        for k in a["snapshot_responses"] or ():
            out.append(task(f"{id}/eval@{k}", a["block"] + "-curve", "eval", deps=[id], student=s, adapter=id,
                            snapshot=str(k), unit=u, samples=E["samples"], hours=hours_eval, **ev))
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


from .models import ModelWait  # noqa: E402


class LowDisk(RuntimeError):
    """Not a task failure: the worker waits for space instead of recording a failure."""


def family(t):
    """Tasks that load the same models the same way: one failing (missing model, out of memory) predicts the rest."""
    p = t["params"]
    return (t["kind"], p.get("plan"), p.get("student"), p.get("teacher"), t["gpus"])


def next_task(ctx, tasks, leases=None, skip=(), gpus=1, avoid=()):
    """First ready task that fits `gpus`; tasks that need exactly `gpus` come first, and tasks of a family that
    failed on this worker (`avoid`) only when nothing else is ready."""
    from . import models
    have = {}

    def missing(t):   # a model of this task is not downloaded yet (OPDGRID_FETCH=1): ready work first
        if not models.enabled():
            return False
        names = [n for n in (t["params"].get("student"), t["params"].get("teacher")) if models.is_hub_id(n)]
        for n in names:
            if n not in have:
                have[n] = models.ready(n) is not None
        return not all(have[n] for n in names)

    best = {}
    for t in tasks:
        if t["gpus"] > gpus or ctx.done(t) or (t["pair"], t["id"]) in skip:
            continue
        if leases is not None and (leases.failed(t) or leases.held(t)):
            continue
        if all(ctx.complete(d) is not None for d in t["deps"]):
            rank = (family(t) in avoid, missing(t), t["gpus"] != gpus)
            if rank == (False, False, False):
                return t
            best.setdefault(rank, t)
    return best[min(best)] if best else None


def live_max_gpus(leases, own, now=None, alive=90.):
    """Largest GPU count among live workers on any node (heartbeat files in runs/.workers), at least our own."""
    now = now or time.time()
    best = own
    for w in leases.workers() if leases is not None else []:
        if w.get("state") != "stopped" and now - float(w.get("time", 0)) <= alive:
            best = max(best, int(w.get("gpus") or 1))
    return best


def stopped_closure(waiting, leases, max_gpus=None):
    """Ids of unfinished tasks that cannot run now: STOPPED after repeated failures, tasks needing more GPUs than any
    live worker has (`max_gpus`), and every task that depends on one (directly or through others). A waiting worker does not wait for these, so the queue ends and run.sh
    reports them instead of hanging."""
    if leases is None:
        return set()
    blocked = {x["id"] for x in waiting if leases.failed(x) or (max_gpus is not None and x["gpus"] > max_gpus)}
    changed = True
    while changed:
        changed = False
        for x in waiting:
            if x["id"] not in blocked and any(d in blocked for d in x["deps"]):
                blocked.add(x["id"])
                changed = True
    return blocked


def idle_reason(ctx, tasks, leases, gpus):
    """Why a worker has nothing to take, in words (shown by `opdgrid queue status`)."""
    left = [t for t in tasks if not ctx.done(t)]
    if not left:
        return "queue complete"
    held = [t for t in left if leases.held(t)]
    stopped = [t for t in left if leases.failed(t)]
    ready = [t for t in left if t not in held and t not in stopped and all(ctx.complete(d) for d in t["deps"])]
    bigger = [t for t in ready if t["gpus"] > gpus]
    if bigger and len(bigger) == len(ready):
        return f"only {len(bigger)} 2-GPU task(s) can start; this worker has {gpus} GPU"
    parts = [f"{len(left) - len(held) - len(stopped) - len(ready)} wait for an earlier step"]
    if held:
        parts.append(f"{len(held)} running elsewhere")
    if stopped:
        parts.append(f"{len(stopped)} STOPPED after failures")
    return "waiting for work: " + ", ".join(parts)


def run_queue(ctx, *, max_tasks=None, log=print, stop_file=None, leases=None, wait=False, poll=60., gpus=1,
              max_streak=3):
    """Run ready tasks until none is left (with leases: shared with other workers on the same runs/ directory)."""
    if leases is None:
        return _run_queue(ctx, max_tasks=max_tasks, log=log, stop_file=stop_file, leases=None, wait=wait, poll=poll,
                          gpus=gpus, max_streak=max_streak)
    leases.beat_worker("starting", gpus=gpus)
    try:
        return _run_queue(ctx, max_tasks=max_tasks, log=log, stop_file=stop_file, leases=leases, wait=wait, poll=poll,
                          gpus=gpus, max_streak=max_streak)
    finally:  # also on Ctrl-C / SIGTERM, so status does not show a stopped worker as live
        leases.beat_worker("stopped", gpus=gpus)


def _run_queue(ctx, *, max_tasks, log, stop_file, leases, wait, poll, gpus, max_streak):
    finished, streak, skip, avoid, failed_families = 0, 0, set(), set(), set()
    ctx.log = log
    while max_tasks is None or finished < max_tasks:
        if stop_file and Path(stop_file).exists():
            log(f"stop file {stop_file} found; stopping")
            break
        tasks = build_queue(ctx)
        t = next_task(ctx, tasks, leases, skip, gpus=gpus, avoid=avoid)
        if leases is not None and t is None:
            leases.beat_worker("idle", gpus=gpus, reason=idle_reason(ctx, tasks, leases, gpus))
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
            blocked = stopped_closure(waiting, leases, live_max_gpus(leases, gpus) if leases is not None else None)
            runnable = [x for x in waiting if x["id"] not in blocked]
            if wait and (running or skip or any(x["gpus"] <= gpus for x in runnable)):
                log(f"waiting: {len(running)} task(s) running elsewhere, {len(waiting)} unfinished")
                skip.clear()
                time.sleep(poll)
                continue
            failed = [x["id"] for x in waiting if leases is not None and leases.failed(x)]
            log(f"queue idle: {len(waiting)} unfinished task(s)"
                + (f"; {len(failed)} STOPPED after repeated failures ({len(blocked) - len(failed)} wait on them): "
                   f"{', '.join(failed[:10])} — fix, then bash scripts/grid/run.sh retry-failed and start again"
                   if failed else ""))
            break
        began = time.monotonic()
        _reset_peak()
        log(f"start {t['id']} ({t['kind']}, {t['gpus']} GPU, est {t['hours']:.2f}h)")
        if leases is not None:
            leases.beat_worker("running", gpus=gpus, task=t["id"])
        ctx.lease = lease
        try:
            execute(ctx, t)
        except LowDisk as error:
            log(f"WAIT  {error}; retrying in {poll:.0f} s (not counted as a failure)")
            time.sleep(poll)
            continue
        except ModelWait as error:
            # another node is downloading this model, or the download failed for now: run other work meanwhile
            log(f"WAIT  {t['id']}: {error} (not counted as a failure; other tasks first)")
            skip.add((t["pair"], t["id"]))
            avoid.add(family(t))
            continue
        except Exception as error:  # noqa: BLE001 - recorded, then the worker moves on
            if leases is None:
                raise
            count = leases.record_failure(t, error)
            log(f"FAIL  {t['id']} ({count}/{leases.max_failures}): {type(error).__name__}: {error}")
            ctx._runtime.clear()
            ctx._gc()
            avoid.add(family(t))          # other kinds of tasks first; this family is retried only when idle
            streak += 1
            failed_families.add(family(t))
            if streak >= max_streak and len(failed_families) >= max_streak:
                # consecutive failures in different families: this GPU / process is broken, not one cell
                log(f"stopping this worker: {streak} failures in a row in {len(failed_families)} different kinds "
                    "of task (broken GPU or environment? details: runs/.failures/)")
                break
            continue
        finally:
            if lease is not None:
                lease.release()
        streak = 0
        failed_families.clear()
        avoid.discard(family(t))
        skip.clear()
        hours = (time.monotonic() - began) / 3600
        log(f"done  {t['id']} in {hours:.3f}h")
        logs = ctx.runs / "queue-logs"
        logs.mkdir(exist_ok=True)
        name = (leases.worker if leases is not None else "local").replace("/", "_").replace(":", "_")
        with open(logs / f"{name}.jsonl", "a") as handle:   # one file per worker: appends from several NFS
                                                             # clients to one file can overwrite each other
            handle.write(json.dumps({"task": t["id"], "hours": hours, "gpus": t["gpus"], "est_hours": t["hours"],
                                     "block": t["block"],
                                     "worker": leases.worker if leases is not None else None,
                                     "peak_gpu_gb": _peak_gpu_gb(),
                                     "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
        finished += 1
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


def status(ctx, leases=None, *, now=None, log_dir=None):
    """The status task model (opdgrid.status.task_model): one record per task, workers, speeds, time left."""
    from .status import task_model
    model = task_model(ctx, leases, now=now, log_dir=log_dir)
    model["ctx"] = ctx
    return model


def format_status(model, **kwargs):
    from .status import render
    return render(model, ctx=model.get("ctx"), **kwargs)


# ================================================================ executors
def execute(ctx, t):
    out = ctx.dir(t)
    out.mkdir(parents=True, exist_ok=True)
    need = ctx.cfg.get("queue", {}).get("min_free_gb", 30)
    free = shutil.disk_usage(out).free / 2 ** 30
    if free < need:
        raise LowDisk(f"only {free:.1f} GB free under {out}; need {need} GB")
    write_json(out / "task.json", t)
    ctx.progress = None if t["kind"] == "train" else out / "progress.json"
    ctx.report(stage="loading")
    result = {"teacher_targets": run_teacher_targets, "train": run_train, "eval": run_eval}[t["kind"]](ctx, t, out)
    lease = getattr(ctx, "lease", None)
    if lease is not None and lease.lost:
        raise RuntimeError(f"{t['id']}: lease taken over by another worker during the run; results not written")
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
    if p.get("frozen"):   # v4 capacity arm: the handoff adapter is frozen in the model, the new adapter starts at B = 0
        plan["frozen"] = {"task": p["frozen"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]}
        plan["lora"] = p["lora"]
    else:
        plan["start"] = {"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]}
    if p.get("lr") is not None:
        plan["lr"] = p["lr"]
    if p.get("objective") is not None:   # v3 plans carry no key (their plan hashes stay the same)
        plan["objective"] = p["objective"]
    if p.get("snapshot_responses"):
        plan["snapshot_responses"] = list(p["snapshot_responses"])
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
                          gpus=t["gpus"], lora=p.get("lora"), frozen=p.get("frozen"))
    return Unit(runtime, ctx.dataset, plan, out, executor=ctx.executor, identifier=ctx.identifier).run()


def run_eval(ctx, t, out):
    from .measure import evaluate
    from .train import load_adapter
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(student=p["student"], lora=p.get("lora"), frozen=p.get("frozen"))
    complete = ctx.complete(p["adapter"])
    if complete is None:
        raise RuntimeError(f"{p['adapter']} is not complete")
    if p.get("snapshot"):   # v4 learning curve: the adapter saved when the run had used `snapshot` responses
        snap = complete["snapshots"][p["snapshot"]]
        load_adapter(snap["adapter"], runtime, sha256=snap["adapter_sha256"])
        complete = dict(complete, final_policy_hash=snap["policy_hash"])
    else:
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
