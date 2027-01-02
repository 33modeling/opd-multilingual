"""The size grid of docs/DESIGN-v3-size-grid-2026-11-29.md as a resumable, GPU-aware task queue.

No gates: every task is listed from the config alone, and a task runs once its inputs exist. A task is finished when
runs/grid/<task id>/COMPLETE.json and its declared artifacts pass validation.

Tasks (S = student tag, T = teacher tag, u = unit, s = seed)
  targets/T/u/s<seed>          handoff teacher (30B-A3B) samples on the F items of u, and the verified SFT targets
  handoff/S/s<seed>            handoff SFT of student S: 32 updates x 8 over the targets of all units (one start
                               checkpoint per student and seed, shared by every OPD and RL arm of that student)
  start/S/s<seed>/u            evaluation of the handoff checkpoint on E_u (start accuracy, recorded)
  opd/S/T/<cond>/u/s<seed>     OPD on the U items of u (T-def for every teacher > student; T-en for the T-en block)
  rl/S/u/s<seed>               GRPO on the U items of u
  .../eval                     the trained checkpoint on E_u (4 samples per item: lenient and strict pass@1)
  .../passk                    the trained checkpoint on the first items of E_u with 16 samples (pass@16, secondary)

Designs v4-v7 add arms to the same queue (v4_tasks, v6_tasks, v7_tasks); design v6 adds .../curve tasks (kind eval,
params curve): the fixed first items of E_u at update 0, at every kept adapter (every 25 updates) and at the end.
Design v7 adds .../dev tasks (kind eval, params split "dev": the fixed S0 split) and v7/select/... tasks (kind
select, CPU: the learning rate picked on S0, read by the +lrsel runs when their plan is built).
Design v11 adds two optional task params, present only on its thinking-mode tasks: thinking (every prompt of the
task with enable_thinking=True; the answer part after the last "</think>" is what is scored) and max_new (token cap
of a targets / evaluation / curve task instead of the unit's cap).
Design v12 adds second-stage runs that start from the final adapter of a finished run of another design (relay of
two training stages); its tasks carry relay and cycle_offset, and sit between the v10 and the v11 tasks.
Design v13 adds evaluation-only tasks next to its training runs: teacher/T/<cond>/u (kind eval, params role
"teacher": the frozen teacher itself on E_u, no adapter) and <run>/probe (kind eval, params probe: a finished
adapter decoded greedily and sampled once per item with the next-token entropy recorded); its RLVR runs may carry
reward "lenient" (last-number reward). Its tasks sit after the v12 tasks and before the v11 tasks.
Design v14 adds the out-of-sample test of the prescription: on nine units no grid run trained on, start
evaluations, the teacher itself on E_u, reverse-KL OPD, RLVR that stops at the reverse-KL run's training
GPU-seconds, and relays from those runs (the stage 2 of RLVR stops at the GPU-seconds of the OPD stage 2). Its tasks
sit after the v13 tasks and before the v11 tasks. New task param: gpu_budget (source run, its GPUs, the run's GPUs,
max_updates); the plan key gpu_budget carries the target read from the finished source run, and train.Unit stops
after the update whose cumulative GPU-seconds reach it.
Design v15 adds the domain-teacher test: the teacher itself trained by RLVR on one unit (rl+teacher/T/u/s<seed>,
params from_base: a fresh adapter on the base model, no handoff), reverse-KL OPD from that teacher (params
teacher_adapter: the id of the finished teacher run, whose adapter stays frozen on the teacher), the teacher with its
adapter on E_u, and RLVR stopped at the summed GPU-seconds of several finished runs (gpu_budget with "sources"). Its
tasks sit after the v14 tasks and before the v11 tasks.
Design v16 adds RLVR with the language-checking reward (rl+lang/S/u/s<seed>, params reward "strict+lang": strict-
correct and the reasoning in the question language; controls are the finished grid RLVR and reverse-KL runs) and
evaluations of finished grid end points with a longer token limit (<end point evaluation id>/max<N>, params max_new;
same items, samples and sampling seed as the grid evaluation). A third part (code properties) reads stored
evaluation responses and has no task. Part D (blocks v16-order-*) starts RLVR from other checkpoints than the handoff:
rl+after-fkl, rl+after-rkl_sample-<teacher>, rl+after-sft2 (from handoff+sft2/S/s<seed>, a second SFT stage: plan
"handoff" with params start, sft_stage and updates) and the 2048-response runs rl+r2048 and rl+r2048+after-rkl_sample
with held-out curves. Part E (blocks v16-confirm-*) repeats RLVR, reverse-KL OPD and both two-stage orders with the
grid plans at the seeds of the v14 seed setup (v16_confirm_plan). The v16 tasks sit after the v13 tasks and before the
v14 tasks; the part E tasks wait for the v14 handoffs through their dependencies.

GPUs: a task needs 2 GPUs when 2 bytes x (student + teacher parameters) exceeds runtime.one_gpu_limit_gb (training
only); its worker must see two devices (student on the first, teacher on the second). A worker takes tasks that fit
its GPU count and prefers tasks that need exactly that many.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import errno
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time
import traceback
import uuid

from .data import Dataset
from . import h100_ops, h100_recovery, incidents
from .lease import LeaseLost
from . import gpu_check, receipt
from .util import attempt_start, domain_of, length_group, model_size, read_json, read_jsonl, sha256_file, shuffled, stable_seed, write_json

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
    """Short directory tag of a model: "Qwen/Qwen3-30B-A3B" -> "30b-a3b", "Qwen/Qwen3-0.6B" -> "0.6b"; another model
    family keeps its family name (design v9: "allenai/Olmo-3-7B-Instruct" -> "olmo-3-7b-instruct")."""
    name = model.split("/")[-1]
    if name.lower().startswith(("olmo", "gemma", "llama", "granite")):
        return name.lower()
    return name.split("-", 1)[1].lower()


def task(id, block, kind, deps=(), hours=0., gpus=1, **params):
    return {"id": id, "block": block, "kind": kind, "pair": PAIR, "deps": list(deps), "hours": hours, "gpus": gpus,
            "params": params}


def max_new(cfg, which, unit):
    value = cfg["lengths"][which]
    return int(value[length_group(unit)] if isinstance(value, dict) else value)


def task_max_new(cfg, which, p):
    """Token cap of a targets / evaluation / curve task: design v11 thinking tasks carry "max_new", which replaces
    the unit's cap; tasks of v3-v10 carry no such key."""
    return int(p["max_new"]) if p.get("max_new") else max_new(cfg, which, p["unit"])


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
        self.first = None     # where the progress of this attempt began (util.attempt_start)
        self.sign = time.time()   # last time the running task reported (read by the stall watch of the worker)
        self.downloading = False  # a model download is running: it has its own stall restart (models.download)

    def report(self, **info):
        self.sign = time.time()
        if getattr(self, "monitor", None) and "done" in info:
            self.monitor.progress(info["done"], info.get("total"), stage=info.get("stage", "sampling"))
        if self.progress is not None:
            try:
                if "done" in info:
                    self.first = attempt_start(self.first, info)
                    info = {**info, "from": self.first}
                write_json(self.progress, {**info, "time": time.time()})
            except OSError:
                pass

    def _on_batch(self, done, total):
        lease = getattr(self, "lease", None)
        if lease is not None and lease.lost:
            raise LeaseLost(f"{lease.task['id']}: lease taken over by another worker; sampling stops")
        self.report(stage="sampling", done=done, total=total)

    def still_mine(self):
        """Raises LeaseLost when another worker took the running task over or has already finished it."""
        lease = getattr(self, "lease", None)
        if lease is not None and (lease.check() or (self.dir(lease.task) / "COMPLETE.json").exists()):
            raise LeaseLost(f"{lease.task['id']}: lease taken over by another worker during the run; results not written")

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

    # Cache positive reads during a worker's scans of thousands of tasks on NFS. A new status command
    # checks from disk, and execution checks its inputs again even if the queue cached an earlier result.
    def report_mode(self):
        """One read-only pass of the analyses: every completion record is read once and the queue is built once."""
        self._scanning = self._report = True
        self._missing = set()
        return self

    def read_all(self):
        """report_mode: every completion record at once, 32 reads at a time (they are on a network disk)."""
        ids = {t["id"] for t in build_queue(self) if t["pair"] == PAIR}
        with ThreadPoolExecutor(32) as pool:
            list(pool.map(self.complete, ids))
        return self

    def done(self, t):
        if self.__dict__.get("_report") and t["pair"] == PAIR:
            return self.complete(t["id"]) is not None
        key = (t["pair"], t["id"])
        cache = self.__dict__.setdefault("_done", set())
        if self.__dict__.get("_scanning") and key in cache:
            return True
        if receipt.read_complete(self.dir(t), t["id"]) is not None:
            cache.add(key)
            return True
        cache.discard(key)
        self.__dict__.get("_complete", {}).pop(t["id"], None)
        return False

    def complete(self, id):
        cache = self.__dict__.setdefault("_complete", {})
        if self.__dict__.get("_scanning") and id in cache:
            return cache[id]
        if self.__dict__.get("_report") and id in self._missing:
            return None
        record = receipt.read_complete(self.runs / PAIR / id, id)
        if record is None:
            if self.__dict__.get("_report"):
                self._missing.add(id)
            cache.pop(id, None)
            return None
        cache[id] = record
        return record

    def runtime(self, *, student=None, teacher=None, gpus=1, lora=None, frozen=None, thinking=False,
                teacher_frozen=None, teacher_routes=None):
        """lora: adapter settings replacing runtime.lora (design v4 capacity arms); frozen: id of a finished train
        task whose adapter (runtime.lora shape) stays frozen under the new adapter. thinking (design v11): prompts
        rendered with enable_thinking=True; not part of the cache key, so it is set on the runtime at every call
        (a task that does not ask for it gets a runtime with thinking off, whatever the task before it used).
        teacher_frozen (design v15): id of a finished train task whose adapter (runtime.lora shape) is attached,
        frozen, to the teacher (the domain teacher); None = the base teacher (every earlier design).
        teacher_routes (design v22): ids of finished train tasks whose adapters the one teacher model carries in turn
        (Runtime.route_teacher picks one before each scoring pass)."""
        key = (student, teacher, gpus, json.dumps(lora, sort_keys=True), frozen) if teacher_frozen is None \
            else (student, teacher, gpus, json.dumps(lora, sort_keys=True), frozen, teacher_frozen)
        if teacher_routes:
            key = (*key, "routes", *sorted(teacher_routes))
        if key not in self._runtime:
            from .runtime import Runtime
            self._runtime.clear()
            self._gc()
            from .models import ensure
            revisions = dict(self.cfg.get("model_revisions") or {})
            for repo in (student, teacher):     # downloads a missing model first (run.sh: OPDGRID_FETCH=1)
                if repo is not None:
                    self.report(stage=f"model {repo}")
                    self.downloading = True
                    try:
                        rev = ensure(repo, revisions.get(repo), log=getattr(self, "log", print))
                    finally:
                        self.downloading = False
                        self.sign = time.time()
                    if rev:
                        revisions[repo] = rev
            # design v9 (another model family): per-model settings; "template_from" renders every prompt of the runtime
            # with one model's chat template (the 32B OLMo teacher and the 7B OLMo student ship different default
            # system lines), "stop_tokens" are extra end-of-turn tokens; the Qwen models have none (unchanged)
            ms = self.cfg.get("model_settings") or {}
            first = student if student is not None else teacher
            template_from = (ms.get(first) or {}).get("template_from")
            stop = sorted({x for m in (student, teacher) if m for x in (ms.get(m) or {}).get("stop_tokens", [])})
            if template_from and template_from != first:
                self.report(stage=f"model {template_from}")
                self.downloading = True
                try:
                    rev = ensure(template_from, revisions.get(template_from), log=getattr(self, "log", print))
                finally:
                    self.downloading = False
                    self.sign = time.time()
                if rev:
                    revisions[template_from] = rev
            models = {"student": student, "teacher": teacher, "revisions": revisions}
            if template_from and template_from != first:
                models["template_from"] = template_from
            if stop:
                models["stop_tokens"] = stop
            for key_ in ("same_vocabulary", "teacher_own_template"):   # design v23 (Gemma 4), set on the teacher
                if teacher and student and (ms.get(teacher) or {}).get(key_):
                    models[key_] = True
            settings = dict(self.cfg["runtime"], lora=lora) if lora else self.cfg["runtime"]
            frozen_state = None if frozen is None else self.frozen_adapter(frozen)
            extra = {} if teacher_frozen is None else {"teacher_frozen": self.frozen_adapter(teacher_frozen)}
            if teacher_routes:
                extra = {"teacher_routes": {x: self.frozen_adapter(x) for x in sorted(teacher_routes)}}
            self._runtime[key] = Runtime(models, settings, adapter_seed=stable_seed(0, "adapter"),
                                         load_student=student is not None, load_teacher=teacher is not None, gpus=gpus,
                                         frozen=frozen_state, **extra)
        self._runtime[key].on_batch = self._on_batch
        self._runtime[key].guard = self.still_mine   # called before an evaluation writes its rows (measure.py)
        self._runtime[key].thinking = bool(thinking)
        return self._runtime[key]

    def frozen_adapter(self, id):
        """{"state", "rank", "alpha"} of the final adapter of finished train task `id` (sha256 checked)."""
        import torch
        done = self.complete(id)
        if done is None:
            raise RuntimeError(f"{id} is not complete")
        if sha256_file(done["adapter"]) != done["adapter_sha256"]:
            raise ValueError(f"{done['adapter']}: sha256 differs from the recorded value")
        base = self.cfg["runtime"]["lora"]
        return {"state": torch.load(done["adapter"], map_location="cpu", weights_only=False)["adapter"],
                "rank": base["rank"], "alpha": base["alpha"]}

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
    if not ctx.__dict__.get("_report"):
        return _build_queue(ctx)
    if ctx.__dict__.get("_report_queue") is None:
        ctx._report_queue = _build_queue(ctx)
    return [{**t, "deps": list(t["deps"]), "params": dict(t["params"])} for t in ctx._report_queue]


def _build_queue(ctx):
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
    out = out + v4_tasks(ctx) + v6_tasks(ctx)
    out = out + v7_tasks(ctx, {t["id"] for t in out})
    out = out + v8_tasks(ctx, {t["id"] for t in out})
    out = out + v9_tasks(ctx, {t["id"] for t in out})
    out = out + v10_tasks(ctx, {t["id"] for t in out})
    # design v12 runs before v11 (v11 is long and v12 needs only finished v3-v5 runs). v11 is built from the same
    # ids as before v12 existed, so its tasks are the same with and without v12; the two share no id.
    have = {t["id"] for t in out}
    v12, v11 = v12_tasks(ctx, have), v11_tasks(ctx, have)
    both = {t["id"] for t in v12} & {t["id"] for t in v11}
    if both:
        raise ValueError(f"v12 and v11 both add {sorted(both)[:3]}")
    # design v13 sits right after v12 and before v11 (as v12, it needs only finished v3-v8 runs and the v12 ids);
    # v11 and v12 are built from the same ids as before v13 existed, so their tasks are unchanged
    v13 = v13_tasks(ctx, have | {t["id"] for t in v12})
    both = {t["id"] for t in v13} & {t["id"] for t in v11}
    if both:
        raise ValueError(f"v13 and v11 both add {sorted(both)[:3]}")
    # design v14 sits right after v13 and before v11 (it needs only the finished grid handoffs); v11-v13 are built
    # from the same ids as before v14 existed, so their tasks are unchanged
    v14 = v14_tasks(ctx, have | {t["id"] for t in v12} | {t["id"] for t in v13})
    both = {t["id"] for t in v14} & {t["id"] for t in v11}
    if both:
        raise ValueError(f"v14 and v11 both add {sorted(both)[:3]}")
    # design v15 sits right after v14 and before v11; v11-v14 are built from the same ids as before v15 existed,
    # so their tasks are unchanged
    v15 = v15_tasks(ctx, have | {t["id"] for t in v12} | {t["id"] for t in v13} | {t["id"] for t in v14})
    both = {t["id"] for t in v15} & {t["id"] for t in v11}
    if both:
        raise ValueError(f"v15 and v11 both add {sorted(both)[:3]}")
    # design v16 sits right after v13 and before v14 (it is small and needs only finished v3-v5 runs). v14, v15 and
    # v11 are built from the same ids as before v16 existed (the v16 ids are not passed to them), so their tasks are
    # unchanged; v16 shares no id with them
    # part E of v16 (confirmation on new seeds) starts from handoffs of the v14 seed setup: its tasks sit with the
    # other v16 tasks and wait for those handoffs through their dependencies (no v14 task moves); `others` is read
    # only to find the tasks it reuses and to refuse a (student, unit, seed) that already has an RLVR or relay run
    v16 = v16_tasks(ctx, have | {t["id"] for t in v12} | {t["id"] for t in v13}, others=out + v12 + v13 + v14 + v15 + v11)
    both = {t["id"] for t in v16} & ({t["id"] for t in v14} | {t["id"] for t in v15} | {t["id"] for t in v11})
    if both:
        raise ValueError(f"v16 and a later block both add {sorted(both)[:3]}")
    out = out + v12 + v13 + v16 + v14 + v15 + v11
    if v16 or (cfg.get("v16") or {}).get("code"):   # the stored evaluations the v16 code analysis reads (no task)
        ids = {t["id"] for t in out}
        for x in v16_code_pairs(cfg):
            for need in (x["rkl"], x["rl"]):
                if need not in ids:
                    raise ValueError(f"v16.code: {need} is not in the queue (the analysis reads finished runs)")
    if cfg.get("v17"):
        from .v17 import experiment
        out.extend(experiment(ctx, out)[0])
    if cfg.get("v18"):
        from .v18_grid import experiment as v18_tasks
        out.extend(v18_tasks(ctx, out))
    if cfg.get("v19"):
        from .v19 import experiment as v19_tasks
        out.extend(v19_tasks(ctx, out))
    if cfg.get("v20"):
        from .v20 import experiment as v20_tasks
        out.extend(v20_tasks(ctx, out))
    if cfg.get("v21"):
        from .v21 import experiment as v21_tasks
        out.extend(v21_tasks(ctx, out))
    if cfg.get("v24"):   # before v22: its result decides what the next experiments are
        from .v24 import experiment as v24_tasks
        out.extend(v24_tasks(ctx, out))
    if cfg.get("v25"):   # supplement of v24
        from .v25 import experiment as v25_tasks
        out.extend(v25_tasks(ctx, out))
    if cfg.get("v22"):
        from .v22 import experiment as v22_tasks
        out.extend(v22_tasks(ctx, out))
    if cfg.get("v23"):
        from .v23 import experiment as v23_tasks
        out.extend(v23_tasks(ctx, out))
    if cfg.get("v26"):
        from .v26 import experiment as v26_tasks
        out.extend(v26_tasks(ctx, out))
    if cfg.get("v27"):
        from .v27 import experiment as v27_tasks
        out.extend(v27_tasks(ctx, out))
    if cfg.get("v28"):
        from .v28 import experiment as v28_tasks
        out.extend(v28_tasks(ctx, out))
    if cfg.get("v29"):
        from .v29 import experiment as v29_tasks
        out.extend(v29_tasks(ctx, out))
    if cfg.get("v30"):
        from .v30 import experiment as v30_tasks
        out.extend(v30_tasks(ctx, out))
    if cfg.get("v31"):
        from .v31 import experiment as v31_tasks
        out.extend(v31_tasks(ctx, out))
    if cfg.get("v32"):
        from .v32 import experiment as v32_tasks
        out.extend(v32_tasks(ctx, out))
    if cfg.get("v33"):
        from .v33 import experiment as v33_tasks
        out.extend(v33_tasks(ctx, out))
    if cfg.get("v34"):
        from .v34 import experiment as v34_tasks
        out.extend(v34_tasks(ctx, out))
    if cfg.get("v35"):
        from .v35 import experiment as v35_tasks
        out.extend(v35_tasks(ctx, out))
    if cfg.get("v36"):
        from .v36 import experiment as v36_tasks
        out.extend(v36_tasks(ctx, out))
    if cfg.get("v37"):
        from .v37 import experiment as v37_tasks
        out.extend(v37_tasks(ctx, out))
    if cfg.get("v38"):
        from .v38 import experiment as v38_tasks
        out.extend(v38_tasks(ctx, out))
    if cfg.get("v39"):
        from .v39 import experiment as v39_tasks
        out.extend(v39_tasks(ctx, out))
    if cfg.get("v40"):
        from .v40 import experiment as v40_tasks
        out.extend(v40_tasks(ctx, out))
    return out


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


# ================================================================ design v6 (docs/DESIGN-v6-budget-replication-2026-12-03.md)
def v6_arms(cfg):
    """Every v6 training run as a dict (block, method, objective, student, teacher, unit, seed, variant, updates,
    rollout_budget or absent). Blocks:
      v6-updates    rl+u128/S/u/s<seed>: GRPO with 128 gradient updates (no response cap), grid seeds
      v6-replicate  opd/S/T/T-def+rkl_sample/u/s<new seed> and rl/S/u/s<new seed> (v3/v4 plans), new seeds
      v6-long       opd/S/T/T-def+rkl_sample+b2048/u/s<seed>, rl+b2048/S/u/s<seed>: 2048 responses"""
    v6 = cfg.get("v6") or {}
    g = cfg["grid"]
    out = []

    def add(block, method, s, t, u, seed, objective=None, variant="", **extra):
        out.append({"block": block, "method": method, "objective": objective, "student": s, "teacher": t, "unit": u,
                    "seed": seed, "variant": variant, **extra})

    A = v6.get("updates")
    if A:
        if A.get("arm", "rl") != "rl":
            raise ValueError("v6.updates.arm: only rl")
        for s in A["students"]:
            for u in g["units"]:
                for seed in A["seeds"]:
                    add("v6-updates", "rl", s, None, u, seed, None, A["variant"], updates=int(A["updates"]),
                        rollout_budget=A.get("rollout_budget"))
    B = v6.get("replicate")
    if B:
        overlap = set(B["seeds"]) & set(g["seeds"])
        if overlap:
            raise ValueError(f"v6.replicate.seeds {sorted(overlap)} are grid seeds (the replication needs new ones)")
        for s in B["students"]:
            teachers = [t for t in g["teachers"] if model_size(t) > model_size(s)]
            for u in g["units"]:
                for seed in B["seeds"]:
                    for arm in B["arms"]:
                        if arm == "rl":
                            add("v6-replicate", "rl", s, None, u, seed)
                        elif arm in OBJECTIVES and arm != "fkl":
                            for t in teachers:
                                add("v6-replicate", "opd", s, t, u, seed, arm)
                        else:
                            raise ValueError(f"v6.replicate.arms: {arm!r}")
    C = v6.get("long")
    if C:
        rl_students = []
        for s, t in C["cells"]:
            if model_size(t) <= model_size(s):
                raise ValueError(f"v6.long.cells: {t} is not larger than {s}")
            for u in g["units"]:
                for seed in C["seeds"]:
                    for arm in C["arms"]:
                        if arm == "rl":
                            continue
                        add("v6-long", "opd", s, t, u, seed, arm, C["variant"], updates=int(C["updates"]),
                            rollout_budget=int(C["rollout_budget"]))
            if "rl" in C["arms"] and s not in rl_students:
                rl_students.append(s)
        for s in rl_students:   # one RL run per student, unit and seed (RL has no teacher)
            for u in g["units"]:
                for seed in C["seeds"]:
                    add("v6-long", "rl", s, None, u, seed, None, C["variant"], updates=int(C["updates"]),
                        rollout_budget=int(C["rollout_budget"]))
    return out


def v6_seed_tasks(ctx):
    """Teacher targets, handoff SFT and start evaluations of the new replication seeds (same plans as the grid)."""
    cfg = ctx.cfg
    B = (cfg.get("v6") or {}).get("replicate")
    if not B:
        return []
    g, E, T, e = cfg["grid"], cfg["eval"], cfg["teacher_targets"], cfg["estimates_hours"]
    ht = g["handoff_teacher"]
    out = []
    for seed in B["seeds"]:
        for u in g["units"]:
            items = cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]
            out.append(task(f"targets/{tag(ht)}/{u}/s{seed}", "v6-setup", "teacher_targets",
                            hours=e["teacher_per_1000_responses"] * items * T["samples"] / 1000 * size_factor(cfg, ht),
                            teacher=ht, unit=u, seed=seed))
        for s in B["students"]:
            h = f"handoff/{tag(s)}/s{seed}"
            out.append(task(h, "v6-setup", "train", deps=[f"targets/{tag(ht)}/{u}/s{seed}" for u in g["units"]],
                            hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32,
                            plan="handoff", student=s, seed=seed, units=g["units"]))
            for u in g["units"]:
                out.append(task(f"start/{tag(s)}/s{seed}/{u}", "v6-setup", "eval", deps=[h],
                                hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                                student=s, adapter=h, unit=u, samples=E["samples"]))
    return out


def v6_run_id(a):
    return v4_arm_id(a["method"], a["student"], a["teacher"], a["unit"], a["seed"], objective=a["objective"],
                     variant=a["variant"])


def v6_tasks(ctx):
    cfg = ctx.cfg
    v6 = cfg.get("v6")
    if not v6:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R = v6["record"]
    factor = float((v6.get("updates") or {}).get("plan_responses_factor", 1.))
    out = v6_seed_tasks(ctx)
    for a in v6_arms(cfg):
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        id = v6_run_id(a)
        h = f"handoff/{tag(s)}/s{seed}"
        opd = a["method"] == "opd"
        if opd:
            updates = a.get("updates") or tr["opd"]["updates"]
            hours = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t)) * updates / 128
        else:
            # planning rule: rl_128 per 512 responses; budget-capped runs by their budget, the uncapped 128-update
            # arm by the responses it is expected to use (plan_responses_factor x 512)
            budget = a["rollout_budget"] if "rollout_budget" in a else tr["rollout_budget"]
            spent = budget / tr["rollout_budget"] if budget else factor
            hours = e["rl_128"] * size_factor(cfg, s) * spent
        extra = {k: a[k] for k in ("objective", "updates") if a.get(k) is not None}
        if "rollout_budget" in a:
            extra["rollout_budget"] = a["rollout_budget"]
        out.append(task(id, a["block"], "train", deps=[h], hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                        plan=a["method"], student=s, teacher=t if opd else None, condition="T-def" if opd else None,
                        unit=u, seed=seed, start=h, snapshot_every=int(R["snapshot_every"]), **extra))
        out.append(task(f"{id}/eval", a["block"], "eval", deps=[id], student=s, adapter=id, unit=u,
                        samples=E["samples"],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))))
        steps = a.get("updates") or tr[a["method"]]["updates"]
        points = 2 + steps // int(R["snapshot_every"])   # start, every kept adapter, final (planning)
        out.append(task(f"{id}/curve", a["block"] + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"])))))
    return out


# ================================================================ design v7 (docs/DESIGN-v7-followup-2026-12-03.md)
V7_OBJECTIVES = ("rkl_sample", "rkl_sample_rew")


def v7_select_id(arm, student, teacher=None):
    """CPU task that picks the learning rate of one arm-cell on the S0 split: v7/select/<arm>/<S>[/<T>]."""
    return f"v7/select/{arm}/{tag(student)}" + (f"/{tag(teacher)}" if teacher else "")


def select_lr(means, prefer=1e-4):
    """The registered rule: the candidate with the highest mean; ties go to `prefer` (1e-4), then to the lower lr.
    means: {lr: mean or None}; None when a candidate has no value (no choice is made then)."""
    if not means or any(v is None for v in means.values()):
        return None
    best = max(means.values())
    tied = [lr for lr, v in means.items() if v == best]
    for lr in tied:
        if math.isclose(lr, prefer, rel_tol=1e-9):
            return lr
    return min(tied)


def v7_arms(cfg):
    """Every v7 training run as a dict (block, method, objective, student, teacher, unit, seed, variant, plus
    rollout_max_new / reward_weight / lr / lr_select). Order = queue order: v7-repair, v7-length (grid seeds
    first), v7-lr-a; the seed-B runs (v7-lr-b) wait on their selection task.
      v7-repair  opd/S/T/T-def+rkl_sample_rew/u/s<seed>          reverse KL + strict reward advantage (w fixed)
      v7-length  opd/S/T/T-def+rkl_sample+lenE/u/s<seed>, rl+lenE/S/u/s<seed>   rollout cap = evaluation cap
      v7-lr-a    opd/S/T/T-def+rkl_sample+lr<v>/u/s<seed>, rl+lr<v>/S/u/s<seed>  seeds A, lr != the existing 1e-4
      v7-lr-b    opd/S/T/T-def+rkl_sample+lrsel/u/s<seed>, rl+lrsel/S/u/s<seed>  seeds B, lr read from the selection"""
    v7 = cfg.get("v7") or {}
    g = cfg["grid"]
    out = []

    def add(block, method, s, t, u, seed, objective=None, variant="", **extra):
        if t is not None and model_size(t) <= model_size(s):
            raise ValueError(f"v7: teacher {t} is not larger than {s}")
        out.append({"block": block, "method": method, "objective": objective if method == "opd" else None,
                    "student": s, "teacher": t if method == "opd" else None, "unit": u, "seed": seed,
                    "variant": variant, **extra})

    R = v7.get("repair")
    if R:
        if R["objective"] not in V7_OBJECTIVES or R["objective"] == "rkl_sample":
            raise ValueError(f"v7.repair.objective: {R['objective']!r}")
        for s, t in R["cells"]:
            for u in g["units"]:
                for seed in R["seeds"]:
                    add("v7-repair", "opd", s, t, u, seed, R["objective"], reward_weight=float(R["reward_weight"]))
    L = v7.get("length")
    if L:
        if L.get("rollout_max_new", "eval") != "eval":
            raise ValueError("v7.length.rollout_max_new: only 'eval' (the unit's evaluation cap)")
        missing = set(L["units"]) - set(g["units"])
        if missing:
            raise ValueError(f"v7.length.units {sorted(missing)} are not grid units")
        groups = [([L["test_cell"]], L["test_seeds"])] + [([c], L["measured_seeds"]) for c in L.get("measured_cells", [])]
        runs = []
        for cells, seeds in groups:
            for s, t in cells:
                for seed in seeds:
                    runs.append((seed not in g["seeds"], s, t, seed))
        seen_rl = set()
        for new, s, t, seed in sorted(runs, key=lambda r: r[0]):   # grid seeds first (stable otherwise)
            for u in L["units"]:
                cap = max_new(cfg, "eval", u)
                for arm in L["arms"]:
                    if arm == "rl":
                        if (s, u, seed) in seen_rl:
                            continue
                        seen_rl.add((s, u, seed))
                        add("v7-length", "rl", s, None, u, seed, None, L["variant"], rollout_max_new=cap)
                    elif arm in V7_OBJECTIVES:
                        add("v7-length", "opd", s, t, u, seed, arm, L["variant"], rollout_max_new=cap)
                    else:
                        raise ValueError(f"v7.length.arms: {arm!r}")
    F = v7.get("lr")
    if F:
        overlap = set(F["seeds_b"]) & (set(g["seeds"]) | set(F["seeds_a"]))
        if overlap:
            raise ValueError(f"v7.lr.seeds_b {sorted(overlap)} are not new seeds")
        existing = float(F["existing"])
        for arm, s, t in F["arm_cells"]:
            method = "rl" if arm == "rl" else "opd"
            for value in F["candidates"]:
                if math.isclose(float(value), existing, rel_tol=1e-9):
                    continue
                for u in g["units"]:
                    for seed in F["seeds_a"]:
                        add("v7-lr-a", method, s, t, u, seed, None if arm == "rl" else arm, f"+lr{value:g}",
                            lr=float(value))
        for arm, s, t in F["arm_cells"]:
            method = "rl" if arm == "rl" else "opd"
            for u in g["units"]:
                for seed in F["seeds_b"]:
                    add("v7-lr-b", method, s, t, u, seed, None if arm == "rl" else arm, F["variant_selected"],
                        lr_select=v7_select_id(arm, s, t))
    return out


def v7_run_id(a):
    return v4_arm_id(a["method"], a["student"], a["teacher"], a["unit"], a["seed"], objective=a["objective"],
                     variant=a["variant"])


def v7_dev_runs(cfg):
    """{select task id: (arm, student, teacher, {lr: [train ids at seeds A, every unit]})}: the runs evaluated on S0.
    The lr equal to `existing` is the finished v3/v4/v5 run (no variant)."""
    F = (cfg.get("v7") or {}).get("lr")
    if not F:
        return {}
    g = cfg["grid"]
    out = {}
    for arm, s, t in F["arm_cells"]:
        method = "rl" if arm == "rl" else "opd"
        by = {}
        for value in F["candidates"]:
            same = math.isclose(float(value), float(F["existing"]), rel_tol=1e-9)
            by[float(value)] = [v4_arm_id(method, s, t, u, seed, objective=None if arm == "rl" else arm,
                                          variant="" if same else f"+lr{value:g}")
                                for u in g["units"] for seed in F["seeds_a"]]
        out[v7_select_id(arm, s, t)] = (arm, s, t, by)
    return out


def dev_items(ctx, unit):
    """Number of S0 dev items of a unit after the v7 exclusion (planning; cached per process)."""
    cache = ctx.__dict__.setdefault("_dev_items", {})
    if unit not in cache:
        try:
            cache[unit] = len(v7_dev_problems(ctx, unit))
        except (RuntimeError, KeyError):
            cache[unit] = ctx.cfg["splits"]["mgsm" if unit.startswith("mgsm-") else "mathcode"]["S0"]
    return cache[unit]


def v7_dev_problems(ctx, unit):
    D = ctx.cfg["v7"]["lr"]["dev"]
    units = [u for u in ctx.cfg["grid"]["units"]]
    return ctx.dataset.dev_problems(unit, exclude_seeds=D["exclude_seeds"], units=units)


def v7_seed_tasks(ctx, have):
    """Targets, handoff SFT and start evaluations for the new seeds v7 needs that no earlier block provides (`have`:
    ids already in the queue). With the registered configs: handoff/0.6b/s<seed B> and its 9 start evaluations."""
    cfg = ctx.cfg
    g, E, T, e = cfg["grid"], cfg["eval"], cfg["teacher_targets"], cfg["estimates_hours"]
    ht = g["handoff_teacher"]
    need = []
    for a in v7_arms(cfg):
        if a["seed"] not in g["seeds"] and (a["student"], a["seed"]) not in need:
            need.append((a["student"], a["seed"]))
    out, made = [], set(have)
    for s, seed in sorted(need, key=lambda x: (x[1], model_size(x[0]))):
        for u in g["units"]:
            id = f"targets/{tag(ht)}/{u}/s{seed}"
            if id not in made:
                items = cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]
                out.append(task(id, "v7-setup", "teacher_targets",
                                hours=e["teacher_per_1000_responses"] * items * T["samples"] / 1000 * size_factor(cfg, ht),
                                teacher=ht, unit=u, seed=seed))
                made.add(id)
        h = f"handoff/{tag(s)}/s{seed}"
        if h in made:
            continue
        out.append(task(h, "v7-setup", "train", deps=[f"targets/{tag(ht)}/{u}/s{seed}" for u in g["units"]],
                        hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32,
                        plan="handoff", student=s, seed=seed, units=g["units"]))
        made.add(h)
        for u in g["units"]:
            out.append(task(f"start/{tag(s)}/s{seed}/{u}", "v7-setup", "eval", deps=[h],
                            hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                            student=s, adapter=h, unit=u, samples=E["samples"]))
    return out


def v7_tasks(ctx, have=()):
    """Design v7 tasks in queue order (after v6): v7-repair, v7-length, v7-lr-a (each with eval and curve),
    v7-lr-dev (S0 evaluations of every seed-A run), v7-lr-select (CPU), v7-setup, v7-lr-b."""
    cfg = ctx.cfg
    v7 = cfg.get("v7")
    if not v7:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R = v7["record"]
    have = set(have)
    arms = v7_arms(cfg)
    out = []

    def run_tasks(a):
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        id = v7_run_id(a)
        h = f"handoff/{tag(s)}/s{seed}"
        opd = a["method"] == "opd"
        factor = a.get("rollout_max_new", cfg["lengths"]["rollout"]) / cfg["lengths"]["rollout"]   # tokens
        if opd:
            hours = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t)) \
                * tr["opd"]["updates"] / 128 * factor
        else:
            hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128 * factor
        extra = {k: a[k] for k in ("objective", "lr", "reward_weight", "rollout_max_new", "lr_select")
                 if a.get(k) is not None}
        deps = [h] + ([a["lr_select"]] if a.get("lr_select") else [])
        block = a["block"]
        res = [task(id, block, "train", deps=deps, hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                    plan=a["method"], student=s, teacher=t if opd else None, condition="T-def" if opd else None,
                    unit=u, seed=seed, start=h, snapshot_every=int(R["snapshot_every"]), **extra),
               task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                    hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))))]
        points = 2 + tr[a["method"]]["updates"] // int(R["snapshot_every"])
        res.append(task(f"{id}/curve", block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"])))))
        return res

    for a in arms:
        if a["block"] != "v7-lr-b":
            out += run_tasks(a)
    F = v7.get("lr")
    if F:
        ids = have | {t["id"] for t in out}
        D = F["dev"]
        for sel, (arm, s, t, by) in v7_dev_runs(cfg).items():
            for value, runs in by.items():
                for run in runs:
                    if run not in ids:
                        raise ValueError(f"v7.lr: {run} (lr {value:g}) is not in the queue (the seed-A control runs "
                                         "come from v3/v4/v5; merge their configs)")
                    u = run.split("/")[-2]
                    out.append(task(f"{run}/dev", "v7-lr-dev", "eval", deps=[run], student=s, adapter=run, unit=u,
                                    split="dev", samples=int(D["samples"]),
                                    hours=eval_hours(cfg, s, u, int(D["samples"]), dev_items(ctx, u))))
        for sel, (arm, s, t, by) in v7_dev_runs(cfg).items():
            out.append(task(sel, "v7-lr-select", "select", deps=[f"{r}/dev" for runs in by.values() for r in runs],
                            hours=0.001, arm=arm, cell=[s, t], metric=F["select_metric"],
                            prefer=float(F["existing"]),
                            dev={f"{v:g}": [f"{r}/dev" for r in runs] for v, runs in by.items()}))
        out += v7_seed_tasks(ctx, have | {t["id"] for t in out})
        for a in arms:
            if a["block"] == "v7-lr-b":
                out += run_tasks(a)
    else:
        out += v7_seed_tasks(ctx, have | {t["id"] for t in out})
    return out


def run_config_select(ctx, t, out):
    """Design v15 tuning: the configuration (responses per prompt, lr) with the highest mean S0 value over its
    selection runs (every seed of the cell); ties go to the grid default, then to the lower lr, then to fewer
    responses per prompt. Reads only finished S0 evaluations (its dependencies)."""
    p = t["params"]
    metric, rows = p["metric"], []
    for c in p["configs"]:
        vals = []
        for id in c["dev"]:
            done = ctx.complete(id)
            if done is None:
                raise RuntimeError(f"{id} is not complete")
            vals.append(100 * done[metric])
        rows.append({"samples": int(c["samples"]), "lr": float(c["lr"]), "value": sum(vals) / len(vals),
                     "n": len(vals)})
    default = p["default"]
    best = max(rows, key=lambda r: (round(r["value"], 9), (r["samples"], r["lr"]) == (default["samples"], default["lr"]),
                                    -r["lr"], -r["samples"]))
    choice = {"samples": best["samples"], "lr": best["lr"]}
    write_json(out / "selection.json", {"configs": rows, "choice": choice})
    return {"choice": choice, "configs": rows, "metric": metric, "method": p["method"], "cell": p["cell"],
            "rule": "highest mean S0 value; ties: the grid default, then the lower lr, then fewer responses per prompt",
            "split": "dev"}


def run_completion(ctx, t, out):
    """Design v15 contamination probe (measured only): the base student (adapter at B = 0) continues the first half
    of each question text (raw tokens, no chat template) greedily for `new_tokens` tokens; per item the length of
    the common prefix of the continuation with the true second half, and whether the first `match_tokens` tokens are
    reproduced exactly. Two item sets: the evaluation set E_u and the U split (training pool) of the unit."""
    p = t["params"]
    runtime = ctx.runtime(student=p["student"])
    runtime.reset_adapter(0)
    tok = runtime.tokenizer
    n_new, n_match = int(p["new_tokens"]), int(p["match_tokens"])
    result = {}
    for split in ("eval", "U"):
        if split == "eval":
            problems = ctx.dataset.eval_problems(p["unit"], limit=p.get("limit"))
        else:
            problems = ctx.dataset.problems(ctx.splits(p["seed"], p["unit"])["U"], p["unit"])
        prompts, truths, ids = [], [], []
        for x in problems:
            text = x.get("question") or x.get("task") or ""
            toks = tok.encode(text, add_special_tokens=False)
            if len(toks) < 2 * n_match:
                continue
            half = len(toks) // 2
            prompts.append(toks[:half])
            truths.append(toks[half:half + n_new])
            ids.append(x["id"])
        outs = runtime.sample(runtime.student, prompts, [0] * len(prompts), max_new=n_new, greedy=True,
                              batch_seqs=ctx.cfg["runtime"]["sample_batch"]) if prompts else []
        rows = []
        for id, truth, o in zip(ids, truths, outs):
            got = o["response_ids"]
            k = 0
            while k < min(len(got), len(truth)) and got[k] == truth[k]:
                k += 1
            rows.append({"id": id, "common_prefix": k, "exact": int(k >= n_match)})
        write_json(out / f"completion-{split}.json", rows)
        result[split] = {"items": len(rows), "exact_rate": sum(r["exact"] for r in rows) / len(rows) if rows else None,
                         "mean_common_prefix": sum(r["common_prefix"] for r in rows) / len(rows) if rows else None}
    return {"completion": True, "unit": p["unit"], "student": p["student"], "new_tokens": n_new,
            "match_tokens": n_match, "splits": result}


def run_select(ctx, t, out):
    """Design v7 learning-rate choice of one arm-cell: mean S0 value of each candidate over its seed-A runs (every
    unit and seed), then select_lr. Reads only finished S0 evaluations (its dependencies)."""
    p = t["params"]
    metric = p["metric"]
    by, n = {}, {}
    for value, ids in p["dev"].items():
        vals = []
        for id in ids:
            c = ctx.complete(id)
            if c is None:
                raise RuntimeError(f"{id} is not complete")
            vals.append(100 * c[metric])
        by[value], n[value] = sum(vals) / len(vals), len(vals)
    chosen = select_lr({float(k): v for k, v in by.items()}, float(p["prefer"]))
    write_json(out / "selection.json", {"by_lr": by, "n": n, "lr": chosen})
    return {"lr": chosen, "by_lr": by, "n": n, "metric": metric, "arm": p["arm"], "cell": p["cell"],
            "rule": "highest mean S0 value; ties: 1e-4, then the lower lr", "split": "dev"}


# ================================================================ design v8 (docs/DESIGN-v8-stage-order-language-2026-12-05.md)
def v8_start_ten(student, seed):
    """Handoff SFT on English-reasoning (T-en) teacher targets for the v8 units (T-def targets elsewhere)."""
    return f"handoff+ten/{tag(student)}/s{seed}"


def v8_control_ids(cfg):
    """The runs each registered v8 test reads, as {role: [(train id, arm dict)]}; arms not in the queue yet are
    added by v8_tasks (block v8-control). Roles: cross (P1: fkl T-def, fkl T-en, rkl_sample T-def, rkl_sample T-en at
    the cross seeds), keep (P2: rl at the keep seeds), ten (P3: rl+ten at the T-en seeds)."""
    V = cfg["v8"]
    T = V["teacher"]
    out = {"cross": [], "keep": [], "ten": []}

    def opd(s, u, seed, cond, objective, block):
        id = f"opd/{tag(s)}/{tag(T)}/{cond}" + (f"+{objective}" if objective else "") + f"/{u}/s{seed}"
        return id, {"block": block, "method": "opd", "objective": objective, "condition": cond, "student": s,
                    "teacher": T, "unit": u, "seed": seed, "start": f"handoff/{tag(s)}/s{seed}"}

    for s in V["students"]:
        for u in V["units"]:
            for seed in V["cross"]["seeds"]:
                for cond, obj in (("T-def", None), ("T-en", None), ("T-def", "rkl_sample"), ("T-en", "rkl_sample")):
                    block = "v8-cross" if (cond, obj) == ("T-en", V["cross"]["objective"]) else "v8-control"
                    out["cross"].append(opd(s, u, seed, cond, obj, block))
            for seed in V["keep"]["seeds"]:
                out["keep"].append((f"rl/{tag(s)}/{u}/s{seed}",
                                    {"block": "v8-control", "method": "rl", "objective": None, "condition": None,
                                     "student": s, "teacher": None, "unit": u, "seed": seed,
                                     "start": f"handoff/{tag(s)}/s{seed}"}))
            for seed in V["ten"]["seeds"]:
                out["ten"].append((f"rl{V['ten']['variant']}/{tag(s)}/{u}/s{seed}",
                                   {"block": "v8-ten", "method": "rl", "objective": None, "condition": None,
                                    "student": s, "teacher": None, "unit": u, "seed": seed,
                                    "start": v8_start_ten(s, seed)}))
    return out


def v8_runs_planned(cfg, have):
    """Training runs v8 adds (in queue order): the new arms (v8-cross, v8-ten) and every control run of a registered
    test that no earlier design provides (v8-control). `have`: ids already in the queue."""
    ids = v8_control_ids(cfg)
    out, seen = [], set(have)
    for role in ("cross", "ten", "keep"):
        for id, a in ids[role]:
            if a["block"] == "v8-control" and id in have:
                continue
            if id in seen:
                continue
            seen.add(id)
            out.append((id, a))
    return out


def v8_setup_tasks(ctx, have, runs):
    """T-en teacher targets of the v8 units, the T-en handoff SFT and its start evaluations at the T-en seeds; and
    any target / handoff / start task a v8 run or test needs that no earlier design provides."""
    cfg = ctx.cfg
    V, g, E, Tt, e = cfg["v8"], cfg["grid"], cfg["eval"], cfg["teacher_targets"], cfg["estimates_hours"]
    ht = g["handoff_teacher"]
    made, out = set(have), []

    def target(u, seed, cond="T-def"):
        id = f"targets/{tag(ht)}/{u}/s{seed}" + ("" if cond == "T-def" else f"/{cond}")
        if id not in made:
            items = cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]
            extra = {} if cond == "T-def" else {"condition": cond}
            out.append(task(id, "v8-setup", "teacher_targets",
                            hours=e["teacher_per_1000_responses"] * items * Tt["samples"] / 1000 * size_factor(cfg, ht),
                            teacher=ht, unit=u, seed=seed, **extra))
            made.add(id)
        return id

    def handoff(s, seed, ten=False):
        id = v8_start_ten(s, seed) if ten else f"handoff/{tag(s)}/s{seed}"
        if id not in made:
            sources = {u: target(u, seed, "T-en" if ten and u in V["units"] else "T-def") for u in g["units"]}
            extra = {"target_tasks": {u: sources[u] for u in V["units"]}} if ten else {}
            out.append(task(id, "v8-setup", "train", deps=[sources[u] for u in g["units"]],
                            hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32,
                            plan="handoff", student=s, seed=seed, units=g["units"], **extra))
            made.add(id)
        return id

    def start(s, seed, u, ten=False):
        h = handoff(s, seed, ten)
        id = (f"start+ten/{tag(s)}/s{seed}/{u}" if ten else f"start/{tag(s)}/s{seed}/{u}")
        if id not in made:
            extra = {"language": True} if ten else {}
            out.append(task(id, "v8-setup", "eval", deps=[h],
                            hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                            student=s, adapter=h, unit=u, samples=E["samples"], **extra))
            made.add(id)

    for s in V["students"]:
        for seed in V["ten"]["seeds"]:
            for u in V["units"]:
                start(s, seed, u, ten=True)
                start(s, seed, u)            # the T-def start of the same seed (stage-1 contrast)
    for id, a in runs:
        if a["start"] not in made:
            handoff(a["student"], a["seed"])
    for s in V["students"]:
        for seed in V["keep"]["seeds"]:
            for u in V["units"]:
                start(s, seed, u)
    return out


def v8_tasks(ctx, have=()):
    """Design v8 tasks in queue order (after v7): v8-setup, then v8-cross, v8-ten and v8-control runs, each with its
    final evaluation (target-language ratio recorded) and held-out curve (adapters every 25 updates)."""
    cfg = ctx.cfg
    V = cfg.get("v8")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R = V["record"]
    have = set(have)
    missing = set(V["units"]) - set(cfg["grid"]["units"])
    if missing:
        raise ValueError(f"v8.units {sorted(missing)} are not grid units")
    runs = v8_runs_planned(cfg, have)
    out = v8_setup_tasks(ctx, have, runs)
    for id, a in runs:
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        opd = a["method"] == "opd"
        if opd:
            hours = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t)) \
                * tr["opd"]["updates"] / 128
        else:
            hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128
        extra = {"objective": a["objective"]} if a.get("objective") else {}
        block = a["block"]
        out.append(task(id, block, "train", deps=[a["start"]], hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                        plan=a["method"], student=s, teacher=t if opd else None,
                        condition=a["condition"] if opd else None, unit=u, seed=seed, start=a["start"],
                        snapshot_every=int(R["snapshot_every"]), **extra))
        out.append(task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                        language=True,
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))))
        points = 2 + tr[a["method"]]["updates"] // int(R["snapshot_every"])
        out.append(task(f"{id}/curve", block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, language=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"])))))
    return out


# ================================================================ design v9 (docs/DESIGN-v9-replication-family-2026-12-08.md)
def v9_runs(cfg):
    """Every v9 training run as a dict (block, method, objective, condition, student, teacher, unit, seed, start,
    variant, language, plus updates / rollout_budget / lr_select / gate). Queue order: olmo, lowres, tenstrong,
    lrseed, sizelang.
      v9-olmo     a second model family (OLMo 3: 7B student, 32B teacher), its own targets / SFT / start, then
                  rl, rl+u128, rkl_sample and fkl (T-def) on every unit and rkl_sample with the T-en teacher (MGSM)
      v9-lowres   RL at seeds 501-531 on two more low-resource MGSM languages (th, sw) from the grid handoff
      v9-strong   RL after a handoff SFT on English-only T-en targets (v8 V3 rerun), gated by the manipulation check
      v9-lr       the v7 seed-B arms (each at the lr picked on S0 in v7) on four new seeds
      v9-size     rkl_sample with the T-en teacher for the 14B student (grid seeds) and at seeds 501-531"""
    V = cfg.get("v9") or {}
    g, tr = cfg["grid"], cfg["train"]
    out = []

    def add(block, method, s, t, u, seed, start, *, objective=None, condition=None, variant="", language=False,
            **extra):
        if t is not None and model_size(t) <= model_size(s):
            raise ValueError(f"v9: teacher {t} is not larger than {s}")
        out.append({"block": block, "method": method, "objective": objective, "condition": condition,
                    "student": s, "teacher": t, "unit": u, "seed": seed, "start": start, "variant": variant,
                    "language": language, **extra})

    O = V.get("olmo")
    if O:
        s, t, S = O["student"], O["teacher"], tag(O["student"])
        U = O["u128"]
        for seed in O["seeds"]:
            h = f"handoff/{S}/s{seed}"
            for u in g["units"]:
                mg = u.startswith("mgsm-")
                add("v9-olmo", "rl", s, None, u, seed, h, language=mg)
                add("v9-olmo", "rl", s, None, u, seed, h, variant=U["variant"], language=mg,
                    updates=int(U["updates"]), rollout_budget=U.get("rollout_budget"))
                add("v9-olmo", "opd", s, t, u, seed, h, objective="rkl_sample", condition="T-def", language=mg)
                if seed in O["fkl_seeds"]:
                    add("v9-olmo", "opd", s, t, u, seed, h, objective="fkl", condition="T-def", language=mg)
                if u in O["ten_units"]:
                    add("v9-olmo", "opd", s, t, u, seed, h, objective="rkl_sample", condition="T-en", language=True)
    L = V.get("lowres")
    if L:
        for s in L["students"]:
            for u in L["units"]:
                for seed in L["seeds"]:
                    add("v9-lowres", "rl", s, None, u, seed, f"handoff/{tag(s)}/s{seed}", language=True)
    T = V.get("tenstrong")
    if T:
        for s in T["students"]:
            for u in T["units"]:
                for seed in T["seeds"]:
                    add("v9-strong", "rl", s, None, u, seed, v9_strong_handoff(s, seed), variant=T["variant"],
                        language=True, gate=V9_GATE)
    F = V.get("lrseed")
    if F:
        lr = cfg["v7"]["lr"]
        overlap = set(F["seeds"]) & (set(g["seeds"]) | set(lr["seeds_a"]) | set(lr["seeds_b"]))
        if overlap:
            raise ValueError(f"v9.lrseed.seeds {sorted(overlap)} are not new seeds")
        for arm, s, t in lr["arm_cells"]:
            method = "rl" if arm == "rl" else "opd"
            for u in g["units"]:
                for seed in F["seeds"]:
                    add("v9-lr", method, s, t if method == "opd" else None, u, seed, f"handoff/{tag(s)}/s{seed}",
                        objective=None if method == "rl" else arm, condition=None if method == "rl" else "T-def",
                        variant=lr["variant_selected"], lr_select=v7_select_id(arm, s, t))
    Z = V.get("sizelang")
    if Z:
        for s in Z["students"]:
            for seed in Z["seeds"]:
                for u in Z["units"]:
                    add("v9-size", "opd", s, Z["teacher"], u, seed, f"handoff/{tag(s)}/s{seed}",
                        objective="rkl_sample", condition="T-en", language=True)
        for s in Z["new_seed_students"]:
            for seed in Z["new_seeds"]:
                for u in Z["units"]:
                    add("v9-size", "opd", s, Z["teacher"], u, seed, f"handoff/{tag(s)}/s{seed}",
                        objective="rkl_sample", condition="T-en", language=True)
    return out


V9_GATE = "v9/gate/tenstrong"


def v9_strong_handoff(student, seed):
    return f"handoff+tenstrong/{tag(student)}/s{seed}"


def v9_run_id(a):
    if a["method"] == "rl":
        return f"rl{a['variant']}/{tag(a['student'])}/{a['unit']}/s{a['seed']}"
    return (f"opd/{tag(a['student'])}/{tag(a['teacher'])}/{a['condition']}+{a['objective']}{a['variant']}"
            f"/{a['unit']}/s{a['seed']}")


def v9_setup_tasks(ctx, have):
    """Targets, handoff SFT, start evaluations and the gate that the v9 runs need and no earlier design provides:
    OLMo targets (32B teacher) and handoff of every OLMo seed; the grid handoff of the new lr seeds; the English-only
    T-en targets, their handoff, starts and the manipulation gate (tenstrong); start evaluations on the new
    low-resource units."""
    cfg = ctx.cfg
    V, g, E, Tt, e = cfg["v9"], cfg["grid"], cfg["eval"], cfg["teacher_targets"], cfg["estimates_hours"]
    made, out = set(have), []

    def items_of(u):
        return cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]

    def target(block, teacher, u, seed, suffix="", **extra):
        id = f"targets/{tag(teacher)}/{u}/s{seed}{suffix}"
        if id not in made:
            samples = int(extra.get("samples") or Tt["samples"])
            out.append(task(id, block, "teacher_targets",
                            hours=e["teacher_per_1000_responses"] * items_of(u) * samples / 1000 * size_factor(cfg, teacher),
                            teacher=teacher, unit=u, seed=seed, **extra))
            made.add(id)
        return id

    def handoff(block, s, seed, id=None, sources=None):
        id = id or f"handoff/{tag(s)}/s{seed}"
        if id not in made:
            ht = g["handoff_teacher"]
            sources = sources or {}
            deps = [sources.get(u) or target(block, ht, u, seed) for u in g["units"]]
            extra = {"target_tasks": dict(sources)} if sources else {}
            out.append(task(id, block, "train", deps=deps,
                            hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32,
                            plan="handoff", student=s, seed=seed, units=g["units"], **extra))
            made.add(id)
        return id

    def start(block, s, seed, u, h, prefix="start", language=False):
        id = f"{prefix}/{tag(s)}/s{seed}/{u}"
        if id not in made:
            extra = {"language": True} if language else {}
            out.append(task(id, block, "eval", deps=[h],
                            hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                            student=s, adapter=h, unit=u, samples=E["samples"], **extra))
            made.add(id)
        return id

    O = V.get("olmo")
    if O:
        for seed in O["seeds"]:
            sources = {u: target("v9-olmo-setup", O["teacher"], u, seed) for u in g["units"]}
            h = handoff("v9-olmo-setup", O["student"], seed, sources=sources)
            for u in g["units"]:
                start("v9-olmo-setup", O["student"], seed, u, h, language=u.startswith("mgsm-"))
    L = V.get("lowres")
    if L:
        for s in L["students"]:
            for seed in L["seeds"]:
                h = f"handoff/{tag(s)}/s{seed}"
                if h not in made:
                    raise ValueError(f"v9.lowres: {h} is not in the queue (the grid handoff of seeds 501-531 comes "
                                     "from designs v6/v7)")
                for u in L["units"]:
                    start("v9-lowres-setup", s, seed, u, h, language=True)
    T = V.get("tenstrong")
    if T:
        pairs = []
        for s in T["students"]:
            for seed in T["seeds"]:
                ht = g["handoff_teacher"]
                sources = {u: target("v9-strong-setup", ht, u, seed, "/T-en-strong", condition="T-en",
                                     samples=int(T["target_samples"]), target_r_max=float(T["target_r_max"]))
                           for u in T["units"]}
                h = handoff("v9-strong-setup", s, seed, v9_strong_handoff(s, seed), sources)
                for u in T["units"]:
                    b = start("v9-strong-setup", s, seed, u, h, prefix="start+tenstrong", language=True)
                    a = f"start/{tag(s)}/s{seed}/{u}"
                    if a not in made:
                        raise ValueError(f"v9.tenstrong: the T-def start {a} is not in the queue")
                    pairs.append([a, b])
        out.append(task(V9_GATE, "v9-strong-gate", "gate", deps=sorted({x for p in pairs for x in p}), hours=0.001,
                        pairs=pairs, threshold_pp=float(T["manipulation_min_pp"]),
                        rule="mean over students x units x seeds of r(start) - r(start+tenstrong) >= threshold; "
                             "else every rl+tenstrong run, its evaluation and curve record skipped"))
        made.add(V9_GATE)
    F = V.get("lrseed")
    if F:
        lr = cfg["v7"]["lr"]
        for s in sorted({c[1] for c in lr["arm_cells"]}, key=model_size):
            for seed in F["seeds"]:
                h = handoff("v9-lr-setup", s, seed)
                for u in g["units"]:
                    start("v9-lr-setup", s, seed, u, h)
    return out


def v9_tasks(ctx, have=()):
    """Design v9 tasks in queue order (after v8): setup (targets, handoff, starts, gate), then every run with its
    final evaluation and held-out curve (adapters every 25 updates; MGSM runs record r)."""
    cfg = ctx.cfg
    V = cfg.get("v9")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R = V["record"]
    have = set(have)
    out = v9_setup_tasks(ctx, have)
    ids = have | {t["id"] for t in out}
    factor = float((V.get("olmo") or {}).get("u128", {}).get("plan_responses_factor", 1.))
    for a in v9_runs(cfg):
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        id = v9_run_id(a)
        if id in ids:
            raise ValueError(f"v9: {id} is already in the queue")
        ids.add(id)
        opd = a["method"] == "opd"
        if a["start"] not in ids:
            raise ValueError(f"v9: start {a['start']} of {id} is not in the queue")
        updates = a.get("updates") or tr[a["method"]]["updates"]
        if opd:
            hours = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t)) * updates / 128
        else:
            spent = factor if a.get("updates") and "rollout_budget" in a and a["rollout_budget"] is None else 1.
            hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128 * spent
        extra = {k: a[k] for k in ("objective", "updates", "lr_select", "gate") if a.get(k) is not None}
        if "rollout_budget" in a:
            extra["rollout_budget"] = a["rollout_budget"]
        deps = [a["start"]] + [a[k] for k in ("lr_select", "gate") if a.get(k)]
        block = a["block"]
        lang = {"language": True} if a["language"] else {}
        out.append(task(id, block, "train", deps=deps, hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                        plan=a["method"], student=s, teacher=t if opd else None,
                        condition=a["condition"] if opd else None, unit=u, seed=seed, start=a["start"],
                        snapshot_every=int(R["snapshot_every"]), **extra))
        out.append(task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))), **lang))
        points = 2 + updates // int(R["snapshot_every"])
        out.append(task(f"{id}/curve", block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"]))), **lang))
    return out


# ================================================================ design v10 (docs/DESIGN-v10-equal-gpu-time-2026-12-14.md)
def v10_runs(cfg):
    """Every v10 training run as a dict. Block v10-gpu: rl+gpu/S/u/s<seed>, RLVR with the plan of rl+u128/S/u/s<seed>
    (same start, items, order, rollout seeds, dynamic sampling, no response cap) and as many updates as fit in the
    training GPU-seconds of opd/S/30B-A3B/T-def+rkl_sample/u/s<seed> (fixed when its plan is built, v10_match)."""
    G = (cfg.get("v10") or {}).get("gpu")
    if not G:
        return []
    src = (cfg.get("v6") or {}).get("updates") or {}
    if src.get("variant") != G["source_variant"]:
        raise ValueError(f"v10.gpu.source_variant {G['source_variant']!r} is not the v6 updates arm")
    if set(G["seeds"]) - set(src.get("seeds") or ()) or set(G["students"]) - set(src.get("students") or ()):
        raise ValueError("v10.gpu: every student and seed needs its v6 rl+u128 run")
    T = G["teacher"]
    out = []
    for s in G["students"]:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v10: teacher {T} is not larger than {s}")
        for u in cfg["grid"]["units"]:
            for seed in G["seeds"]:
                out.append({"block": "v10-gpu", "method": "rl", "objective": None, "condition": None, "student": s,
                            "teacher": None, "unit": u, "seed": seed, "variant": G["variant"],
                            "start": f"handoff/{tag(s)}/s{seed}", "rollout_budget": None,
                            "opd": f"opd/{tag(s)}/{tag(T)}/T-def+rkl_sample/{u}/s{seed}",
                            "rl_source": f"rl{G['source_variant']}/{tag(s)}/{u}/s{seed}"})
    return out


def v10_run_id(a):
    return v4_arm_id(a["method"], a["student"], a["teacher"], a["unit"], a["seed"], variant=a["variant"])


def v10_match(ctx, m):
    """Updates of a v10 rl+gpu run: target = training GPU-seconds of the reverse-KL run (sum of its per-update
    seconds x its GPUs); the first k where the rl+u128 cumulative GPU-seconds reach it, else extended past that
    run's last update at its mean GPU-seconds per update, at most max_updates."""
    def gpu_seconds(id, gpus):
        if ctx.complete(id) is None:
            raise RuntimeError(f"{id} is not complete")
        return [float(r.get("seconds", 0.)) * gpus for r in read_jsonl(ctx.runs / PAIR / id / "updates.jsonl")]
    opd, rl = gpu_seconds(m["opd"], m["opd_gpus"]), gpu_seconds(m["rl"], m["rl_gpus"])
    if not opd or not rl or sum(rl) <= 0:
        raise RuntimeError(f"{m['opd']} / {m['rl']}: no measured update seconds")
    target, total, k = sum(opd), 0., None
    for i, x in enumerate(rl, 1):
        total += x
        if total >= target:
            k = i
            break
    extended = k is None
    if extended:
        k = len(rl) + math.ceil((target - total) / (total / len(rl)))
    capped = k > int(m["max_updates"])
    k = min(k, int(m["max_updates"]))
    return {"opd": m["opd"], "rl": m["rl"], "opd_gpus": m["opd_gpus"], "rl_gpus": m["rl_gpus"],
            "target_gpu_seconds": round(target, 3), "rl_source_updates": len(rl),
            "rl_source_gpu_seconds": round(sum(rl), 3), "updates": int(k), "extended": extended, "capped": capped}


def v10_tasks(ctx, have=()):
    """Design v10 tasks in queue order (after v9): every rl+gpu run with its final evaluation (full E_u) and its
    held-out curve (adapters every 25 updates). A run waits for its reverse-KL run and its rl+u128 run."""
    cfg = ctx.cfg
    V = cfg.get("v10")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R, G = V["record"], V["gpu"]
    ids, out = set(have), []
    for a in v10_runs(cfg):
        s, u, seed = a["student"], a["unit"], a["seed"]
        id = v10_run_id(a)
        if id in ids:
            raise ValueError(f"v10: {id} is already in the queue")
        for need in (a["start"], a["opd"], a["rl_source"]):
            if need not in ids:
                raise ValueError(f"v10: {need} (needed by {id}) is not in the queue")
        ids.add(id)
        match = {"opd": a["opd"], "rl": a["rl_source"], "opd_gpus": gpus_for(cfg, s, G["teacher"]),
                 "rl_gpus": gpus_for(cfg, s), "max_updates": int(G["max_updates"])}
        hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128 * float(G["plan_responses_factor"])
        block = a["block"]
        out.append(task(id, block, "train", deps=[a["start"], a["opd"], a["rl_source"]], hours=hours,
                        gpus=gpus_for(cfg, s), plan="rl", student=s, teacher=None, condition=None, unit=u, seed=seed,
                        start=a["start"], snapshot_every=int(R["snapshot_every"]), rollout_budget=None,
                        match_gpu=match))
        out.append(task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))))
        points = 2 + 128 // int(R["snapshot_every"])
        out.append(task(f"{id}/curve", block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"])))))
    return out


# ================================================================ design v11 (docs/DESIGN-v11-reinforcement-2026-12-15.md)
V11_ARMS = ("rkl_sample", "fkl", "rl")


def v11_think_handoff(student, seed):
    """Handoff SFT on thinking-mode teacher targets of the think units."""
    return f"handoff+think/{tag(student)}/s{seed}"


def v11_think_target(cfg, unit, seed):
    return f"targets/{tag(cfg['v11']['think']['teacher'])}/{unit}/s{seed}/think"


def v11_runs(cfg):
    """Every training run a v11 test reads, as a dict (block, method, objective, condition, student, teacher, unit,
    seed, start, variant, language, plus thinking / rollout_max_new / max_new for the think block and reuse for the
    plain RL runs of the small block, which an earlier design may already have put in the queue). Queue order:
    think, small, family.
      v11-think   thinking on, long responses: rl+think/S/u/s<seed>, opd/S/T/T-def+rkl_sample+think/u/s<seed>,
                  opd/S/T/T-def+fkl+think/u/s<seed> from the handoff+think checkpoint (grid seeds)
      v11-small   the 0.6B student on new seeds: opd/0.6b/T/T-def+rkl_sample/u/s<seed> for every grid teacher and
                  rl/0.6b/u/s<seed>, from the grid handoff of those seeds
      v11-family  Qwen2.5 small students with the Qwen2.5 7B teacher: rl, rkl_sample and fkl (T-def), own targets,
                  handoff SFT and start evaluations (as the v9 OLMo block)"""
    V = cfg.get("v11") or {}
    g = cfg["grid"]
    out = []

    def add(block, arm, s, t, u, seed, start, *, variant="", language=False, **extra):
        if arm not in V11_ARMS:
            raise ValueError(f"v11 {block}: arm {arm!r}")
        opd = arm != "rl"
        if opd and model_size(t) <= model_size(s):
            raise ValueError(f"v11: teacher {t} is not larger than {s}")
        out.append({"block": block, "method": "opd" if opd else "rl", "objective": arm if opd else None,
                    "condition": "T-def" if opd else None, "student": s, "teacher": t if opd else None, "unit": u,
                    "seed": seed, "start": start, "variant": variant, "language": language, **extra})

    K = V.get("think")
    if K:
        missing = set(K["units"]) - set(g["units"])
        if missing:
            raise ValueError(f"v11.think.units {sorted(missing)} are not grid units")
        if not K.get("variant"):
            raise ValueError("v11.think.variant is empty (the thinking runs need their own ids)")
        for s in K["students"]:
            for u in K["units"]:
                for seed in K["seeds"]:
                    for arm in K["arms"]:
                        add("v11-think", arm, s, K["teacher"], u, seed, v11_think_handoff(s, seed),
                            variant=K["variant"], thinking=True, rollout_max_new=int(K["rollout_max_new"]),
                            max_new=int(K["max_new"]))
    Z = V.get("small")
    if Z:
        s = Z["student"]
        for u in g["units"]:
            for seed in Z["seeds"]:
                for arm in Z["arms"]:
                    if arm == "rl":
                        add("v11-small", arm, s, None, u, seed, f"handoff/{tag(s)}/s{seed}", reuse=True)
                    else:
                        for t in Z["teachers"]:
                            add("v11-small", arm, s, t, u, seed, f"handoff/{tag(s)}/s{seed}")
    Q = V.get("family")
    if Q:
        for s in Q["students"]:
            for u in g["units"]:
                for seed in Q["seeds"]:
                    for arm in Q["arms"]:
                        add("v11-family", arm, s, Q["teacher"], u, seed, f"handoff/{tag(s)}/s{seed}",
                            language=u.startswith("mgsm-"))
    return out


def v11_run_id(a):
    return v4_arm_id(a["method"], a["student"], a["teacher"], a["unit"], a["seed"], objective=a["objective"],
                     variant=a["variant"])


def v11_think_controls(cfg):
    """The finished non-thinking runs the think tests K5 / K6 read: {(student, unit, seed): (rkl_sample id, rl id)}."""
    K = (cfg.get("v11") or {}).get("think")
    if not K or not {"rkl_sample", "rl"} <= set(K["arms"]):
        return {}
    return {(s, u, seed): (v4_arm_id("opd", s, K["teacher"], u, seed, objective="rkl_sample"),
                           v4_arm_id("rl", s, None, u, seed))
            for s in K["students"] for u in K["units"] for seed in K["seeds"]}


def v11_setup_tasks(ctx, have):
    """Targets, handoff SFT and start evaluations the v11 runs need and no earlier design provides: thinking-mode
    teacher targets of the think units, their handoff SFT and start evaluations (think); start evaluations of the
    0.6B student that are not in the queue yet (small; its handoff must be); the family teacher's targets of every
    unit, the handoff SFT of each family student and its start evaluations (family)."""
    cfg = ctx.cfg
    V, g, E, Tt, e = cfg["v11"], cfg["grid"], cfg["eval"], cfg["teacher_targets"], cfg["estimates_hours"]
    made, out = set(have), []

    def items_of(u):
        return cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]

    def add(id, block, kind, **kw):
        if id in made:
            raise ValueError(f"v11: {id} is already in the queue")
        out.append(task(id, block, kind, **kw))
        made.add(id)
        return id

    K = V.get("think")
    if K:
        T, cap = K["teacher"], int(K["max_new"])
        think = {"thinking": True, "max_new": cap}
        for id in sorted({x for pair in v11_think_controls(cfg).values() for x in pair}):
            if id not in made:
                raise ValueError(f"v11.think: the non-thinking control {id} is not in the queue (tests K5 / K6 read "
                                 "the v3-v5 runs of the same student, unit and seed)")
        for seed in K["seeds"]:
            sources = {}
            for u in K["units"]:
                factor = cap / max_new(cfg, "targets", u)      # tokens
                sources[u] = add(v11_think_target(cfg, u, seed), "v11-think-setup", "teacher_targets",
                                 hours=e["teacher_per_1000_responses"] * items_of(u) * Tt["samples"] / 1000
                                 * size_factor(cfg, T) * factor, teacher=T, unit=u, seed=seed, **think)
            factor = sum(cap / max_new(cfg, "targets", u) for u in K["units"]) / len(K["units"])
            for s in K["students"]:
                h = add(v11_think_handoff(s, seed), "v11-think-setup", "train", deps=list(sources.values()),
                        hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32 * factor,
                        plan="handoff", student=s, seed=seed, units=list(K["units"]), target_tasks=dict(sources),
                        thinking=True)
                for u in K["units"]:
                    add(f"start+think/{tag(s)}/s{seed}/{u}", "v11-think-setup", "eval", deps=[h],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
                        * cap / max_new(cfg, "eval", u), student=s, adapter=h, unit=u, samples=E["samples"], **think)
    Z = V.get("small")
    if Z:
        s = Z["student"]
        for seed in Z["seeds"]:
            h = f"handoff/{tag(s)}/s{seed}"
            if h not in made:
                raise ValueError(f"v11.small: {h} is not in the queue (the grid handoff of the 0.6B student at seeds "
                                 "501-531 comes from design v7)")
            for u in g["units"]:
                id = f"start/{tag(s)}/s{seed}/{u}"
                if id not in made:
                    add(id, "v11-small-setup", "eval", deps=[h],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                        student=s, adapter=h, unit=u, samples=E["samples"])
    Q = V.get("family")
    if Q:
        T = Q["teacher"]
        for seed in Q["seeds"]:
            sources = {u: add(f"targets/{tag(T)}/{u}/s{seed}", "v11-family-setup", "teacher_targets",
                              hours=e["teacher_per_1000_responses"] * items_of(u) * Tt["samples"] / 1000
                              * size_factor(cfg, T), teacher=T, unit=u, seed=seed) for u in g["units"]}
            for s in Q["students"]:
                h = add(f"handoff/{tag(s)}/s{seed}", "v11-family-setup", "train", deps=list(sources.values()),
                        hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32,
                        plan="handoff", student=s, seed=seed, units=g["units"], target_tasks=dict(sources))
                for u in g["units"]:
                    extra = {"language": True} if u.startswith("mgsm-") else {}
                    add(f"start/{tag(s)}/s{seed}/{u}", "v11-family-setup", "eval", deps=[h],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                        student=s, adapter=h, unit=u, samples=E["samples"], **extra)
    return out


def v11_tasks(ctx, have=()):
    """Design v11 tasks in queue order (after v10): setup (think targets, handoff+think, start+think; family
    targets, handoff, starts), then every run with its final evaluation (full E_u) and held-out curve (adapters
    every 25 updates). A plain RL run of the small block that an earlier design already put in the queue is not
    added again (it is read where it is). Think tasks carry thinking = True; their targets, start, evaluation and
    curve tasks carry max_new, their training runs rollout_max_new."""
    cfg = ctx.cfg
    V = cfg.get("v11")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R = V["record"]
    have = set(have)
    out = v11_setup_tasks(ctx, have)
    ids = have | {t["id"] for t in out}
    for a in v11_runs(cfg):
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        id = v11_run_id(a)
        if id in ids:
            if a.get("reuse") and id in have:
                continue
            raise ValueError(f"v11: {id} is already in the queue")
        if a["start"] not in ids:
            raise ValueError(f"v11: start {a['start']} of {id} is not in the queue")
        ids.add(id)
        opd = a["method"] == "opd"
        factor = a.get("rollout_max_new", cfg["lengths"]["rollout"]) / cfg["lengths"]["rollout"]   # tokens
        if opd:
            hours = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t)) \
                * tr["opd"]["updates"] / 128 * factor
        else:
            hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128 * factor
        extra = {k: a[k] for k in ("objective", "rollout_max_new", "thinking") if a.get(k) is not None}
        ev = {k: a[k] for k in ("thinking", "max_new") if a.get(k) is not None}
        if a["language"]:
            ev["language"] = True
        longer = a["max_new"] / max_new(cfg, "eval", u) if a.get("max_new") else 1.   # tokens
        block = a["block"]
        out.append(task(id, block, "train", deps=[a["start"]], hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                        plan=a["method"], student=s, teacher=t if opd else None,
                        condition=a["condition"] if opd else None, unit=u, seed=seed, start=a["start"],
                        snapshot_every=int(R["snapshot_every"]), **extra))
        out.append(task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))) * longer,
                        **ev))
        points = 2 + tr[a["method"]]["updates"] // int(R["snapshot_every"])
        out.append(task(f"{id}/curve", block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"]))) * longer, **ev))
    return out


# ================================================================ design v12 (docs/DESIGN-v12-relay-2026-12-15.md)
V12_ARMS = ("rkl_sample", "fkl", "rl")


def v12_stage1_id(cfg, arm, student, unit, seed):
    """The finished grid run a relay starts from: rl/S/u/s<seed> (v3), opd/S/T/T-def+rkl_sample/u/s<seed> (v4/v5)
    or opd/S/T/T-def/u/s<seed> (v3 forward KL), T = the relay teacher."""
    T = cfg["v12"]["relay"]["teacher"]
    if arm == "rl":
        return v4_arm_id("rl", student, None, unit, seed)
    if arm == "fkl":
        return f"opd/{tag(student)}/{tag(T)}/T-def/{unit}/s{seed}"
    return v4_arm_id("opd", student, T, unit, seed, objective=arm)


def v12_sequence(first, second):
    return f"{first}>{second}"


def v12_runs(cfg):
    """Every second-stage run of design v12 as a dict (block, method, objective, condition, student, teacher, unit,
    seed, variant, start, first, second, sequence, tail, language). A sequence "A>B" is stage 1 = the finished grid
    run of arm A (its final adapter is the start, not trained again) and stage 2 = arm B with the grid plan:
      rl+after-<A>/S/u/s<seed>                     stage 2 = RLVR
      opd/S/T/T-def+<B>+after-<A>/u/s<seed>        stage 2 = OPD with objective B
    tail: responses after which the stage-2 adapter is also kept and evaluated on the full E_u (the short RLVR
    tail of relay.tail.sequences), else None."""
    R = (cfg.get("v12") or {}).get("relay")
    if not R:
        return []
    g = cfg["grid"]
    T = R["teacher"]
    tail = R.get("tail") or {}
    tails = {v12_sequence(*x) for x in tail.get("sequences", [])}
    seqs = [tuple(x) for x in R["sequences"]]
    if len(set(seqs)) != len(seqs) or tails - {v12_sequence(*x) for x in seqs}:
        raise ValueError("v12.relay: a sequence is listed twice, or a tail sequence is not a sequence")
    out = []
    for s in R["students"]:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v12: teacher {T} is not larger than {s}")
        for u in g["units"]:
            for seed in R["seeds"]:
                for first, second in seqs:
                    if first not in V12_ARMS or second not in V12_ARMS:
                        raise ValueError(f"v12.relay.sequences: {first!r} > {second!r}")
                    opd = second != "rl"
                    name = v12_sequence(first, second)
                    out.append({"block": "v12-relay", "method": "opd" if opd else "rl",
                                "objective": second if opd else None, "condition": "T-def" if opd else None,
                                "student": s, "teacher": T if opd else None, "unit": u, "seed": seed,
                                "variant": f"+after-{first}", "start": v12_stage1_id(cfg, first, s, u, seed),
                                "first": first, "second": second, "sequence": name,
                                "tail": int(tail["responses"]) if name in tails else None,
                                "language": u.startswith("mgsm-")})
    return out


def v12_run_id(a):
    return v4_arm_id(a["method"], a["student"], a["teacher"], a["unit"], a["seed"], objective=a["objective"],
                     variant=a["variant"])


def v12_tail_eval(a):
    """Evaluation task of the kept adapter of a tail sequence (None for the other runs)."""
    return f"{v12_run_id(a)}/eval@{a['tail']}" if a.get("tail") else None


def v12_tasks(ctx, have=()):
    """Design v12 tasks in queue order (after v10, before v11): every second-stage run with its final evaluation
    (full E_u), the evaluation of its kept tail adapter (tail sequences) and its held-out curve (adapters every 25
    updates; update 0 = the stage-1 final adapter). A run waits for its stage-1 run, which must be in the queue
    (designs v3-v5); stage 1 is never trained again. The second stage uses the same U items and order as the first
    and counts them as the next pass (cycle_offset 1), so its rollout seeds differ from the first pass."""
    cfg = ctx.cfg
    V = cfg.get("v12")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R = V["record"]
    ids, out = set(have), []
    for a in v12_runs(cfg):
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        id = v12_run_id(a)
        if id in ids:
            raise ValueError(f"v12: {id} is already in the queue")
        if a["start"] not in ids:
            raise ValueError(f"v12: stage 1 {a['start']} (needed by {id}) is not in the queue")
        ids.add(id)
        opd = a["method"] == "opd"
        if opd:
            hours = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t)) \
                * tr["opd"]["updates"] / 128
        else:
            hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128
        extra = {"objective": a["objective"]} if opd else {}
        if a["tail"]:
            extra["snapshot_responses"] = [a["tail"]]
        ev = {"language": True} if a["language"] else {}
        block = a["block"]
        out.append(task(id, block, "train", deps=[a["start"]], hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                        plan=a["method"], student=s, teacher=t if opd else None,
                        condition=a["condition"] if opd else None, unit=u, seed=seed, start=a["start"],
                        snapshot_every=int(R["snapshot_every"]), cycle_offset=1,
                        relay={"stage": 2, "first": a["first"], "second": a["second"]}, **extra))
        hours_eval = eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
        out.append(task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                        hours=hours_eval, **ev))
        if a["tail"]:
            out.append(task(v12_tail_eval(a), block + "-tail", "eval", deps=[id], student=s, adapter=id,
                            snapshot=str(a["tail"]), unit=u, samples=E["samples"], hours=hours_eval, **ev))
        points = 2 + tr[a["method"]]["updates"] // int(R["snapshot_every"])
        out.append(task(f"{id}/curve", block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"]))), **ev))
    return out


# ================================================================ design v13 (docs/DESIGN-v13-causes-2026-12-16.md)
V13_ARMS = ("rkl_sample", "fkl", "rl")
V13_SOLO = ("v13-teacher", "v13-probe")    # evaluation-only blocks: every task is its own experiment (status)
V13_PROBE_PASSES = ("greedy", "sampled")


def v13_teacher_id(teacher, condition, unit):
    return f"teacher/{tag(teacher)}/{condition}/{unit}"


def v13_teacher_evals(cfg):
    """Teacher-only evaluations of design v13: [{teacher, condition, unit}]. Every grid teacher on every grid unit
    with the prompt it reads during OPD (T-def = the student's prompt), and the T-en teacher on the T-en units with
    the T-en prompt. No training and no seed: the evaluation seeds are the fixed ones of every final evaluation."""
    T = (cfg.get("v13") or {}).get("teacher")
    if not T:
        return []
    g = cfg["grid"]
    out = [{"teacher": t, "condition": "T-def", "unit": u} for t in T["teachers"] for u in g["units"]]
    en = T.get("t_en")
    if en:
        missing = set(en["units"]) - set(g["units"])
        if missing:
            raise ValueError(f"v13.teacher.t_en.units {sorted(missing)} are not grid units")
        out += [{"teacher": en["teacher"], "condition": "T-en", "unit": u} for u in en["units"]]
    return out


def v13_runs(cfg):
    """Every training run of design v13 as a dict (block, method, objective, condition, student, teacher, unit,
    seed, variant, start, language, control, plus reward / rollout_max_new / first, second, sequence). Queue order:
    reward, long, relay.
      v13-reward  rl+lenient/S/u/s<seed>: the v3 RLVR plan with the last-number (lenient) score as the reward
                  (no answer-line requirement); control rl/S/u/s<seed>
      v13-long    rl+len2048/S/u/s<seed>, opd/S/T/T-def+rkl_sample+len2048/u/s<seed>,
                  opd/S/T/T-def+fkl+len2048/u/s<seed>: the grid plan with a rollout cap of 2048 tokens instead of
                  512 (evaluation as the grid); controls = the same ids without +len2048
      v13-relay   the design v12 second-stage runs for one more student (ids, start, cycle and relay params as
                  v12_runs), on the units the pooled tests read"""
    V = cfg.get("v13") or {}
    g = cfg["grid"]
    out = []

    def add(block, arm, s, t, u, seed, start, *, variant, control, **extra):
        if arm not in V13_ARMS:
            raise ValueError(f"v13 {block}: arm {arm!r}")
        opd = arm != "rl"
        if opd and model_size(t) <= model_size(s):
            raise ValueError(f"v13: teacher {t} is not larger than {s}")
        if u not in g["units"]:
            raise ValueError(f"v13 {block}: {u} is not a grid unit")
        out.append({"block": block, "method": "opd" if opd else "rl", "objective": arm if opd else None,
                    "condition": "T-def" if opd else None, "student": s, "teacher": t if opd else None, "unit": u,
                    "seed": seed, "start": start, "variant": variant, "language": u.startswith("mgsm-"),
                    "control": control, **extra})

    W = V.get("reward")
    if W:
        if W["reward"] != "lenient" or not W.get("variant"):
            raise ValueError("v13.reward: reward must be 'lenient' and the variant not empty")
        for s in W["students"]:
            for u in W["units"]:
                for seed in W["seeds"]:
                    add("v13-reward", "rl", s, None, u, seed, f"handoff/{tag(s)}/s{seed}", variant=W["variant"],
                        control=v4_arm_id("rl", s, None, u, seed), reward=W["reward"])
    L = V.get("long")
    if L:
        if not L.get("variant"):
            raise ValueError("v13.long.variant is empty (the long-cap runs need their own ids)")
        cap, T = int(L["rollout_max_new"]), L["teacher"]
        more = L["rl"].get("more") or {}
        if set(more.get("units", [])) - set(L["units"]):
            raise ValueError("v13.long.rl.more.units are not units of v13.long")
        groups = [("rl", L["rl"]["students"], L["rl"]["seeds"])] + \
                 [(arm, L["opd"]["students"], L["opd"]["seeds"]) for arm in (L.get("opd") or {}).get("arms", [])]
        for arm, students, seeds in groups:
            for s in students:
                for u in L["units"]:
                    extra = list(more.get("seeds", [])) if arm == "rl" and u in more.get("units", []) else []
                    for seed in list(seeds) + extra:
                        control = v4_arm_id("rl", s, None, u, seed) if arm == "rl" else \
                            (f"opd/{tag(s)}/{tag(T)}/T-def/{u}/s{seed}" if arm == "fkl"
                             else v4_arm_id("opd", s, T, u, seed, objective=arm))
                        add("v13-long", arm, s, T, u, seed, f"handoff/{tag(s)}/s{seed}", variant=L["variant"],
                            control=control, rollout_max_new=cap)
    R = V.get("relay")
    if R:
        T = R["teacher"]
        seqs = [tuple(x) for x in R["sequences"]]
        if len(set(seqs)) != len(seqs):
            raise ValueError("v13.relay: a sequence is listed twice")
        for s in R["students"]:
            for u in R["units"]:
                for seed in R["seeds"]:
                    for first, second in seqs:
                        if first not in V13_ARMS or second not in V13_ARMS or "fkl" in (first, second):
                            raise ValueError(f"v13.relay.sequences: {first!r} > {second!r}")
                        stage1 = v4_arm_id("rl", s, None, u, seed) if first == "rl" else \
                            v4_arm_id("opd", s, T, u, seed, objective=first)
                        add("v13-relay", second, s, T, u, seed, stage1, variant=f"+after-{first}", control=None,
                            first=first, second=second, sequence=v12_sequence(first, second))
    return out


def v13_run_id(a):
    if a["method"] == "opd" and a["objective"] == "fkl":
        # forward KL keeps the v3 condition name: opd/S/T/T-def+fkl+len2048/u/s<seed>
        return f"opd/{tag(a['student'])}/{tag(a['teacher'])}/T-def+fkl{a['variant']}/{a['unit']}/s{a['seed']}"
    return v4_arm_id(a["method"], a["student"], a["teacher"], a["unit"], a["seed"], objective=a["objective"],
                     variant=a["variant"])


def v13_probes(cfg):
    """Decoding probes of design v13: [{arm, student, unit, seed, adapter, eval, id}]. arm start = the handoff
    checkpoint, fkl / rkl_sample / rl = the finished grid run of that arm (teacher = probe.teacher); eval = the
    stored final evaluation of the same adapter (4 samples per item, temperature 1), id = <eval source>/probe."""
    P = (cfg.get("v13") or {}).get("probe")
    if not P:
        return []
    T = P["teacher"]
    out = []
    for s in P["students"]:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v13.probe: teacher {T} is not larger than {s}")
        for u in cfg["grid"]["units"]:
            for seed in P["seeds"]:
                for arm in P["arms"]:
                    if arm == "start":
                        adapter, ev = f"handoff/{tag(s)}/s{seed}", f"start/{tag(s)}/s{seed}/{u}"
                        id = f"{ev}/probe"
                    elif arm in V13_ARMS:
                        adapter = f"opd/{tag(s)}/{tag(T)}/T-def/{u}/s{seed}" if arm == "fkl" else \
                            v4_arm_id("rl", s, None, u, seed) if arm == "rl" else \
                            v4_arm_id("opd", s, T, u, seed, objective=arm)
                        ev, id = f"{adapter}/eval", f"{adapter}/probe"
                    else:
                        raise ValueError(f"v13.probe.arms: {arm!r}")
                    out.append({"arm": arm, "student": s, "unit": u, "seed": seed, "adapter": adapter, "eval": ev,
                                "id": id})
    return out


def v13_tasks(ctx, have=()):
    """Design v13 tasks in queue order (after v12, before v11): the teacher-only evaluations, the decoding probes of
    finished grid adapters, then every training run with its final evaluation (full E_u, grid caps) and held-out
    curve (adapters every 25 updates). Every run and probe waits only for tasks of earlier designs, which must be
    in the queue; no earlier run is trained again."""
    cfg = ctx.cfg
    V = cfg.get("v13")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R = V["record"]
    ids, out = set(have), []

    def new(id):
        if id in ids:
            raise ValueError(f"v13: {id} is already in the queue")
        ids.add(id)
        return id

    for x in v13_teacher_evals(cfg):
        T, u = x["teacher"], x["unit"]
        out.append(task(new(v13_teacher_id(T, x["condition"], u)), "v13-teacher", "eval", teacher=T, role="teacher",
                        condition=x["condition"], unit=u, samples=E["samples"],
                        hours=eval_hours(cfg, T, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                        **({"language": True} if u.startswith("mgsm-") else {})))
    for x in v13_probes(cfg):
        for need in (x["adapter"], x["eval"]):
            if need not in ids:
                raise ValueError(f"v13.probe: {need} is not in the queue (the probes read finished v3-v5 runs)")
        s, u = x["student"], x["unit"]
        out.append(task(new(x["id"]), "v13-probe", "eval", deps=[x["adapter"]], student=s, adapter=x["adapter"],
                        unit=u, probe=True, samples=1,
                        hours=eval_hours(cfg, s, u, len(V13_PROBE_PASSES),
                                         eval_items(ctx, u, E.get("limit_per_set"))),
                        **({"language": True} if u.startswith("mgsm-") else {})))
    for a in v13_runs(cfg):
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        id = new(v13_run_id(a))
        for need in (a["start"], a["control"]):
            if need is not None and need not in ids:
                raise ValueError(f"v13: {need} (needed by {id}) is not in the queue")
        opd = a["method"] == "opd"
        factor = a.get("rollout_max_new", cfg["lengths"]["rollout"]) / cfg["lengths"]["rollout"]   # tokens
        if opd:
            hours = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, t)) \
                * tr["opd"]["updates"] / 128 * factor
        else:
            hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128 * factor
        extra = {k: a[k] for k in ("objective", "rollout_max_new", "reward") if a.get(k) is not None}
        if extra.get("objective") == "fkl":   # forward KL is the plan default: no key, as the v3 runs
            del extra["objective"]
        if a.get("sequence"):
            extra.update(cycle_offset=1, relay={"stage": 2, "first": a["first"], "second": a["second"]})
        ev = {"language": True} if a["language"] else {}
        block = a["block"]
        out.append(task(id, block, "train", deps=[a["start"]], hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                        plan=a["method"], student=s, teacher=t if opd else None,
                        condition=a["condition"] if opd else None, unit=u, seed=seed, start=a["start"],
                        snapshot_every=int(R["snapshot_every"]), **extra))
        out.append(task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))), **ev))
        points = 2 + tr[a["method"]]["updates"] // int(R["snapshot_every"])
        out.append(task(f"{id}/curve", block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"]))), **ev))
    return out


# ================================================================ design v14 (docs/DESIGN-v14-prescription-2026-12-18.md)
V14_CLASSES = ("low", "high", "math", "code")
V14_SOLO = ("v14-teacher", "v14-temp")    # evaluation-only blocks: every task is its own experiment (status)
V14_FIRST = ("rkl_sample", "rl+gpu")
V14_SECOND = ("rkl_sample", "rl")
V14_BUDGET = ("rkl_sample", "rkl_sample")   # the relay whose stage-2 GPU-seconds the RLVR stage 2 runs stop at


def v14_units(cfg):
    """The v14 units in registered order (low, high, math, code); none may be a grid unit (they are the conditions
    no earlier design trained on) and none may appear twice."""
    U = cfg["v14"]["units"]
    out = [u for c in V14_CLASSES for u in U.get(c, [])]
    if len(set(out)) != len(out):
        raise ValueError("v14.units: a unit is listed twice")
    grid = set(cfg["grid"]["units"])
    if grid & set(out):
        raise ValueError(f"v14.units: {sorted(grid & set(out))} are grid units (v14 uses units no design trained on)")
    return out


def v14_class(cfg, unit):
    return next(c for c in V14_CLASSES if unit in cfg["v14"]["units"].get(c, []))


def v14_teacher_evals(cfg):
    """Teacher-only evaluations of design v14: the v14 teacher on every v14 unit with the student's prompt (T-def,
    the prompt it reads when it scores OPD responses), the final-evaluation seeds, samples and caps."""
    V = cfg.get("v14")
    if not V:
        return []
    out = [{"teacher": V["teacher"], "condition": "T-def", "unit": u} for u in v14_units(cfg)]
    E = V.get("teacher_language")   # addition E: the teacher with the English-reasoning prompt (manipulation check)
    if E:
        out += [{"teacher": V["teacher"], "condition": E["condition"], "unit": u} for u in E["units"]]
    return out


def v14_relay_id(second, student, teacher, unit, seed, first):
    """Stage-2 id of a v14 relay: rl+after-<first>/S/u/s<seed> or opd/S/T/T-def+rkl_sample+after-<first>/u/s<seed>
    (the design v12 pattern; first = rkl_sample or rl+gpu)."""
    if second == "rl":
        return v4_arm_id("rl", student, None, unit, seed, variant=f"+after-{first}")
    return v4_arm_id("opd", student, teacher, unit, seed, objective=second, variant=f"+after-{first}")


def v14_runs(cfg):
    """Every training run of design v14 as a dict (block, arm, method, objective, condition, student, teacher, unit,
    seed, start, language, group, plus gpu_source / first / second / sequence).
    Queue order: rkl, gpu, relay (the OPD-twice relay before the two relays that end with RLVR).
      v14-rkl    opd/S/T/T-def+rkl_sample/u/s<seed>     the v4/v5 reverse-KL plan (teacher = v14.teacher)
      v14-gpu    rl+gpu/S/u/s<seed>                      RLVR (the v6 plan: no response cap, dynamic sampling) that
                                                         stops at the training GPU-seconds of the reverse-KL run of
                                                         the same student, unit and seed (gpu_source; plan key
                                                         gpu_budget, checked after every update)
      v14-relay  stage 2 of the registered sequences, stage 1 = the v14 run of the first arm (its final adapter):
                 opd/S/T/T-def+rkl_sample+after-rkl_sample/u/s<seed> (the grid OPD plan, 512 responses), and
                 rl+after-<first>/S/u/s<seed> (RLVR stopped at the training GPU-seconds of that OPD stage 2)
    group "main" = v14.students x v14.seeds (more_seeds on their classes), "small" = v14.small (the exception)."""
    V = cfg.get("v14")
    if not V:
        return []
    T = V["teacher"]
    units = v14_units(cfg)
    groups = [("main", V["students"], V["seeds"])]
    if V.get("small"):
        groups.append(("small", V["small"]["students"], V["small"]["seeds"]))
    seen = set()
    for _, students, seeds in groups:
        for s in students:
            for seed in seeds:
                if (s, seed) in seen:
                    raise ValueError(f"v14: {s} at seed {seed} is listed in two groups")
                seen.add((s, seed))
            if model_size(T) <= model_size(s):
                raise ValueError(f"v14: teacher {T} is not larger than {s}")
    more = list((V.get("more_seeds") or {}).get("seeds", []))
    more_units = {u for c in (V.get("more_seeds") or {}).get("classes", []) for u in V["units"][c]}
    if set(more) & set(V["seeds"]):
        raise ValueError("v14.more_seeds repeats a v14 seed")
    base = []
    for group, students, seeds in groups:
        for s in students:
            for u in units:
                extra = more if group == "main" and u in more_units else []
                for seed in list(seeds) + extra:
                    base.append((group, s, u, seed))
    out = []

    def add(block, arm, group, s, u, seed, **extra):
        opd = extra.pop("opd_run", False)
        condition = extra.pop("condition", "T-def")
        out.append({"block": block, "arm": arm, "method": "opd" if opd else "rl",
                    "objective": "rkl_sample" if opd else None, "condition": condition if opd else None,
                    "student": s, "teacher": T if opd else None, "unit": u, "seed": seed,
                    "language": u.startswith("mgsm-"), "group": group, **extra})

    G = V["gpu"]
    for group, s, u, seed in base:
        add("v14-rkl", "rkl_sample", group, s, u, seed, opd_run=True, start=f"handoff/{tag(s)}/s{seed}",
            variant="")
    for group, s, u, seed in base:
        add("v14-gpu", "rl+gpu", group, s, u, seed, start=f"handoff/{tag(s)}/s{seed}", variant=G["variant"],
            gpu_source=v4_arm_id("opd", s, T, u, seed, objective="rkl_sample"))
    R = V.get("relay")
    if R:
        seqs = [tuple(x) for x in R["sequences"]]
        if len(set(seqs)) != len(seqs):
            raise ValueError("v14.relay: a sequence is listed twice")
        for first, second in seqs:
            if first not in V14_FIRST or second not in V14_SECOND:
                raise ValueError(f"v14.relay.sequences: {first!r} > {second!r}")
        if any(second == "rl" for _, second in seqs) and V14_BUDGET not in seqs:
            raise ValueError("v14.relay: a stage 2 of RLVR needs the OPD-twice relay (its GPU-time source)")
        seqs.sort(key=lambda x: x != V14_BUDGET)   # the GPU-time source first
        runs = {(a["arm"], a["student"], a["unit"], a["seed"]): a for a in out}
        rel_units = V["units"][R["units"]] if isinstance(R["units"], str) else R["units"]
        for s in R["students"]:
            for u in rel_units:
                for seed in R["seeds"]:
                    for first, second in seqs:
                        stage1 = runs.get((first, s, u, seed))
                        if stage1 is None:
                            raise ValueError(f"v14.relay: no v14 {first} run for {s} {u} s{seed} (stage 1)")
                        extra = {}
                        if second == "rl":
                            extra["gpu_source"] = v14_relay_id(V14_BUDGET[1], s, T, u, seed, V14_BUDGET[0])
                        add("v14-relay", f"{first}>{second}", "main", s, u, seed, opd_run=second != "rl",
                            start=v14_run_id(stage1), variant=f"+after-{first}", first=first, second=second,
                            sequence=f"{first}>{second}", **extra)
    E = V.get("teacher_language")   # addition E: the same reverse-KL OPD with the teacher reasoning in English
    if E:
        if E["condition"] != "T-en":
            raise ValueError("v14.teacher_language.condition: only T-en (the English-reasoning teacher prompt)")
        for s in E["students"]:
            for u in E["units"]:
                if u not in V["units"]["low"] + V["units"]["high"]:
                    raise ValueError(f"v14.teacher_language: {u} is not a v14 MGSM unit")
                for seed in E["seeds"]:
                    if ("rkl_sample", s, u, seed) not in {(a["arm"], a["student"], a["unit"], a["seed"]) for a in out}:
                        raise ValueError(f"v14.teacher_language: no v14 rkl control for {s} {u} s{seed}")
                    add("v14-ten", "rkl_ten", "ten", s, u, seed, opd_run=True, condition=E["condition"],
                        start=f"handoff/{tag(s)}/s{seed}", variant="",
                        control=v4_arm_id("opd", s, T, u, seed, objective="rkl_sample"))
    L = V.get("long")   # addition D: RLVR with the long rollout cap against the grid cap, new pairs on mgsm-bn
    if L:
        if not L.get("variant"):
            raise ValueError("v14.long.variant is empty")
        seen = set()
        for G in L["groups"]:
            for s in G["students"]:
                for seed in G["seeds"]:
                    if (s, seed) in seen:
                        raise ValueError(f"v14.long: {s} at seed {seed} is listed twice")
                    seen.add((s, seed))
                    h = f"handoff/{tag(s)}/s{seed}"
                    add("v14-long", "rl_cap", "long", s, L["unit"], seed, start=h, variant="")
                    add("v14-long", "rl_len", "long", s, L["unit"], seed, start=h, variant=L["variant"],
                        rollout_max_new=int(L["rollout_max_new"]), control=v4_arm_id("rl", s, None, L["unit"], seed))
    return out


def v14_run_id(a):
    if a["block"] == "v14-relay":
        return v14_relay_id(a["second"], a["student"], a["teacher"], a["unit"], a["seed"], a["first"])
    if a["method"] == "opd" and a["condition"] != "T-def":   # addition E: opd/S/T/T-en+rkl_sample/u/s<seed>
        return f"opd/{tag(a['student'])}/{tag(a['teacher'])}/{a['condition']}+{a['objective']}/{a['unit']}/s{a['seed']}"
    return v4_arm_id(a["method"], a["student"], a["teacher"], a["unit"], a["seed"], objective=a["objective"],
                     variant=a["variant"])


def v14_start_evals(cfg):
    """(student, seed, unit) of every start evaluation v14 reads: the handoff checkpoint of each v14 student and
    seed on each unit it trains on (a start that is already in the queue is reused by v14_tasks)."""
    V = cfg.get("v14")
    if not V:
        return []
    out = [(s, seed, u) for s in V["students"] for seed in V["seeds"] for u in v14_units(cfg)]
    M = V.get("more_seeds") or {}
    out += [(s, seed, u) for s in V["students"] for seed in M.get("seeds", []) for c in M.get("classes", [])
            for u in V["units"][c]]
    if V.get("small"):
        out += [(s, seed, u) for s in V["small"]["students"] for seed in V["small"]["seeds"] for u in v14_units(cfg)]
    N = V.get("new_seeds")   # addition A: mgsm-en at the new seeds, the reference of the resource check (D2)
    if N:
        out += [(s, seed, "mgsm-en") for s in V["students"] for seed in N["seeds"] if seed in V["seeds"]]
    L = V.get("long")   # addition D: the start of every long-cap pair (its RLVR drift is measured against it)
    if L:
        out += [(s, seed, L["unit"]) for G in L["groups"] for s in G["students"] for seed in G["seeds"]]
    return out


def v14_seed_tasks(ctx, have):
    """Addition A: the grid preparation at the new seeds of v14.new_seeds (as design v6): 30B-A3B targets on the F
    items of the nine grid units and one handoff SFT per listed student (the grid handoff plan). Seeds already used
    by any earlier design are refused."""
    cfg = ctx.cfg
    N = (cfg.get("v14") or {}).get("new_seeds")
    if not N:
        return []
    g, T, e = cfg["grid"], cfg["teacher_targets"], cfg["estimates_hours"]
    ht = g["handoff_teacher"]
    taken = {int(x.split("/s")[-1]) for x in have if x.startswith("handoff/") and "/s" in x}
    if set(N["seeds"]) & taken:
        raise ValueError(f"v14.new_seeds {sorted(set(N['seeds']) & taken)} have a handoff already (not new seeds)")
    out = []
    for seed in N["seeds"]:
        for u in g["units"]:
            items = cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]
            out.append(task(f"targets/{tag(ht)}/{u}/s{seed}", "v14-seed-setup", "teacher_targets",
                            hours=e["teacher_per_1000_responses"] * items * T["samples"] / 1000 * size_factor(cfg, ht),
                            teacher=ht, unit=u, seed=seed))
        for s in N["students"]:
            out.append(task(f"handoff/{tag(s)}/s{seed}", "v14-seed-setup", "train",
                            deps=[f"targets/{tag(ht)}/{u}/s{seed}" for u in g["units"]],
                            hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32,
                            plan="handoff", student=s, seed=seed, units=g["units"]))
    return out


def v14_temp_probes(cfg):
    """Addition C: [{arm, student, unit, seed, adapter, id, temperatures, t1_probe}] for the temperature probes of
    finished grid adapters (forward KL = opd/S/T/T-def, reverse KL = opd/S/T/T-def+rkl_sample, RLVR = rl/S), id
    <adapter>/temp. With temperature.t1_from_v13_probe, temperature 1 is left out where the design v13 probe sampled
    the same adapter at temperature 1 (t1_probe = that probe's id); elsewhere t1_probe is None."""
    P = (cfg.get("v14") or {}).get("temperature")
    if not P:
        return []
    T, out = P["teacher"], []
    # temperature 1 of an adapter the design v13 probe already sampled (one response per item, temperature 1, entropy
    # of every row) is read from that probe (<adapter>/probe, pass "sampled"), not sampled again
    V13 = (cfg.get("v13") or {}).get("probe") or {}
    seen13 = {(a, s, seed) for a in V13.get("arms", []) for s in V13.get("students", []) for seed in V13.get("seeds", [])
              if V13.get("teacher") == T} if P.get("t1_from_v13_probe") else set()
    for s in P["students"]:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v14.temperature: teacher {T} is not larger than {s}")
        for u in cfg["grid"]["units"]:
            for seed in P["seeds"]:
                for arm, temps in P["arms"].items():
                    if not temps or any(not 0 < float(x) <= 1 for x in temps) or len(set(temps)) != len(temps):
                        raise ValueError(f"v14.temperature.arms.{arm}: temperatures in (0, 1], each once")
                    adapter = {"fkl": f"opd/{tag(s)}/{tag(T)}/T-def/{u}/s{seed}", "rl": v4_arm_id("rl", s, None, u, seed),
                               "rkl_sample": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample")}.get(arm)
                    if adapter is None:
                        raise ValueError(f"v14.temperature.arms: {arm!r}")
                    temps = [float(x) for x in temps]
                    t1 = f"{adapter}/probe" if (arm, s, seed) in seen13 and 1.0 in temps else None
                    if t1:
                        temps = [x for x in temps if x != 1.0]
                    if not temps:
                        raise ValueError(f"v14.temperature.arms.{arm}: no temperature left to sample for {s}")
                    out.append({"arm": arm, "student": s, "unit": u, "seed": seed, "adapter": adapter,
                                "id": f"{adapter}/temp", "temperatures": temps, "t1_probe": t1})
    return out


def v14_gpu_budget(ctx, b):
    """Design v14 GPU-time stop of an RLVR run: target = training GPU-seconds of the finished source run (sum of
    its per-update seconds x its GPUs); the run stops after the first update whose own cumulative GPU-seconds reach
    the target (train.Unit), at most max_updates. Fixed when the plan is built, so a resumed run keeps its target."""
    if ctx.complete(b["source"]) is None:
        raise RuntimeError(f"{b['source']} is not complete")
    secs = [float(r.get("seconds", 0.)) for r in read_jsonl(ctx.runs / PAIR / b["source"] / "updates.jsonl")]
    if not secs or sum(secs) <= 0:
        raise RuntimeError(f"{b['source']}: no measured update seconds")
    return {"source": b["source"], "source_gpus": int(b["source_gpus"]), "gpus": int(b["gpus"]),
            "max_updates": int(b["max_updates"]), "source_updates": len(secs),
            "target_gpu_seconds": round(sum(secs) * int(b["source_gpus"]), 3)}


def v14_tasks(ctx, have=()):
    """Design v14 tasks in queue order (after v13, before v11): the start evaluations of the v14 units (shared
    preparation), the teacher-only evaluations, then every training run with its final evaluation (full E_u) and,
    on the classes of record.curve_classes (main group), its held-out curve (adapters every 25 updates on every run;
    MGSM units record r). A run waits for its start (the grid handoff, which must be in the queue); an RLVR run with a
    GPU-time stop also waits for its source run (rl+gpu: its reverse-KL run; a relay ending with RLVR: the OPD-twice
    stage 2 of the same student, unit and seed)."""
    cfg = ctx.cfg
    V = cfg.get("v14")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    R, G, T = V["record"], V["gpu"], V["teacher"]
    curve_classes = set(R.get("curve_classes") or V14_CLASSES)
    ids, out = set(have), []

    def new(id):
        if id in ids:
            raise ValueError(f"v14: {id} is already in the queue")
        ids.add(id)
        return id

    def lang(u):
        return {"language": True} if u.startswith("mgsm-") else {}

    for t in v14_seed_tasks(ctx, ids):   # addition A: targets and handoffs of the new seeds
        new(t["id"])
        out.append(t)
    for s, seed, u in v14_start_evals(cfg):
        h, id = f"handoff/{tag(s)}/s{seed}", f"start/{tag(s)}/s{seed}/{u}"
        if h not in ids:
            raise ValueError(f"v14: {h} is not in the queue (v14 starts from the finished grid handoffs)")
        if id in ids:   # an earlier design evaluated this handoff on this unit already: the same task, reused
            continue
        out.append(task(new(id), "v14-setup", "eval", deps=[h],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                        student=s, adapter=h, unit=u, samples=E["samples"], **lang(u)))
    for x in v14_teacher_evals(cfg):
        u = x["unit"]
        out.append(task(new(v13_teacher_id(x["teacher"], x["condition"], u)), "v14-teacher", "eval",
                        teacher=x["teacher"], role="teacher", condition=x["condition"], unit=u, samples=E["samples"],
                        hours=eval_hours(cfg, x["teacher"], u, E["samples"],
                                         eval_items(ctx, u, E.get("limit_per_set"))), **lang(u)))
    P = V.get("temperature")
    for x in v14_temp_probes(cfg):   # addition C: finished grid adapters at several temperatures
        s, u = x["student"], x["unit"]
        if x["adapter"] not in ids:
            raise ValueError(f"v14.temperature: {x['adapter']} is not in the queue (the probes read finished grid runs)")
        n = int(P["samples"]) * len(x["temperatures"])
        out.append(task(new(x["id"]), "v14-temp", "eval", deps=[x["adapter"]], student=s, adapter=x["adapter"],
                        unit=u, probe=True, temperatures=x["temperatures"], samples=int(P["samples"]),
                        hours=eval_hours(cfg, s, u, n, eval_items(ctx, u, E.get("limit_per_set"))), **lang(u)))
    opd_hours = lambda s: (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) \
        * tr["opd"]["updates"] / 128  # noqa: E731
    for a in v14_runs(cfg):
        s, t, u, seed = a["student"], a["teacher"], a["unit"], a["seed"]
        id = new(v14_run_id(a))
        opd = a["method"] == "opd"
        deps = [a["start"]] + ([a["gpu_source"]] if a.get("gpu_source") else [])
        for need in deps:
            if need not in ids:
                raise ValueError(f"v14: {need} (needed by {id}) is not in the queue")
        extra = {}
        if opd:
            hours = opd_hours(s)
            extra["objective"] = a["objective"]
        elif a.get("rollout_max_new"):   # addition D: the grid RLVR plan with a longer rollout cap
            hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128 \
                * a["rollout_max_new"] / cfg["lengths"]["rollout"]
            extra["rollout_max_new"] = a["rollout_max_new"]
        elif a.get("gpu_source"):   # stops at the GPU-seconds of an OPD run: plan that run's estimate
            hours = opd_hours(s) * gpus_for(cfg, s, T) / gpus_for(cfg, s)
            extra["rollout_budget"] = None
            extra["gpu_budget"] = {"source": a["gpu_source"], "source_gpus": gpus_for(cfg, s, T),
                                   "gpus": gpus_for(cfg, s), "max_updates": int(G["max_updates"])}
        else:
            hours = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128
        if a.get("sequence"):
            extra.update(cycle_offset=1, relay={"stage": 2, "first": a["first"], "second": a["second"]})
        block = a["block"]
        out.append(task(id, block, "train", deps=deps, hours=hours, gpus=gpus_for(cfg, s, t if opd else None),
                        plan=a["method"], student=s, teacher=t if opd else None,
                        condition=a["condition"] if opd else None, unit=u, seed=seed, start=a["start"],
                        snapshot_every=int(R["snapshot_every"]), **extra))
        out.append(task(f"{id}/eval", block, "eval", deps=[id], student=s, adapter=id, unit=u, samples=E["samples"],
                        hours=eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))),
                        **lang(u)))
        if a["group"] != "main" or v14_class(cfg, u) not in curve_classes:
            continue
        points = 2 + int(tr[a["method"]]["updates"]) // int(R["snapshot_every"])
        out.append(task(f"{id}/curve", block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                        curve=True, samples=int(R["curve_samples"]), limit=int(R["curve_items"]),
                        hours=points * eval_hours(cfg, s, u, int(R["curve_samples"]),
                                                  eval_items(ctx, u, int(R["curve_items"]))), **lang(u)))
    return out


# ================================================================ design v15 (docs/V15-DOMAIN-TEACHER-DESIGN-2026-12-19.md)
V15_CLASSES = ("language", "math", "code")
V15_SOLO = ("v15-teacher",)   # evaluation-only block: the base and the domain teacher on E_u (status)


def v15_units(cfg):
    """The v15 units in registered order (language, math, code); each must be a grid unit (the domain teacher is
    trained and the students are distilled on the grid units, whose base-teacher OPD and RLVR the grid measured)."""
    U = cfg["v15"]["units"]
    out = [u for c in V15_CLASSES for u in U.get(c, [])]
    if len(set(out)) != len(out):
        raise ValueError("v15.units: a unit is listed twice")
    other = set(out) - set(cfg["grid"]["units"])
    if other:
        raise ValueError(f"v15.units: {sorted(other)} are not grid units")
    return out


def v15_class(cfg, unit):
    return next(c for c in V15_CLASSES if unit in cfg["v15"]["units"].get(c, []))


def v15_teacher_rl_id(teacher, unit, seed):
    """rl+teacher/T/u/s<seed>: RLVR of the teacher itself (grid RLVR plan, fresh adapter on the base teacher, the
    student prompt = the T-def prompt the teacher reads when it scores OPD responses)."""
    return f"rl+teacher/{tag(teacher)}/{unit}/s{seed}"


def v15_teacher_eval_id(teacher, unit, seed=None):
    """teacher/T/T-def/u (the base teacher, the design v13 id) or teacher/T+dom/s<seed>/T-def/u (the domain teacher
    of that unit and seed: the base teacher with the adapter of rl+teacher/T/u/s<seed>)."""
    if seed is None:
        return v13_teacher_id(teacher, "T-def", unit)
    return f"teacher/{tag(teacher)}+dom/s{seed}/T-def/{unit}"


V15_ARMS = ("rkl", "rkld", "rlgd", "rlgt")   # base-teacher OPD, domain-teacher OPD, RLVR at its student / total cost


def v15_runs(cfg):
    """Every training run of design v15 as a dict (block, arm, method, objective, student, teacher, unit, seed,
    start, id, plus teacher_adapter / gpu_sources). Queue order: teacher RLVR, base-teacher OPD, domain-teacher
    OPD, RLVR at the domain OPD run's GPU-seconds, RLVR at the domain OPD run's plus the teacher RLVR's GPU-seconds.
      v15-teacher-rl  rl+teacher/T/u/s<seed>                 the teacher trained by RLVR on u (one per unit and seed,
                                                              shared by the students of that seed)
      v15-rkl         opd/S/T/T-def+rkl_sample/u/s<seed>      reverse-KL OPD from the base teacher (v4/v5 plan)
      v15-rkld        opd/S/T/T-def+rkl_sample+dom/u/s<seed>  the same plan with the domain teacher (base teacher plus
                                                              the frozen adapter of rl+teacher/T/u/s<seed>)
      v15-rlgd        rl+gpudom/S/u/s<seed>                   RLVR (v6 plan) stopped at rkld's training GPU-seconds
      v15-rlgt        rl+gputot/S/u/s<seed>                   RLVR stopped at rkld's plus the teacher RLVR's training
                                                              GPU-seconds (the whole cost of the domain teacher is
                                                              charged to every student that uses it)"""
    V = cfg.get("v15")
    if not V:
        return []
    T = V["teacher"]
    units = v15_units(cfg)
    for s in V["students"]:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v15: teacher {T} is not larger than {s}")
    if len(set(V["seeds"])) != len(V["seeds"]):
        raise ValueError("v15.seeds: a seed is listed twice")
    G = V["gpu"]
    out = []
    for u in units:
        for seed in V["seeds"]:
            out.append({"block": "v15-teacher-rl", "arm": "teacher-rl", "method": "rl", "objective": None,
                        "student": T, "teacher": None, "unit": u, "seed": seed, "start": None,
                        "id": v15_teacher_rl_id(T, u, seed), "from_base": True})
    keys = [(s, u, seed) for s in V["students"] for u in units for seed in V["seeds"]]
    for s, u, seed in keys:
        h = f"handoff/{tag(s)}/s{seed}"
        rkl = v4_arm_id("opd", s, T, u, seed, objective="rkl_sample")
        rkld = v4_arm_id("opd", s, T, u, seed, objective="rkl_sample", variant="+dom")
        trl = v15_teacher_rl_id(T, u, seed)
        base = {"student": s, "unit": u, "seed": seed, "start": h}
        out.append(dict(base, block="v15-rkl", arm="rkl", method="opd", objective="rkl_sample", teacher=T, id=rkl))
        out.append(dict(base, block="v15-rkld", arm="rkld", method="opd", objective="rkl_sample", teacher=T, id=rkld,
                        teacher_adapter=trl))
        out.append(dict(base, block="v15-rlgd", arm="rlgd", method="rl", objective=None, teacher=None,
                        id=v4_arm_id("rl", s, None, u, seed, variant="+gpudom"),
                        gpu_sources=[{"source": rkld, "gpus": gpus_for(cfg, s, T)}],
                        max_updates=int(G["max_updates_student"])))
        out.append(dict(base, block="v15-rlgt", arm="rlgt", method="rl", objective=None, teacher=None,
                        id=v4_arm_id("rl", s, None, u, seed, variant="+gputot"),
                        gpu_sources=[{"source": rkld, "gpus": gpus_for(cfg, s, T)},
                                     {"source": trl, "gpus": gpus_for(cfg, T)}],
                        max_updates=int(G["max_updates_total"])))
    order = {b: i for i, b in enumerate(("v15-teacher-rl", "v15-rkl", "v15-rkld", "v15-rlgd", "v15-rlgt"))}
    return sorted(out, key=lambda a: order[a["block"]])   # stable: within a block the listing order above


def v15_seed_tasks(ctx, have):
    """The grid preparation at the v15 seeds (as design v6 and v14 addition A): 30B-A3B targets on the F items of
    the nine grid units and one handoff SFT per v15 student. Seeds with any handoff already are refused."""
    cfg = ctx.cfg
    V = cfg.get("v15") or {}
    if not V:
        return []
    g, T, e = cfg["grid"], cfg["teacher_targets"], cfg["estimates_hours"]
    ht = g["handoff_teacher"]
    taken = {int(x.split("/s")[-1]) for x in have if x.startswith("handoff/") and "/s" in x}
    if set(V["seeds"]) & taken:
        raise ValueError(f"v15.seeds {sorted(set(V['seeds']) & taken)} have a handoff already (not new seeds)")
    out = []
    for seed in V["seeds"]:
        for u in g["units"]:
            items = cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]
            out.append(task(f"targets/{tag(ht)}/{u}/s{seed}", "v15-seed-setup", "teacher_targets",
                            hours=e["teacher_per_1000_responses"] * items * T["samples"] / 1000 * size_factor(cfg, ht),
                            teacher=ht, unit=u, seed=seed))
        for s in V["students"]:
            out.append(task(f"handoff/{tag(s)}/s{seed}", "v15-seed-setup", "train",
                            deps=[f"targets/{tag(ht)}/{u}/s{seed}" for u in g["units"]],
                            hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32,
                            plan="handoff", student=s, seed=seed, units=g["units"]))
    return out


def v15_gpu_budget(ctx, b):
    """Design v15 GPU-time stop of an RLVR run: target = the summed training GPU-seconds of the finished source runs
    (each: sum of its per-update seconds x its GPUs). Fixed when the plan is built, so a resumed run keeps it."""
    parts = []
    for src in b["sources"]:
        if ctx.complete(src["source"]) is None:
            raise RuntimeError(f"{src['source']} is not complete")
        secs = [float(r.get("seconds", 0.)) for r in read_jsonl(ctx.runs / PAIR / src["source"] / "updates.jsonl")]
        if not secs or sum(secs) <= 0:
            raise RuntimeError(f"{src['source']}: no measured update seconds")
        parts.append({"source": src["source"], "gpus": int(src["gpus"]), "updates": len(secs),
                      "gpu_seconds": round(sum(secs) * int(src["gpus"]), 3)})
    return {"source": "+".join(p["source"] for p in parts), "sources": parts, "gpus": int(b["gpus"]),
            "max_updates": int(b["max_updates"]),
            "target_gpu_seconds": round(sum(p["gpu_seconds"] for p in parts), 3)}


def v15_tasks(ctx, have=()):
    """Design v15 tasks in queue order (after v14, before v11): the targets and handoffs of the v15 seeds, the
    start evaluations, the base teacher on the v15 units (the design v13 evaluation when it is in the queue), the
    teacher RLVR runs, the domain teacher on its unit, then every student run with its final evaluation (full E_u;
    MGSM units record r). Adapters are kept every record.snapshot_every updates (no held-out curve is registered)."""
    cfg = ctx.cfg
    V = cfg.get("v15")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    T = V["teacher"]
    ids, out = set(have), []

    def new(id):
        if id in ids:
            raise ValueError(f"v15: {id} is already in the queue")
        ids.add(id)
        return id

    def lang(u):
        return {"language": True} if u.startswith("mgsm-") else {}

    def ev_hours(m, u):
        return eval_hours(cfg, m, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))

    for t in v15_seed_tasks(ctx, ids):
        new(t["id"])
        out.append(t)
    units = v15_units(cfg)
    for s in V["students"]:
        for seed in V["seeds"]:
            for u in units:
                h, id = f"handoff/{tag(s)}/s{seed}", f"start/{tag(s)}/s{seed}/{u}"
                out.append(task(new(id), "v15-setup", "eval", deps=[h], hours=ev_hours(s, u), student=s, adapter=h,
                                unit=u, samples=E["samples"], **lang(u)))
    for u in units:   # the base teacher: reused when design v13 evaluates it already
        id = v15_teacher_eval_id(T, u)
        if id not in ids:
            out.append(task(new(id), "v15-teacher", "eval", teacher=T, role="teacher", condition="T-def", unit=u,
                            samples=E["samples"], hours=ev_hours(T, u), **lang(u)))
    rl_hours = lambda m: e["rl_128"] * size_factor(cfg, m) * tr["rl"]["updates"] / 128  # noqa: E731
    opd_hours = lambda s: (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) \
        * tr["opd"]["updates"] / 128  # noqa: E731
    snap = int(V["record"]["snapshot_every"])
    for a in v15_runs(cfg):
        s, u, seed = a["student"], a["unit"], a["seed"]
        id = new(a["id"])
        if a["block"] == "v15-teacher-rl":
            out.append(task(id, a["block"], "train", hours=rl_hours(T), gpus=gpus_for(cfg, T), plan="rl", student=T,
                            teacher=None, condition=None, unit=u, seed=seed, start=None, from_base=True,
                            snapshot_every=snap))
            out.append(task(new(v15_teacher_eval_id(T, u, seed)), "v15-teacher", "eval", deps=[id], teacher=T,
                            role="teacher", condition="T-def", unit=u, samples=E["samples"], teacher_adapter=id,
                            hours=ev_hours(T, u), **lang(u)))
            continue
        deps = [a["start"]] + ([a["teacher_adapter"]] if a.get("teacher_adapter") else []) \
            + [x["source"] for x in a.get("gpu_sources", [])]
        for need in deps:
            if need not in ids:
                raise ValueError(f"v15: {need} (needed by {id}) is not in the queue")
        opd = a["method"] == "opd"
        extra = {}
        if opd:
            hours = opd_hours(s)
            extra["objective"] = a["objective"]
            if a.get("teacher_adapter"):
                extra["teacher_adapter"] = a["teacher_adapter"]
        else:
            hours = opd_hours(s) * gpus_for(cfg, s, T) / gpus_for(cfg, s) \
                + (rl_hours(T) * gpus_for(cfg, T) / gpus_for(cfg, s) if a["block"] == "v15-rlgt" else 0.)
            extra["rollout_budget"] = None
            extra["gpu_budget"] = {"sources": a["gpu_sources"], "gpus": gpus_for(cfg, s),
                                   "max_updates": a["max_updates"]}
        out.append(task(id, a["block"], "train", deps=deps, hours=hours, gpus=gpus_for(cfg, s, a["teacher"]),
                        plan=a["method"], student=s, teacher=a["teacher"], condition="T-def" if opd else None,
                        unit=u, seed=seed, start=a["start"], snapshot_every=snap, **extra))
        out.append(task(f"{id}/eval", a["block"], "eval", deps=[id], student=s, adapter=id, unit=u,
                        samples=E["samples"], hours=ev_hours(s, u), **lang(u)))
    return out + v15_more_tasks(ctx, ids, new)


# ---------------------------------------------------------------- design v15 additions B-E (REVIEWER-QA section 6)
def v15_decode_evals(cfg):
    """Addition B: [{id, student, unit, seed, adapter, point}] re-evaluations of finished grid end points (start =
    the handoff, fkl = opd/S/T/T-def, rkl = opd/S/T/T-def+rkl_sample, rl) with the recommended decoding; id
    <end point evaluation id>/rec."""
    B = (cfg.get("v15") or {}).get("decoding")
    if not B:
        return []
    T, out = B["teacher"], []
    for s in B["students"]:
        for u in cfg["grid"]["units"]:
            for seed in B["seeds"]:
                for point in B["points"]:
                    adapter = {"start": f"handoff/{tag(s)}/s{seed}", "fkl": f"opd/{tag(s)}/{tag(T)}/T-def/{u}/s{seed}",
                               "rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample"),
                               "rl": v4_arm_id("rl", s, None, u, seed)}[point]
                    base = f"start/{tag(s)}/s{seed}/{u}" if point == "start" else f"{adapter}/eval"
                    out.append({"id": f"{base}/rec", "student": s, "unit": u, "seed": seed, "adapter": adapter,
                                "point": point, "t1": base})
    return out


def v15_new_seed_tasks(ctx, have, seeds, students, block, teacher=None):
    """Targets of `teacher` (default the grid handoff teacher) on the F items of the nine grid units and one handoff
    SFT per student at each new seed (as design v6 / v11 family). Seeds with a handoff already are refused."""
    cfg = ctx.cfg
    g, Tt, e = cfg["grid"], cfg["teacher_targets"], cfg["estimates_hours"]
    ht = teacher or g["handoff_teacher"]
    taken = {(x.split("/")[1], int(x.split("/s")[-1])) for x in have if x.startswith("handoff/") and "/s" in x}
    out = []
    for seed in seeds:
        src = {}
        for u in g["units"]:
            id = f"targets/{tag(ht)}/{u}/s{seed}"
            src[u] = id
            if id in have:
                continue
            items = cfg["splits"]["mgsm" if u.startswith("mgsm-") else "mathcode"]["F"]
            out.append(task(id, block, "teacher_targets",
                            hours=e["teacher_per_1000_responses"] * items * Tt["samples"] / 1000 * size_factor(cfg, ht),
                            teacher=ht, unit=u, seed=seed))
        for s in students:
            if (tag(s), seed) in taken:
                raise ValueError(f"v15: handoff/{tag(s)}/s{seed} exists already (not a new seed)")
            extra = {} if teacher is None else {"target_tasks": dict(src)}
            out.append(task(f"handoff/{tag(s)}/s{seed}", block, "train", deps=list(src.values()),
                            hours=e["sft_32x8"] * size_factor(cfg, s) * cfg["train"]["handoff"]["updates"] / 32,
                            plan="handoff", student=s, seed=seed, units=g["units"], **extra))
    return out


def v15_tune_id(method, s, T, u, seed, samples, lr):
    v = f"+g{int(samples)}lr{float(lr):g}"
    return v4_arm_id(method, s, T, u, seed, objective=None if method == "rl" else "rkl_sample", variant=v)


def v15_more_tasks(ctx, ids, new):
    """Additions B-E of design v15 in queue order: evaluation only first (B recommended decoding, contamination
    probe), then training (setup of the new Qwen3 seeds, D random reward, C tuning: selection then confirmation,
    E other model families, E long budget)."""
    cfg = ctx.cfg
    V = cfg["v15"]
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    out = []

    def lang(u):
        return {"language": True} if u.startswith("mgsm-") else {}

    def ev_hours(m, u, n=None, limit=None):
        return eval_hours(cfg, m, u, n or E["samples"], eval_items(ctx, u, limit or E.get("limit_per_set")))

    def need(id, by):
        if id not in ids:
            raise ValueError(f"v15: {id} (needed by {by}) is not in the queue")

    def opd_h(s, T, responses=512):
        return (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) * responses / 512

    def rl_h(s, responses=512):
        return e["rl_128"] * size_factor(cfg, s) * responses / 512

    def train(id, block, *, method, s, T, u, seed, start, hours, deps=None, eval_extra=None, curve=None, **params):
        new(id)
        deps = [start] + list(deps or [])
        for d in deps:
            need(d, id)
        snap = int(V["record"]["snapshot_every"])
        out.append(task(id, block, "train", deps=deps, hours=hours, gpus=gpus_for(cfg, s, T if method == "opd" else None),
                        plan=method, student=s, teacher=T if method == "opd" else None,
                        condition="T-def" if method == "opd" else None, unit=u, seed=seed, start=start,
                        snapshot_every=snap, **({"objective": "rkl_sample"} if method == "opd" else {}), **params))
        out.append(task(new(f"{id}/eval"), block, "eval", deps=[id], student=s, adapter=id, unit=u,
                        samples=E["samples"], hours=ev_hours(s, u), **lang(u), **(eval_extra or {})))
        if curve:
            points = 2 + int(curve["updates"]) // snap
            out.append(task(new(f"{id}/curve"), block + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                            curve=True, samples=int(curve["samples"]), limit=int(curve["items"]),
                            hours=points * ev_hours(s, u, int(curve["samples"]), int(curve["items"])), **lang(u)))

    # B: recommended decoding (evaluation only, finished grid adapters)
    B = V.get("decoding")
    for x in v15_decode_evals(cfg):
        need(x["adapter"], x["id"])
        need(x["t1"], x["id"])
        out.append(task(new(x["id"]), "v15-decode", "eval", deps=[x["adapter"]], student=x["student"],
                        adapter=x["adapter"], unit=x["unit"], samples=E["samples"], hours=ev_hours(x["student"], x["unit"]),
                        decoding={k: B[k] for k in ("temperature", "top_p", "top_k", "eval_seed")}, **lang(x["unit"])))
    # contamination probe (measured only)
    C0 = V.get("contamination")
    if C0:
        for s in C0["students"]:
            for u in C0["units"]:
                out.append(task(new(f"contam/{tag(s)}/{u}"), "v15-contam", "eval", student=s, unit=u, completion=True,
                                seed=int(C0["split_seed"]), new_tokens=int(C0["new_tokens"]),
                                match_tokens=int(C0["match_tokens"]), hours=0.05 * size_factor(cfg, s)))
    Q = V.get("qwen_seeds")
    if not Q:
        return out
    for t in v15_new_seed_tasks(ctx, ids, Q["seeds"], Q["students"], "v15-q-setup"):
        new(t["id"])
        out.append(t)
    T = Q["teacher"]

    def starts(students, seeds, units, block):
        for s in students:
            for seed in seeds:
                for u in units:
                    id = f"start/{tag(s)}/s{seed}/{u}"
                    if id in ids:
                        continue
                    need(f"handoff/{tag(s)}/s{seed}", id)
                    out.append(task(new(id), block, "eval", deps=[f"handoff/{tag(s)}/s{seed}"], hours=ev_hours(s, u),
                                    student=s, adapter=f"handoff/{tag(s)}/s{seed}", unit=u, samples=E["samples"],
                                    **lang(u)))

    # D: random reward against the strict reward (same plan, same responses)
    D = V.get("reward")
    if D:
        starts(D["students"], D["seeds"], D["units"], "v15-q-setup")
        for s in D["students"]:
            for u in D["units"]:
                for seed in D["seeds"]:
                    h = f"handoff/{tag(s)}/s{seed}"
                    rid = v4_arm_id("rl", s, None, u, seed)
                    if rid not in ids:
                        train(rid, "v15-reward", method="rl", s=s, T=None, u=u, seed=seed, start=h, hours=rl_h(s))
                    train(v4_arm_id("rl", s, None, u, seed, variant="+random"), "v15-reward", method="rl", s=s, T=None,
                          u=u, seed=seed, start=h, hours=rl_h(s), reward="random")
    # C: tuning parity (selection on S0 at the selection seeds, then best and default at the confirmation seeds)
    C = V.get("tuning")
    if C:
        budget = int(C["budget_responses"])
        starts(C["students"], C["confirm_seeds"], C["units"], "v15-q-setup")
        for s in C["students"]:
            for u in C["units"]:
                for method in ("rl", "opd"):
                    configs = []
                    for g in C["samples"]:
                        for lr in C["lr"]:
                            devs = []
                            for seed in C["select_seeds"]:
                                id = v15_tune_id(method, s, T, u, seed, g, lr)
                                h = f"handoff/{tag(s)}/s{seed}"
                                hours = opd_h(s, T, budget) if method == "opd" else rl_h(s, budget)
                                new(id)
                                need(h, id)
                                out.append(task(id, "v15-tune-select", "train", deps=[h], hours=hours,
                                                gpus=gpus_for(cfg, s, T if method == "opd" else None), plan=method,
                                                student=s, teacher=T if method == "opd" else None,
                                                condition="T-def" if method == "opd" else None, unit=u, seed=seed,
                                                start=h, lr=float(lr), rollout_samples=int(g), updates=budget // int(g),
                                                rollout_budget=budget, snapshot_every=int(V["record"]["snapshot_every"]),
                                                **({"objective": "rkl_sample"} if method == "opd" else {})))
                                out.append(task(new(f"{id}/dev"), "v15-tune-select", "eval", deps=[id], student=s,
                                                adapter=id, unit=u, samples=E["samples"], split="dev",
                                                dev_exclude_seeds=[int(x) for x in C["select_seeds"]],
                                                hours=ev_hours(s, u)))
                                devs.append(f"{id}/dev")
                            configs.append({"samples": int(g), "lr": float(lr), "dev": devs})
                    sel = f"v15/select/{method}/{tag(s)}/{u}"
                    out.append(task(new(sel), "v15-tune-select", "select", deps=[d for c in configs for d in c["dev"]],
                                    hours=0.001, configs=configs, method=method, cell=f"{tag(s)}/{u}",
                                    metric=C["metric"], default={"samples": int(tr[method]["samples"]),
                                                                 "lr": float(tr["lr"])}))
                    for seed in C["confirm_seeds"]:
                        h = f"handoff/{tag(s)}/s{seed}"
                        best = v4_arm_id(method, s, T, u, seed, objective=None if method == "rl" else "rkl_sample",
                                         variant="+best")
                        train(best, "v15-tune", method=method, s=s, T=T, u=u, seed=seed, start=h, deps=[sel],
                              hours=opd_h(s, T, budget) if method == "opd" else rl_h(s, budget),
                              config_select=sel, budget_responses=budget, rollout_budget=budget)
                        default = v4_arm_id(method, s, T, u, seed, objective=None if method == "rl" else "rkl_sample")
                        if default not in ids:
                            train(default, "v15-tune", method=method, s=s, T=T, u=u, seed=seed, start=h,
                                  hours=opd_h(s, T) if method == "opd" else rl_h(s))
    # E: other model families (own targets and handoffs at new seeds), reverse-KL OPD and RLVR at its GPU-seconds
    F = V.get("family")
    if F:
        for pair in F["pairs"]:
            S, TT = pair["student"], pair["teacher"]
            for t in v15_new_seed_tasks(ctx, ids, F["seeds"], [S], "v15-family-setup", teacher=TT):
                new(t["id"])
                out.append(t)
            starts([S], F["seeds"], F["units"], "v15-family-setup")
            for u in F["units"]:
                for seed in F["seeds"]:
                    h = f"handoff/{tag(S)}/s{seed}"
                    rkl = v4_arm_id("opd", S, TT, u, seed, objective="rkl_sample")
                    train(rkl, "v15-family", method="opd", s=S, T=TT, u=u, seed=seed, start=h, hours=opd_h(S, TT))
                    train(v4_arm_id("rl", S, None, u, seed, variant="+gpu"), "v15-family", method="rl", s=S, T=None, u=u,
                          seed=seed, start=h, deps=[rkl], hours=opd_h(S, TT) * gpus_for(cfg, S, TT) / gpus_for(cfg, S),
                          rollout_budget=None, gpu_budget={"source": rkl, "source_gpus": gpus_for(cfg, S, TT),
                                                           "gpus": gpus_for(cfg, S), "max_updates": int(F["max_updates"])})
    # E: long budget with held-out curves (r and answer line at every kept adapter)
    L = V.get("budget")
    if L:
        starts(L["students"], L["seeds"], L["units"], "v15-q-setup")
        n = int(L["responses"])
        for s in L["students"]:
            for u in L["units"]:
                for seed in L["seeds"]:
                    h = f"handoff/{tag(s)}/s{seed}"
                    curve = {"updates": n // int(tr["opd"]["samples"]), "samples": L["curve_samples"],
                             "items": L["curve_items"]}
                    train(v4_arm_id("opd", s, T, u, seed, objective="rkl_sample", variant=L["variant"]), "v15-long",
                          method="opd", s=s, T=T, u=u, seed=seed, start=h, hours=opd_h(s, T, n), curve=curve,
                          updates=n // int(tr["opd"]["samples"]), rollout_budget=n)
                    train(v4_arm_id("rl", s, None, u, seed, variant=L["variant"]), "v15-long", method="rl", s=s, T=None,
                          u=u, seed=seed, start=h, hours=rl_h(s, n), curve=dict(curve, updates=n // int(tr["rl"]["samples"])),
                          updates=n // int(tr["rl"]["samples"]), rollout_budget=n)
    return out


# ================================================================ design v16 (configs/prereg-v16.json)
V16_SOLO = ("v16-evallong",)   # evaluation-only block: every task is its own experiment (status)
V16_POINTS = ("start", "fkl", "rkl", "rl")


def script_language_unit(unit):
    """True for an MGSM unit whose target-language ratio r is the script rule of tasks.langid (share of
    question-script characters; ru, zh, ja, th, bn), which needs no language-identifier model."""
    from .util import NON_LATIN
    return unit.startswith("mgsm-") and unit.split("-", 1)[1] in NON_LATIN


def v16_point_ids(student, teacher, unit, seed):
    """{point: (adapter task, stored grid evaluation)} of the grid end points of one student, unit and seed: start =
    the handoff, fkl = opd/S/T/T-def, rkl = opd/S/T/T-def+rkl_sample, rl = rl/S."""
    s, T = tag(student), tag(teacher)
    fkl = f"opd/{s}/{T}/T-def/{unit}/s{seed}"
    rkl = v4_arm_id("opd", student, teacher, unit, seed, objective="rkl_sample")
    rl = v4_arm_id("rl", student, None, unit, seed)
    return {"start": (f"handoff/{s}/s{seed}", f"start/{s}/s{seed}/{unit}"), "fkl": (fkl, f"{fkl}/eval"),
            "rkl": (rkl, f"{rkl}/eval"), "rl": (rl, f"{rl}/eval")}


def v16_runs(cfg):
    """Block v16-lang: [{block, method, student, teacher, unit, seed, start, variant, reward, control, rkl, id,
    language}]. rl+lang/S/u/s<seed> = the grid RLVR plan with reward "strict+lang"; control = the finished grid RLVR
    run rl/S/u/s<seed>, rkl = the finished grid reverse-KL OPD run with the v16 teacher (neither is trained again)."""
    V = cfg.get("v16") or {}
    W = V.get("language_reward")
    if not W:
        return []
    from .tasks.langid import MATCH_THRESHOLD
    if W["reward"] != "strict+lang" or not W.get("variant"):
        raise ValueError("v16.language_reward: reward must be 'strict+lang' and the variant not empty")
    if float(W["min_r"]) != MATCH_THRESHOLD:
        raise ValueError(f"v16.language_reward.min_r must be {MATCH_THRESHOLD} (the match threshold of the "
                         "language measure the evaluation uses)")
    T, out = V["teacher"], []
    for s in W["students"]:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v16: teacher {T} is not larger than {s}")
        for u in W["units"]:
            if u not in cfg["grid"]["units"]:
                raise ValueError(f"v16.language_reward: {u} is not a grid unit")
            if not script_language_unit(u):
                raise ValueError(f"v16.language_reward: r of {u} is not the script rule (it would need a "
                                 "language-identifier model at training time)")
            for seed in W["seeds"]:
                pts = v16_point_ids(s, T, u, seed)
                out.append({"block": "v16-lang", "method": "rl", "objective": None, "student": s, "teacher": None,
                            "unit": u, "seed": seed, "start": pts["start"][0], "variant": W["variant"],
                            "reward": W["reward"], "control": pts["rl"][0], "rkl": pts["rkl"][0], "language": True,
                            "id": v4_arm_id("rl", s, None, u, seed, variant=W["variant"])})
    return out


def v16_long_evals(cfg):
    """Block v16-evallong: [{id, point, student, unit, seed, adapter, base, max_new}], one evaluation per finished
    grid end point with the token limit eval_limit.max_new instead of the unit's grid limit; id = <stored grid
    evaluation id>/max<N>, base = that stored evaluation (the same adapter at the grid limit)."""
    V = cfg.get("v16") or {}
    B = V.get("eval_limit")
    if not B:
        return []
    T, cap, out = V["teacher"], int(B["max_new"]), []
    for s in B["students"]:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v16: teacher {T} is not larger than {s}")
        for u in B["units"]:
            if u not in cfg["grid"]["units"]:
                raise ValueError(f"v16.eval_limit: {u} is not a grid unit")
            if cap <= max_new(cfg, "eval", u):
                raise ValueError(f"v16.eval_limit.max_new {cap} is not above the grid evaluation limit of {u} "
                                 f"({max_new(cfg, 'eval', u)})")
            for seed in B["seeds"]:
                pts = v16_point_ids(s, T, u, seed)
                for point in B["points"]:
                    if point not in V16_POINTS:
                        raise ValueError(f"v16.eval_limit.points: {point!r}")
                    adapter, base = pts[point]
                    out.append({"id": f"{base}/max{cap}", "point": point, "student": s, "unit": u, "seed": seed,
                                "adapter": adapter, "base": base, "max_new": cap})
    return out


def v16_code_pairs(cfg):
    """Part C (no task): [{key: (student tag, unit, seed), group, student, unit, seed, rkl, rl}], the stored final
    evaluations of reverse-KL OPD (v16 teacher) and of RLVR the code-property analysis compares. group "grid": RLVR =
    rl/S/u/s<seed>; group "v14": RLVR = rl+gpu/S/u/s<seed> (rl_variant of the group)."""
    V = cfg.get("v16") or {}
    C = V.get("code")
    if not C:
        return []
    T, out, seen = V["teacher"], [], set()
    for group in ("grid", "v14"):
        G = C.get(group)
        if not G:
            continue
        for s in G["students"]:
            if model_size(T) <= model_size(s):
                raise ValueError(f"v16.code: teacher {T} is not larger than {s}")
            for u in G["units"]:
                if domain_of(u) != "code":
                    raise ValueError(f"v16.code.{group}.units: {u} is not a code unit")
                for seed in G["seeds"]:
                    key = (tag(s), u, seed)
                    if key in seen:
                        raise ValueError(f"v16.code: {key} is listed twice")
                    seen.add(key)
                    out.append({"key": key, "group": group, "student": s, "unit": u, "seed": seed,
                                "rkl": v4_arm_id("opd", s, T, u, seed, objective="rkl_sample") + "/eval",
                                "rl": v4_arm_id("rl", s, None, u, seed, variant=G.get("rl_variant") or "") + "/eval"})
    return out


V16_ORDER_ARMS = ("loss", "teacher", "sft", "usft", "len-sft", "len-rkl")


def v16_usft_id(student, unit, seed):
    """The second SFT stage on one unit's targets only: handoff+sft2-<language>/S/s<seed> (MGSM units)."""
    return f"handoff+sft2-{unit.split('-', 1)[1]}/{tag(student)}/s{seed}"


def v16_sft2_id(student, seed):
    return f"handoff+sft2/{tag(student)}/s{seed}"


def v16_order_runs(cfg):
    """Part D (blocks v16-order-*): RLVR started from another checkpoint than the handoff, as a list of dicts {arm,
    block, id, method, objective, variant, student, teacher, unit, seed, start (adapter task), start_eval, first,
    responses, cycle_offset, curve, language}. The RLVR stage is the design v12 second-stage plan (grid RLVR plan, 512
    responses, the same U items counted as the next pass, new optimizer) unless stated:
      loss     rl+after-fkl/S/u/s<seed>              from the finished forward-KL OPD run (v16 teacher)
      teacher  rl+after-rkl_sample-<t>/S/u/s<seed>   from the finished reverse-KL OPD run with teacher t (order.teacher)
      sft      rl+after-sft2/S/u/s<seed>             from handoff+sft2/S/s<seed> (the second SFT stage, v16_sft2_runs)
      usft     rl+after-sft2u/S/u/s<seed>            from handoff+sft2-<language>/S/s<seed> (the second SFT stage on
                                                     the targets of unit u only, v16_usft_runs)
      len-sft  rl+r<N>/S/u/s<seed>                   the grid RLVR plan from the handoff with N responses
      len-rkl  rl+r<N>+after-rkl_sample/S/u/s<seed>  the second-stage plan from the finished reverse-KL OPD run (v16
                                                     teacher) with N responses
    start_eval = the full-E_u evaluation of the start checkpoint (r of the start)."""
    V = cfg.get("v16") or {}
    D = V.get("order")
    if not D:
        return []
    T, out = V["teacher"], []
    T2 = (D.get("teacher") or {}).get("teacher")
    L = D.get("length") or {}
    sft = D.get("more_sft") or {}

    def add(arm, block, s, u, seed, variant, start, start_eval, first, responses=None, cycle_offset=1, curve=False):
        out.append({"arm": arm, "block": block, "method": "rl", "objective": None, "teacher": None, "student": s,
                    "unit": u, "seed": seed, "variant": variant, "start": start, "start_eval": start_eval,
                    "first": first, "responses": responses, "cycle_offset": cycle_offset, "curve": curve,
                    "language": u.startswith("mgsm-"), "id": v4_arm_id("rl", s, None, u, seed, variant=variant)})
    for s in D["students"]:
        for t in (T, T2):
            if t and model_size(t) <= model_size(s):
                raise ValueError(f"v16.order: teacher {t} is not larger than {s}")
        for u in D["units"]:
            if u not in cfg["grid"]["units"]:
                raise ValueError(f"v16.order: {u} is not a grid unit")
            for seed in D["seeds"]:
                pts = v16_point_ids(s, T, u, seed)
                if D.get("loss"):
                    add("loss", "v16-order-loss", s, u, seed, "+after-fkl", pts["fkl"][0], pts["fkl"][1], "fkl")
                if T2:
                    rkl2 = v4_arm_id("opd", s, T2, u, seed, objective="rkl_sample")
                    add("teacher", "v16-order-teacher", s, u, seed, f"+after-rkl_sample-{tag(T2)}", rkl2,
                        f"{rkl2}/eval", f"rkl_sample-{tag(T2)}")
                if sft:
                    add("sft", "v16-order-sft", s, u, seed, "+after-sft2", v16_sft2_id(s, seed),
                        f"start+sft2/{tag(s)}/s{seed}/{u}", "sft2")
                if D.get("unit_sft") is not None:
                    hu = v16_usft_id(s, u, seed)
                    add("usft", "v16-order-usft", s, u, seed, "+after-sft2u", hu,
                        f"{hu.replace('handoff+', 'start+', 1)}/{u}", "sft2u")
    for s in L.get("students") or []:
        if s not in D["students"]:
            raise ValueError(f"v16.order.length: {s} is not an order student")
        for u in L["units"]:
            if u not in D["units"]:
                raise ValueError(f"v16.order.length: {u} is not an order unit")
            for seed in D["seeds"]:
                pts = v16_point_ids(s, T, u, seed)
                n, v = int(L["responses"]), L["variant"]
                add("len-sft", "v16-order-length", s, u, seed, v, pts["start"][0], pts["start"][1], None,
                    responses=n, cycle_offset=0, curve=True)
                add("len-rkl", "v16-order-length", s, u, seed, f"{v}+after-rkl_sample", pts["rkl"][0], pts["rkl"][1],
                    "rkl_sample", responses=n, curve=True)
    return out


def v16_sft2_runs(cfg):
    """Part D-c: the second SFT stage, one per student and seed: [{id, student, seed, start (the handoff), updates,
    evals: {unit: start evaluation id}}]. handoff+sft2/S/s<seed> starts from the handoff adapter and continues the
    handoff's target sequence (same targets, same order) with a new optimizer for more_sft.updates optimizer updates
    of the handoff batch."""
    V = cfg.get("v16") or {}
    D = V.get("order") or {}
    M = D.get("more_sft")
    if not M:
        return []
    return [{"id": v16_sft2_id(s, seed), "student": s, "seed": seed, "start": f"handoff/{tag(s)}/s{seed}",
             "updates": int(M["updates"]),
             "evals": {u: f"start+sft2/{tag(s)}/s{seed}/{u}" for u in D["units"]}}
            for s in D["students"] for seed in D["seeds"]]


def v16_usft_runs(cfg):
    """Part D-e: the second SFT stage on the question-language unit only, one per student, unit and seed: [{id,
    student, unit, seed, start (the handoff), updates, evals: {unit: start evaluation id}}]. The plan of the mixed
    second stage (v16_sft2_runs: handoff settings, new optimizer, the same number of optimizer updates) with one
    change: the targets are the handoff teacher's verified targets of that unit alone (targets/<teacher>/<unit>/
    s<seed>, the handoff's own source), in the handoff's order for the unit from its first target, cycled."""
    V = cfg.get("v16") or {}
    D = V.get("order") or {}
    if D.get("unit_sft") is None:
        return []
    if not D.get("more_sft"):
        raise ValueError("v16.order.unit_sft needs order.more_sft (it has the same number of updates)")
    out = []
    for s in D["students"]:
        for u in D["units"]:
            if not u.startswith("mgsm-"):
                raise ValueError(f"v16.order.unit_sft: {u} is not an MGSM unit")
            for seed in D["seeds"]:
                id = v16_usft_id(s, u, seed)
                out.append({"id": id, "student": s, "unit": u, "seed": seed, "start": f"handoff/{tag(s)}/s{seed}",
                            "updates": int(D["more_sft"]["updates"]),
                            "evals": {u: f"{id.replace('handoff+', 'start+', 1)}/{u}"}})
    return out


def v16_order_controls(cfg):
    """Part D controls, never trained by v16: per (student, unit, seed) of the order arms the finished grid RLVR run
    with the handoff's start evaluation (d after SFT) and the design v12 / v13 relay run rl+after-rkl_sample with the
    evaluation of its start, the reverse-KL OPD run of the v16 teacher (d after rkl)."""
    V = cfg.get("v16") or {}
    D = V.get("order")
    if not D:
        return []
    out = []
    for s in D["students"]:
        for u in D["units"]:
            for seed in D["seeds"]:
                pts = v16_point_ids(s, V["teacher"], u, seed)
                relay = v4_arm_id("rl", s, None, u, seed, variant="+after-rkl_sample")
                out.append({"key": (tag(s), u, seed), "student": s, "unit": u, "seed": seed,
                            "sft": {"run": pts["rl"][0], "eval": pts["rl"][1], "start": pts["start"][0],
                                    "start_eval": pts["start"][1]},
                            "rkl": {"run": relay, "eval": f"{relay}/eval", "start": pts["rkl"][0],
                                    "start_eval": pts["rkl"][1]}})
    return out


def v16_confirm_plan(cfg, others):
    """Part E (blocks v16-confirm-*), the registered confirmation of the order contrast on seeds no RLVR or relay
    result exists for. Per cell (student, unit, seed) the grid plans (512 responses) from the handoff of that seed,
    which another design's seed setup trains (never a new handoff):
      start   start/S/s<seed>/u                                  the handoff on E_u
      rl      rl/S/u/s<seed>                                     grid RLVR plan
      rkl     opd/S/T/T-def+rkl_sample/u/s<seed>                 grid reverse-KL OPD plan (T = the v16 teacher)
      rkl>rl  rl+after-rkl_sample/S/u/s<seed>                    design v12 second stage (RLVR) after rkl
      rl>rkl  opd/S/T/T-def+rkl_sample+after-rl/u/s<seed>        design v12 second stage (OPD) after rl
    others: every task of the queue outside these blocks. A needed task that already exists there is reused when its
    parameters are identical and is an error when they differ. A cell must have no other RLVR run and no relay stage
    in the queue, except ids whose first part is listed in confirm.known_prior (stated in the registration); such a
    run makes a cell of confirm.students an error and leaves a cell of confirm.optional out with its reason.
    Returns {"cells": [...], "excluded": [{student, unit, seed, reason}], "reused": [ids], "new": [tasks params]}."""
    V = cfg.get("v16") or {}
    C = V.get("confirm")
    if not C:
        return {"cells": [], "excluded": [], "reused": []}
    T, E, snap = V["teacher"], cfg["eval"], int(V["record"]["snapshot_every"])
    by = {t["id"]: t for t in others}
    prior = {}
    for t in others:
        p = t["params"]
        if t["kind"] == "train" and (p.get("plan") == "rl" or p.get("relay")):
            prior.setdefault((p["student"], p["unit"], p["seed"]), []).append(t["id"])
    known = tuple(C.get("known_prior") or ())
    cells, excluded, reused = [], [], []
    groups = [(s, C["seeds"], False) for s in C["students"]] + \
             [(o["student"], o["seeds"], True) for o in C.get("optional") or []]
    for s, seeds, optional in groups:
        if model_size(T) <= model_size(s):
            raise ValueError(f"v16.confirm: teacher {T} is not larger than {s}")
        for u in C["units"]:
            if u not in cfg["grid"]["units"]:
                raise ValueError(f"v16.confirm: {u} is not a grid unit")
            for seed in seeds:
                h = f"handoff/{tag(s)}/s{seed}"
                rl = v4_arm_id("rl", s, None, u, seed)
                rkl = v4_arm_id("opd", s, T, u, seed, objective="rkl_sample")
                rkl_rl = v4_arm_id("rl", s, None, u, seed, variant="+after-rkl_sample")
                rl_rkl = v4_arm_id("opd", s, T, u, seed, objective="rkl_sample", variant="+after-rl")
                common = {"student": s, "unit": u, "seed": seed, "snapshot_every": snap}
                want = {
                    f"start/{tag(s)}/s{seed}/{u}": {"student": s, "adapter": h, "unit": u, "samples": E["samples"],
                                                    **({"language": True} if u.startswith("mgsm-") else {})},
                    rl: {"plan": "rl", "teacher": None, "condition": None, "start": h, **common},
                    rkl: {"plan": "opd", "teacher": T, "condition": "T-def", "start": h, "objective": "rkl_sample",
                          **common},
                    rkl_rl: {"plan": "rl", "teacher": None, "condition": None, "start": rkl, "cycle_offset": 1,
                             "relay": {"stage": 2, "first": "rkl_sample", "second": "rl"}, **common},
                    rl_rkl: {"plan": "opd", "teacher": T, "condition": "T-def", "start": rl, "objective": "rkl_sample",
                             "cycle_offset": 1, "relay": {"stage": 2, "first": "rl", "second": "rkl_sample"},
                             **common}}
                why = None
                if h not in by:
                    why = f"{h} is not in the queue (no handoff at this seed)"
                other = [x for x in prior.get((s, u, seed), []) if x not in want and x.split("/")[0] not in known]
                same = [x for x in prior.get((s, u, seed), []) if x in want and by[x]["params"] != want[x]]
                if why is None and (other or same):
                    why = (f"an RLVR or relay run is already in the queue for ({tag(s)}, {u}, s{seed}): "
                           f"{', '.join(sorted(other + same))}")
                if why is None:
                    differ = [x for x in want if x in by and by[x]["params"] != want[x]]
                    if differ:
                        why = f"{differ[0]} exists with other parameters"
                if why:
                    if not optional:
                        raise ValueError(f"v16.confirm: {why}")
                    excluded.append({"student": s, "unit": u, "seed": seed, "reason": why})
                    continue
                here = [x for x in want if x in by]
                for x in here:
                    if by[x]["kind"] == "train" and f"{x}/eval" not in by:
                        raise ValueError(f"v16.confirm: {x} is reused but has no final evaluation in the queue")
                reused += here
                cells.append({"key": (tag(s), u, seed), "student": s, "unit": u, "seed": seed, "handoff": h,
                              "start_eval": f"start/{tag(s)}/s{seed}/{u}", "rl": rl, "rkl": rkl, "rkl>rl": rkl_rl,
                              "rl>rkl": rl_rkl, "want": want, "reused": here,
                              "prior_known": [x for x in prior.get((s, u, seed), []) if x not in want]})
    return {"cells": cells, "excluded": excluded, "reused": reused}


def v16_tasks(ctx, have=(), others=()):
    """Design v16 tasks in queue order (after v13, before v14): RLVR with the language-checking reward and its final
    evaluation (full E_u, grid limits; adapters kept every record.snapshot_every updates, no held-out curve), then
    the long-limit evaluations of finished grid end points, then part D (order): RLVR after forward-KL OPD, after
    reverse-KL OPD with another teacher, the second SFT stage with its start evaluations and RLVR after it, and the
    long RLVR runs with their held-out curves. Every task waits only for a finished task of designs v3-v5 or for a
    v16 task; no earlier run is trained again."""
    cfg = ctx.cfg
    V = cfg.get("v16")
    if not V:
        return []
    e, E, tr = cfg["estimates_hours"], cfg["eval"], cfg["train"]
    ids, out = set(have), []

    def new(id):
        if id in ids:
            raise ValueError(f"v16: {id} is already in the queue")
        ids.add(id)
        return id

    def ev_hours(s, u):
        return eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))

    snap = int(V["record"]["snapshot_every"])
    for a in v16_runs(cfg):
        s, u, seed = a["student"], a["unit"], a["seed"]
        id = new(a["id"])
        for need in (a["start"], a["control"], f"{a['control']}/eval", a["rkl"], f"{a['rkl']}/eval"):
            if need not in ids:
                raise ValueError(f"v16: {need} (needed by {id}) is not in the queue")
        out.append(task(id, a["block"], "train", deps=[a["start"]],
                        hours=e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128, gpus=gpus_for(cfg, s),
                        plan="rl", student=s, teacher=None, condition=None, unit=u, seed=seed, start=a["start"],
                        snapshot_every=snap, reward=a["reward"]))
        out.append(task(new(f"{id}/eval"), a["block"], "eval", deps=[id], student=s, adapter=id, unit=u,
                        samples=E["samples"], hours=ev_hours(s, u), language=True))
    for x in v16_long_evals(cfg):
        s, u = x["student"], x["unit"]
        for need in (x["adapter"], x["base"]):
            if need not in ids:
                raise ValueError(f"v16.eval_limit: {need} is not in the queue (the evaluations read finished grid runs)")
        out.append(task(new(x["id"]), "v16-evallong", "eval", deps=[x["adapter"]], student=s, adapter=x["adapter"],
                        unit=u, samples=E["samples"], max_new=x["max_new"],
                        hours=ev_hours(s, u) * x["max_new"] / max_new(cfg, "eval", u),   # tokens: an upper bound
                        **({"language": True} if u.startswith("mgsm-") else {})))
    # part D: what protects the reasoning language when RLVR follows another stage
    D = V.get("order")
    if not D:
        return out + v16_confirm_tasks(ctx, ids, others)

    def lang(u):
        return {"language": True} if u.startswith("mgsm-") else {}
    for c in v16_order_controls(cfg):   # the controls are finished runs of designs v3-v5, v12 and v13
        for part in ("sft", "rkl"):
            for need in c[part].values():
                if need not in ids:
                    raise ValueError(f"v16.order: the control {need} is not in the queue (designs v3-v5, v12, v13)")
    h = tr["handoff"]
    for x in v16_sft2_runs(cfg):
        s, seed = x["student"], x["seed"]
        if x["start"] not in ids:
            raise ValueError(f"v16.order: {x['start']} (needed by {x['id']}) is not in the queue")
        targets = [f"targets/{tag(cfg['grid']['handoff_teacher'])}/{u}/s{seed}" for u in cfg["grid"]["units"]]
        out.append(task(new(x["id"]), "v16-order-sft-setup", "train", deps=[x["start"]] + targets,
                        hours=e["sft_32x8"] * size_factor(cfg, s) * x["updates"] / 32, gpus=gpus_for(cfg, s),
                        plan="handoff", student=s, seed=seed, units=cfg["grid"]["units"], start=x["start"],
                        sft_stage=2, updates=x["updates"], snapshot_every=snap))
        for u, id in x["evals"].items():
            out.append(task(new(id), "v16-order-sft-setup", "eval", deps=[x["id"]], hours=ev_hours(s, u), student=s,
                            adapter=x["id"], unit=u, samples=E["samples"], **lang(u)))
    for x in v16_usft_runs(cfg):   # D-e: the same stage on the targets of one unit
        s, seed, u = x["student"], x["seed"], x["unit"]
        target = f"targets/{tag(cfg['grid']['handoff_teacher'])}/{u}/s{seed}"
        for need in (x["start"], target):
            if need not in ids:
                raise ValueError(f"v16.order: {need} (needed by {x['id']}) is not in the queue")
        out.append(task(new(x["id"]), "v16-order-usft-setup", "train", deps=[x["start"], target],
                        hours=e["sft_32x8"] * size_factor(cfg, s) * x["updates"] / 32, gpus=gpus_for(cfg, s),
                        plan="handoff", student=s, seed=seed, units=[u], start=x["start"], sft_stage=2,
                        updates=x["updates"], sequence_offset=0, snapshot_every=snap))
        out.append(task(new(x["evals"][u]), "v16-order-usft-setup", "eval", deps=[x["id"]], hours=ev_hours(s, u),
                        student=s, adapter=x["id"], unit=u, samples=E["samples"], **lang(u)))
    L = D.get("length") or {}
    for a in v16_order_runs(cfg):
        s, u, seed = a["student"], a["unit"], a["seed"]
        id = new(a["id"])
        for need in (a["start"], a["start_eval"]):
            if need not in ids:
                raise ValueError(f"v16.order: {need} (needed by {id}) is not in the queue")
        n = a["responses"] or tr["rollout_budget"]
        extra = {}
        if a["cycle_offset"]:   # the design v12 second stage: next pass over the same items, new optimizer
            extra.update(cycle_offset=a["cycle_offset"], relay={"stage": 2, "first": a["first"], "second": "rl"})
        if a["responses"]:
            extra.update(updates=n // int(tr["rl"]["samples"]), rollout_budget=n)
        out.append(task(id, a["block"], "train", deps=[a["start"]],
                        hours=e["rl_128"] * size_factor(cfg, s) * n / 512, gpus=gpus_for(cfg, s), plan="rl",
                        student=s, teacher=None, condition=None, unit=u, seed=seed, start=a["start"],
                        snapshot_every=snap, **extra))
        out.append(task(new(f"{id}/eval"), a["block"], "eval", deps=[id], student=s, adapter=id, unit=u,
                        samples=E["samples"], hours=ev_hours(s, u), **lang(u)))
        if a["curve"]:
            points = 2 + (n // int(tr["rl"]["samples"])) // snap
            items = eval_items(ctx, u, int(L["curve_items"]))
            out.append(task(new(f"{id}/curve"), a["block"] + "-curve", "eval", deps=[id], student=s, adapter=id, unit=u,
                            curve=True, samples=int(L["curve_samples"]), limit=int(L["curve_items"]),
                            hours=points * eval_hours(cfg, s, u, int(L["curve_samples"]), items), **lang(u)))
    return out + v16_confirm_tasks(ctx, ids, others)


def v16_confirm_tasks(ctx, ids, others):
    """Tasks of part E in queue order: missing start evaluations, then per cell RLVR, reverse-KL OPD and the two
    second stages, each with its final evaluation. A task that another design already has is not added again."""
    cfg = ctx.cfg
    V = cfg.get("v16") or {}
    if not V.get("confirm"):
        return []
    e, E, tr, T = cfg["estimates_hours"], cfg["eval"], cfg["train"], V["teacher"]
    P = v16_confirm_plan(cfg, [t for t in others if not t["block"].startswith("v16-confirm")])
    out = []

    def add(id, block, kind, deps, hours, gpus, params):
        if id in ids:
            raise ValueError(f"v16.confirm: {id} is already in the queue")
        ids.add(id)
        out.append(task(id, block, kind, deps=deps, hours=hours, gpus=gpus, **params))
    for c in P["cells"]:
        s, u = c["student"], c["unit"]
        if c["start_eval"] not in c["reused"]:
            add(c["start_eval"], "v16-confirm-setup", "eval", [c["handoff"]],
                eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set"))), 1,
                c["want"][c["start_eval"]])
    for c in P["cells"]:
        s, u = c["student"], c["unit"]
        ev = eval_hours(cfg, s, u, E["samples"], eval_items(ctx, u, E.get("limit_per_set")))
        rl_h = e["rl_128"] * size_factor(cfg, s) * tr["rl"]["updates"] / 128
        opd_h = (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) \
            * tr["opd"]["updates"] / 128
        for name, block in (("rl", "v16-confirm-rl"), ("rkl", "v16-confirm-rkl"), ("rkl>rl", "v16-confirm-relay"),
                            ("rl>rkl", "v16-confirm-relay")):
            id = c[name]
            if id in c["reused"]:
                continue
            p = c["want"][id]
            opd = p["plan"] == "opd"
            add(id, block, "train", [p["start"]], opd_h if opd else rl_h, gpus_for(cfg, s, T if opd else None), p)
            add(f"{id}/eval", block, "eval", [id], ev, 1,
                {"student": s, "adapter": id, "unit": u, "samples": E["samples"],
                 **({"language": True} if u.startswith("mgsm-") else {})})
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
from .second import told_to_drain  # noqa: E402
from . import gpu_time  # noqa: E402


class LowDisk(RuntimeError):
    """Not a task failure: the worker waits for space instead of recording a failure."""


def family(t):
    """Tasks that load the same models the same way: one failing (missing model, out of memory) predicts the rest."""
    p = t["params"]
    return (t["kind"], p.get("plan"), p.get("student"), p.get("teacher"), t["gpus"])


AFTER_V30 = ("v22", "v23", "v26", "v27", "v28", "v29")


def order_rank(t):
    design = t["block"].split("-")[0]
    return 5 if design in AFTER_V30 else {"v38": -1, "v31": 1, "v35": 1, "v30": 2, "v37": 2, "v34": 3, "v32": 4, "v33": 6, "v36": 7, "v39": 8, "v40": 9}.get(design, 0)


def run_order(tasks):
    """Prioritize the early v38 curve, then v31 and v35, then v30 and v37, v34 and v32. Give shared RLVR starts
    the priority of their earliest OPD study. Keep IDs and build_queue unchanged."""
    needed = {t["params"]["start"] for t in tasks if t["block"] in ("v34-opd", "v37-opd") and t["kind"] == "train"}
    priority = 2 if any(t["block"] == "v37-opd" for t in tasks) else 3
    return sorted(tasks, key=lambda t: min(order_rank(t), priority) if t["id"] in needed else order_rank(t))


def next_task(ctx, tasks, leases=None, skip=(), gpus=1, avoid=()):
    """First ready task that fits `gpus`; tasks that need exactly `gpus` come first, and tasks of a family that
    failed on this worker (`avoid`) only when nothing else is ready."""
    from . import models
    tasks = run_order(tasks)
    have = {}

    def missing(t):   # a model of this task is not downloaded yet (OPDGRID_FETCH=1): ready work first
        if not models.enabled():
            return False
        names = [n for n in (t["params"].get("student"), t["params"].get("teacher")) if models.is_hub_id(n)]
        for n in names:
            if n not in have:
                have[n] = models.ready(n) is not None
        return not all(have[n] for n in names)

    unfinished = set()   # looked up once in this scan: hundreds of tasks can wait for the same one

    def ready(t):
        for d in t["deps"]:
            if d in unfinished:
                return False
            if ctx.complete(d) is None:
                unfinished.add(d)
                return False
        return True

    best, candidates = {}, []
    left = h100_ops.remaining_seconds()
    loaded = {key[:3] for key in getattr(ctx, "_runtime", {})}
    balance = getattr(ctx, "balance", False) or left is not None or (os.getenv("OPDGRID_OPS_WORK") and loaded)
    window_end = None
    for index, t in enumerate(tasks):
        if window_end is not None and (index >= window_end or candidates[0]["block"] != t["block"]):
            break
        if t["gpus"] > gpus or ctx.done(t) or (t["pair"], t["id"]) in skip:
            continue
        if ready(t) and not (leases is not None and (leases.failed(t) or leases.held(t))):   # two reads per task: last
            rank = (family(t) in avoid, missing(t), t["gpus"] != gpus)
            smaller = best.get((False, False, True))   # a 2-GPU task does not go before an earlier design
            if smaller is not None and order_rank(t) > order_rank(smaller):
                break
            if rank == (False, False, False):
                if not balance:
                    return t
                # Bound network metadata reads and never jump ahead of an earlier block.
                if not candidates:
                    window_end = index + 32
                candidates.append(t)
                if len(candidates) >= 8:
                    break
            best.setdefault(rank, t)
    if candidates:
        def remaining(task):
            progress = h100_ops.read(ctx.dir(task) / "progress.json")
            done = h100_ops._num(progress.get("done"), 0)
            total = h100_ops._num(progress.get("total"))
            seconds = task["hours"] * 3600 * (1 - min(1, done / total) if total else 1)
            params = task["params"]
            model = (params.get("student"), params.get("teacher") if params.get("plan") in ("opd", "fixed")
                     or task["kind"] == "teacher_targets" else None, task["gpus"])
            fit, cold, estimate = h100_recovery.rank(ctx.runs.resolve().parent, task["id"], seconds,
                                                    left, model=model, loaded=loaded)
            return fit, cold, estimate if fit == 2 else -estimate
        return min(candidates, key=remaining)
    return best[min(best)] if best else None


def saved_amount(folder):
    """What a task has saved, as [finished files, last saved update, bytes of partial answers]: a larger list = more."""
    files, step, size = 0, 0, 0
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                name = entry.name
                if name.endswith(".partial.jsonl"):
                    size += entry.stat().st_size
                elif name == "latest.json":
                    step = int(h100_ops.read(entry.path).get("step") or 0)
                elif not name.startswith((".", "COMPLETE", "task.json", "progress.json", "recovery", "latest", "previous",
                                          "updates.jsonl", "adapter@")) and ".tmp" not in name:
                    files += 1
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return [files, step, size]


def live_max_gpus(leases, own, now=None, alive=90.):
    """Largest GPU count among live workers on any node (heartbeat files in runs/.workers), at least our own."""
    now = now or time.time()
    best = own
    for w in leases.workers() if leases is not None else []:
        if w.get("state") != "stopped" and now - float(w.get("time", 0)) <= alive:
            best = max(best, int(w.get("max_gpus") or w.get("gpus") or 1))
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


def _place(worker):
    """(host, GPU ids) of a worker name `host:gpu0,1:pid7`."""
    parts = str(worker or "").split(":")
    return parts[0], frozenset((parts[1] if len(parts) > 1 else "").removeprefix("gpu").split(","))


def failed_here(tasks, leases, now=None, alive=90.):
    """{(pair, id)} of the tasks whose last failure was on this worker's GPU and that another live worker, on other
    GPUs, is large enough to take. A worker that has finished nothing since a failure leaves them to that worker, so
    one broken GPU cannot use up both attempts of a task."""
    now = now or time.time()
    host, ids = _place(leases.worker)

    def same(worker):
        other, theirs = _place(worker)
        return other == host and bool(ids & theirs)
    mine = {(f.get("pair"), f.get("task")) for f in leases.failed_list() if same(f.get("worker"))}
    if not mine:
        return set()
    others = max((int(w.get("max_gpus") or w.get("gpus") or 1) for w in leases.workers() if w.get("state") != "stopped"
                  and now - float(w.get("time", 0)) <= alive and not same(w.get("worker"))), default=0)
    return {(t["pair"], t["id"]) for t in tasks if (t["pair"], t["id"]) in mine and t["gpus"] <= others}


def idle_reason(ctx, tasks, leases, gpus, left_to_others=()):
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
    given = [t for t in ready if (t["pair"], t["id"]) in left_to_others]
    if given:
        parts.append(f"{len(given)} failed on this GPU, left to another worker")
    return "waiting for work: " + ", ".join(parts)


class Stalled(RuntimeError):
    """The running task gave no sign of life for the stall limit (a hung GPU call, a deadlock)."""


def free_models(ctx, error):
    """Drop the models of a failed task: the runtime, and the tensors its traceback still holds."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__
    ctx._runtime.clear()
    try:
        ctx._gc()
    except Exception:  # noqa: BLE001 - emptying the cache of a broken GPU raises; the check below decides
        pass


def gpu_fault(ctx, error="", log=print):
    """Why the failure is the fault of this worker's GPU(s) and not of the task (gpu_check.node_fault), else None. A
    check that fails itself says nothing about the GPU. A run on the CPU has no GPU to blame."""
    if (getattr(ctx, "cfg", None) or {}).get("runtime", {}).get("device", "cpu") == "cpu":
        return None
    try:
        return gpu_check.node_fault(error, getattr(ctx, "own_gpus", None), group="copy", log=log)   # group: several GPUs
    except Exception as problem:  # noqa: BLE001
        log(f"the GPU check itself failed ({type(problem).__name__}: {problem}); this GPU stays in use")
        return None


class Health:
    """What a worker knows about its own GPU: the failures since its last finished task. Handed to the new process
    when a stall restarts the worker (environment variable, valid for the same process id only); without it every
    stall looked like the first one, and a broken GPU stopped one task after the other."""
    ENV = "OPDGRID_WORKER_HEALTH"

    def __init__(self):
        self.avoid = set()             # families that failed here: other work first
        self.streak, self.families = 0, set()            # failures of any kind in a row
        self.stalls, self.stalled = 0, set()             # stalls among them
        self.charged = None            # task the last stall was counted against, until the GPU test after the restart

    def failure(self, t, stall=False):
        self.avoid.add(family(t))
        self.streak += 1
        self.families.add(family(t))
        if stall:
            self.stalls += 1
            self.stalled.add(family(t))

    def success(self, t):
        self.avoid.discard(family(t))
        self.streak, self.stalls = 0, 0
        self.families.clear()
        self.stalled.clear()

    def broken(self, max_streak):
        """Why this GPU or process is judged broken (not one task), or None. A stall costs hours, so two in different
        kinds of task are enough; three in a row when only one kind is left."""
        if self.stalls >= 3 or len(self.stalled) >= 2:
            return f"{self.stalls} tasks in a row gave no sign of life"
        if self.streak >= max_streak and len(self.families) >= max_streak:
            return f"{self.streak} failures in a row in {len(self.families)} different kinds of task"
        return None

    def save(self):
        os.environ[self.ENV] = json.dumps({"pid": os.getpid(), "streak": self.streak, "stalls": self.stalls,
                                            "charged": self.charged, **{
            k: [list(f) for f in getattr(self, k)] for k in ("avoid", "families", "stalled")}})

    @classmethod
    def load(cls):
        health = cls()
        try:
            saved = json.loads(os.environ.pop(cls.ENV, "null"))
            if saved and saved["pid"] == os.getpid():
                sets = {k: {tuple(f) for f in saved[k]} for k in ("avoid", "families", "stalled")}
                health.streak, health.stalls = int(saved["streak"]), int(saved["stalls"])
                health.charged = saved.get("charged")
                health.__dict__.update(sets)
        except (ValueError, KeyError, TypeError):
            return cls()
        return health


_stop_asked = threading.Event()


def note_signals(on_stop=None):
    """Lets stop_asked() see a signal whose Python handler cannot run because the main thread hangs in a GPU call: the C
    signal handler writes to a pipe and a thread reads it. on_stop (Leases.stop_asked) runs in that thread."""
    _stop_asked.clear()
    read, write = os.pipe()
    os.set_blocking(write, False)
    signal.set_wakeup_fd(write, warn_on_full_buffer=False)

    def watch():
        if os.read(read, 1):
            _stop_asked.set()
            if on_stop is not None:
                on_stop()
    threading.Thread(target=watch, daemon=True).start()


def stop_asked():
    return _stop_asked.is_set()


def leave(code):
    """End this process now. The normal end frees the CUDA context first, which can hang on a broken GPU and would keep
    the GPU memory and run.sh waiting; the leases are released before."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(code)


def _restart_worker(health=None):
    """Replace this worker process by a new one with the same command line, GPUs and process id. A task whose main
    thread hangs inside a GPU call cannot be interrupted from Python; the new process image drops it."""
    if health is not None:
        health.save()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    try:
        argv = list(getattr(sys, "orig_argv", None) or [sys.executable, "-m", "opdgrid", *sys.argv[1:]])
        os.execv(sys.executable, [sys.executable, *argv[1:]])
    except Exception:  # noqa: BLE001
        os._exit(70)


class StallWatch:
    """Watches the task a worker runs. Signs of life: ctx.report (every sampled batch, every stage), and any file
    written into the task folder (progress.json of a training run at every update, saved partial results). The lease
    heartbeat is a thread of its own and keeps beating while the task hangs, so no other worker takes the task
    (2026-12-20: an evaluation sat for 8 hours after loading its weights and stayed 'running'). After `limit`
    seconds without a sign the watch writes the stack of every thread to the worker log, records a failure of the
    task with the stack of the hung thread (after max_failures the task is STOPPED and shows that stack), gives the
    lease back and restarts the worker process with its Health; the new process tests its GPU before it takes work. When
    the GPU does not compute, the failure is not counted against the task and the worker ends instead. The task is then taken again, by another GPU when one
    is live. A model
    download is not watched here (models.download restarts a download that stops growing)."""

    def __init__(self, ctx, t, lease, leases, *, log=print, limit=7200., tick=None, act=None,
                 health=None, second=None):
        self.health, self.second = health, second
        self.ctx, self.t, self.lease, self.leases, self.log = ctx, t, lease, leases, log
        self.limit, self.tick, self.act = float(limit), float(tick or min(60., limit / 4)), act
        self.began = time.time()
        self.main = threading.get_ident()
        self.fired = False
        self._stop = threading.Event()
        ctx.sign = self.began
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def last_sign(self):
        newest = max(self.began, float(getattr(self.ctx, "sign", 0.) or 0.))
        try:
            with os.scandir(self.ctx.dir(self.t)) as entries:
                for entry in entries:
                    try:
                        newest = max(newest, entry.stat().st_mtime)
                    except OSError:
                        continue
        except OSError:
            pass
        return newest

    def quiet(self, now=None):
        if getattr(self.ctx, "downloading", False):
            self.ctx.sign = time.time()
            return 0.
        return (now or time.time()) - self.last_sign()

    def _loop(self):
        while not self._stop.wait(self.tick):
            quiet = self.quiet()
            if quiet > self.limit and not self._stop.is_set():
                if self.fire(quiet):
                    return

    def fire(self, quiet):
        """False: the task moved again while its GPU was tested, and the watch goes on."""
        self.fired = True
        frame = sys._current_frames().get(self.main)
        stack = "".join(traceback.format_stack(frame)) if frame is not None else ""
        message = (f"{self.t['id']}: no sign of life for {quiet / 60:.0f} min (limit {self.limit / 60:.0f} min); "
                   f"the worker restarts and the task is taken again. Stack of the task thread:\n{stack[-3000:]}")
        self.log(f"STALL {message}")
        try:
            import faulthandler
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        except Exception:  # noqa: BLE001
            pass
        fault = gpu_fault(self.ctx, log=self.log) if self.act is None else None   # the lease is still held and beating
        if self._stop.is_set():      # the task ended after all while the GPU was tested
            self.fired = False
            return True
        if self.act is None and self.quiet() < self.limit:
            self.log(f"{self.t['id']} moves again; going on")
            self.fired = False
            return False
        if self.act is None and stop_asked():   # Ctrl-C or TERM: a new process would not know of it and take work
            self.log(f"stopped while {self.t['id']} hung; not counted against it")
            self.lease.release()
            if self.second is not None:
                self.second.stop()
            self.leases.beat_worker("stopped")
            leave(130)
        counts = False
        try:
            if self.lease.check():   # this process was frozen and the task has a new owner: not a failure of the task
                self.log(f"LOST  {self.t['id']}: another worker has it; this worker restarts")
            else:
                stall_id = uuid.uuid4().hex
                monitor = getattr(self.ctx, "monitor", None)
                self.log(f"INCIDENT {self.t['id']} event_id={stall_id} {incidents.location(monitor)}")
                count = self.leases.record_failure(self.t, Stalled(message), node_fault=fault,
                                                   event_id=stall_id, stalled=True, monitor=monitor)
                counts = not fault
                self.log(f"FAIL  {self.t['id']} ({count}/{self.leases.max_failures}): Stalled")
        except Exception as error:  # noqa: BLE001
            self.log(f"could not record the stall of {self.t['id']}: {error}")
        try:
            self.lease.release()
            self.leases.beat_worker("stopped")
        except Exception:  # noqa: BLE001
            pass
        if self.act is not None:
            self.act()
            return True
        if self.second is not None:
            self.second.stop()
        if fault:
            self.log(f"NODE FAULT, stopping this worker: {fault}. Not counted against {self.t['id']}")
            leave(gpu_check.NODE_FAULT_EXIT)
        if self.health is not None:
            self.health.failure(self.t, stall=True)
            self.health.charged = ({"pair": self.t["pair"], "id": self.t["id"], "stall_id": stall_id}
                                   if counts else None)
        _restart_worker(self.health)

    def stop(self):
        self._stop.set()


STORAGE_ERRORS = (errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.ESTALE)


def run_queue(ctx, *, max_tasks=None, log=print, stop_file=None, leases=None, wait=False, poll=60., gpus=1,
              max_streak=3, second=None):
    """Run ready tasks until none is left (with leases: shared with other workers on the same runs/ directory).
    second: opdgrid.second.SecondWorker of a 2-GPU worker, which keeps its other GPU busy during one-GPU tasks."""
    if leases is None:
        return _run_queue(ctx, max_tasks=max_tasks, log=log, stop_file=stop_file, leases=None, wait=wait, poll=poll,
                          gpus=gpus, max_streak=max_streak)
    if os.getenv("OPDGRID_WORKER_PROBE") == "1":
        from .orchestrate import check_worker
        check_worker(gpus, log)
    leases.beat_worker("starting", gpus=gpus)
    try:
        while True:
            try:
                finished = _run_queue(ctx, max_tasks=max_tasks, log=log, stop_file=stop_file, leases=leases, wait=wait,
                                      poll=poll, gpus=gpus, max_streak=max_streak, second=second)
                if second is not None and second.alive():   # no more work here, or this GPU broke: the other one goes on
                    log(f"only the worker on GPU {second.gpu} goes on")
                    leases.beat_worker("stopped", gpus=1)
                    second.wait()
                return finished
            except OSError as error:
                if not wait or error.errno not in STORAGE_ERRORS or max_tasks is not None:
                    raise
                log(f"WAIT  queue storage unavailable: {error} errno={error.errno} worker={leases.worker}")
                time.sleep(poll)
    finally:  # also on Ctrl-C / SIGTERM, so status does not show a stopped worker as live
        ctx._scanning = False
        if second is not None:
            second.stop()
        leases.beat_worker("stopped", gpus=gpus)


def _run_queue(ctx, *, max_tasks, log, stop_file, leases, wait, poll, gpus, max_streak, second=None):
    finished, skip, both = 0, set(), False
    health = Health.load()
    ctx.log = log
    ctx.node_fault = None              # set when this worker ends because of its GPU (cli: exit code 5)
    if leases is not None and health.stalls:   # restarted after a stall: the hung task is gone, is the GPU all right?
        fault = gpu_fault(ctx, log=log)
        if fault:
            try:
                if health.charged:
                    log(f"GPU probe {health.charged['id']} event_id={health.charged.get('stall_id', '?')}")
                    leases.blame_node(health.charged, fault)
            except OSError as problem:            # the worker ends all the same
                log(f"could not correct the failure record of {health.charged['id']}: {problem}")
            log(f"NODE FAULT, stopping this worker before it takes a task: {fault}")
            ctx.node_fault = fault
            return 0
    health.charged = None
    refresh = 0.
    while max_tasks is None or finished < max_tasks:
        if time.monotonic() >= refresh:
            ctx._done, ctx._complete = set(), {}
            refresh = time.monotonic() + 300
        ctx._scanning = True
        if stop_file and Path(stop_file).exists():
            log(f"stop file {stop_file} found; stopping")
            break
        if told_to_drain():
            log("the 2-GPU worker needs this GPU; ending")
            break
        broken = health.broken(max_streak) if leases is not None else None
        if broken:   # this GPU / process is broken, not one cell
            log(f"stopping this worker: {broken} (broken GPU or environment? details: runs/.failures/)")
            break
        dropped = leases.drop_older_failures(start=False) if leases is not None else 0
        if dropped:
            log(f"{dropped} STOPPED task(s) of older code can be tried again")
        tasks = build_queue(ctx)
        workers = leases.workers() if leases is not None and os.getenv("OPDGRID_OPS_WORK") else []
        ctx.balance = any(w.get("worker") != leases.worker and w.get("state") != "stopped"
                          and time.time() - float(w.get("time", 0)) <= 90 for w in workers)
        others = failed_here(tasks, leases) if leases is not None and (health.streak or ctx.balance) else set()
        if second is not None:
            second.alive()                 # takes note of its end
            if second.broken:
                gpus = 1
        t = next_task(ctx, tasks, leases, skip | others, gpus=gpus, avoid=health.avoid)
        if second is not None and t is not None:
            if t["gpus"] < 2:
                if both:                    # a 2-GPU task left its models on the other GPU
                    ctx._runtime.clear()
                    ctx._gc()
                second.start()
            elif not second.ask_to_end(f"{t['id']} needs both GPUs"):   # not leased yet: another worker may take it
                leases.beat_worker("idle", gpus=gpus, reason=f"{t['id']} needs both GPUs; GPU {second.gpu} finishes its task")
                time.sleep(min(poll, 5.))
                continue
            both = t["gpus"] >= 2
            ctx.own_gpus = [second.first] if second.first is not None and not both else None
        if leases is not None and t is None:
            leases.beat_worker("idle", gpus=gpus, reason=idle_reason(ctx, tasks, leases, gpus, others))
        lease = None
        if t is not None and leases is not None:
            try:
                lease = leases.acquire(t)
            except OSError as error:
                if error.errno in STORAGE_ERRORS:
                    raise
                log(f"lease error on {t['id']}: {error}")
            if lease is None:
                skip.add((t["pair"], t["id"]))
                continue
            try:
                already_done = ctx.done(t)
            except BaseException:
                lease.release()
                raise
            if already_done:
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
                   f"{', '.join(failed[:10])} — a start of bash scripts/run.sh tries them again (at most 2 times under the same code)"
                   if failed else ""))
            break
        began = time.monotonic()
        _reset_peak()
        log(f"start {t['id']} ({t['kind']}, {t['gpus']} GPU, est {t['hours']:.2f}h)")
        if leases is not None:
            leases.beat_worker("running", gpus=gpus, task=t["id"])
        ctx.lease = lease
        ctx.monitor = None
        watch = None
        if lease is not None:
            limit = float(ctx.cfg.get("queue", {}).get("stall_minutes", 120)) * 60
            if t["kind"] != "v18":        # these save outside the task folder
                leases.note_start(t, saved_amount(ctx.dir(t)))
            if limit > 0:
                watch = StallWatch(ctx, t, lease, leases, log=log, limit=limit, health=health, second=second)
        try:
            ctx._scanning = False
            work = os.getenv("OPDGRID_OPS_WORK")
            if work and ctx.runs.name == "runs-grid":
                ctx.monitor = h100_ops.Run(work, "opd-multilingual", t["id"], t["gpus"],
                                           config=(ctx.cfg, t), estimated_seconds=t["hours"] * 3600)
            gpu_time.CLOCK.begin(t["gpus"])
            execute(ctx, t)
            spent = gpu_time.CLOCK.end() or {}
            if ctx.monitor:
                ctx.monitor.finish()
        except LowDisk as error:
            if ctx.monitor:
                ctx.monitor.finish("stopped", error)
            if lease is not None:
                leases.forget_start(t)
            log(f"WAIT  {error}; retrying in {poll:.0f} s (not counted as a failure)")
            time.sleep(poll)
            continue
        except ModelWait as error:
            if ctx.monitor:
                ctx.monitor.finish("skipped", error)
            # another node is downloading this model, or the download failed for now: run other work meanwhile
            if lease is not None:
                leases.forget_start(t)
            log(f"WAIT  {t['id']}: {error} (not counted as a failure; other tasks first)")
            skip.add((t["pair"], t["id"]))
            health.avoid.add(family(t))
            continue
        except LeaseLost as error:
            if ctx.monitor:
                ctx.monitor.finish("lost", error)
            log(f"LOST  {error} (not counted as a failure)")
            continue
        except Exception as error:  # noqa: BLE001 - recorded, then the worker moves on
            if ctx.monitor:
                ctx.monitor.finish("failed", error)
            if isinstance(error, OSError) and error.errno in STORAGE_ERRORS:
                if leases is None:
                    raise
                log(f"WAIT  {t['id']}: storage error {error} (not counted as a failure) "
                    f"errno={error.errno} {incidents.location(ctx.monitor)}")
                time.sleep(poll)
                continue
            if leases is None:
                raise
            event_id = uuid.uuid4().hex
            log(f"INCIDENT {t['id']} event_id={event_id} {incidents.location(ctx.monitor)}")
            if os.getenv("OPDGRID_WORKER_PROBE") == "1":
                from .orchestrate import check_failure
                if watch is not None:
                    watch.stop()
                check_failure(ctx, leases, lease, t, error, log, event_id=event_id)
                if lease.check():
                    log(f"LOST  {t['id']}: reassigned during GPU check")
                    continue
            text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
            free_models(ctx, error)
            if watch is not None:
                watch.stop()              # the check has its own time limits
            fault = gpu_fault(ctx, text, log)
            if lease.check():             # frozen during the check: the task has a new owner
                log(f"LOST  {t['id']}: another worker has it (not counted as a failure)")
                if not fault:
                    continue
                log(f"NODE FAULT, stopping this worker: {fault}")
                ctx.node_fault = fault
                break
            try:
                count = leases.record_failure(t, error, node_fault=fault, monitor=ctx.monitor, event_id=event_id)
            except OSError as problem:
                if not fault:
                    raise
                log(f"could not record the failure of {t['id']}: {problem}")   # the worker ends all the same
                count = leases.failure_count(t)
            log(f"FAIL  {t['id']} ({count}/{leases.max_failures}): {type(error).__name__}: {error}")
            if fault:
                log(f"NODE FAULT, stopping this worker: {fault}. Not counted against {t['id']}; it goes on from what "
                    "it saved on another GPU")
                ctx.node_fault = fault
                break
            health.failure(t)             # other kinds of tasks first; this family is retried only when idle
            continue
        except BaseException as error:
            if ctx.monitor:
                ctx.monitor.finish("stopped", error)
            raise
        finally:
            gpu_time.CLOCK.end()         # the time of a task that did not finish is not recorded
            ctx.monitor = None
            if watch is not None:
                watch.stop()
            if lease is not None:
                lease.release()
        health.success(t)
        skip.clear()
        hours = (time.monotonic() - began) / 3600
        log(f"done  {t['id']} in {hours:.3f}h  {gpu_time.text(spent)}".rstrip())
        logs = ctx.runs / "queue-logs"
        logs.mkdir(exist_ok=True)
        name = (leases.worker if leases is not None else "local").replace("/", "_").replace(":", "_")
        with open(logs / f"{name}.jsonl", "a") as handle:   # one file per worker: appends from several NFS
                                                             # clients to one file can overwrite each other
            handle.write(json.dumps({"task": t["id"], "hours": hours, "gpus": t["gpus"], "est_hours": t["hours"],
                                     "block": t["block"], "kind": gpu_time.kind_of({"task": t["id"]}),
                                     **{k: spent[k] for k in ("parts", "tokens", "gpu_busy") if k in spent},
                                     "worker": leases.worker if leases is not None else None,
                                     "peak_gpu_gb": _peak_gpu_gb(),
                                     "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
        finished += 1
    ctx._scanning = False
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
    work = os.getenv("OPDGRID_OPS_WORK")
    if work and ctx.runs.name == "runs-grid":
        from .ops_audit import publish
        publish(work, ctx, model["records"])
    model["ctx"] = ctx
    return model


def format_status(model, **kwargs):
    from .status import render
    return render(model, ctx=model.get("ctx"), **kwargs)


# ================================================================ executors
def _time_parts():
    """Seconds per part of a task (gpu_time.py): put around the functions, whose registered files stay as they are."""
    from . import measure, runtime, train
    made = lambda out: sum(len(o["response_ids"]) for o in out)     # noqa: E731
    gpu_time.wrap(runtime.Runtime, "__init__", "load")
    gpu_time.wrap(runtime.Runtime, "sample", "generate", tokens=made)
    gpu_time.wrap(runtime.Runtime, "teacher_logprobs", "teacher")
    gpu_time.wrap(measure, "response_rows", "score")
    gpu_time.wrap(train.Unit, "step", "train")
    gpu_time.wrap(train.Unit, "_checkpoint", "save")
    gpu_time.wrap(train, "save_adapter", "save")


def execute(ctx, t):
    _time_parts()
    out = ctx.dir(t)
    out.mkdir(parents=True, exist_ok=True)
    need = ctx.cfg.get("queue", {}).get("min_free_gb", 30)
    free = shutil.disk_usage(out).free / 2 ** 30
    if free < need:
        raise LowDisk(f"only {free:.1f} GB free under {out}; need {need} GB")
    lease = getattr(ctx, "lease", None)
    for dep in t.get("deps", ()):
        if ctx.complete(dep) is None:
            ctx.__dict__.get("_done", set()).discard((PAIR, dep))
            raise LeaseLost(f"{t['id']}: prerequisite {dep} no longer complete")
    existing = receipt.prepare(out, t["id"], lease.check if lease is not None else lambda: False, lease)
    # A queue worker must yield to a completed claim. Direct callers can deliberately repeat an evaluation.
    if existing is not None and lease is not None:
        raise LeaseLost(f"{t['id']}: already completed")
    write_json(out / "task.json", t)
    ctx.progress = None if t["kind"] == "train" else out / "progress.json"
    ctx.first = None
    ctx.report(stage="loading")
    reason = skipped_by(ctx, t)
    if reason:   # design v9 gate: a registered precondition failed, so this task records "skipped" and does no work
        result = {"skipped": reason}
    else:
        special = None
        if t["kind"] == "v18":
            from .v18_grid import execute as special
        elif t["kind"] == "eval":   # design v6 curve; design v13 teacher-only evaluation and decoding probe
            q = t["params"]
            special = run_curve if q.get("curve") else run_probe if q.get("probe") else \
                run_teacher_eval if q.get("role") == "teacher" else run_completion if q.get("completion") else None
            if q.get("step_probe") or q.get("states"):   # design v21: one-update probe; states of a run on S0
                from . import v21
                special = v21.run_step if q.get("step_probe") else v21.run_states
        elif t["kind"] == "gate" and t["params"].get("match"):   # design v21: states with the same r and accuracy
            from .v21 import run_match as special
        elif t["kind"] == "teacher_targets" and t["params"].get("v40"):   # design v40: solutions of the OPD problems
            from .v40 import run_solutions as special
        elif t["kind"] == "teacher_targets" and t["params"].get("keep"):   # design v21: several verified solutions
            from .v21 import run_solutions as special
        elif t["kind"] == "select" and t["params"].get("configs"):   # design v15 tuning: best configuration
            special = run_config_select
        run = special or \
            {"teacher_targets": run_teacher_targets, "train": run_train, "eval": run_eval, "select": run_select,
             "gate": run_gate}[t["kind"]]
        result = run(ctx, t, out)
    lease = getattr(ctx, "lease", None)
    if lease is not None and t["kind"] == "train" and lease.check():   # train.Unit wrote its COMPLETE.json under its guard
        raise LeaseLost(f"{t['id']}: lease taken over by another worker during the run; results not written")
    if t["kind"] != "train":
        ctx.still_mine()
    sizes = dict(receipt.artifacts(out, result))
    marker = {**result, **sizes, "task": t["id"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with receipt.publish(out, marker, write_json, lease):
        for partial in out.glob("*.partial.jsonl"):
            if lease is not None and lease.check():
                break
            try:
                partial.unlink(missing_ok=True)
            except OSError as exc:
                print(f"completed {t['id']}, leftover partial: {exc}", flush=True)
    return result


def skipped_by(ctx, t):
    """Why a task is skipped (design v9 gates), or None: its gate task recorded passed = False, or a dependency was
    skipped (the evaluation and curve of a skipped run). Tasks of designs v3-v8 have no gate and no skipped
    dependency, so this is always None for them."""
    gate = t["params"].get("gate")
    if gate:
        g = ctx.complete(gate)
        if g is not None and g.get("passed") is False:
            return f"{gate}: {g.get('reason', 'precondition failed')}"
    for d in t["deps"]:
        c = ctx.complete(d)
        if c is not None and c.get("skipped"):
            return c["skipped"]
    return None


def eval_r(ctx, id):
    """Target-language ratio r (fraction) of a finished evaluation: stored by language evaluations, else from its
    rows file; None when neither exists."""
    c = ctx.complete(id)
    if c is None:
        return None
    lang = c.get("language")
    if lang is None:
        rows = ctx.runs / PAIR / id / "eval.rows.jsonl.gz"
        lang = rows_language(rows) if rows.exists() else {}
    return lang.get("r")


def run_gate(ctx, t, out):
    """Design v9 registered precondition (CPU): mean over the pairs of 100 * [r(a) - r(b)] >= threshold (pp).
    pairs: [[a, b], ...] evaluation ids (tenstrong: T-def start, stronger T-en start of the same student, unit and
    seed). Passed False makes the gated runs record "skipped" (skipped_by)."""
    p = t["params"]
    diffs = []
    for a, b in p["pairs"]:
        ra, rb = eval_r(ctx, a), eval_r(ctx, b)
        if ra is None or rb is None:
            raise RuntimeError(f"gate {t['id']}: no r for {a if ra is None else b}")
        diffs.append(100 * (ra - rb))
    mean = sum(diffs) / len(diffs)
    passed = mean >= float(p["threshold_pp"])
    reason = (f"manipulation check passed: mean r difference {mean:.2f} pp >= {p['threshold_pp']:g} pp" if passed else
              f"manipulation failed: mean r difference {mean:.2f} pp < {p['threshold_pp']:g} pp over {len(diffs)} pairs")
    write_json(out / "gate.json", {"diffs_pp": diffs, "mean_pp": mean, "passed": passed})
    return {"passed": passed, "mean_pp": mean, "pairs": len(diffs), "threshold_pp": float(p["threshold_pp"]),
            "reason": reason, "rule": p.get("rule")}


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
    thinking = bool(p.get("thinking"))   # design v11: teacher prompt with thinking on, answer part verified
    think = {"thinking": True} if thinking else {}
    runtime = ctx.runtime(teacher=p["teacher"], thinking=thinking)
    if T["source"] == "reference":  # smoke and tests only
        texts = [reference_text(x) for x in problems]
        if thinking:   # the reference written as a thinking-mode response
            texts = [f"<think>\nreference\n</think>\n\n{x}" for x in texts]
        ids = [runtime.tokenizer.encode(x, add_special_tokens=False) + [runtime.eos[0]] for x in texts]
        rows = response_rows(texts, problems, response_ids=ids, truncated=[False] * len(texts), executor=ctx.executor,
                             identifier=ctx.identifier, extras=[{"sample": 0, "response_ids": i} for i in ids],
                             **think)
        write_rows(out / "teacher.rows.jsonl.gz", rows)
    else:
        rows = sample_teacher(runtime, problems, condition=p.get("condition") or "T-def",
                              samples=int(p.get("samples") or T["samples"]),
                              max_new=task_max_new(cfg, "targets", p), label=T["label"], out_dir=out,
                              name="teacher", executor=ctx.executor, identifier=ctx.identifier,
                              batch_seqs=cfg["runtime"]["teacher_sample_batch"])
    by_item = {}
    for r in rows:
        by_item.setdefault(r["id"], []).append(r)
    targets, statuses = {}, {}
    r_max = p.get("target_r_max")   # design v9 tenstrong: only samples reasoning in English (target-language r <= r_max)
    for problem in problems:
        samples = sorted(by_item.get(problem["id"], []), key=lambda r: r["sample"])
        if r_max is not None:
            samples = [r for r in samples if r.get("r") is not None and float(r["r"]) <= float(r_max)]
        numbers = [r["sample"] for r in samples]
        samples = [{"response_ids": r["response_ids"], "truncated": bool(r["truncated"]), "text": r["text"]}
                   for r in samples]
        target = verified_target(runtime.tokenizer, samples, problem, runtime.eos, executor=ctx.executor, **think)
        if target and r_max is not None:   # sample_index counts the English samples only; keep the drawn number
            target["teacher_sample"] = numbers[target["sample_index"]]
        targets[problem["id"]] = target
        if target:
            statuses[target["status"]] = statuses.get(target["status"], 0) + 1
    write_json(out / "targets.json", targets)
    return {"verified": sum(v is not None for v in targets.values()), "items": len(problems), "statuses": statuses,
            "source": T["source"], "summary": summarize(rows), "targets_sha256": sha256_file(out / "targets.json"),
            **({"thinking": True, "max_new_tokens": task_max_new(cfg, "targets", p)} if thinking else {}),
            **({"target_r_max": r_max, "samples": int(p.get("samples") or T["samples"])} if r_max is not None else {})}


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
    if p.get("thinking"):                # design v11: every prompt of the run with thinking on (train.Unit)
        plan["thinking"] = True
    if p["plan"] == "handoff":
        h = tr["handoff"]
        teacher = tag(cfg["grid"]["handoff_teacher"])
        # design v8: "target_tasks" names another targets task for some units (the T-en targets of the T-en
        # handoff); v3-v7 handoff tasks carry no such key
        source = {u: (p.get("target_tasks") or {}).get(u, f"targets/{teacher}/{u}/s{seed}") for u in p["units"]}
        cache = {u: read_json(ctx.runs / PAIR / source[u] / "targets.json") for u in p["units"]}
        per_unit = {u: shuffled([x for x, v in cache[u].items() if v], seed, "handoff", u) for u in p["units"]}
        sequence, counters = [], {u: 0 for u in p["units"]}
        # design v16: a second SFT stage ("sft_stage") continues the handoff's own target sequence after the part
        # the handoff trained on, for its own number of updates; handoff tasks of v3-v15 carry no such key
        # (its "sequence_offset" 0: a stage on other units than the handoff's starts its own sequence)
        first = int(p["sequence_offset"]) if p.get("sequence_offset") is not None else h["updates"] * h["batch"]
        total = first + (int(p["updates"]) * h["batch"] if p.get("sft_stage") else 0)
        while len(sequence) < total and any(per_unit.values()):
            for u in p["units"]:
                if per_unit[u]:
                    sequence.append((per_unit[u][counters[u] % len(per_unit[u])], u))
                    counters[u] += 1
        sequence = sequence[:total]
        if p.get("sft_stage") and len(sequence) < total:
            raise RuntimeError(f"{t['id']}: no verified target for {p['units']} in {sorted(set(source.values()))}")
        if p.get("sft_stage"):
            start = ctx.complete(p["start"])
            if start is None:
                raise RuntimeError(f"{p['start']} is not complete")
            if not Path(start["adapter"]).exists():
                raise RuntimeError(f"{t['id']}: the adapter of {p['start']} is not on disk ({start['adapter']})")
            sequence = sequence[first:]
            plan["start"] = {"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]}
            distinct = len({(x, u) for x, u in sequence})
            plan["sft_stage"] = {"stage": int(p["sft_stage"]), "start": p["start"], "updates": int(p["updates"]),
                                 "batch": h["batch"], "sequence_offset": first,
                                 "stage1_updates": start.get("updates"), "units": list(p["units"]),
                                 "verified_targets": {u: len(per_unit[u]) for u in p["units"]},
                                 "sequences": len(sequence), "distinct_targets": distinct,
                                 "passes": len(sequence) / distinct if distinct else None}
            if p.get("snapshot_every"):
                plan["snapshot_every"] = int(p["snapshot_every"])
        plan["kind"] = "sft"
        plan["targets"] = [{"item": x, "unit": u, "response_ids": cache[u][x]["response_ids"]} for x, u in sequence]
        plan["steps"] = [{"method": "sft", "targets": list(range(k * h["batch"], (k + 1) * h["batch"]))}
                         for k in range(len(sequence) // h["batch"])]
        plan["composition"] = {u: sum(1 for _, m in sequence if m == u) for u in p["units"]}
        return plan
    if p["plan"] == "fixed":             # design v21: stored teacher solutions, stopped at the OPD run's loss tokens
        if p.get("v40"):
            from .v40 import solution_plan
            return solution_plan(ctx, t, plan)
        from .v21 import fixed_plan
        return fixed_plan(ctx, t, plan)
    if p.get("lr_select"):               # design v7 seed-B runs: the lr picked on S0 by the selection task
        chosen = (ctx.complete(p["lr_select"]) or {}).get("lr")
        if chosen is None:
            raise RuntimeError(f"{p['lr_select']} has not picked a learning rate")
        plan["lr"] = float(chosen)
        plan["lr_select"] = p["lr_select"]
    if p.get("from_base"):               # design v15 teacher RLVR: a fresh adapter on the base model, no start task
        start = None
        plan["from_base"] = True
    else:
        start = ctx.complete(p["start"])
        if start is None:
            if p.get("relay"):
                raise RuntimeError(f"{t['id']}: a verified stage-1 adapter is not on disk for {p['start']}")
            raise RuntimeError(f"{t['id']}: prerequisite {p['start']} is not complete")
    if "v28_start_step" in p:
        from .v28 import starting_point
        start = starting_point(start, p["v28_start_step"])
        plan["v28_start_step"] = p["v28_start_step"]
    if start is None and p.get("from_base"):
        pass
    elif p.get("frozen") and p["frozen"] != p["start"]:   # design v22: second stage of a run with a frozen handoff
        below = ctx.complete(p["frozen"])
        plan["frozen"] = {"task": p["frozen"], "adapter": below["adapter"], "sha256": below["adapter_sha256"]}
        plan["lora"] = p["lora"]
        plan["start"] = {"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]}
    elif p.get("frozen"):   # v4 capacity arm: the handoff adapter is frozen in the model, the new adapter starts at B = 0
        plan["frozen"] = {"task": p["frozen"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]}
        plan["lora"] = p["lora"]
    else:
        plan["start"] = {"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]}
    if p.get("start_match"):             # design v21: start from the kept adapter the matching task chose
        from .v21 import matched_state
        plan["start"] = matched_state(ctx, p["start"], p["start_match"])
    if p.get("record_cost"):
        plan["record_cost"] = True
    if p.get("lr") is not None:
        plan["lr"] = p["lr"]
    if p.get("objective") is not None:   # v3 plans carry no key (their plan hashes stay the same)
        plan["objective"] = p["objective"]
    if p.get("snapshot_responses"):
        plan["snapshot_responses"] = list(p["snapshot_responses"])
    if p.get("snapshot_every"):          # design v6: adapters kept every N updates (held-out curve)
        plan["snapshot_every"] = int(p["snapshot_every"])
    if p.get("reward_weight") is not None:   # design v7 rkl_sample_rew: weight of the strict-reward advantage
        plan["reward_weight"] = float(p["reward_weight"])
    if p.get("reward"):                  # design v13: RLVR reward = this score of the response (v3-v12: strict)
        from .v17 import REWARDS as additional_rewards
        if p["plan"] != "rl" or p["reward"] not in ("strict", "lenient", "random", "strict+lang", *additional_rewards):
            raise ValueError(f"{t['id']}: reward {p['reward']!r} (RLVR runs only; strict, lenient, random or "
                             "strict+lang)")
        if p["reward"] in additional_rewards:
            if (not script_language_unit(p["unit"]) or p.get("rollout_max_new") != 2048
                    or p.get("rollout_samples", tr["rl"]["samples"]) != 4):
                raise ValueError("v17 needs a script-based MGSM unit, four samples and cap 2048")
        if p["reward"] == "strict+lang" and p.get("language_id"):   # design v22: Latin units by sentence identification
            if any(not u.startswith("mgsm-") for u in p.get("units") or [p["unit"]]):
                raise ValueError(f"{t['id']}: reward 'strict+lang' needs MGSM units")
        elif p["reward"] == "strict+lang" and not script_language_unit(p["unit"]):   # design v16
            raise ValueError(f"{t['id']}: reward 'strict+lang' needs an MGSM unit whose language measure is the "
                             f"script rule (no language-identifier model at training time); {p['unit']} is not one")
        plan["reward"] = p["reward"]
    if p.get("teacher_adapter"):         # design v15: OPD from the teacher with the frozen adapter of a finished run
        done = ctx.complete(p["teacher_adapter"])
        if done is None:
            raise RuntimeError(f"{p['teacher_adapter']} is not complete")
        plan["teacher_adapter"] = {"task": p["teacher_adapter"], "adapter": done["adapter"],
                                   "sha256": done["adapter_sha256"]}
    if p.get("teacher_routes"):          # design v22: another frozen teacher adapter for each language
        plan["teacher_routes"] = {}
        for u, id in p["teacher_routes"].items():
            done = ctx.complete(id)
            if done is None:
                raise RuntimeError(f"{id} is not complete")
            plan["teacher_routes"][u] = {"task": id, "adapter": done["adapter"], "sha256": done["adapter_sha256"]}
    if p.get("advantage"):               # design v22: RLOO instead of GRPO advantages
        if p["plan"] != "rl" or p["advantage"] != "rloo":
            raise ValueError(f"{t['id']}: advantage {p['advantage']!r} (RLVR runs only; rloo)")
        plan["advantage"] = p["advantage"]
    if p.get("relay"):                   # design v12: second stage, started from a finished run's final adapter
        if not Path(start["adapter"]).exists():
            raise RuntimeError(f"{t['id']}: the final adapter of stage 1 ({p['start']}) is not on disk "
                               f"({start['adapter']}); stage 1 has to be trained again before this run")
        plan["relay"] = dict(p["relay"], stage1=p["start"], stage1_updates=start.get("updates"),
                             stage1_responses=start.get("responses"))
    method = p["plan"]
    m = tr[method]
    plan["rollout"] = {"samples": m["samples"], "max_new": cfg["lengths"]["rollout"], "tag": "r0"}
    if p.get("rollout_samples"):         # design v15 tuning: responses per prompt (RLVR group size, OPD samples)
        plan["rollout"]["samples"] = int(p["rollout_samples"])
    if p.get("rollout_max_new"):         # design v7 length arms: rollout cap = the unit's evaluation cap
        plan["rollout"]["max_new"] = int(p["rollout_max_new"])
    # design v6: "rollout_budget" in the task (None = no response cap, RL stops after its updates) and "updates"
    # replace the v3 values; v3-v5 tasks carry neither key, so their plans are unchanged
    plan["rollout_budget"] = p["rollout_budget"] if "rollout_budget" in p else tr["rollout_budget"]
    if p.get("rollout_budget_per_unit"):      # design v22: a teacher of several languages
        plan["rollout_budget_per_unit"] = p["rollout_budget_per_unit"]
    if p.get("match_gpu"):               # design v10: updates that fit in the reverse-KL run's GPU-seconds
        plan["match_gpu"] = v10_match(ctx, p["match_gpu"])
        updates = plan["match_gpu"]["updates"]
    elif p.get("gpu_budget"):            # design v14: RLVR that stops at a finished OPD run's GPU-seconds
        # design v15: "sources" = several finished runs whose GPU-seconds are summed
        plan["gpu_budget"] = (v15_gpu_budget if "sources" in p["gpu_budget"] else v14_gpu_budget)(ctx, p["gpu_budget"])
        updates = plan["gpu_budget"]["max_updates"]
    elif p.get("token_budget"):          # design v21: OPD that stops at another run's loss tokens
        from .v21 import token_target
        plan["token_budget"] = token_target(ctx, p["token_budget"])
        updates = int(p["updates"])
    else:
        updates = int(p.get("updates") or m["updates"])
    if p.get("config_select"):           # design v15 tuning: the configuration picked on S0 by the selection task
        chosen = (ctx.complete(p["config_select"]) or {}).get("choice")
        if chosen is None:
            raise RuntimeError(f"{p['config_select']} has not picked a configuration")
        plan["lr"] = float(chosen["lr"])
        plan["rollout"]["samples"] = int(chosen["samples"])
        plan["config_select"] = {"task": p["config_select"], **chosen}
        updates = int(p["budget_responses"]) // int(chosen["samples"])
    if p.get("v40"):
        from .v40 import fixed_steps
        plan["steps"] = fixed_steps(ctx, p)
        return plan
    if p.get("v36"):
        from .v36 import fixed_steps
        plan["steps"] = fixed_steps(ctx, p)
        return plan
    if p.get("v35"):
        from .v35 import fixed_steps
        plan["steps"] = fixed_steps(ctx, p)
        return plan
    if p.get("v34") or p.get("v37"):
        from .v34 import fixed_steps
        plan["steps"] = fixed_steps(ctx, p)
        return plan
    if p.get("v32"):
        from .v32 import fixed_steps
        plan["steps"] = fixed_steps(ctx, p)
        return plan
    if p.get("v31"):
        from .v31 import fixed_steps
        plan["steps"] = fixed_steps(ctx, p)
        return plan
    if p.get("units"):                   # design v22: one run over several languages
        from .v22 import mixed_steps
        plan["steps"] = mixed_steps(cfg, p, {u: ctx.stage2_order(seed, u) for u in p["units"]}, updates, method)
        return plan
    if p.get("v30"):
        from .v30 import fixed_steps
        plan["steps"] = fixed_steps(ctx, p)
        return plan
    if p.get("v28"):
        from .v28 import fixed_steps
        plan["steps"] = fixed_steps(ctx, p)
        return plan
    if "v27_arm" in p:
        from .v27 import fixed_steps
        plan["v27_arm"] = p["v27_arm"]
        plan["checkpoint_every"] = 1
        plan["steps"] = fixed_steps(ctx, p, updates)
        return plan
    if "v26_arm" in p:
        from .v26 import fixed_steps
        if method != "rl" or plan.get("reward", "strict") != "strict" or plan["rollout"]["samples"] != 4:
            raise ValueError("v26 requires four responses scored by strict answer correctness")
        plan["v26_arm"] = p["v26_arm"]
        plan["steps"] = fixed_steps(ctx, p, updates)
        return plan
    order = ctx.stage2_order(seed, p["unit"])
    # design v12: a second stage goes over the same items as the next pass (cycle_offset 1: other rollout seeds
    # than the first pass); tasks of v3-v11 carry no such key
    offset = int(p.get("cycle_offset") or 0)
    plan["steps"] = [{"method": method, "item": order[k % len(order)], "unit": p["unit"],
                      "cycle": offset + k // len(order), "condition": p.get("condition") or "T-def"}
                     for k in range(updates)]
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
    extra = {"teacher_frozen": p["teacher_adapter"]} if p.get("teacher_adapter") and p["plan"] == "opd" else {}
    if p.get("teacher_routes"):
        extra["teacher_routes"] = sorted(set(p["teacher_routes"].values()))
    runtime = ctx.runtime(student=p["student"], teacher=p.get("teacher") if p["plan"] in ("opd", "fixed") else None,
                          gpus=t["gpus"], lora=p.get("lora"), frozen=p.get("frozen"),
                          thinking=p.get("thinking", False), **extra)
    lease = getattr(ctx, "lease", None)   # a run whose lease was taken over stops before writing COMPLETE.json
    unit = Unit(runtime, ctx.dataset, plan, out, executor=ctx.executor, identifier=ctx.identifier, lease=lease,
                guard=(lambda: lease.check() or (out / "COMPLETE.json").exists()) if lease is not None else None)
    unit.monitor = getattr(ctx, "monitor", None)
    return unit.run()


def curve_points(complete):
    """(update, adapter, sha256, policy hash) of every point of a v6 run's held-out curve: the start (update 0),
    every kept adapter and the final adapter (when it is not one of them)."""
    pts = []
    for k, snap in sorted((complete.get("update_snapshots") or {}).items(), key=lambda x: int(x[0])):
        pts.append((int(k), snap["adapter"], snap["adapter_sha256"], snap["policy_hash"]))
    if not pts or pts[-1][0] != complete["updates"]:
        pts.append((int(complete["updates"]), complete["adapter"], complete["adapter_sha256"],
                    complete["final_policy_hash"]))
    return pts


def reusable_point(out, name, problems, samples, eval_seed, cap, metadata):
    """Only reuse a matched summary and response set, including legacy files without a digest."""
    from .records import read_rows, summarize_eval
    import gzip
    import zlib
    raw = out / f"{name}.rows.jsonl.gz"
    try:
        info = read_json(out / f"{name}.json")
        expected = {**metadata, "samples": samples, "eval_seed": eval_seed, "max_new_tokens": cap}
        if not isinstance(info, dict) or any(info.get(k) != v for k, v in expected.items()):
            return False
        if "rows_sha256" in info and sha256_file(raw) != info["rows_sha256"]:
            return False
        rows = read_rows(raw)
        def keys(r):
            return r["unit"], r["id"], r.get("set")
        wanted = {(keys(q), j) for q in problems for j in range(samples)}
        if len(rows) != len(problems) * samples or {(keys(r), r["sample"]) for r in rows} != wanted:
            return False
        if "decoding" in metadata and any(not {"entropy", "logprob", "top1"} <= r.keys() for r in rows):
            return False
        return info["combined"] == summarize_eval(rows)["combined"]
    except (FileNotFoundError, EOFError, ValueError, KeyError, TypeError, gzip.BadGzipFile, zlib.error):
        return False


def run_curve(ctx, t, out):
    """Design v6 held-out curve: the fixed first `limit` items of E_u (final-evaluation seeds) at update 0 (start
    adapter), at every kept adapter and at the end. One file pair curve-u<k>.rows.jsonl.gz / .json per point;
    points already written are kept when the task is resumed."""
    from .measure import evaluate
    from .train import load_adapter
    from .util import read_json as _read
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(student=p["student"], thinking=p.get("thinking", False))
    complete = ctx.complete(p["adapter"])
    if complete is None:
        raise RuntimeError(f"{p['adapter']} is not complete")
    plan = _read(ctx.runs / PAIR / p["adapter"] / "plan.json")
    start = ctx.complete(plan["start"]["task"])
    if "v28_start_step" in plan:
        from .v28 import starting_point
        start = starting_point(start, plan["v28_start_step"])
    points = [(0, start["adapter"], start["adapter_sha256"], start["final_policy_hash"])] + curve_points(complete)
    if p.get("split") == "v27-dev":
        from .v27 import development
        problems = development(ctx, p["unit"])
    else:
        problems = ctx.dataset.eval_problems(p["unit"], limit=p["limit"])
    result = {}
    for k, adapter, sha, policy in points:
        name = f"curve-u{k}"
        meta = {"task": t["id"], "unit": p["unit"], "adapter_task": p["adapter"], "update": k,
                "policy_hash": policy}
        if not reusable_point(out, name, problems, p["samples"], cfg["eval"]["eval_seed"],
                              task_max_new(cfg, "eval", p), meta):
            load_adapter(adapter, runtime, sha256=sha)
            evaluate(runtime, problems, role="student", eval_seed=cfg["eval"]["eval_seed"], samples=p["samples"],
                     max_new=task_max_new(cfg, "eval", p), out_dir=out, name=name, executor=ctx.executor,
                     identifier=ctx.identifier, batch_seqs=cfg["runtime"]["sample_batch"], ks=(1,),
                     meta=meta)
        c = _read(out / f"{name}.json")["combined"]
        result[str(k)] = {"update": k, "acc": c["acc"], "strict_acc": c["strict_acc"], "format": c.get("format"),
                          "truncated": c.get("truncated"), "mean_tokens": c.get("mean_tokens"),
                          "items": c["items"], "responses": c["responses"],
                          "rows_sha256": sha256_file(out / f"{name}.rows.jsonl.gz")}
        if p.get("language"):   # design v8: target-language ratio r of the point (MGSM units)
            result[str(k)]["language"] = rows_language(out / f"{name}.rows.jsonl.gz")
        if p.get("thinking"):   # design v11: share of responses whose thinking ended within the cap
            result[str(k)]["think_closed"] = c.get("think_closed")
        if getattr(ctx, "monitor", None):
            ctx.monitor.progress(len(result), len(points), stage="heldout", saved=True)
    return {"curve": True, "points": result, "items": len(problems), "samples": p["samples"],
            "updates": complete["updates"], "series": "heldout_eval"}


def run_eval(ctx, t, out):
    from .measure import evaluate
    from .train import load_adapter
    p, cfg = t["params"], ctx.cfg
    made = None
    if p.get("mix"):   # design v40: a point between two adapters, at twice the rank
        from .v40 import load_mix, mixed_lora
        p = {**p, "lora": mixed_lora(cfg)}
    runtime = ctx.runtime(student=p["student"], lora=p.get("lora"), frozen=p.get("frozen"),
                          thinking=p.get("thinking", False))
    complete = ctx.complete(p["adapter"])
    if complete is None:
        raise RuntimeError(f"{p['adapter']} is not complete")
    if p.get("mix"):
        policy, made = load_mix(ctx, runtime, p)
        complete = dict(complete, final_policy_hash=policy)
    elif p.get("v27_update"):  # fixed-strength prefixes use the same optimizer trajectory
        snap = complete["update_snapshots"][str(p["v27_update"])]
        load_adapter(snap["adapter"], runtime, sha256=snap["adapter_sha256"])
        complete = dict(complete, final_policy_hash=snap["policy_hash"])
    elif p.get("snapshot"):   # v4 learning curve: the adapter saved when the run had used `snapshot` responses
        snap = complete["snapshots"][p["snapshot"]]
        load_adapter(snap["adapter"], runtime, sha256=snap["adapter_sha256"])
        complete = dict(complete, final_policy_hash=snap["policy_hash"])
    elif p.get("start_match"):   # design v21: the kept adapter the matching task chose
        from .v21 import matched_state
        snap = matched_state(ctx, p["adapter"], p["start_match"])
        load_adapter(snap["adapter"], runtime, sha256=snap["sha256"])
        complete = dict(complete, final_policy_hash=snap["policy_hash"])
    else:
        load_adapter(complete["adapter"], runtime, sha256=complete["adapter_sha256"])
    if p.get("split") == "v27-dev":
        from .v27 import development
        problems = development(ctx, p["unit"])
    elif p.get("split") == "indic-math-500":
        from .v28_indic import problems as indic_problems
        problems = indic_problems(ctx.root)
    elif p.get("split") == "dev" and p.get("dev_exclude_seeds"):   # design v15 tuning: F/U of its selection seeds
        problems = ctx.dataset.dev_problems(p["unit"], exclude_seeds=p["dev_exclude_seeds"],
                                            units=list(ctx.cfg["grid"]["units"]))
    elif p.get("split") == "dev":   # design v7 learning-rate choice: the fixed S0 split, not E_u
        problems = v7_dev_problems(ctx, p["unit"])
    else:
        problems = ctx.dataset.eval_problems(p["unit"], limit=p.get("limit") or cfg["eval"].get("limit_per_set"))
    if p.get("v40_prompt"):
        from .v40 import with_prompt
        problems = with_prompt(cfg, problems, p["v40_prompt"])
    samples = p["samples"]
    D = p.get("decoding") or {}   # design v15: recommended decoding (temperature, top_p, top_k, own sampling seed)
    dec = {k: D[k] for k in ("temperature", "top_p", "top_k") if D.get(k) is not None}
    if p.get("prompt_line"):   # design v21: one of the instruction lines of the initial prompt comparison
        from .v21 import line_text
        dec["prompt_line"] = line_text(p["prompt_line"], p["unit"])
    summary = evaluate(runtime, problems, role="student", eval_seed=D.get("eval_seed", cfg["eval"]["eval_seed"]),
                       samples=samples,
                       max_new=task_max_new(cfg, "eval", p), out_dir=out, name="eval", executor=ctx.executor,
                       identifier=ctx.identifier, batch_seqs=cfg["runtime"]["sample_batch"],
                       ks=tuple(k for k in (1, 4, 16) if k <= samples),
                       meta={"task": t["id"], "unit": p["unit"], "adapter_task": p["adapter"],
                             "policy_hash": complete["final_policy_hash"], **({"decoding": D} if D else {}),
                             **({"mix": made} if made else {}),
                             **({"v40_prompt": p["v40_prompt"]} if p.get("v40_prompt") else {}),
                             **({"prompt_line": dec["prompt_line"]} if p.get("prompt_line") else {})},
                       **dec)
    c = summary["combined"]
    result = {"acc": c["acc"], "strict_acc": c["strict_acc"], "combined": c, "per_set": summary["per_set"],
              "samples": samples, "items": c["items"], "rows": str(out / "eval.rows.jsonl.gz"),
              "rows_sha256": sha256_file(out / "eval.rows.jsonl.gz")}
    if p.get("split") in ("dev", "v27-dev"):
        result.update(split=p["split"], item_ids=[x["id"] for x in problems])
    if p.get("language"):   # design v8: target-language ratio r (MGSM units)
        result["language"] = rows_language(out / "eval.rows.jsonl.gz")
    if p.get("thinking"):   # design v11: thinking on; share of responses whose thinking ended within the cap
        result.update(thinking=True, think_closed=c.get("think_closed"), max_new_tokens=task_max_new(cfg, "eval", p))
    elif p.get("max_new"):  # design v16: an evaluation with its own token limit records the limit and the seed
        result.update(max_new_tokens=task_max_new(cfg, "eval", p), eval_seed=summary["eval_seed"])
    return result


def run_teacher_eval(ctx, t, out):
    """Design v13: the frozen teacher itself on E_u (no student, no adapter) with the prompt of `condition`
    (T-def = the student's prompt, the one it reads when it scores OPD responses; T-en on MGSM units), the
    final-evaluation seeds, samples and token caps. Same files and result keys as a student evaluation."""
    from .measure import evaluate
    p, cfg = t["params"], ctx.cfg
    extra = {"teacher_frozen": p["teacher_adapter"]} if p.get("teacher_adapter") else {}   # design v15 domain teacher
    runtime = ctx.runtime(teacher=p["teacher"], **extra)
    problems = ctx.dataset.eval_problems(p["unit"], limit=p.get("limit") or cfg["eval"].get("limit_per_set"))
    samples = p["samples"]
    summary = evaluate(runtime, problems, role="teacher", condition=p["condition"],
                       eval_seed=cfg["eval"]["eval_seed"], samples=samples, max_new=task_max_new(cfg, "eval", p),
                       out_dir=out, name="eval", executor=ctx.executor, identifier=ctx.identifier,
                       batch_seqs=cfg["runtime"]["teacher_sample_batch"],
                       ks=tuple(k for k in (1, 4, 16) if k <= samples),
                       meta={"task": t["id"], "unit": p["unit"], "teacher": p["teacher"], "role": "teacher",
                             "condition": p["condition"]})
    c = summary["combined"]
    result = {"acc": c["acc"], "strict_acc": c["strict_acc"], "combined": c, "per_set": summary["per_set"],
              "samples": samples, "items": c["items"], "rows": str(out / "eval.rows.jsonl.gz"),
              "rows_sha256": sha256_file(out / "eval.rows.jsonl.gz"), "role": "teacher", "teacher": p["teacher"],
              "condition": p["condition"]}
    if p.get("language"):
        result["language"] = rows_language(out / "eval.rows.jsonl.gz")
    return result


def run_probe(ctx, t, out):
    """Design v13 decoding probe of a finished adapter on E_u, one response per item and pass: "greedy" (argmax
    decoding) and "sampled" (temperature 1 with the seed of sample 0 of the final evaluation). Every response row
    stores the mean next-token entropy of the policy along the response (nats), the mean log-probability of the
    produced tokens and the mean top-1 probability. One file pair probe-<pass>.rows.jsonl.gz / .json per pass; a
    pass already written is kept when the task is resumed."""
    from .measure import evaluate
    from .records import read_rows
    from .train import load_adapter
    from .util import read_json as _read
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(student=p["student"])
    complete = ctx.complete(p["adapter"])
    if complete is None:
        raise RuntimeError(f"{p['adapter']} is not complete")
    load_adapter(complete["adapter"], runtime, sha256=complete["adapter_sha256"])
    problems = ctx.dataset.eval_problems(p["unit"], limit=p.get("limit") or cfg["eval"].get("limit_per_set"))
    passes = {}
    # design v14 addition C: one pass per temperature (p["samples"] responses per item, logits / T), named t<T>
    plan = [(f"t{x:g}", None, float(x)) for x in p["temperatures"]] if p.get("temperatures") else \
        [(name, name == "greedy", None) for name in V13_PROBE_PASSES]
    samples = int(p.get("samples") or 1) if p.get("temperatures") else 1
    for name, greedy, temperature in plan:
        file = f"probe-{name}"
        meta = {"task": t["id"], "unit": p["unit"], "adapter_task": p["adapter"], "decoding": name,
                "policy_hash": complete["final_policy_hash"],
                **({"temperature": temperature} if temperature is not None else {})}
        if not reusable_point(out, file, problems, samples, cfg["eval"]["eval_seed"],
                              task_max_new(cfg, "eval", p), meta):
            more = {"temperature": temperature} if temperature is not None else {"greedy": greedy}
            evaluate(runtime, problems, role="student", eval_seed=cfg["eval"]["eval_seed"], samples=samples,
                     max_new=task_max_new(cfg, "eval", p), out_dir=out, name=file, executor=ctx.executor,
                     identifier=ctx.identifier, batch_seqs=cfg["runtime"]["sample_batch"], ks=(1,),
                     stats=True, **more, meta=meta)
        c = _read(out / f"{file}.json")["combined"]
        rows = read_rows(out / f"{file}.rows.jsonl.gz")
        n = sum(r["tokens"] for r in rows)
        passes[name] = {"decoding": name, "acc": c["acc"], "strict_acc": c["strict_acc"], "format": c.get("format"),
                        "truncated": c.get("truncated"), "mean_tokens": c.get("mean_tokens"), "items": c["items"],
                        "responses": c["responses"],
                        # token-weighted over all responses of the pass, and the plain mean over responses
                        **{k: (sum(r[k] * r["tokens"] for r in rows) / n if n else None)
                           for k in ("entropy", "logprob", "top1")},
                        "entropy_per_response": sum(r["entropy"] for r in rows) / len(rows) if rows else None,
                        "rows_sha256": sha256_file(out / f"{file}.rows.jsonl.gz"),
                        **({"temperature": temperature} if temperature is not None else {})}
        if p.get("language"):
            passes[name]["language"] = rows_language(out / f"{file}.rows.jsonl.gz")
    return {"probe": True, "passes": passes, "items": len(problems), "samples": samples, "adapter_task": p["adapter"],
            "policy_hash": complete["final_policy_hash"]}


def rows_language(path):
    """Target-language ratio of an evaluation rows file (design v8, MGSM units): r = mean over the response rows
    with letters (r not None) within each set (MGSM, MSVAMP), then the mean of the set means, as the multilingual
    study's r_acc; language_match = share of responses with r >= 0.5 (same per-set averaging); latin = mean Latin
    letter share. Fractions, None when no row carries the value (math and code units)."""
    from .records import read_rows
    rows = read_rows(path)
    out = {"responses": len(rows)}
    for key, col in (("r", "r"), ("language_match", "language_match"), ("latin", "latin_letter_share")):
        sets = {}
        for r in rows:
            if r.get(col) is not None:
                sets.setdefault(str(r.get("set")), []).append(float(r[col]))
        out[key] = sum(sum(v) / len(v) for v in sets.values()) / len(sets) if sets else None
    out["r_missing"] = sum(r.get("r") is None for r in rows)
    return out
