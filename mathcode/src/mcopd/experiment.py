"""Run grid of design §5 as a resumable queue, and the executor for every task kind.

The queue is rebuilt from the config and the gate files after every task, so blocks that depend on a stage-0
decision appear only once that decision file exists. A task is finished when its COMPLETE.json exists and is skipped
afterwards. Outputs: runs/<pair>/<task id>/.

Task kinds
  scorer           CPU: reference solutions of every stored code item through the executor, math references through
                   the scorer (the scorer gate of design §2.2)
  measure          generation + scoring on stage-0 items (S0-a, S0-b, handoff p_t / c^S_t)
  teacher_targets  teacher samples on F or U items and the verified SFT targets built from them
  train            one SFT / OPD / RL / mixed unit (train.Unit)
  eval             a checkpoint on one evaluation set (E_t, HumanEval; 4 samples, temperature 1)
  conv_shift       teacher T-conv vs T-def distributions on handoff-student samples (design §4 M0): marker-token
                   mass and KL(T-conv || T-def) at convention positions and elsewhere
  gate             stage-0 / conditional decisions (gates.py), CPU only

Task ids name the unit t (and for evaluations the evaluation set): s0a/student/<t>, s0a/teacher-<c>/<t>,
s0b/<line>/<t>, targets/<c>/<F|U>-s<seed>/<t>, handoff/s<seed>-u<updates>, start/s<seed>-u<updates>/<set>,
p/s<seed>-u<updates>/<t>, g/<opd|rl>-<t>-s<seed>/eval-<set>, gref/sft-<t>-s<seed>, i/<sft|opd>-tconv-<t>-s<seed>,
k/opd-tpriv-<t>-s<seed>, a/<matched|swapped>-s<seed>, w/<sft|rl>-<W|N>-s<seed>, b/opdmask-tconv-<t>-s<seed>.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import time
import traceback

from . import gates as G
from . import gpu_check
from .data import Dataset
from .records import read_rows
from .util import domain_of, length_group, read_json, sha256_file, shuffled, stable_seed, \
    write_json

CONDITIONS = ("T-def", "T-conv", "T-priv")
GATES_SOURCE = Path(__file__).with_name("gates.py")


def deep_update(base, extra):
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path=None, overrides=None):
    default = Path(__file__).resolve().parents[2] / "configs" / "default.json"
    cfg = read_json(default)
    for part in (str(path).split(",") if path else []):  # "a.json,b.json": merged left to right
        if part and Path(part).resolve() != default.resolve():
            cfg = deep_update(cfg, read_json(part))
    return deep_update(cfg, overrides)


def task(id, block, kind, pair="main", deps=(), hours=0., **params):
    return {"id": id, "block": block, "kind": kind, "pair": pair, "deps": list(deps), "hours": hours,
            "params": params}


def max_new(cfg, which, unit):
    """Token limit of `which` ("eval", "stage0", "targets", "rollout") for a unit or evaluation set."""
    return int(cfg["lengths"][which][length_group(unit)])


class Context:
    def __init__(self, cfg, *, root=None):
        self.cfg = cfg
        self.root = Path(root or ".")
        self.runs = self.root / cfg["paths"]["runs"]
        self._dataset = None
        self._runtime = {}
        self._executor = None

    # ------------------------------------------------------------ data
    @property
    def dataset(self):
        if self._dataset is None:
            self._dataset = Dataset.load(self.root / self.cfg["paths"]["data"])
        return self._dataset

    @property
    def executor(self):
        if self._executor is None:
            from .codeexec import configure
            self._executor = configure(self.cfg.get("code"))
        return self._executor

    def splits(self, seed, unit):
        s = self.cfg["splits"]
        return self.dataset.splits(seed, unit, split_seed=s["split_seed"], sizes=s)

    def stage2_order(self, seed, unit):
        return shuffled(self.splits(seed, unit)["U"], seed, "stage2-order", unit)

    # ------------------------------------------------------------ files
    def dir(self, t):
        return self.runs / t["pair"] / t["id"]

    def done(self, t):
        return (self.dir(t) / "COMPLETE.json").exists()

    def complete(self, pair, id):
        path = self.runs / pair / id / "COMPLETE.json"
        return read_json(path) if path.exists() else None

    def gate(self, pair, name):
        return self.complete(pair, f"gates/{name}")

    # ------------------------------------------------------------ models
    def runtime(self, pair):
        if pair not in self._runtime:
            from .runtime import Runtime
            for other in list(self._runtime):
                del self._runtime[other]
            self._gc()
            models = {**self.cfg["model_pairs"][pair], "revisions": self.cfg.get("model_revisions") or {}}
            self._runtime[pair] = Runtime(models, self.cfg["runtime"], adapter_seed=stable_seed(0, "adapter"))
        return self._runtime[pair]

    @staticmethod
    def _gc():
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ================================================================ queue
def _hours(cfg, key, count=1.):
    return cfg["estimates_hours"][key] * count


def _gen_hours(cfg, generations, role):
    per = cfg["estimates_hours"]["teacher_generations_per_hour" if role == "teacher" else "student_generations_per_hour"]
    return generations / per


def _eval_hours(cfg, name):
    return _hours(cfg, "eval_E", min(1., len_eval(cfg, name) / 500.))


def len_eval(cfg, name):
    return {"kc-leetcode": 250, "kc-algorithm": 250, "kc-taco": 250, "humaneval": 164}.get(name, 500)


def final_stage0(ctx, pair="main"):
    """The latest stage-0 decision file (handoff 32, or 48 after a format-gate extension)."""
    cfg = ctx.cfg
    for updates in (cfg["train"]["handoff"]["extended_updates"], cfg["train"]["handoff"]["updates"]):
        decision = ctx.gate(pair, f"a-u{updates}")
        if decision is not None:
            return decision
    return None


def s0b_conditions(cfg, unit):
    from .prompts import S0B_LINES
    return [c for c in cfg["stage0"]["s0b_conditions"] if c in S0B_LINES[domain_of(unit)]]


def stage0_tasks(ctx, pair="main", units=None, seeds=None):
    """S0-a, S0-b, scorer, teacher targets on F, handoff units, handoff SFT, start evaluation, p-measurement,
    convention shift, gates A, S0-d and gates B (main pair). For pair x a reduced version (S0-a T-def, handoff,
    start)."""
    cfg = ctx.cfg
    S, E = cfg["stage0"], cfg["eval"]
    units = list(units or cfg["units"])
    seeds = list(seeds or cfg["seeds"]["grid"])
    n_s0 = cfg["splits"]["S0"] * S["samples"]
    out = []
    if pair == "main":
        out.append(task("s0/scorer", "S0-a", "scorer", pair, hours=_hours(cfg, "scorer")))
    for u in units:
        out.append(task(f"s0a/student/{u}", "S0-a", "measure", pair, hours=_gen_hours(cfg, n_s0, "student"),
                        role="initial", condition="T-def", unit=u, items="S0"))
    conditions = CONDITIONS if pair == "main" else ("T-def",)
    for c in conditions:
        for u in units:
            out.append(task(f"s0a/teacher-{c}/{u}", "S0-a", "measure", pair, hours=_gen_hours(cfg, n_s0, "teacher"),
                            role="teacher", condition=c, unit=u, items="S0"))
    if pair == "main":
        for u in units:
            for c in s0b_conditions(cfg, u):
                out.append(task(f"s0b/{c}/{u}", "S0-b", "measure", pair, hours=_gen_hours(cfg, n_s0, "student"),
                                role="initial", condition=c, unit=u, items="S0"))
    out += handoff_chain(ctx, pair, seeds, units, block="S0-c", gate_seeds=seeds)
    return out


def start_sets(cfg, units):
    """Evaluation sets of a handoff checkpoint: its units, plus HumanEval when a code unit is among them."""
    extra = [s for s in cfg["eval"]["aux_sets"] if any(domain_of(u) == domain_of(s) for u in units)]
    return list(units) + [s for s in extra if s not in units]


def handoff_chain(ctx, pair, seeds, units, *, block, gate_seeds, measure=True):
    """Teacher targets on F, the handoff-unit decision (from gate_seeds), handoff SFT, start evaluation,
    p-measurement (and the convention shift for the first seed)."""
    cfg = ctx.cfg
    T, E, S = cfg["teacher_targets"], cfg["eval"], cfg["stage0"]
    out = []
    for seed in sorted(set(seeds) | set(gate_seeds)):
        for u in units:
            out.append(task(f"targets/T-def/F-s{seed}/{u}", block, "teacher_targets", pair,
                            hours=_gen_hours(cfg, cfg["splits"]["F"] * T["samples"], "teacher"),
                            condition="T-def", unit=u, itemset="F", seed=seed))
    hu_id = "gates/handoff-units-" + "-".join(map(str, gate_seeds))
    out.append(task(hu_id, block, "gate", pair, deps=[f"targets/T-def/F-s{s}/{u}" for s in gate_seeds for u in units],
                    name="handoff_units", seeds=list(gate_seeds), units=units))
    decision = ctx.complete(pair, hu_id)
    if decision is None:
        return out
    hunits = decision["units"]
    updates = handoff_updates(ctx, pair)
    for seed in seeds:
        h = f"handoff/s{seed}-u{updates}"
        out.append(task(h, block, "train", pair, deps=[f"targets/T-def/F-s{seed}/{u}" for u in hunits],
                        hours=_hours(cfg, "sft_32x8", updates / 32), plan="handoff", seed=seed, units=hunits,
                        updates=updates))
        if not measure:
            continue
        for s in start_sets(cfg, hunits):
            out.append(task(f"start/s{seed}-u{updates}/{s}", block, "eval", pair, deps=[h], hours=_eval_hours(cfg, s),
                            adapter=h, set=s, eval_seed=E["eval_seed"]))
        for u in hunits:
            out.append(task(f"p/s{seed}-u{updates}/{u}", block, "measure", pair, deps=[h],
                            hours=_gen_hours(cfg, cfg["splits"][S["p_items"]] * S["samples"], "student"),
                            role="student", adapter=h, condition="T-def", unit=u, items=S["p_items"], seed=seed,
                            keep_ids=(seed == seeds[0])))
    if pair == "main" and measure:
        seed0 = seeds[0]
        for u in hunits:
            out.append(task(f"shift/s{seed0}-u{updates}/{u}", block, "conv_shift", pair,
                            deps=[f"p/s{seed0}-u{updates}/{u}"], hours=_hours(cfg, "conv_shift"), unit=u,
                            seed=seed0, measure=f"p/s{seed0}-u{updates}/{u}"))
    return out


def handoff_updates(ctx, pair):
    cfg = ctx.cfg
    base = cfg["train"]["handoff"]["updates"]
    first = ctx.gate(pair, f"a-u{base}")
    if first is not None and first.get("extend_handoff"):
        return cfg["train"]["handoff"]["extended_updates"]
    return base


def stage0_gate_tasks(ctx, tasks):
    cfg = ctx.cfg
    updates = handoff_updates(ctx, "main")
    deps = [t["id"] for t in tasks if t["pair"] == "main" and (t["block"] in ("S0-a", "S0-b")
            or t["id"].startswith(("start/", "p/", "shift/")) and f"-u{updates}/" in t["id"])]
    deps += [t["id"] for t in tasks if t["id"].startswith("gates/handoff-units")]
    out = [task(f"gates/a-u{updates}", "S0-c", "gate", "main", deps=deps, name="stage0_a", updates=updates)]
    decision = ctx.gate("main", f"a-u{updates}")
    if decision is None or not decision.get("proceed"):
        return out
    seed0 = cfg["seeds"]["grid"][0]
    handoff = f"handoff/s{seed0}-u{updates}"
    s0d_ids = []
    for u in decision["selection"]["S0d"]:
        for method in ("opd", "rl"):
            for tag in cfg["stage0"]["s0d_tags"]:
                id = f"s0d/{method}-{u}-{tag}"
                out.append(task(id, "S0-d", "train", deps=[handoff], hours=_hours(cfg, f"{method}_128"),
                                plan=method, seed=seed0, unit=u, start=handoff, condition="T-def", tag=tag))
                out.append(task(f"{id}/eval-{u}", "S0-d", "eval", deps=[id], hours=_eval_hours(cfg, u), adapter=id,
                                set=u, eval_seed=cfg["eval"]["eval_seed"]))
                s0d_ids.append(f"{id}/eval-{u}")
    out.append(task("gates/b", "S0-d", "gate", deps=s0d_ids, name="stage0_b", updates=updates))
    return out


def second_stage(ctx, id, block, plan, *, seed, unit, start, eval_sets, condition="T-def", tag="r0", deps=(),
                 extra=None, cross_sets=()):
    """One training task and its evaluations: eval_sets in `block`, cross_sets (other domain) in block G-x."""
    cfg = ctx.cfg
    key = {"opd": "opd_128", "opd_mask": "opd_128", "rl": "rl_128", "sft_continue": "sft_128x8", "mixed": "opd_128",
           "washout_sft": "sft_32x8"}[plan]
    out = [task(id, block, "train", deps=[start] + list(deps) if start else list(deps), hours=_hours(cfg, key),
                plan=plan, seed=seed, unit=unit, start=start, condition=condition, tag=tag, **(extra or {}))]
    for s, b in [(s, block) for s in eval_sets] + [(s, "G-x") for s in cross_sets]:
        out.append(task(f"{id}/eval-{s}", b, "eval", deps=[id], hours=_eval_hours(cfg, s), adapter=id, set=s,
                        eval_seed=cfg["eval"]["eval_seed"]))
    return out


def own_sets(cfg, unit):
    """E_t of a unit plus its auxiliary sets (mbpp: HumanEval)."""
    return [unit] + list(cfg["eval"]["aux"].get(unit, []))


def cross_sets(cfg, unit):
    """G-x: math runs on the code sets, code runs on the math sets (design §4 G-x)."""
    return list(cfg["eval"]["cross"][domain_of(unit)])


def parallel_blocks(cfg):
    """True: after stage 0 every block is queued at once and gates only label results (configs/h100.json)."""
    return bool(cfg.get("queue", {}).get("parallel_blocks", False))


def m3_pilot_plan(ctx, a):
    """The two included units with the highest and lowest p (ties: unit order) and the first seeds."""
    cfg = ctx.cfg
    ranked = sorted(a["included"], key=lambda u: (a["p"][u], cfg["units"].index(u)))
    seeds = cfg["seeds"]["grid"][:cfg["gates"]["m3_pilot_seeds"]]
    return {"high_p": ranked[-1], "low_p": ranked[0], "seeds": seeds} if len(ranked) >= 2 else None


def grid_tasks(ctx, a, b):
    """Blocks G, G-ref, G-x, I, K, then the conditional blocks A, W, B and X.

    Sequential mode: G starts with the M3 pilot (highest-p and lowest-p units, two seeds); the rest of G runs
    only after gates/m3-pilot says go, except the OPD runs that M1b and M4 use as their T-def arm. Blocks I, K, A,
    W and B wait for their gates. Parallel mode (queue.parallel_blocks): G covers all handoff units and the six grid
    seeds, and every block is queued at once; the gate files are still written and the analysis uses them to label
    each result as a verdict or a record. G-x (cross-domain evaluation) covers the grid runs of the base grid seeds."""
    cfg = ctx.cfg
    par = parallel_blocks(cfg)
    updates = a["handoff_updates"]
    sel = a["selection"]
    all_seeds = cfg["seeds"]["grid"] + cfg["seeds"]["grid_extra"]
    count = len(all_seeds) if par else b["grid_seed_count"]
    seeds = all_seeds[:count]
    grid_units = list(a["handoff_units"]) if par else list(a["included"])
    out = []
    if count > len(cfg["seeds"]["grid"]):
        extra = seeds[len(cfg["seeds"]["grid"]):]
        out += handoff_chain(ctx, "main", extra, cfg["units"], block="G", gate_seeds=cfg["seeds"]["grid"])
    T = cfg["teacher_targets"]
    imprint_go = par or a["imprint"]["outcome"] == "go"
    gap_go = par or a["gap"]["outcome"] == "go"
    pilot_plan = m3_pilot_plan(ctx, a)
    pilot = ctx.gate("main", "m3-pilot")
    full_grid = par or (pilot is not None and pilot.get("go"))
    keep_opd = set(sel["M1"]) | (set(sel["M4"]) if gap_go else set())

    def in_pilot(u, seed):
        return pilot_plan is not None and u in (pilot_plan["high_p"], pilot_plan["low_p"]) \
            and seed in pilot_plan["seeds"]

    for seed in seeds:
        h = f"handoff/s{seed}-u{updates}"
        cross = seed in cfg["seeds"]["grid"]
        for u in grid_units:
            for method in ("opd", "rl"):
                if not (full_grid or in_pilot(u, seed) or (method == "opd" and u in keep_opd)):
                    continue
                out += second_stage(ctx, f"g/{method}-{u}-s{seed}", "G", method, seed=seed, unit=u, start=h,
                                    eval_sets=own_sets(cfg, u), cross_sets=cross_sets(cfg, u) if cross else ())
            if not (full_grid or u in sel["M1"]):
                continue
            tid = f"targets/T-def/U-s{seed}/{u}"
            out.append(task(tid, "G-ref", "teacher_targets",
                            hours=_gen_hours(cfg, cfg["splits"]["U"] * T["samples"], "teacher"),
                            condition="T-def", unit=u, itemset="U", seed=seed))
            out += second_stage(ctx, f"gref/sft-{u}-s{seed}", "G-ref", "sft_continue", seed=seed, unit=u, start=h,
                                eval_sets=[u], deps=[tid])
        if imprint_go:
            for u in sel["M1"]:
                tid = f"targets/T-conv/U-s{seed}/{u}"
                out.append(task(tid, "I", "teacher_targets",
                                hours=_gen_hours(cfg, cfg["splits"]["U"] * T["samples"], "teacher"),
                                condition="T-conv", unit=u, itemset="U", seed=seed))
                out += second_stage(ctx, f"i/sft-tconv-{u}-s{seed}", "I", "sft_continue", seed=seed, unit=u, start=h,
                                    eval_sets=[u], condition="T-conv", deps=[tid])
                out += second_stage(ctx, f"i/opd-tconv-{u}-s{seed}", "I", "opd", seed=seed, unit=u, start=h,
                                    eval_sets=[u], condition="T-conv")
        if gap_go:
            for u in sel["M4"]:
                out += second_stage(ctx, f"k/opd-tpriv-{u}-s{seed}", "K", "opd", seed=seed, unit=u, start=h,
                                    eval_sets=[u], condition="T-priv")
    if pilot is None and pilot_plan is not None:
        deps = [f"g/{m}-{u}-s{s}/eval-{u}" for m in ("opd", "rl") for u in (pilot_plan["high_p"], pilot_plan["low_p"])
                for s in pilot_plan["seeds"]]
        out.append(task("gates/m3-pilot", "G", "gate", deps=deps, name="m3_pilot"))
    if par or pilot is not None:  # gates/m5 needs the whole grid listed, so it waits for the pilot decision
        grid_eval = [t["id"] for t in out if t["block"] == "G" and t["kind"] == "eval"]
        out.append(task("gates/m5", "A", "gate", deps=grid_eval + ["gates/b"], name="allocation"))
    m5 = ctx.gate("main", "m5")
    if par or (m5 and m5.get("go")):
        aseeds = cfg["seeds"]["allocation"]
        out += handoff_chain(ctx, "main", aseeds, cfg["units"], block="A", gate_seeds=cfg["seeds"]["grid"],
                             measure=False)
        groups = sel["M5"]
        for seed in aseeds:
            h = f"handoff/s{seed}-u{updates}"
            for arm in ("matched", "swapped"):
                out += second_stage(ctx, f"a/{arm}-s{seed}", "A", "mixed", seed=seed, unit=None, start=h,
                                    eval_sets=groups["A"] + groups["B"], extra={"arm": arm, "groups": groups})
    out += washout_tasks(ctx, a)
    m2b = ctx.gate("main", "m2b")
    if m2b is None and imprint_go:
        deps = [t["id"] for t in out if t["block"] == "I" and t["kind"] == "eval"]
        deps += [f"g/opd-{u}-s{s}/eval-{u}" for u in sel["M1"] for s in seeds]
        out.append(task("gates/m2b", "B", "gate", deps=deps, name="m2b"))
    if par or (m2b is not None and m2b.get("go")):
        for seed in seeds[:4]:
            for u in sel["B"]:
                out += second_stage(ctx, f"b/opdmask-tconv-{u}-s{seed}", "B", "opd_mask", seed=seed, unit=u,
                                    start=f"handoff/s{seed}-u{updates}", eval_sets=[u], condition="T-conv")
    out += x_tasks(ctx, a)
    return out


def washout_tasks(ctx, a):
    """Block W (design §4 M6): handoff SFT on math + code units (arm W) or on the math units only (arm N), then the
    same gsm8k RL; the code units' accuracy and format are measured at SFT end (eval seeds a and b) and after RL."""
    cfg = ctx.cfg
    m6 = a["selection"]["M6"]
    wseeds = cfg["seeds"]["washout"]
    pilots = wseeds[:cfg["gates"]["washout_pilot_seeds"]]
    E = cfg["eval"]
    out = []
    for seed in wseeds:
        for u in m6["W"]:
            out.append(task(f"targets/T-def/F-s{seed}/{u}", "W", "teacher_targets",
                            hours=_gen_hours(cfg, cfg["splits"]["F"] * cfg["teacher_targets"]["samples"], "teacher"),
                            condition="T-def", unit=u, itemset="F", seed=seed))
    gate = ctx.gate("main", "m6")
    go = parallel_blocks(cfg) or bool(gate and gate.get("go"))
    for seed in wseeds:
        if seed not in pilots and not go:
            continue
        for arm in ("W", "N"):
            sft = f"w/sft-{arm}-s{seed}"
            out.append(task(sft, "W", "train", deps=[f"targets/T-def/F-s{seed}/{u}" for u in m6[arm]],
                            hours=_hours(cfg, "sft_32x8"), plan="washout_sft", seed=seed, units=m6[arm]))
            for s in m6["eval"]:
                for which, es in (("a", E["eval_seed"]), ("b", E["second_eval_seed"])):
                    out.append(task(f"{sft}/eval-{which}-{s}", "W", "eval", deps=[sft], hours=_eval_hours(cfg, s),
                                    adapter=sft, set=s, eval_seed=es))
            if go:
                out += second_stage(ctx, f"w/rl-{arm}-s{seed}", "W", "rl", seed=seed, unit=m6["rl"], start=sft,
                                    eval_sets=list(m6["eval"]) + [m6["rl"]])
    if gate is None:
        deps = [f"w/sft-{arm}-s{s}/eval-a-{u}" for s in pilots for arm in ("W", "N") for u in m6["eval"]]
        out.append(task("gates/m6", "W", "gate", deps=deps, name="washout"))
    return out


def x_tasks(ctx, a):
    cfg = ctx.cfg
    units = a["selection"]["X"]
    seeds = cfg["seeds"]["x"]
    out = stage0_tasks(ctx, "x", units=units, seeds=seeds)
    for t in out:
        t["block"] = "X"
    decision = ctx.complete("x", "gates/handoff-units-" + "-".join(map(str, seeds)))
    if decision is None:
        return out
    updates = cfg["train"]["handoff"]["updates"]
    for seed in seeds:
        for u in decision["units"]:
            for method in ("opd", "rl"):
                for t in second_stage(ctx, f"g/{method}-{u}-s{seed}", "X", method, seed=seed, unit=u,
                                      start=f"handoff/s{seed}-u{updates}", eval_sets=[u]):
                    t["pair"] = "x"
                    out.append(t)
    return out


def build_queue(ctx):
    tasks = stage0_tasks(ctx, "main")
    tasks += stage0_gate_tasks(ctx, tasks)
    a, b = final_stage0(ctx), ctx.gate("main", "b")
    if a is not None and a.get("proceed") and (parallel_blocks(ctx.cfg) or (b is not None and b.get("grid_seed_count"))):
        tasks += grid_tasks(ctx, a, b)
    seen, unique = set(), []
    for t in tasks:
        key = (t["pair"], t["id"])
        if key not in seen:
            seen.add(key)
            unique.append(t)
    return unique


PENDING_BLOCKS = {  # design §5 run counts, shown by the dry run before the gates exist
    "S0-c+": ("handoff SFT x4, start evaluation x44 and p-measurement x40, convention shift x10",
              lambda c: 4 * _hours(c, "sft_32x8") + 44 * _hours(c, "eval_E")
              + 40 * _gen_hours(c, c["splits"]["S0"] * c["stage0"]["samples"], "student") + 10 * _hours(c, "conv_shift")),
    "S0-d": ("16 reruns (gsm8k, mbpp x OPD, RL x 4) + evaluations",
             lambda c: 8 * (_hours(c, "opd_128") + _hours(c, "rl_128")) + 16 * _hours(c, "eval_E")),
    "G": ("80 runs + 88 evals", lambda c: 40 * (_hours(c, "opd_128") + _hours(c, "rl_128")) + 88 * _hours(c, "eval_E")),
    "G-ref": ("40 SFT runs + teacher targets on U", lambda c: 40 * (_hours(c, "sft_128x8") + _hours(c, "eval_E"))
              + 40 * _gen_hours(c, c["splits"]["U"] * 4, "teacher")),
    "G-x": ("80 runs: math on mbpp + HumanEval, code on gsm8k (evaluation only)",
            lambda c: (96 + 32) * _hours(c, "eval_E")),
    "I": ("32 runs (OPD T-conv, SFT T-conv)", lambda c: 16 * (_hours(c, "opd_128") + _hours(c, "sft_128x8"))
          + 32 * _hours(c, "eval_E") + 16 * _gen_hours(c, c["splits"]["U"] * 4, "teacher")),
    "K": ("16 OPD T-priv runs", lambda c: 16 * (_hours(c, "opd_128") + _hours(c, "eval_E"))),
    "A": ("16 mixed runs, 4-unit evaluation (conditional)", lambda c: 16 * (_hours(c, "opd_128") + 4 * _hours(c, "eval_E"))),
    "W": ("16 SFT + 16 gsm8k RL, code evaluation (conditional)", lambda c: 16 * (_hours(c, "sft_32x8") + _hours(c, "rl_128"))
          + 16 * 7 * _hours(c, "eval_E")),
    "X": ("second pair: stage 0 + 16 runs", lambda c: 2. + 16 * (_hours(c, "opd_128") + _hours(c, "eval_E"))),
    "B": ("8 masked-OPD runs (conditional)", lambda c: 8 * (_hours(c, "opd_128") + _hours(c, "eval_E"))),
}


def dry_run(ctx):
    tasks = build_queue(ctx)
    lines, total, left = [], 0., 0.
    blocks = {}
    for t in tasks:
        state = "done" if ctx.done(t) else ("ready" if all(ctx.complete(t["pair"], d) for d in t["deps"]) else "waiting")
        lines.append(f"{state:7s} {t['pair']:4s} {t['block']:6s} {t['kind']:15s} {t['hours']:6.2f}h  {t['id']}")
        total += t["hours"]
        left += 0 if state == "done" else t["hours"]
        blocks.setdefault(t["block"], [0, 0.])
        blocks[t["block"]][0] += 1
        blocks[t["block"]][1] += t["hours"]
    pending = []
    ids = {t["id"] for t in tasks}
    for name, (what, hours) in PENDING_BLOCKS.items():
        present = (any(i.startswith("handoff/") for i in ids) if name == "S0-c+" else name in blocks)
        if not present:
            pending.append((name, what, hours(ctx.cfg)))
    return {"tasks": tasks, "lines": lines, "total_hours": total, "remaining_hours": left, "blocks": blocks,
            "pending_blocks": pending}


def next_task(ctx, tasks, leases=None, skip=()):
    for t in tasks:
        if ctx.done(t) or (t["pair"], t["id"]) in skip:
            continue
        if leases is not None and (leases.failed(t) or leases.held(t)):
            continue
        if all(ctx.complete(t["pair"], d) is not None for d in t["deps"]):
            return t
    return None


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
        return gpu_check.node_fault(error, group=True, log=log)   # group: only for a worker with several GPUs
    except Exception as problem:  # noqa: BLE001
        log(f"the GPU check itself failed ({type(problem).__name__}: {problem}); this GPU stays in use")
        return None


def run_queue(ctx, *, max_tasks=None, log=print, stop_file=None, leases=None, wait=False, poll=60.,
              max_streak=3):
    """Run ready tasks until none is left. With `leases` (several workers on one runs/ directory) a task is taken
    only under its lease, a failing task is recorded and retried up to the failure limit, and with `wait` the
    worker sleeps while other workers hold tasks that may unlock more work. A worker stops after `max_streak`
    failures in a row (a broken environment would otherwise mark every task failed), and after one when its GPU
    no longer computes (ctx.node_fault; not counted against the task)."""
    ctx.node_fault = None
    finished, streak, skip = 0, 0, set()
    kinds = set()   # of the failures in a row: work of another kind comes first, one bad model must not end the worker

    def kind(x):
        return x["kind"], x["pair"], *(x["params"].get(k) for k in ("student", "teacher", "method"))
    while max_tasks is None or finished < max_tasks:
        if stop_file and Path(stop_file).exists():
            log(f"stop file {stop_file} found; stopping")
            break
        tasks = build_queue(ctx)
        t = next_task(ctx, tasks, leases, skip)
        if t is not None and kind(t) in kinds:
            t = next_task(ctx, [x for x in tasks if kind(x) not in kinds], leases, skip) or t
        lease = None
        if t is not None and leases is not None:
            try:
                lease = leases.acquire(t)
            except OSError as error:
                log(f"lease error on {t['pair']}/{t['id']}: {error}")
            if lease is None:
                skip.add((t["pair"], t["id"]))  # taken by another worker, or not removable: try the next task
                continue
            if ctx.done(t):  # finished by the previous owner just before its lease went away
                lease.release()
                continue
        if t is None:
            waiting = [x for x in tasks if not ctx.done(x)]
            running = leases.live() if leases is not None else []
            if wait and (running or skip):
                log(f"waiting: {len(running)} task(s) running on other workers, {len(waiting)} unfinished")
                skip.clear()
                time.sleep(poll)
                continue
            failed = [x["id"] for x in waiting if leases is not None and leases.failed(x)]
            log(f"queue idle: {len(waiting)} unfinished task(s) wait on gates or missing inputs"
                + (f"; {len(failed)} stopped after repeated failures: {', '.join(failed[:10])}" if failed else ""))
            break
        began = time.monotonic()
        _reset_peak()
        log(f"start {t['pair']}/{t['id']} ({t['kind']}, est {t['hours']:.2f}h)")
        try:
            execute(ctx, t)
        except Exception as error:  # noqa: BLE001 - recorded, then the worker moves on
            if leases is None:
                raise
            text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
            free_models(ctx, error)
            fault = gpu_fault(ctx, text, log)
            count = leases.record_failure(t, error, node_fault=fault)
            log(f"FAIL  {t['pair']}/{t['id']} ({count}/{leases.max_failures}): {type(error).__name__}: {error}")
            if fault:
                log(f"NODE FAULT, stopping this worker: {fault}. Not counted against {t['id']}; it goes on from what "
                    "it saved on another GPU")
                ctx.node_fault = fault
                break
            streak += 1
            kinds.add(kind(t))
            if streak >= max_streak:
                log(f"stopping this worker: {streak} failures in a row (details: runs/.failures/)")
                break
            continue
        finally:
            if lease is not None:
                lease.release()
        streak = 0
        kinds.clear()
        skip.clear()
        log(f"done  {t['pair']}/{t['id']} in {(time.monotonic() - began) / 3600:.3f}h")
        with open(ctx.runs / "queue.log", "a") as handle:
            handle.write(json.dumps({"task": t["id"], "pair": t["pair"], "hours": (time.monotonic() - began) / 3600,
                                     "worker": leases.worker if leases is not None else None,
                                     "peak_gpu_gb": _peak_gpu_gb(),
                                     "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")
        finished += 1
    return finished


def _reset_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


def _peak_gpu_gb():
    try:
        import torch
        return round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def _iso_seconds(text):
    try:
        return time.mktime(time.strptime(text[:19], "%Y-%m-%dT%H:%M:%S"))
    except (TypeError, ValueError):
        return None


def _duration_hours(out):
    """Wall hours of a finished task: task.json is written when it starts, COMPLETE.json when it ends.
    A task resumed after a kill counts from its last start, so this is a rough figure."""
    try:
        return max(0., ((out / "COMPLETE.json").stat().st_mtime - (out / "task.json").stat().st_mtime) / 3600.)
    except OSError:
        return None


def _train_progress(out):
    """(updates done, updates planned) of a running train task, from plan.json and latest.json."""
    try:
        total = len(read_json(out / "plan.json")["steps"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    try:
        done = int(read_json(out / "latest.json")["step"])
    except (OSError, ValueError, KeyError, TypeError):
        done = 0
    return done, total


def status(ctx, leases):
    """Everything `queue status` prints: totals, per-block counts, running tasks with progress, failures,
    what the waiting tasks wait on, and the time left measured from the tasks this cluster has finished."""
    tasks = build_queue(ctx)
    running = {(r.get("pair"), r.get("task")): r for r in leases.live()}
    failed_by_key = {(f.get("pair"), f.get("task")): f for f in leases.failed_list()}
    rows, totals = {}, {k: 0 for k in ("done", "running", "ready", "waiting", "failed")}
    measured = {}  # (block, kind) and kind -> finished wall hours
    waiting_on, states = {}, []
    last_finished = None
    for t in tasks:
        if ctx.done(t):
            state = "done"
            try:
                last_finished = max(last_finished or 0., (ctx.dir(t) / "COMPLETE.json").stat().st_mtime)
            except OSError:
                pass
            h = _duration_hours(ctx.dir(t))
            if h is not None:
                measured.setdefault((t["block"], t["kind"]), []).append(h)
                measured.setdefault(t["kind"], []).append(h)
        elif (t["pair"], t["id"]) in running:
            state = "running"
        elif leases.failed(t):
            state = "failed"
        else:
            missing = [d for d in t["deps"] if ctx.complete(t["pair"], d) is None]
            if not missing:
                state = "ready"
            else:
                state = "waiting"
                first = missing[0]
                gate = first if first.startswith("gates/") else None
                key = (f"gate {t['pair']}/{gate}" if gate else
                       f"earlier tasks {t['pair']}/{first.split('/')[0]}/... (e.g. {first})")
                waiting_on[key] = waiting_on.get(key, 0) + 1
        states.append((t, state))
        name = f"{t['pair']}/{t['block']}"
        row = rows.setdefault(name, {k: 0 for k in ("done", "running", "ready", "waiting", "failed")})
        row[state] += 1
        totals[state] += 1

    def estimate(t, slow=False):
        for key in ((t["block"], t["kind"]), t["kind"]):
            values = measured.get(key)
            if values and len(values) >= 2:
                if slow:   # the slowest quarter of the measured times of this kind
                    v = sorted(values)
                    return v[min(len(v) - 1, int(round(.75 * (len(v) - 1))))], True
                return sum(values) / len(values), True
        return float(t.get("hours") or 0.), False

    left, left_high, measured_share, run_rows = 0., 0., [0, 0], []
    block_end = {}   # block -> (low, high) GPU-hours of all unfinished work up to its last task in queue order
    for t, state in states:
        if state == "done":
            continue
        h, real = estimate(t)
        h_high = estimate(t, slow=True)[0]
        if state == "running":
            prog = _train_progress(ctx.dir(t)) if t["kind"] == "train" else None
            if prog and prog[1]:
                h *= max(0., 1. - prog[0] / prog[1])
                h_high *= max(0., 1. - prog[0] / prog[1])
            r = running[(t["pair"], t["id"])]
            started = _iso_seconds(r.get("started"))
            run_rows.append({"task": f"{t['pair']}/{t['id']}", "kind": t["kind"], "worker": r.get("worker"),
                             "stage": f"{t['pair']}/{t['block']}",
                             "progress": prog, "for_s": None if started is None else max(0, time.time() - started),
                             "left_h": h if real else None})
        if state == "failed":
            continue
        left += h
        left_high += max(h, h_high)
        block_end[f"{t['pair']}/{t['block']}"] = (left, left_high)
        measured_share[0 if real else 1] += 1
    live_workers = {r.get("worker") for r in running.values()}
    workers = max(1, len(live_workers))
    hosts = {str(w).split(":")[0] for w in live_workers if w}
    gpus = {tuple(str(w).split(":")[:2]) for w in live_workers if w}
    failed = []
    for (pair, task), f in failed_by_key.items():
        lines = [x for x in (f.get("error") or "").strip().splitlines() if x.strip()]
        failed.append({"task": f"{pair}/{task}", "count": f.get("count"), "time": f.get("time"),
                       "error": lines[-1].strip() if lines else "", "skipped": f.get("count", 0) >= leases.max_failures,
                       "node": str(f.get("worker") or "?").split(":")[0]})
    for name, row in rows.items():
        row["total"] = sum(row[k] for k in ("done", "running", "ready", "waiting", "failed"))
    return {"blocks": rows, "totals": totals, "tasks": len(tasks), "running": run_rows, "failed": failed,
            "waiting_on": dict(sorted(waiting_on.items(), key=lambda kv: -kv[1])),
            "hours_left_gpu": left, "workers": workers, "hours_left_wall": left / workers,
            "hours_left_wall_high": left_high / workers, "live_workers": len(live_workers),
            "nodes": len(hosts), "gpus": len(gpus), "last_finished": last_finished,
            "block_end_wall": {k: (lo / workers, hi / workers) for k, (lo, hi) in block_end.items()},
            "estimate_from_cluster": measured_share[0], "estimate_from_plan": measured_share[1],
            "parallel_blocks": bool(ctx.cfg.get("queue", {}).get("parallel_blocks"))}


def _hm(seconds):
    if seconds is None:
        return "?"
    m = int(seconds // 60)
    return f"{m // 60}:{m % 60:02d}"


START_COMMAND = "bash scripts/h100/run.sh"
REPORT_COMMAND = "bash scripts/h100/run.sh report"


def status_top(result, now=None, color=False, code=None, details=(), attention=(), nodes_text=None, full=False):
    """The common status screen (statusbox.screen): title, details (--full), attention, nodes, stage table, and the
    summary box as the last two lines."""
    from pathlib import Path
    from . import statusbox as sb
    now = now or time.time()
    T = result["totals"]
    c = sb.counts(result["tasks"], T["done"], T["running"], T["failed"])
    measured = result.get("estimate_from_cluster", 0) > 0
    working = result.get("live_workers", T["running"] and 1)

    def span(key_lo, key_hi=None):
        if not (measured and working):
            return None
        return key_lo * 3600, (key_hi if key_hi is not None else key_lo) * 3600

    total = span(result.get("hours_left_wall", 0.), result.get("hours_left_wall_high"))
    rows = []
    for name, row in result["blocks"].items():
        if row["done"] == row["total"]:
            fin = "done"
        elif row["failed"] and row["done"] + row["failed"] == row["total"]:
            fin = "stopped (failed)"
        else:
            end = result.get("block_end_wall", {}).get(name)
            s = span(*end) if end else None
            fin = (s[0], s[1], now) if s else "unknown"
        rows.append(sb.stage_row(name, row["done"], row["total"], row["running"], row["failed"], fin))
    if c["left"] == 0:
        total_finish = "done"
    elif total and c["left"] > c["failed"]:
        total_finish = (total[0], total[1], now)
    else:
        total_finish = "unknown"
    return sb.screen("opd-multilingual-acl2027/mathcode", code or sb.code_hash(Path(__file__).resolve().parents[2]), now, c, rows,
                  finish=total if c["left"] > c["failed"] else "unknown (only failed tasks left)",
                  total_finish=total_finish, start_cmd=START_COMMAND, report_cmd=REPORT_COMMAND,
                  nodes=result.get("nodes", 0), gpus=result.get("gpus"), last_finished=result.get("last_finished"),
                  details=details, attention_lines=attention, nodes_text=nodes_text,
                  max_rows=None if full else 10, color=color)


def format_status(result, now=None, color=False, code=None, full=False):
    """Text for `queue status` (and run.sh status). Default: title, failed tasks (grouped by error), one nodes line,
    stage table, summary box last. `full` adds the details (next step, time-left basis, blocks, every running and
    failed task, what waiting tasks wait on) under the title."""
    from . import statusbox as sb
    T, n = result["totals"], result["tasks"]
    stuck = [f for f in result["failed"] if f.get("skipped")]
    attention = sb.attention([(f["task"], f.get("node"), f["error"]) for f in stuck], color)
    nodes_text = sb.nodes_line(result.get("nodes", 0), color=color) if T["running"] else None
    if nodes_text:
        nodes_text = "\n".join([nodes_text] + sb.node_cells(
            [(str(r.get("worker") or "?").split(":")[0], r.get("stage") or r["kind"]) for r in result["running"]],
            color=color))
    out = _details(result) if full else []
    return "\n".join(status_top(result, now, color, code, details=out, attention=attention, nodes_text=nodes_text,
                                 full=full))


def _details(result):
    """The detail sections of `status --full`."""
    T, n = result["totals"], result["tasks"]
    out = []
    pct = 100. * T["done"] / n if n else 0.
    out.append(f"done {T['done']}/{n} ({pct:.0f}%)   running {T['running']}   ready {T['ready']}   "
               f"waiting {T['waiting']}   failed {T['failed']}")
    if T["done"] == n and n:
        nxt = "all tasks done -> analysis runs at the end of run.sh (runs/analysis/verdicts.json)"
    elif T["failed"] and not (T["running"] or T["ready"]):
        nxt = "stopped on failures below; after a code fix run.sh retries them by itself"
    elif T["running"]:
        nxt = "running normally; nothing to do"
    elif T["ready"]:
        nxt = f"{T['ready']} task(s) can start but no worker is running -> bash scripts/h100/run.sh"
    else:
        nxt = "nothing can start: every left task waits on the gates/inputs listed below"
    out.append(f"next: {nxt}")
    if T["done"] < n:
        src = result["estimate_from_cluster"], result["estimate_from_plan"]
        basis = ("measured on this cluster" if not src[1] else
                 f"{src[0]} tasks from this cluster's times, {src[1]} from plan figures (no finished task of that kind yet)")
        out.append(f"time left: about {result['hours_left_wall']:.1f} h with {result['workers']} worker(s) "
                   f"({result['hours_left_gpu']:.1f} GPU-h; {basis}; tasks still to be listed after gates not included)")
    out.append("")
    out.append(f"{'block':18s} {'done/all':9s} {'run':>4s} {'ready':>5s} {'wait':>5s} {'fail':>4s}   (ready + wait = WAITING)")
    for name, row in result["blocks"].items():
        cell = lambda k: f"{row[k]:d}" if row[k] else "."
        mark = "  ok" if row["done"] == row["total"] else ""
        out.append(f"{name:18s} {str(row['done']) + '/' + str(row['total']):9s} {cell('running'):>4s} {cell('ready'):>5s} "
                   f"{cell('waiting'):>5s} {cell('failed'):>4s}{mark}")
    if result["running"]:
        out.append("")
        out.append(f"running ({len(result['running'])})")
        for r in sorted(result["running"], key=lambda r: r["task"]):
            prog = r["progress"]
            p = f"update {prog[0]}/{prog[1]}" if prog else r["kind"]
            out.append(f"  {r['task']:34s} {p:16s} for {_hm(r['for_s']):>6s}  {r['worker']}")
    if result["failed"]:
        out.append("")
        out.append(f"failed ({len(result['failed'])}) - "
                   "skipped after 2 failures; run.sh retries them by itself when the code changes")
        for f in result["failed"]:
            out.append(f"  {f['task']:34s} x{f['count']}  {f['error'][:160]}")
    if result["waiting_on"]:
        out.append("")
        out.append("waiting on")
        for key, count in list(result["waiting_on"].items())[:8]:
            out.append(f"  {count:4d} task(s)  {key}")
    return out


# ================================================================ executors
def execute(ctx, t):
    out = ctx.dir(t)
    out.mkdir(parents=True, exist_ok=True)
    if t["kind"] not in ("gate", "scorer"):
        need = ctx.cfg.get("queue", {}).get("min_free_gb", 30)
        free = shutil.disk_usage(out).free / 2 ** 30
        if free < need:
            raise RuntimeError(f"only {free:.1f} GB free under {out}; need {need} GB")
    write_json(out / "task.json", t)
    result = {"scorer": run_scorer, "measure": run_measure, "teacher_targets": run_teacher_targets, "train": run_train,
              "eval": run_eval, "conv_shift": run_conv_shift, "gate": run_gate}[t["kind"]](ctx, t, out)
    write_json(out / "COMPLETE.json", {**result, "task": t["id"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    return result


def _items(ctx, p):
    seed = p.get("seed")
    split = ctx.splits(seed if seed is not None else ctx.cfg["seeds"]["grid"][0], p["unit"])
    return split[p["items"]]


def _load_adapter_from(ctx, pair, unit_id, runtime):
    from .train import load_adapter
    complete = ctx.complete(pair, unit_id)
    if complete is None:
        raise RuntimeError(f"{unit_id} is not complete")
    load_adapter(complete["adapter"], runtime, sha256=complete["adapter_sha256"])
    return complete


def run_scorer(ctx, t, out):
    """Scorer gate inputs (design §2.2): every stored code item's reference solution through the executor, and for
    math the lenient score of the reference solution and the strict score of "<solution>\\n#### <gold>"."""
    from .records import write_rows
    from .scoring import gold_answer_text, score_responses
    ds = ctx.dataset
    problems = [ds.problem(x) for u in ds.units() for x in ds.pools[u]]
    problems += [r for name in ds.eval for r in ds.eval_problems(name)]
    math = [p for p in problems if p["domain"] == "math"]
    code = [p for p in problems if p["domain"] == "code"]
    unit = lambda p: p.get("set") or p["unit"]  # noqa: E731
    lenient = score_responses([p["solution"] for p in math], math, ctx.executor)
    strict = score_responses([p["solution"] + "\n#### " + gold_answer_text(p["gold"], unit(p)) for p in math], math,
                             ctx.executor)
    results = ctx.executor.run_many([(p["solution"], p["tests"]) for p in code])
    rows = [{"id": p["id"], "set": p.get("set"), "unit": unit(p), "domain": "math", "lenient": a["lenient"],
             "strict": b["strict"]} for p, a, b in zip(math, lenient, strict)]
    rows += [{"id": p["id"], "set": p.get("set"), "unit": unit(p), "domain": "code", "passed": r["passed"],
              "status": r["status"], "detail": r["detail"]} for p, r in zip(code, results)]
    write_rows(out / "scorer.rows.jsonl.gz", rows)
    per_unit = {}
    for r in rows:
        value = r["passed"] if r["domain"] == "code" else (r["lenient"] + r["strict"]) / 2
        per_unit.setdefault(r["unit"], []).append(value)
    rates = {u: sum(v) / len(v) for u, v in per_unit.items()}
    return {"rates": rates, "items": {u: len(v) for u, v in per_unit.items()}, "executor": ctx.executor.describe(),
            "failures": [r for r in rows if (r.get("passed") == 0 or r.get("lenient") == 0 or r.get("strict") == 0)][:200],
            "rows": str(out / "scorer.rows.jsonl.gz")}


def run_measure(ctx, t, out):
    from .measure import measure
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(t["pair"])
    role = p["role"]
    if role == "student":
        _load_adapter_from(ctx, t["pair"], p["adapter"], runtime)
    problems = ctx.dataset.problems(_items(ctx, p), p["unit"])
    summary, _ = measure(runtime, problems, role=role, condition=p["condition"], samples=cfg["stage0"]["samples"],
                         max_new=max_new(cfg, "stage0", p["unit"]), label=cfg["stage0"]["label"],
                         executor=ctx.executor, out_dir=out, name="measure", batch_seqs=cfg["runtime"]["sample_batch"],
                         keep_ids=p.get("keep_ids", False), meta={"task": t["id"], "unit": p["unit"]})
    return {"summary": summary["summary"], "rows": str(out / "measure.rows.jsonl.gz"),
            "rows_sha256": sha256_file(out / "measure.rows.jsonl.gz")}


def reference_text(problem):
    """The reference solution written as a response (test/smoke mode `teacher_targets.source = "reference"`)."""
    if problem["domain"] == "math":
        return problem["solution"]
    return "```python\n" + problem["solution"] + "\n```"


def run_teacher_targets(ctx, t, out):
    from .measure import measure
    from .records import response_rows, summarize, write_rows
    from .targets import verified_target
    p, cfg = t["params"], ctx.cfg
    T = cfg["teacher_targets"]
    ids = ctx.splits(p["seed"], p["unit"])[p["itemset"]]
    problems = ctx.dataset.problems(ids, p["unit"])
    runtime = ctx.runtime(t["pair"])
    if T["source"] == "reference":
        # Smoke/test mode only: reference solutions stand in for teacher samples. Never used by default.
        texts = [reference_text(x) for x in problems]
        token_ids = [runtime.tokenizer.encode(x, add_special_tokens=False) + [runtime.eos[0]] for x in texts]
        rows = response_rows(texts, problems, response_ids=token_ids, truncated=[False] * len(texts),
                             executor=ctx.executor, extras=[{"sample": 0, "response_ids": i} for i in token_ids])
        write_rows(out / "measure.rows.jsonl.gz", rows)
    else:
        cache = ctx.runs / t["pair"] / "targets" / p["condition"] / p["unit"] / "cache.rows.jsonl.gz"
        cached = {}
        if cache.exists():
            for r in read_rows(cache):
                cached.setdefault(r["id"], []).append(r)
        missing = [x for x in problems if x["id"] not in cached]
        rows = [r for x in problems if x["id"] in cached for r in cached[x["id"]]]
        if missing:
            _, new = measure(runtime, missing, role="teacher", condition=p["condition"], samples=T["samples"],
                             max_new=max_new(cfg, "targets", p["unit"]), label=T["label"], executor=ctx.executor,
                             out_dir=out, name="new", batch_seqs=cfg["runtime"]["sample_batch"], keep_ids=True)
            rows += new
            everything = [r for v in cached.values() for r in v] + new
            write_rows(cache, everything)
        write_rows(out / "measure.rows.jsonl.gz", rows)
    by_item = {}
    for r in rows:
        by_item.setdefault(r["id"], []).append(r)
    targets, statuses = {}, {}
    for problem in problems:
        samples = sorted(by_item.get(problem["id"], []), key=lambda r: r["sample"])
        samples = [{"response_ids": r["response_ids"], "truncated": bool(r["truncated"]), "text": r["text"]} for r in samples]
        target = verified_target(runtime.tokenizer, samples, problem, runtime.eos, ctx.executor)
        targets[problem["id"]] = target
        if target:
            statuses[target["status"]] = statuses.get(target["status"], 0) + 1
    write_json(out / "targets.json", targets)
    return {"verified": sum(v is not None for v in targets.values()), "items": len(problems), "statuses": statuses,
            "source": T["source"], "summary": summarize(rows), "targets_sha256": sha256_file(out / "targets.json")}


def _targets(ctx, pair, condition, itemset, seed, unit):
    path = ctx.runs / pair / "targets" / condition / f"{itemset}-s{seed}" / unit / "targets.json"
    return read_json(path)


def rollout_lengths(cfg):
    return dict(cfg["lengths"]["rollout"])


def build_plan(ctx, t):
    """Turn a train task into a train.Unit plan (steps, targets, start adapter)."""
    p, cfg = t["params"], ctx.cfg
    tr = cfg["train"]
    seed = p["seed"]
    plan = {"kind": None, "seed": seed, "lr": tr["lr"], "clip": tr["clip"], "checkpoint_every": tr["checkpoint_every"],
            "adapter_seed": stable_seed(seed, "adapter"), "segment_first": tr["opd"]["segment_first"]}
    if p.get("start"):
        start = ctx.complete(t["pair"], p["start"])
        plan["start"] = {"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]}
    name = p["plan"]
    if name in ("handoff", "washout_sft"):
        updates = p.get("updates") or tr["washout_sft"]["updates"]
        batch = tr["handoff"]["batch"] if name == "handoff" else tr["washout_sft"]["batch"]
        cache = {u: _targets(ctx, t["pair"], "T-def", "F", seed, u) for u in p["units"]}
        per_unit = {u: shuffled([x for x, v in cache[u].items() if v], seed, name, u) for u in p["units"]}
        sequence, counters = [], {u: 0 for u in p["units"]}
        while len(sequence) < updates * batch and any(per_unit.values()):
            for u in p["units"]:
                if per_unit[u]:
                    sequence.append((per_unit[u][counters[u] % len(per_unit[u])], u))
                    counters[u] += 1
        sequence = sequence[:updates * batch]
        plan["targets"] = [{"item": x, "unit": u, "response_ids": cache[u][x]["response_ids"]} for x, u in sequence]
        plan["steps"] = [{"method": "sft", "targets": list(range(k * batch, (k + 1) * batch))}
                         for k in range(len(sequence) // batch)]
        plan["kind"] = "sft"
        plan["composition"] = {u: sum(1 for _, m in sequence if m == u) for u in p["units"]}
        plan.pop("start", None)
        return plan
    if name == "sft_continue":
        sc = tr["sft_continue"]
        targets = _targets(ctx, t["pair"], p["condition"], "U", seed, p["unit"])
        usable = [x for x, v in targets.items() if v]
        sequence, epoch = [], 0
        while usable and len(sequence) < sc["updates"] * sc["batch"]:
            sequence += shuffled(usable, seed, "sft-continue", p["unit"], epoch)
            epoch += 1
        sequence = sequence[:sc["updates"] * sc["batch"]]
        plan["targets"] = [{"item": x, "unit": p["unit"], "response_ids": targets[x]["response_ids"]} for x in sequence]
        plan["steps"] = [{"method": "sft", "targets": list(range(k * sc["batch"], (k + 1) * sc["batch"]))}
                         for k in range(len(sequence) // sc["batch"])]
        plan["kind"] = "sft"
        plan["skipped_items"] = len(targets) - len(usable)
        return plan
    key = {"opd": "opd", "opd_mask": "opd", "rl": "rl", "mixed": "opd"}[name]
    plan["rollout"] = {"samples": tr[key]["samples"], "max_new": rollout_lengths(cfg), "tag": p.get("tag", "r0")}
    if name in ("opd", "opd_mask", "rl"):
        order = ctx.stage2_order(seed, p["unit"])
        updates = tr["rl" if name == "rl" else "opd"]["updates"]
        plan["steps"] = [{"method": name, "item": order[k % len(order)], "unit": p["unit"], "cycle": k // len(order),
                          "condition": p.get("condition", "T-def")} for k in range(updates)]
        if name == "rl":
            for k, s in enumerate(plan["steps"]):
                s["candidates"] = rl_candidates(cfg, order, k)
        plan["kind"] = name
        if name == "opd_mask":
            plan["mask"] = dict(tr["opd_mask"])
        return plan
    if name == "mixed":
        groups, arm = p["groups"], p["arm"]
        methods = {"A": "opd", "B": "rl"} if arm == "matched" else {"A": "rl", "B": "opd"}
        orders = {u: ctx.stage2_order(seed, u) for g in ("A", "B") for u in groups[g]}
        steps = []
        for k in range(tr["allocation"]["updates"]):
            group = "A" if k % 2 == 0 else "B"
            j = k // 2
            units = groups[group]
            u = units[j % len(units)]
            order = orders[u]
            steps.append({"method": methods[group], "group": group, "unit": u,
                          "item": order[(j // len(units)) % len(order)], "cycle": 0, "condition": "T-def"})
            if methods[group] == "rl":
                steps[-1]["candidates"] = rl_candidates(cfg, order, j // len(units))
        plan["steps"], plan["kind"], plan["arm"] = steps, "mixed", arm
        return plan
    raise ValueError(name)


def rl_candidates(cfg, order, k):
    """Dynamic sampling (multilingual pre-registration change of 2026-11-27, kept): the RL update at position k tries
    order[k] first and, while all samples of a problem get the same reward (zero advantage, no gradient), the next
    problems order[k + j * stride], up to max_tries problems. The first candidate is the item of the original
    schedule, so the first rollout of an RL arm and an OPD arm with the same seed are still identical."""
    d = cfg["train"]["rl"].get("dynamic_sampling") or {}
    tries, stride, n = int(d.get("max_tries", 1)), int(d.get("stride", 1)), len(order)
    return [order[(k + j * stride) % n] for j in range(max(1, min(tries, n)))]


def run_train(ctx, t, out):
    from .train import Unit
    plan = build_plan(ctx, t)
    if not plan["steps"]:
        raise RuntimeError(f"{t['id']}: no steps (no verified targets?)")
    runtime = ctx.runtime(t["pair"])
    return Unit(runtime, ctx.dataset, plan, out, executor=ctx.executor).run()


def run_eval(ctx, t, out):
    from .measure import evaluate
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(t["pair"])
    role = "initial"
    meta = {"task": t["id"], "set": p["set"], "adapter_task": p.get("adapter")}
    if p.get("adapter"):
        complete = _load_adapter_from(ctx, t["pair"], p["adapter"], runtime)
        role = "student"
        meta["policy_hash"] = complete["final_policy_hash"]
    problems = ctx.dataset.eval_problems(p["set"], limit=cfg["eval"].get("limit_per_set"))
    summary = evaluate(runtime, problems, role=role, eval_seed=p["eval_seed"], samples=cfg["eval"]["samples"],
                       max_new=max_new(cfg, "eval", p["set"]), executor=ctx.executor, out_dir=out, name="eval",
                       batch_seqs=cfg["runtime"]["sample_batch"], meta=meta)
    result = {"acc": summary["combined"]["acc"], "combined": summary["combined"], "per_set": summary["per_set"],
              "rows": str(out / "eval.rows.jsonl.gz"), "rows_sha256": sha256_file(out / "eval.rows.jsonl.gz")}
    result.update(_collapse(ctx, t, result["acc"]))
    return result


def _collapse(ctx, t, acc):
    """Collapse flag: more than 6 points below the start (the handoff checkpoint's evaluation on the same set, when
    that evaluation exists)."""
    from .measure import collapse_flag
    p = t["params"]
    adapter = p.get("adapter")
    plan_path = ctx.runs / t["pair"] / adapter / "plan.json" if adapter else None
    if not plan_path or not plan_path.exists():
        return {}
    start = read_json(plan_path).get("start", {}).get("task", "")
    if not start.startswith("handoff/"):
        return {}
    start_eval = ctx.complete(t["pair"], "start/" + start.split("/", 1)[1] + "/" + p["set"])
    if start_eval is None:
        return {}
    return {"start_acc": start_eval["acc"],
            "collapse": collapse_flag(acc, start_eval["acc"], ctx.cfg["gates"]["collapse_pp"])}


def run_conv_shift(ctx, t, out):
    """Design §4 M0: does the convention instruction move the teacher on student prefixes? On handoff-student samples
    (sample 0 of the p-measurement, up to stage0.shift_items items): the teacher's probability mass on marker tokens
    under T-def and T-conv, and the mean per-position KL(T-conv || T-def) at the convention positions, in the first
    positions and elsewhere."""
    import torch
    from .targets import CONVENTION_SEGMENTS, segments
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(t["pair"])
    measured = ctx.complete(t["pair"], p["measure"])
    rows = [r for r in read_rows(measured["rows"]) if r["sample"] == 0][:cfg["stage0"]["shift_items"]]
    domain = domain_of(p["unit"])
    mass = {"T-def": [], "T-conv": []}
    kl = {"convention": [0., 0], "first": [0., 0], "other": [0., 0]}
    first = int(cfg["train"]["opd"]["segment_first"])
    with runtime.teacher_ready():
        for r in rows:
            if not r.get("response_ids"):
                continue
            problem = ctx.dataset.problem(r["id"], p["unit"])
            logq = {}
            for c in mass:
                logq[c], m = runtime.teacher_logprobs(runtime.teacher_prompt(problem, c), r["response_ids"],
                                                      marker_domain=domain)
                mass[c].append(sum(m) / len(m))
            per_position = (logq["T-conv"].exp() * (logq["T-conv"] - logq["T-def"])).sum(-1)
            labels = segments(runtime.tokenizer, r["response_ids"], runtime.eos, first=first, domain=domain)
            for value, label in zip(per_position.tolist(), labels):
                key = "convention" if label in CONVENTION_SEGMENTS else ("first" if label == "first" else "other")
                kl[key][0] += value
                kl[key][1] += 1
            del logq, per_position
    result = {"marker_mass": {c: (sum(v) / len(v) if v else None) for c, v in mass.items()},
              "kl_conv_def": {k: (s / n if n else None) for k, (s, n) in kl.items()},
              "positions": {k: n for k, (_, n) in kl.items()}, "responses": len(mass["T-def"]),
              "source": measured["rows"]}
    write_json(out / "shift.json", result)
    return result


# ------------------------------------------------------------ gate executors
def _files_hash(paths):
    return {str(p): sha256_file(p) for p in paths}


def run_gate(ctx, t, out):
    name = t["params"]["name"]
    result = {"handoff_units": gate_handoff_units, "stage0_a": gate_stage0_a, "stage0_b": gate_stage0_b,
              "allocation": gate_allocation, "washout": gate_washout, "m2b": gate_m2b,
              "m3_pilot": gate_m3_pilot}[name](ctx, t)
    result["gates_source_sha256"] = sha256_file(GATES_SOURCE)
    return result


def gate_handoff_units(ctx, t):
    p = t["params"]
    verified, files = {}, []
    for seed in p["seeds"]:
        verified[seed] = {}
        for u in p["units"]:
            c = ctx.complete(t["pair"], f"targets/T-def/F-s{seed}/{u}")
            verified[seed][u] = c["verified"]
            files.append(ctx.runs / t["pair"] / f"targets/T-def/F-s{seed}/{u}" / "targets.json")
    out = G.handoff_units(verified, ctx.cfg["gates"]["verified_min"])
    out["verified"] = verified
    out["input_files"] = _files_hash(files)
    return out


def _summary(ctx, pair, id):
    return ctx.complete(pair, id)["summary"]


def gate_stage0_a(ctx, t):
    cfg = ctx.cfg
    updates = t["params"]["updates"]
    seeds = cfg["seeds"]["grid"]
    handoff = ctx.complete("main", "gates/handoff-units-" + "-".join(map(str, seeds)))
    units = handoff["units"]
    files = []

    def take(id):
        files.append(ctx.runs / "main" / id / "COMPLETE.json")
        return _summary(ctx, "main", id)
    q, c_t = {}, {}
    for c in CONDITIONS:
        q[c], c_t[c] = {}, {}
        for u in cfg["units"]:
            s = take(f"s0a/teacher-{c}/{u}")
            q[c][u], c_t[c][u] = s["lenient"], s["c"]
    p_strict, p_len, c_s = {}, {}, {}
    for seed in seeds:
        p_strict[seed], p_len[seed], c_s[seed] = {}, {}, {}
        for u in units:
            s = take(f"p/s{seed}-u{updates}/{u}")
            p_strict[seed][u], p_len[seed][u], c_s[seed][u] = s["strict"], s["lenient"], s["c"]
    shift = {}
    for u in units:
        shift[u] = ctx.complete("main", f"shift/s{seeds[0]}-u{updates}/{u}")
        files.append(ctx.runs / "main" / f"shift/s{seeds[0]}-u{updates}/{u}" / "COMPLETE.json")
    scorer_file = ctx.complete("main", "s0/scorer")
    files.append(ctx.runs / "main" / "s0/scorer" / "COMPLETE.json")
    scorer = G.scorer_gate(scorer_file["rates"], cfg["gates"])
    s0b = {c: {u: take(f"s0b/{c}/{u}") for u in cfg["units"] if c in s0b_conditions(cfg, u)}
           for c in cfg["stage0"]["s0b_conditions"]}
    student0 = {u: take(f"s0a/student/{u}") for u in cfg["units"]}
    out = G.stage0_a(cfg, handoff=handoff, q=q, c_teacher=c_t, p_strict=p_strict, p_lenient=p_len, c_student=c_s,
                     shift=shift, scorer=scorer, handoff_updates=updates)
    out["s0b"] = {c: {u: {k: v[k] for k in ("strict", "lenient", "c", "format", "truncated")} for u, v in d.items()}
                  for c, d in s0b.items()}
    out["initial_student"] = {u: {k: v[k] for k in ("strict", "lenient", "c", "format", "truncated")}
                              for u, v in student0.items()}
    out["input_files"] = _files_hash(files)
    return out


def gate_stage0_b(ctx, t):
    cfg = ctx.cfg
    a = final_stage0(ctx)
    seed0 = cfg["seeds"]["grid"][0]
    updates = a["handoff_updates"]
    s0d, start, files = {"opd": {}, "rl": {}}, {}, []
    for u in a["selection"]["S0d"]:
        start[u] = ctx.complete("main", f"start/s{seed0}-u{updates}/{u}")["acc"]
        files.append(ctx.runs / "main" / f"start/s{seed0}-u{updates}/{u}" / "COMPLETE.json")
        for method in ("opd", "rl"):
            s0d[method][u] = []
            for tag in cfg["stage0"]["s0d_tags"]:
                id = f"s0d/{method}-{u}-{tag}/eval-{u}"
                s0d[method][u].append(ctx.complete("main", id)["acc"])
                files.append(ctx.runs / "main" / id / "COMPLETE.json")
    out = G.stage0_b(cfg, s0d=s0d, start=start)
    out["input_files"] = _files_hash(files)
    return out


def gate_allocation(ctx, t):
    from .analysis import collect_grid, m3_verdicts
    a = final_stage0(ctx)
    grid = collect_grid(ctx, a)
    b = ctx.gate("main", "b")
    m3 = m3_verdicts(ctx.cfg, grid, a, b)
    groups = a["selection"]["M5"]
    d = grid["D_mean"]
    d_mean = {k: (sum(d[u] for u in groups[k]) / len(groups[k]) if all(u in d for u in groups[k]) else None)
              for k in ("A", "B")}
    supported = any(m3[h]["status"] == "supported" for h in ("M3a", "M3a-p"))
    out = G.allocation_gate(ctx.cfg, m3a_supported=supported, d_mean=d_mean)
    out["d_mean_pp"] = d_mean
    if b is not None and not b.get("grid_seed_count"):
        out["go"] = False
        out["gate_b"] = b.get("decision")
    out["M3a"], out["M3a-p"] = m3["M3a"], m3["M3a-p"]
    return out


def gate_washout(ctx, t):
    a = final_stage0(ctx)
    cfg = ctx.cfg
    sets = a["selection"]["M6"]["eval"]
    diffs = []
    for seed in cfg["seeds"]["washout"][:cfg["gates"]["washout_pilot_seeds"]]:
        # eval "a": the verdict's SFT-end difference uses eval "b", so selecting on the gate does not select on
        # the verdict's own noise.
        w = [ctx.complete("main", f"w/sft-W-s{seed}/eval-a-{s}")["acc"] for s in sets]
        n = [ctx.complete("main", f"w/sft-N-s{seed}/eval-a-{s}")["acc"] for s in sets]
        diffs.append(100 * (sum(w) / len(w) - sum(n) / len(n)))
    return G.washout_gate(cfg, pilot_diffs_pp=diffs)


def gate_m3_pilot(ctx, t):
    a = final_stage0(ctx)
    plan = m3_pilot_plan(ctx, a)
    d, files = {}, []
    for key in ("high_p", "low_p"):
        u, values = plan[key], []
        for s in plan["seeds"]:
            ids = [f"g/{m}-{u}-s{s}/eval-{u}" for m in ("opd", "rl")]
            values.append(100 * (ctx.complete("main", ids[0])["acc"] - ctx.complete("main", ids[1])["acc"]))
            files += [ctx.runs / "main" / i / "COMPLETE.json" for i in ids]
        d[key] = sum(values) / len(values)
    out = G.m3_pilot_gate(ctx.cfg, d_mean_pp=d)
    out.update(plan=plan, input_files=_files_hash(files))
    return out


def gate_m2b(ctx, t):
    from .analysis import verdicts
    v = verdicts(ctx)
    return {"M1b": v["M1b"], "go": v["M1b"]["status"] == "supported"}
