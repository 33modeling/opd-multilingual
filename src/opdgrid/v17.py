"""Optional v17 counterexperiments. No changes to the v3-v16 task list or identifiers."""
from __future__ import annotations

from itertools import product
from math import cos, pi

from .grid import (eval_hours, eval_items, gpus_for, max_new, script_language_unit,
                   size_factor, tag, task, v16_point_ids, v16_sft2_id)

# Fixed in names, plans and records. The unscaled PAPO adaptation uses a binary
# language check in place of a rubric. The bounded variants use the same 0.2 weight.
REWARDS = ("adaptive-lang", "papo-lang", "bounded-lang", "pooled-time", "matched-time")
ARMS = {"plain": "strict", "gate": "strict+lang", **{key: key for key in REWARDS}}


def components(samples, key, progress=0.):
    """Return the strict outcome and the two *additive* contributions, before policy gradients."""
    import torch
    from .train import grpo_advantages, language_ok

    if key not in REWARDS or len(samples) != 4:
        raise ValueError("v17 needs one group of four and a known rule")
    correct = [int(s["score"]["strict"]) for s in samples]
    language = [language_ok(s["score"]) for s in samples]
    early = [int(not s["truncated"] and len(s["response_ids"]) <= 512) for s in samples]
    good = [i for i, c in enumerate(correct) if c]

    if key == "adaptive-lang":
        # Ki et al. eqs. 2-4, on the common verifier and GRPO implementation.
        if not 0 <= progress <= 1:
            raise ValueError("invalid rollout progress")
        weight = 2 * max(0.1, (1 - cos(pi * progress)) / 2)
        scores = [c * (1 + weight * l) for c, l in zip(correct, language)]
        return grpo_advantages(scores), {"language_ok": language, "scaled_scores": scores,
                                        "language_weight": weight, "progress": progress}

    def normalized(values, groups):
        out = torch.zeros(len(values), dtype=torch.float32)
        for ids in groups:
            if len(ids) >= 2:
                out[ids] = grpo_advantages([values[i] for i in ids])
        return out

    lang = normalized(language, [good]) * (1.0 if key == "papo-lang" else 0.2)
    strata = []
    if key == "pooled-time":
        strata = [good]
    elif key == "matched-time":
        strata = [[i for i in good if language[i] == bit] for bit in (0, 1)]
    timing = normalized(early, strata) * 0.2
    base = grpo_advantages(correct)
    return base + lang + timing, {"language_ok": language, "early": early, "outcome_adv": base.tolist(),
                                 "language_adv": lang.tolist(), "timing_adv": timing.tolist()}


def cells(cfg):
    v = cfg["v17"]
    for key in ("units", "students", "seeds"):
        if not v[key] or len(set(v[key])) != len(v[key]):
            raise ValueError(f"empty or repeated v17.{key}")
    if (v["transfer"] in v["units"] or "mgsm-bn" not in v["units"]
            or not all(map(script_language_unit, v["units"] + [v["transfer"]]))):
        raise ValueError("v17 needs separate script-based training and transfer units")
    if (cfg["train"]["rl"]["samples"] != 4 or cfg["train"]["rollout_budget"] != 512
            or cfg["lengths"]["rollout"] != 512 or cfg["eval"]["samples"] != 4
            or cfg["eval"].get("limit_per_set") or max_new(cfg, "eval", "mgsm-bn") != 768):
        raise ValueError("v17 needs the full grid data, 4 samples, 512 response/token budgets, eval cap 768")
    yield from product(v["students"], v["seeds"], v["units"])


def experiment(ctx, existing):
    """Return tasks and paired evaluation addresses. Reuse completed adapters, never a GPU-timed substitute."""
    cfg = ctx.cfg
    v, e = cfg["v17"], cfg["estimates_hours"]
    stage = v.get("stage", "full")
    if stage not in ("order", "full"):
        raise ValueError("unknown v17 stage")
    by = {t["id"]: t for t in existing}
    extra, addresses = [], {}

    def add(t):
        if t["id"] in by:
            raise ValueError("duplicate task " + t["id"])
        for dep in t["deps"]:
            if dep not in by:
                raise ValueError("missing v17 dependency " + dep)
        by[t["id"]] = t
        extra.append(t)

    def evaluate(arm, adapter, target, cap=768, reuse=None):
        key = (student, seed, unit, arm, target, cap)
        name = reuse or f"{adapter}/v17-eval/{target}/{cap}"
        params = dict(student=student, adapter=adapter, unit=target, samples=4, language=True)
        if reuse:
            if name not in by or by[name]["kind"] != "eval" or by[name]["params"] != params:
                raise ValueError("missing or incompatible evaluation " + name)
        else:
            cost = eval_hours(cfg, student, target, 4, eval_items(ctx, target)) * cap / 768
            add(task(name, "v17-eval", "eval", [adapter], cost, max_new=cap, **params))
        addresses[key] = name

    def train(arm, source, first, limit, reward="strict"):
        name = f"v17/{arm}/{tag(student)}/{unit}/s{seed}"
        params = dict(student=student, unit=unit, seed=seed, plan="rl", teacher=None, condition=None,
                      start=source, snapshot_every=25, rollout_max_new=limit)
        if first:
            params.update(cycle_offset=1, relay={"stage": 2, "first": first, "second": "rl"})
        if reward != "strict":
            params["reward"] = reward
        add(task(name, "v17-rl", "train", [source], e["rl_128"] * size_factor(cfg, student) * limit / 512,
                 gpus_for(cfg, student), **params))
        evaluate(arm, name, unit)
        return name

    for student, seed, unit in cells(cfg):
        if stage == "order" and unit != "mgsm-bn":
            continue
        points = v16_point_ids(student, v["teacher"], unit, seed)
        opd, opd_eval = points["rkl"]
        base, _ = points["start"]
        if opd not in by or by[opd]["params"].get("start") != base or by[opd]["params"].get("gpu_budget"):
            raise ValueError("need grid OPD from the handoff " + opd)
        if stage == "full":
            evaluate("opd", opd, unit, reuse=opd_eval)
        if unit == "mgsm-bn":
            # Replay the two v16 end points at a higher evaluation cap. No optimization.
            suffix = f"{tag(student)}/{unit}/s{seed}"
            forward = "rl+after-rkl_sample/" + suffix
            reverse = opd.replace("T-def+rkl_sample/", "T-def+rkl_sample+after-rl/")
            for name, adapter in (("or", forward), ("ro", reverse)):
                evaluate(name, adapter, unit, reuse=adapter + "/eval")
                evaluate(name, adapter, unit, 2048)
            if stage == "order":
                continue
            # A ceiling after OPD can leave no mixed-language answers. Repeat the timing
            # comparison from the unmodified handoff using the existing v14 long control.
            bare = "rl+len2048/" + suffix
            if (bare not in by or by[bare]["params"]["start"] != base
                    or by[bare]["params"].get("rollout_max_new") != 2048):
                raise ValueError("unexpected v14 training cap or start")
            evaluate("direct", bare, unit, reuse=bare + "/eval")
            for rule in ("matched-time", "pooled-time"):
                train("direct-" + rule, base, None, 2048, rule)
            # Repeat SFT on the original verified handoff targets before either RL cap.
            second = v16_sft2_id(student, seed)
            units = cfg["grid"]["units"]
            teacher = tag(cfg["grid"]["handoff_teacher"])
            targets = [f"targets/{teacher}/{u}/s{seed}" for u in units]
            add(task(second, "v17-sft", "train", [base, *targets], e["sft_32x8"] * size_factor(cfg, student) * 4,
                     gpus_for(cfg, student), plan="handoff", student=student, seed=seed, units=units, start=base,
                     sft_stage=2, updates=128, snapshot_every=25))
            evaluate("sft2", second, unit)
            train("sft2-short", second, "sft2", 512)
            train("sft2-long", second, "sft2", 2048)
        for name, rule in ARMS.items():
            adapter = train(name, opd, "rkl_sample", 2048, rule)
            if name in ("plain", "pooled-time", "matched-time"):
                evaluate(name, adapter, unit, 2048)
                if unit == "mgsm-bn":
                    for target in [*v["units"], v["transfer"]]:
                        if target != unit:
                            evaluate(name, adapter, target)
    return extra, addresses
