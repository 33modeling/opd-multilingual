"""Design v21: the experiments of the plan of 2026-12-27 that no earlier design contains (docs/v21.md).

  confirm  both training orders at seeds 661-731, which no order run has used: joint success of the two final models
  source   what the first stage has to contain: teacher solutions with cross-entropy, the same solutions with the
           teacher's distribution, student responses with the teacher's distribution (reverse KL: the v16 runs), each
           stopped at the reverse-KL run's number of loss tokens and followed by the same RLVR
  match    RLVR from an OPD state and an extra-SFT state with the same language share and accuracy
  step     one update from the same state and the same responses, measured on fixed development problems
  prompt   both final models with other instructions and evaluation limits
  credit   four reward rules from the same SFT start (the plain rule is design v14's rl+len2048)
  long     RLVR with 2048 responses after SFT and after OPD, measured every 512, and OPD after the long RLVR
  cost     RLVR twice and OPD twice next to the two mixed orders

This module holds the tasks and their runners; v21_report.py the analysis.
"""
from __future__ import annotations

import math
from pathlib import Path

from .grid import (PAIR, eval_hours, eval_items, gpus_for, rows_language, size_factor, tag, task, v4_arm_id)
from .records import read_rows, write_rows
from .util import language_of, read_json, read_jsonl, sha256_file, stable_seed, write_json, write_jsonl

STAGE1 = ("ce", "fkl", "ofkl")      # H, F and O-F of the plan; S = no extra stage and O-R = the v16 runs


def name(arm, student, unit, seed):
    return f"v21/{arm}/{tag(student)}/{unit}/s{seed}"


def points(student, teacher, unit, seed):
    """The five checkpoints of the order comparison (v16, v19, v20 ids): {point: (training id, evaluation id)}."""
    h = f"handoff/{tag(student)}/s{seed}"
    opd = {k: v4_arm_id("opd", student, teacher, unit, seed, objective="rkl_sample", variant=k)
           for k in ("", "+after-rl")}
    rl = {k: v4_arm_id("rl", student, None, unit, seed, variant=k) for k in ("", "+after-rkl_sample")}
    ids = {"S": h, "O": opd[""], "R": rl[""], "OR": rl["+after-rkl_sample"], "RO": opd["+after-rl"]}
    out = {k: (x, f"{x}/eval") for k, x in ids.items()}
    out["S"] = (h, f"start/{tag(student)}/s{seed}/{unit}")
    return out


def solutions_id(teacher, unit, seed):
    return f"targets+U/{tag(teacher)}/{unit}/s{seed}"


def line_text(line, unit):
    from .tasks.mgsm_prompts import S0B_LINES
    from .util import LANGUAGE_NAMES
    return S0B_LINES[line].format(language=LANGUAGE_NAMES[language_of(unit)])


def prompt_eval_id(adapter, line, limit):
    return f"{adapter}/v21-eval/{line}/{limit}"


def plain_long_eval(unit, line, limit, adapter, evaluation):
    """Evaluation of a final model with the default instruction: stored by v16 (768) and v17 (Bengali, 2048)."""
    if line == "default" and limit == 768:
        return evaluation
    if line == "default" and unit == "mgsm-bn":
        return f"{adapter}/v17-eval/{unit}/{limit}"
    return prompt_eval_id(adapter, line, limit)


def experiment(ctx, existing):
    """New tasks in queue order. existing: every task already in the queue."""
    cfg = ctx.cfg
    V, e, E, tr = cfg["v21"], cfg["estimates_hours"], cfg["eval"], cfg["train"]
    T, main, every = V["teacher"], V["main_unit"], int(V["record"]["snapshot_every"])
    if set(V["seeds"]) & set(V["confirm_seeds"]) or main not in V["units"]:
        raise ValueError("v21: confirmation seeds must be new and the main unit one of the units")
    by, out = {t["id"]: t for t in existing}, []

    def add(id, block, kind, deps, hours, gpus=1, **params):
        if id in by:
            if by[id]["kind"] != kind or by[id]["params"] != params:
                raise ValueError(f"v21: {id} exists with other parameters")
            return id
        for d in deps:
            if d not in by:
                raise ValueError(f"v21: {id} needs {d}, which is not in the queue")
        by[id] = task(id, block, kind, deps=deps, hours=hours, gpus=gpus, **params)
        out.append(by[id])
        return id

    def ev_h(s, u, limit=768, items=None, samples=None):
        cap = cfg["lengths"]["eval"]
        cap = cap["mgsm"] if isinstance(cap, dict) else cap
        return eval_hours(cfg, s, u, samples or E["samples"], items or eval_items(ctx, u, E.get("limit_per_set"))) \
            * limit / cap

    def rl_h(s, updates=None):
        return e["rl_128"] * size_factor(cfg, s) * (updates or tr["rl"]["updates"]) / 128

    def opd_h(s, updates=None):
        return (e["opd_128"] * size_factor(cfg, s) + e["teacher_pass_128"] * size_factor(cfg, T)) \
            * (updates or tr["opd"]["updates"]) / 128

    def evaluate(id, block, s, u, adapter, deps=None, limit=None, **more):
        return add(id, block, "eval", deps or [adapter], ev_h(s, u, limit or 768), student=s, adapter=adapter, unit=u,
                   samples=E["samples"], language=True, **({"max_new": limit} if limit else {}), **more)

    def rl(id, block, s, u, seed, start, *, first=None, hours=None, deps=None, **more):
        add(id, block, "train", deps or [start], hours or rl_h(s), gpus_for(cfg, s), plan="rl", student=s, teacher=None,
            condition=None, unit=u, seed=seed, start=start, snapshot_every=every, record_cost=True,
            **({"cycle_offset": 1, "relay": {"stage": 2, "first": first, "second": "rl"}} if first else {}), **more)
        evaluate(f"{id}/eval", block, s, u, id)
        return id

    def opd(id, block, s, u, seed, start, *, first=None, hours=None, objective="rkl_sample", **more):
        more.setdefault("snapshot_every", every)
        add(id, block, "train", more.pop("deps", None) or [start], hours or opd_h(s), gpus_for(cfg, s, T), plan="opd",
            student=s, teacher=T, condition="T-def", objective=objective, unit=u, seed=seed, start=start, record_cost=True,
            **({"cycle_offset": 1, "relay": {"stage": 2, "first": first, "second": objective}} if first else {}), **more)
        evaluate(f"{id}/eval", block, s, u, id)
        return id

    def at(id, block, s, u, ks):
        for k in ks:
            evaluate(f"{id}/at{k}", block, s, u, id, snapshot=str(k))

    # ---------------------------------------------------- confirmation on new seeds
    from .v19 import wanted
    for s in V["students"]:
        for seed in V["confirm_seeds"]:
            h = f"handoff/{tag(s)}/s{seed}"
            if h not in by:   # the 1.7B handoffs and every teacher target of these seeds belong to design v15
                other = next((t for t in by.values() if t["kind"] == "train" and t["params"].get("plan") == "handoff"
                              and t["params"]["seed"] == seed and t["id"].startswith("handoff/")), None)
                if other is None:
                    raise ValueError(f"v21: no handoff at seed {seed} to copy")
                add(h, "v21-setup", "train", other["deps"], e["sft_32x8"] * size_factor(cfg, s), gpus_for(cfg, s),
                    **{**other["params"], "student": s})
            for u in V["units"]:
                P = points(s, T, u, seed)
                evaluate(P["S"][1], "v21-setup", s, u, h)
                ids = {"rl": P["R"][0], "rkl": P["O"][0], "rkl>rl": P["OR"][0], "rl>rkl": P["RO"][0]}
                c = {"student": s, "teacher": T, "unit": u, "seed": seed, "handoff": h, "ids": ids}
                for id, p in wanted({"v19": {"record": V["record"]}}, c).items():
                    teach = p["plan"] == "opd"
                    add(id, "v21-confirm", "train", [p["start"]], opd_h(s) if teach else rl_h(s),
                        gpus_for(cfg, s, T if teach else None), **p)
                    evaluate(f"{id}/eval", "v21-confirm", s, u, id)

    for u in V["teacher_units"]:   # the teacher itself in the two languages of v20 it was not evaluated on
        t = by.get(f"teacher/{tag(T)}/T-def/mgsm-th")
        if t is not None:
            add(f"teacher/{tag(T)}/T-def/{u}", "v21-teacher", "eval", t["deps"], t["hours"], t["gpus"],
                **{**t["params"], "unit": u})

    S = V["solutions"]
    for u in V["units"]:
        for seed in V["seeds"]:
            add(solutions_id(T, u, seed), "v21-setup", "teacher_targets", [],
                e["teacher_per_1000_responses"] * cfg["splits"]["mgsm"]["U"] * S["samples"] / 1000 * size_factor(cfg, T),
                teacher=T, unit=u, seed=seed, split=S["split"], samples=int(S["samples"]), keep=int(S["keep"]))

    cells = [(s, u, seed) for u in V["units"] for s in V["students"] for seed in V["seeds"]]
    # ---------------------------------------------------- what the first stage contains
    M, L, C, W, Q = V["match"], V["long"], V["credit"], V["step"], V["prompt"]
    for s, u, seed in cells:
        P, sol = points(s, T, u, seed), solutions_id(T, u, seed)
        budget = {"source": P["O"][0]}
        for arm in STAGE1:
            id = name(f"src-{arm}", s, u, seed)
            if arm == "ofkl":
                opd(id, "v21-source", s, u, seed, P["S"][0], objective="fkl", deps=[P["S"][0], P["O"][0]],
                    token_budget=budget, updates=int(V["source"]["max_updates"]), rollout_budget=None)
            else:
                add(id, "v21-source", "train", [P["S"][0], P["O"][0], sol], opd_h(s) if arm == "fkl" else rl_h(s) / 2,
                    gpus_for(cfg, s, T if arm == "fkl" else None), plan="fixed", objective=arm, student=s,
                    teacher=T if arm == "fkl" else None, unit=u, seed=seed, start=P["S"][0], solutions=sol,
                    group=int(V["source"]["group"]), token_budget=budget, updates=int(V["source"]["max_updates"]),
                    snapshot_every=int(M["snapshot_every"]))
                evaluate(f"{id}/eval", "v21-source", s, u, id)
            rl(f"{name(f'src-{arm}+rl', s, u, seed)}", "v21-source", s, u, seed, id, first=arm)

    bn = [(s, u, seed) for s, u, seed in cells if u == main]
    # ---------------------------------------------------- one update from the same state
    n = int(W["items"]) * int(W["samples"])
    for s, u, seed in bn:
        P = points(s, T, u, seed)
        common = dict(student=s, unit=u, seed=seed, adapter=P["S"][0], **{k: int(v) for k, v in W.items()})
        for kind, branches, T_ in (("credit", 2, None), ("source", 4, T)):
            hours = ev_h(s, u, 512, 1, n * (1 + 2 * branches * int(W["groups"])))
            add(name(f"step-{kind}", s, u, seed), "v21-step", "eval",
                [P["S"][0]] + ([solutions_id(T, u, seed)] if T_ else []), hours, gpus_for(cfg, s, T_), step_probe=kind,
                teacher=T_, **({"solutions": solutions_id(T, u, seed)} if T_ else {}), **common)
    # ---------------------------------------------------- the same language share and accuracy before RLVR
    for s, u, seed in bn:
        P = points(s, T, u, seed)
        tracks = {"opd": opd(name("track-opd", s, u, seed), "v21-match", s, u, seed, P["S"][0],
                             snapshot_every=int(M["snapshot_every"])), "sft": name("src-ce", s, u, seed)}
        states = {k: add(f"{id}/states", "v21-match", "eval", [id], ev_h(s, u, 768, int(M["items"]), int(M["samples"])) * 9,
                         states=True, student=s, adapter=id, unit=u, seed=seed, items=int(M["items"]),
                         samples=int(M["samples"])) for k, id in tracks.items()}
        gate = add(name("match", s, u, seed), "v21-match", "gate", list(states.values()), 0.01, match=states,
                   tolerance_pp=float(M["tolerance_pp"]))
        for side, source in tracks.items():
            choice = {"task": gate, "side": side}
            id = rl(name(f"match-{side}+rl", s, u, seed), "v21-match", s, u, seed, source, deps=[source, gate], gate=gate,
                    start_match=choice, snapshot_responses=list(M["points"]))
            evaluate(f"{id}/at0", "v21-match", s, u, source, deps=[source, gate], gate=gate, start_match=choice)
            at(id, "v21-match", s, u, M["points"])
    # ---------------------------------------------------- longer RLVR, and OPD after it
    for s, u, seed in bn:
        P = points(s, T, u, seed)
        more = dict(updates=int(L["updates"]), rollout_budget=int(L["budget"]), snapshot_responses=list(L["points"]),
                    hours=rl_h(s, int(L["updates"])))
        a = rl(name("long-rl", s, u, seed), "v21-long", s, u, seed, P["S"][0], **more)
        b = rl(name("long-opd+rl", s, u, seed), "v21-long", s, u, seed, P["O"][0], first="rkl_sample", **more)
        for id in (a, b):
            at(id, "v21-long", s, u, L["points"])
        c = opd(name("long-rl+opd", s, u, seed), "v21-long", s, u, seed, a, first="rl",
                snapshot_responses=list(L["recover_points"]))
        at(c, "v21-long", s, u, L["recover_points"])
    # ---------------------------------------------------- the same method twice
    for s, u, seed in cells:
        P = points(s, T, u, seed)
        rl(name("rl-rl", s, u, seed), "v21-cost", s, u, seed, P["R"][0], first="rl")
        opd(name("opd-opd", s, u, seed), "v21-cost", s, u, seed, P["O"][0], first="rkl_sample")
    # ---------------------------------------------------- four reward rules from the SFT start
    cap = int(C["rollout_max_new"])
    for s, u, seed in bn:
        P = points(s, T, u, seed)
        for rule in C["rules"]:
            id = rl(name(f"credit-{rule}", s, u, seed), "v21-credit", s, u, seed, P["S"][0], reward=rule,
                    rollout_max_new=cap, hours=rl_h(s) * cap / 512)
            for k in C["limits"]:
                if k != 768:
                    evaluate(f"{id}/eval{k}", "v21-credit", s, u, id, limit=k)
        plain = f"rl+len{cap}/{tag(s)}/{u}/s{seed}"
        for k in C["limits"]:
            if k != 768:
                evaluate(prompt_eval_id(plain, "default", k), "v21-prompt", s, u, plain, limit=k)
    # ---------------------------------------------------- other instructions and limits on the two final models
    for s, u, seed in cells:
        P = points(s, T, u, seed)
        for order in ("OR", "RO"):
            adapter, stored = P[order]
            for line in ("default", *Q["lines"]):
                for k in Q["limits"]:
                    id = plain_long_eval(u, line, k, adapter, stored)
                    if id == stored or "/v17-eval/" in id:
                        if id not in by:
                            raise ValueError(f"v21: {id} is not in the queue")
                        continue
                    evaluate(id, "v21-prompt", s, u, adapter, limit=k, **({} if line == "default" else
                                                                          {"prompt_line": line}))
    return out


# ================================================================ plans
def token_target(ctx, budget):
    from .train import loss_tokens
    id = budget["source"]
    if ctx.complete(id) is None:
        raise RuntimeError(f"{id} is not complete")
    n = loss_tokens(read_jsonl(ctx.runs / PAIR / id / "updates.jsonl"))
    if n <= 0:
        raise RuntimeError(f"{id}: no response tokens in its updates")
    return {"source": id, "target_tokens": n}


def fixed_plan(ctx, t, plan):
    """Updates on stored teacher solutions: one problem per update in the order of the second stage, `group` solutions
    of it (repeated when it has fewer). Problems without a verified solution are left out and counted."""
    p = t["params"]
    start = ctx.complete(p["start"])
    if start is None:
        raise RuntimeError(f"{p['start']} is not complete")
    solutions = read_json(ctx.runs / PAIR / p["solutions"] / "solutions.json")
    order = ctx.stage2_order(p["seed"], p["unit"])
    items = [x for x in order if solutions.get(x)]
    if not items:
        raise RuntimeError(f"{p['solutions']}: no verified solution")
    targets, where = [], {}
    for x in items:
        where[x] = list(range(len(targets), len(targets) + len(solutions[x])))
        targets += [{"item": x, "unit": p["unit"], "response_ids": ids} for ids in solutions[x]]
    g = int(p["group"])
    plan.update(kind="fixed", objective=p["objective"], targets=targets, snapshot_every=int(p["snapshot_every"]),
                start={"task": p["start"], "adapter": start["adapter"], "sha256": start["adapter_sha256"]},
                token_budget=token_target(ctx, p["token_budget"]), solutions=p["solutions"],
                items_with_solution=len(items), items=len(order),
                steps=[{"method": "fixed", "item": items[k % len(items)], "unit": p["unit"], "cycle": k // len(items),
                        "targets": [where[items[k % len(items)]][(k // len(items) * g + j) % len(where[items[k % len(items)]])]
                                    for j in range(g)]} for k in range(int(p["updates"]))])
    return plan


def matched_state(ctx, id, choice):
    """The kept adapter of run `id` that the matching task chose for this side."""
    m, c = ctx.complete(choice["task"]), ctx.complete(id)
    if not m or not m.get("passed") or c is None:
        raise RuntimeError(f"{choice['task']} chose no state of {id}")
    k = str(m["pair"][choice["side"]]["update"])
    s = c["update_snapshots"][k]
    return {"task": id, "adapter": s["adapter"], "sha256": s["adapter_sha256"], "update": int(k),
            "policy_hash": s["policy_hash"], "match": choice["task"]}


# ================================================================ runners
def run_solutions(ctx, t, out):
    """Verified teacher solutions of the second-stage problems, up to `keep` per problem (samples of the default
    teacher prompt that end, are correct and keep a correct answer line; the rule of verified_target)."""
    from .grid import reference_text, task_max_new
    from .measure import sample_teacher
    from .records import response_rows
    from .tasks import verified_target
    p, cfg = t["params"], ctx.cfg
    T = cfg["teacher_targets"]
    problems = ctx.dataset.problems(ctx.splits(p["seed"], p["unit"])[p["split"]], p["unit"])
    runtime = ctx.runtime(teacher=p["teacher"])
    if T["source"] == "reference":   # tests only
        texts = [reference_text(x) for x in problems]
        ids = [runtime.tokenizer.encode(x, add_special_tokens=False) + [runtime.eos[0]] for x in texts]
        rows = response_rows(texts, problems, response_ids=ids, truncated=[False] * len(ids), executor=ctx.executor,
                             identifier=ctx.identifier, extras=[{"sample": 0, "response_ids": i} for i in ids])
        write_rows(out / "teacher.rows.jsonl.gz", rows)
    else:
        rows = sample_teacher(runtime, problems, condition="T-def", samples=int(p["samples"]),
                              max_new=task_max_new(cfg, "targets", p), label=T["label"] + "-U", out_dir=out,
                              name="teacher", executor=ctx.executor, identifier=ctx.identifier,
                              batch_seqs=cfg["runtime"]["teacher_sample_batch"])
    by = {}
    for r in sorted(rows, key=lambda r: r["sample"]):
        by.setdefault(r["id"], []).append({k: r[k] for k in ("response_ids", "text")} | {"truncated": bool(r["truncated"])})
    solutions = {}
    for x in problems:
        kept = []
        for sample in by.get(x["id"], []):
            v = verified_target(runtime.tokenizer, [sample], x, runtime.eos, executor=ctx.executor)
            if v and list(v["response_ids"]) not in kept:
                kept.append(list(v["response_ids"]))
        solutions[x["id"]] = kept[:int(p["keep"])]
    write_json(out / "solutions.json", solutions)
    n = [len(v) for v in solutions.values()]
    return {"items": len(n), "with_solution": sum(v > 0 for v in n), "solutions": sum(n), "source": T["source"],
            "solutions_sha256": sha256_file(out / "solutions.json"), "verified": sum(v > 0 for v in n)}


def dev_problems(ctx, unit, seed, n):
    """The first n problems of the development split S0 (never trained on, not the evaluation set)."""
    return ctx.dataset.dev_problems(unit, exclude_seeds=[seed], units=list(ctx.cfg["grid"]["units"]))[:n]


def run_states(ctx, t, out):
    """Language share, accuracy and length on the development problems at update 0, every kept adapter and the end."""
    from .grid import curve_points, task_max_new
    from .measure import evaluate
    from .train import load_adapter
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(student=p["student"])
    c = ctx.complete(p["adapter"])
    start = ctx.complete(read_json(ctx.runs / PAIR / p["adapter"] / "plan.json")["start"]["task"])
    problems = dev_problems(ctx, p["unit"], p["seed"], p["items"])
    result = {}
    for k, adapter, sha, policy in [(0, start["adapter"], start["adapter_sha256"], start["final_policy_hash"])] \
            + curve_points(c):
        name_, rows = f"states-u{k}", out / f"states-u{k}.rows.jsonl.gz"
        if not (out / f"{name_}.json").exists():
            load_adapter(adapter, runtime, sha256=sha)
            evaluate(runtime, problems, role="student", eval_seed=cfg["eval"]["eval_seed"], samples=p["samples"],
                     max_new=task_max_new(cfg, "eval", p), out_dir=out, name=name_, executor=ctx.executor,
                     identifier=ctx.identifier, batch_seqs=cfg["runtime"]["sample_batch"],
                     meta={"task": t["id"], "adapter_task": p["adapter"], "update": k, "policy_hash": policy, "split": "dev"})
        s, lang = read_json(out / f"{name_}.json")["combined"], rows_language(rows)
        result[str(k)] = {"update": k, "kept": str(k) in (c.get("update_snapshots") or {}), "acc": 100 * s["acc"],
                          "r": None if lang["r"] is None else 100 * lang["r"], "tokens": s["mean_tokens"],
                          "truncated": 100 * s["truncated"]}
    return {"states": result, "items": len(problems), "samples": p["samples"], "split": "dev"}


def run_match(ctx, t, out):
    """The pair of kept states (one per run) whose language share and accuracy both differ by at most the tolerance;
    of several, the pair with the smallest larger difference. No pair: the RLVR runs of this cell are skipped."""
    p = t["params"]
    states = {}
    for side, id in p["match"].items():
        states[side] = [x for x in ctx.complete(id)["states"].values() if x["kept"] and x["r"] is not None]
    pairs = [((max(abs(a["r"] - b["r"]), abs(a["acc"] - b["acc"])), abs(a["r"] - b["r"]) + abs(a["acc"] - b["acc"]),
               a["update"], b["update"]), a, b) for a in states["opd"] for b in states["sft"]]
    best = min(pairs, key=lambda x: x[0]) if pairs else None
    tol = float(p["tolerance_pp"])
    passed = best is not None and best[0][0] <= tol
    result = {"passed": passed, "tolerance_pp": tol, "pairs": len(pairs),
              "within": sum(x[0][0] <= tol for x in pairs), "nearest_pp": best[0][0] if best else None,
              "pair": {"opd": best[1], "sft": best[2]} if best else None,
              "reason": "states matched" if passed else f"no pair of states within {tol:g} pp"}
    write_json(out / "match.json", result)
    return result


# ---------------------------------------------------------------- one update
def credit(rewards, match):
    """Eq. (3) of the paper on one group: share p in the question language, success rates c1 and c0 with and without it,
    reward SD, and beta = the summed advantage of the matching responses / group size. A rate without responses is None."""
    n = len(rewards)
    yes = [r for r, m in zip(rewards, match) if m]
    no = [r for r, m in zip(rewards, match) if not m]
    mean = sum(rewards) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in rewards) / (n - 1)) if n > 1 else 0.
    return {"p": len(yes) / n, "c1": sum(yes) / len(yes) if yes else None, "c0": sum(no) / len(no) if no else None,
            "sd": sd, "beta": sum(r - mean for r in yes) / (sd + 1e-4) / n}


def without_language_mean(advantages, match):
    """Advantages minus their mean within the responses with the same language label."""
    out = list(advantages)
    for label in (0, 1):
        ids = [i for i, m in enumerate(match) if int(m) == label]
        for i in ids:
            out[i] = advantages[i] - sum(advantages[j] for j in ids) / len(ids)
    return out


def run_step(ctx, t, out):
    """One AdamW update per branch from the same adapter, a fresh optimizer and the same stored responses.
    credit: the first groups with both rewards and both languages, original advantages against advantages without their
    mean per language. source: cross-entropy and forward KL on teacher solutions, forward and reverse KL on student
    responses. Each branch is measured on fixed development problems twice: new responses with the same sampling seeds,
    and the start's own responses weighted by new / old probability (self-normalised, with its effective sample size)."""
    import torch
    from . import lora
    from .measure import generate
    from .train import Unit, fixed_backward, grpo_advantages, language_ok, load_adapter
    p, cfg = t["params"], ctx.cfg
    runtime = ctx.runtime(student=p["student"], teacher=p.get("teacher"), gpus=t["gpus"])
    c = ctx.complete(p["adapter"])
    load_adapter(c["adapter"], runtime, sha256=c["adapter_sha256"])
    start = lora.adapter_state(runtime.student)
    problems = dev_problems(ctx, p["unit"], p["seed"], p["items"])
    cap = cfg["lengths"]["rollout"]

    def sample(path):
        if not path.exists():
            rows, _ = generate(runtime, problems, role="student", samples=p["samples"], max_new=cap, keep_ids=True,
                               executor=ctx.executor, identifier=ctx.identifier, batch_seqs=cfg["runtime"]["sample_batch"],
                               seed_fn=lambda x, j: stable_seed(cfg["eval"]["eval_seed"], "step", x["unit"], x["id"], j))
            write_rows(path, rows)
        return read_rows(path)

    prompts = {x["id"]: runtime.student_prompt(x) for x in problems}
    base = sample(out / "base.rows.jsonl.gz")
    good = [r for r in base if r["response_ids"]]
    logp = lambda: [float(runtime.sequence_logprob(runtime.student, prompts[r["id"]], r["response_ids"]).sum())  # noqa: E731
                    for r in good]
    before = logp()
    values = {"match": lambda r: float(r["language_match"]), "acc": lambda r: float(r["lenient"]),
              "joint": lambda r: float(r["lenient"] and r["language_match"])}
    level = {k: 100 * sum(map(f, base)) / len(base) for k, f in values.items()}
    done = {(x["group"], x["branch"]): x for x in read_jsonl(out / "steps.jsonl")} if (out / "steps.jsonl").exists() else {}

    def branch(group, label, backward):
        if (group, label) in done:
            return
        lora.load_adapter_state(runtime.student, start)
        optimizer = runtime.optimizer(cfg["train"]["lr"])
        optimizer.zero_grad(set_to_none=True)
        runtime.student.train()
        loss = backward()
        params = list(runtime.parameters().values())
        old = [x.detach().clone() for x in params]
        moved = any(x.grad is not None and bool(x.grad.any()) for x in params)
        norm = float(torch.nn.utils.clip_grad_norm_(params, float(cfg["train"]["clip"]))) if moved else 0.
        if moved:   # a branch without a gradient stays at the start (no momentum exists before the first update)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        runtime.student.eval()
        step = math.sqrt(sum(float(((a - b.detach()).float() ** 2).sum()) for a, b in zip(old, params)))
        path = out / f"g{group}-{label}.rows.jsonl.gz"
        new = sample(path)
        w = [math.exp(min(50., a - b)) for a, b in zip(logp(), before)]
        total = sum(w)
        row = {"group": group, "branch": label, "loss": loss, "gradient_norm": norm, "update_norm": step,
               "ess": total ** 2 / sum(x * x for x in w) if w else None, "weighted_responses": len(w),
               "resampled": {k: 100 * sum(map(f, new)) / len(new) - level[k] for k, f in values.items()},
               "weighted": {k: 100 * (sum(x * f(r) for x, r in zip(w, good)) / total
                                      - sum(map(f, good)) / len(good)) for k, f in values.items()} if w else None}
        done[group, label] = row
        write_jsonl(out / "steps.jsonl", done.values())   # whole file, atomic: a killed node leaves no half line

    plan = {"kind": "rl", "seed": p["seed"], "sample_batch": cfg["runtime"]["sample_batch"],
            "rollout": {"samples": cfg["train"]["rl"]["samples"], "max_new": cap, "tag": "r0"}}
    unit = Unit(runtime, ctx.dataset, plan, out, executor=ctx.executor, identifier=ctx.identifier)
    order = ctx.stage2_order(p["seed"], p["unit"])
    solutions = read_json(ctx.runs / PAIR / p["solutions"] / "solutions.json") if p.get("solutions") else None
    groups, used = [], 0
    for k, item in enumerate(order[:p["scan"]]):
        if used == p["groups"]:
            break
        lora.load_adapter_state(runtime.student, start)
        if solutions is not None and not solutions.get(item):
            continue
        problem, prompt, samples = unit.rollouts({"item": item, "unit": p["unit"], "cycle": 0})
        samples = [s for s in samples]
        rewards, match = [int(s["score"]["strict"]) for s in samples], [language_ok(s["score"]) for s in samples]
        row = {"group": k, "item": item, "rewards": rewards, "language_ok": match, "tokens": [len(s["response_ids"]) for s in samples],
               "truncated": [int(s["truncated"]) for s in samples], **credit(rewards, match)}
        ids = [s["response_ids"] for s in samples]
        if solutions is None:
            row["used"] = len(set(rewards)) > 1 and len(set(match)) > 1 and all(ids)
            if row["used"]:
                a = grpo_advantages(rewards).tolist()

                def pg(advantages):
                    def run():
                        total = 0.
                        for x, adv in zip(ids, advantages):
                            loss = -adv * runtime.student_logprob_and_kl(prompt, x)[0].mean() / len(ids)
                            loss.backward()
                            total += float(loss.detach())
                        return total
                    return run
                branch(k, "original", pg(a))
                branch(k, "no-language-mean", pg(without_language_mean(a, match)))
        else:
            row["used"] = all(ids)
            if row["used"]:
                fixed = [solutions[item][j % len(solutions[item])] for j in range(len(ids))]
                for label, xs, objective in (("teacher-ce", fixed, "ce"), ("teacher-fkl", fixed, "fkl"),
                                             ("student-fkl", ids, "fkl"), ("student-rkl", ids, "rkl_sample")):
                    branch(k, label, lambda xs=xs, o=objective: sum(fixed_backward(runtime, problem, xs, o)[1]) / len(xs))
        used += row["used"]
        groups.append(row)
    lora.load_adapter_state(runtime.student, start)
    write_json(out / "groups.json", groups)
    return {"step_probe": p["step_probe"], "start": level, "groups_read": len(groups), "groups_used": used,
            "items": len(problems), "samples": p["samples"],
            "steps": [done[x["group"], b] for x in groups if x["used"] for g, b in done if g == x["group"]],
            "groups": groups}
