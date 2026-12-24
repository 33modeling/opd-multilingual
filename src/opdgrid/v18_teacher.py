"""Response-level language mismatch selection **before** teacher inference."""
from contextlib import contextmanager
import random
import time

import torch
from torch.utils.checkpoint import checkpoint
from torch.nn.functional import linear

from . import train, v18
from .tasks.langid import language_metrics, MATCH_THRESHOLD
from .util import L10, language_of, stable_seed, write_json

DECISIONS = ("teacher-ratio", "teacher-decision", "question-decision")
TEACH_ALL = {"all", "all-project", "opd", "opd-project"}
AFTER = {"opd-then-rl", "opd-then-project"}
ARMS = ("rl", "mismatch", "random", "all", "opd", "opd-then-rl", "opd-then-project",
        "opd-project", "all-project")


def select(arm, ratios, seed, spec, count=None):
    if arm not in ARMS or len(ratios) != 4 or any(r is not None and not 0 <= r <= 1 for r in ratios):
        raise ValueError("invalid policy or ratios")
    if arm == "mismatch":
        return [i for i, r in enumerate(ratios) if r is not None and r < MATCH_THRESHOLD]
    if arm == "random":
        if type(count) is not int or not 0 <= count <= 4:
            raise ValueError("need matched call count")
        rng = random.Random(stable_seed("v18-random", seed, spec["unit"], spec["item"]))
        return sorted(rng.sample(range(4), count))
    return list(range(4)) if arm in TEACH_ALL else []


@contextmanager
def teacher_device(rt, swap):
    """On a small GPU park only frozen student weights. Optimizer parameter identity stays fixed."""
    parked = []
    try:
        if swap:
            if not rt.offload or rt.device.type != "cuda":
                raise ValueError("swap requires one GPU and teacher offload")
            for p in rt.student.parameters():
                if not p.requires_grad and p.is_cuda:
                    parked.append(p)
                    p.data = p.data.cpu()
            torch.cuda.empty_cache()
        with rt.teacher_ready() as teacher:
            yield teacher
    finally:
        for p in parked:
            p.data = p.data.to(rt.device)


@torch.no_grad()
def query(rt, prompt, samples, chosen, swap):
    if not chosen:
        return {}, 0, 0.
    start = time.perf_counter()
    with teacher_device(rt, swap) as teacher:
        q = {i: rt.sequence_logprob(teacher, prompt, samples[i]["response_ids"]) for i in chosen}
    if rt.device.type == "cuda":
        torch.cuda.synchronize(rt.device)
    cost = sum(len(prompt) + len(samples[i]["response_ids"]) for i in chosen)
    return q, cost, time.perf_counter() - start


def _term(h, w, b, y, logq, a, labels, target, protect):
    z = linear(h, w, b).float()
    with torch.no_grad():
        sampled = z.log_softmax(1).gather(1, y[:, None]).flatten()
        delta = logq - sampled if logq is not None else torch.zeros_like(sampled)
    value, diag = v18.objective(z, y, a + delta, labels, target, protect)
    return value, diag, delta


def update_loss(rt, prompt, ids, logq, a, labels, target, protect):
    h = rt.hidden(rt.student, prompt, ids)
    w, b = rt._head(rt.student)
    tokens = torch.tensor(ids, device=h.device)
    parts = []
    for i in range(0, len(ids), rt.chunk):
        s = slice(i, i+rt.chunk)
        q = logq[s].to(h.device) if logq is not None else None
        parts.append(checkpoint(_term, h[s], w, b, tokens[s], q, a, labels, target, protect, use_reentrant=False))
    value, diag, delta = zip(*parts)
    return -torch.cat(value).mean(), torch.stack(diag).sum(0), torch.cat(delta).detach()


class TeacherUnit(v18.MultilingualUnit):
    def rl_step(self, optimizer, spec, budget_left=None):
        rt, arm = self.runtime, self.plan["arm"]
        problem, prompt, samples = self.rollouts(spec)
        lang = language_of(spec["unit"])
        if len(samples) != 4 or any(not s["response_ids"] for s in samples):
            raise ValueError("need four nonempty responses")
        # Re-time exactly the language pass included in ordinary grid scoring.
        began = time.perf_counter_ns()
        ratios = [language_metrics(s["text"], lang, identifier=self.identifier)["r"] for s in samples]
        extra = {}
        if arm in DECISIONS:
            from .v18_lid import classify
            before = time.perf_counter_ns()
            chosen, values = classify(arm, samples, lang, spec.get("reference"), self.identifier, self.plan["lid_model"])
            extra = dict(decision_ms=(time.perf_counter_ns()-before)/1e6, decision_scores=values,
                         reference=spec.get("reference"))
        else:
            chosen = select(arm, ratios, self.plan["seed"], spec, spec.get("calls"))
        identify_ms = (time.perf_counter_ns() - began) / 1e6
        if ratios != [s["score"]["r"] for s in samples]:
            raise ValueError("LID replay mismatch")
        q, cost, seconds = query(rt, prompt, samples, chosen, self.plan["swap"])
        rewards = [s["score"]["strict"] for s in samples]
        pure = arm in ("opd", "opd-project")
        adv = torch.zeros(4) if pure else train.grpo_advantages(rewards)
        protect = arm in ("opd-project", "all-project", "opd-then-project")
        rt.student.train()
        optimizer.zero_grad(set_to_none=True)
        diag = torch.zeros(len(v18.DIAG), device=rt.device)
        values, means = [], [None]*4
        for i, (s, a) in enumerate(zip(samples, adv.tolist())):
            if i not in q and a == 0:
                continue
            loss, stats, delta = update_loss(rt, prompt, s["response_ids"], q.get(i), a, self.labels,
                                             L10.index(lang), protect)
            if i in q:
                means[i] = float(delta.mean())
                s["teacher_logp"] = q[i].tolist()
                s["opd_delta"] = delta.cpu().tolist()
            (loss / 4).backward()
            diag += stats
            values.append(float(loss.detach()))
        if not values:
            for p in rt.parameters().values():
                p.grad = torch.zeros_like(p)
        norm = self._finish(optimizer)
        if not torch.isfinite(diag).all():
            raise FloatingPointError("nonfinite diagnostics")
        write_json(self.out / "rollouts" / (spec["item"].replace("/", "_") + ".json"),
                   dict(plan_hash=self.plan_hash, samples=samples, item=spec["item"], unit=spec["unit"]))
        return dict(item=spec["item"], unit=spec["unit"], arm=arm, responses=4, rewards=rewards,
                    strict_rewards=rewards, language_ok=[train.language_ok(s["score"]) for s in samples],
                    reward_mean=sum(rewards)/4, advantages=adv.tolist(), zero_advantage=int(not adv.any()),
                    group="all_correct" if all(rewards) else "mixed" if any(rewards) else "all_wrong",
                    strict_in_objective=not pure, selected=chosen, teacher_input_tokens=cost,
                    prompt_tokens=len(prompt), teacher_seconds=seconds, lid_replay_ms=identify_ms,
                    opd_mean_delta=means, gradient_norm=norm, loss=sum(values)/4,
                    **dict(zip(v18.DIAG, diag.tolist())), **extra, **self._common(samples))
