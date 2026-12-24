"""Opt-in multilingual credit experiment. No queue hooks or changes to registered rewards."""
from collections import Counter
import math
import random

import torch
from torch.nn.functional import linear
from torch.utils.checkpoint import checkpoint

from . import train, v17
from .util import L10, language_of, stable_seed, write_json

ARMS = ("strict", "project", "shuffle", "gate", "papo", "within", "random-within")
DIAG = ("scored_positions", "cue_positions", "conflicts", "corrected",
        "gradient_sq", "removed_sq", "harm_before", "harm_after")


def lexicon(dataset, tokenizer):
    """Document frequency on the same S0 questions in each language, without answers."""
    split = dataset.splits(0, "mgsm-en")["S0"]
    counts = {}
    for lang in L10:
        ids = Counter()
        questions = [p["question"] for p in dataset.problems(split, "mgsm-" + lang)]
        for pieces in tokenizer(questions, add_special_tokens=False)["input_ids"]:
            ids.update(set(pieces))
        counts[lang] = ids
    result = {lang: [] for lang in L10}
    for idx in sorted(set().union(*counts.values()) - set(tokenizer.all_special_ids)):
        (best, lang), (other, _) = sorted(((v[idx], l) for l, v in counts.items()), reverse=True)[:2]
        if best < 3 or best <= 2 * other:
            continue
        piece = tokenizer.decode([idx]).strip()
        if "\ufffd" not in piece and any(c.isalpha() for c in piece) and not any(c.isnumeric() for c in piece):
            result[lang].append(idx)
    if not all(result.values()):
        raise ValueError("empty language cue set")
    return result


def cue_vector(words, size, seed, shuffle=False):
    ids = [i for lang in L10 for i in words[lang]]
    if len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= size:
        raise ValueError("invalid or overlapping vocabulary sets")
    if shuffle:
        random.Random(stable_seed("v18", seed, "shuffle")).shuffle(ids)
    labels = torch.full((size,), -1, dtype=torch.long)
    labels[ids] = torch.tensor([j for j, lang in enumerate(L10) for _ in words[lang]])
    return labels


def objective(z, tokens, advantage, labels, target, intervene):
    """Surrogate with the desired derivative in independent float32 logits. Maximized."""
    logp = z.log_softmax(-1)
    base = logp.gather(1, tokens[:, None]).flatten() * advantage
    with torch.no_grad():
        local = labels == target
        other = (labels >= 0) & ~local
        direction = (z.masked_fill(~local, -torch.inf).softmax(-1)
                     - z.masked_fill(~other, -torch.inf).softmax(-1))
        # g = A(e_y - p) is the unscaled ascent gradient at a position.
        g = -logp.exp()
        g.scatter_add_(1, tokens[:, None], torch.ones_like(base[:, None]))
        g.mul_(advantage[:, None] if isinstance(advantage, torch.Tensor) and advantage.ndim else advantage)
        inner = (direction * g).sum(1)
        eligible = labels[tokens] >= 0
        bad = eligible & (inner < 0)
        coefficient = torch.where(bad & intervene, inner / direction.square().sum(1), 0.)
        correction = direction * coefficient[:, None]
        harm = lambda x: (-x).clamp_min(0).masked_fill(~eligible, 0.).sum()
        stats = torch.stack([base.new_tensor(len(tokens)), eligible.sum(), bad.sum(), (bad & intervene).sum(),
                             g.square().sum(), correction.square().sum(), harm(inner),
                             harm(((g - correction) * direction).sum(1))])
    if intervene:
        # The correction is detached. Adding zero in the forward pass keeps log-likelihoods comparable.
        base = base - ((z - z.detach()) * correction).sum(1)
    return base, stats


def _chunk(h, w, b, *args):
    return objective(linear(h, w, b).float(), *args)


def loss(runtime, prompt, ids, adv, labels, target, intervene):
    h = runtime.hidden(runtime.student, prompt, ids)
    w, b = runtime._head(runtime.student)
    tokens = torch.tensor(ids, device=h.device)
    terms, stats = [], []
    for start in range(0, len(ids), runtime.chunk):
        s = slice(start, start + runtime.chunk)
        value, diag = checkpoint(_chunk, h[s], w, b, tokens[s], adv, labels, target,
                                 intervene, use_reentrant=False)
        terms.append(value)
        stats.append(diag)
    return -torch.cat(terms).mean(), torch.stack(stats).sum(0)


def signals(samples, arm, seed, spec):
    if arm not in ARMS or len(samples) != 4:
        raise ValueError("expected four rollouts and a v18 arm")
    strict = [s["score"]["strict"] for s in samples]
    lang = [train.language_ok(s["score"]) for s in samples]
    rewards = [c * l for c, l in zip(strict, lang)] if arm == "gate" else strict
    adv = train.grpo_advantages(rewards)
    if arm == "papo":
        adv, _ = v17.components(samples, "papo-lang")
    if arm in ("within", "random-within"):
        groups = list(lang)
        if arm == "random-within":
            random.Random(stable_seed(seed, "v18", spec["unit"], spec["item"])).shuffle(groups)
        for bit in set(groups):
            mask = torch.tensor(groups) == bit
            adv[mask] -= adv[mask].mean()
    return rewards, strict, lang, adv


class MultilingualUnit(train.Unit):
    """Reuse grid sampler, optimizer, resumable per-update journal and adapters."""

    def __init__(self, *args, labels, **kwargs):
        super().__init__(*args, **kwargs)
        self.labels = labels.to(self.runtime.device)

    def rl_step(self, optimizer, spec, budget_left=None):
        runtime, arm = self.runtime, self.plan["arm"]
        if spec.get("candidates") or (budget_left is not None and budget_left < 4):
            raise ValueError("v18 uses fixed groups without retries")
        _, prompt, samples = self.rollouts(spec)
        rewards, strict, lang, adv = signals(samples, arm, self.plan["seed"], spec)
        target = L10.index(language_of(spec["unit"]))
        optimizer.zero_grad(set_to_none=True)
        runtime.student.train()
        values, diag = [], torch.zeros(len(DIAG), device=runtime.device)
        if adv.any():
            for s, a in zip(samples, adv.tolist()):
                if not s["response_ids"] or a == 0:
                    continue
                value, trace = loss(runtime, prompt, s["response_ids"], a, self.labels, target,
                                    arm in ("project", "shuffle"))
                (value / len(samples)).backward()
                values.append(float(value.detach()))
                diag += trace
        else:
            # Match the original AdamW convention on a constant reward group.
            for p in runtime.parameters().values():
                p.grad = torch.zeros_like(p)
        norm = self._finish(optimizer)
        if not torch.isfinite(diag).all() or not math.isfinite(norm):
            raise FloatingPointError("non-finite v18 gradient diagnostics")
        row = {"item": spec["item"], "unit": spec["unit"], "arm": arm, "responses": 4,
               "strict_rewards": strict, "language_ok": lang, "rewards": rewards,
               "reward_mean": sum(rewards) / 4, "advantages": adv.tolist(), "zero_advantage": int(not adv.any()),
               "group": "all_correct" if all(strict) else "all_wrong" if not any(strict) else "mixed",
               "loss": sum(values) / 4, "gradient_norm": norm, **dict(zip(DIAG, diag.tolist())),
               **self._common(samples)}
        write_json(self.out / "rollouts" / (spec["item"].replace("/", "_") + ".json"),
                   {"plan_hash": self.plan_hash, "samples": samples, "item": spec["item"], "unit": spec["unit"]})
        return row
