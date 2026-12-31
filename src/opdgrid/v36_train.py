"""OPD-v36 training measurements. All operations here precede gradient clipping."""
from __future__ import annotations

import math

import numpy as np
import torch

from .tasks import LazyIdentifier
from .tasks.langid import body_text, clean, lid_ratio
from .util import language_of, sha256_json


WIDTH = 4096
_CHUNK = 1 << 18


def loss_positions(lengths, tokens):
    """Water-fill four responses, then take the midpoint of each equal-width bin.

    A zero budget keeps the original loss over every token, including EOS.
    There is no padding, resampling or duplication if the budget cannot be met.
    """
    if len(lengths) != 4 or any(n < 1 for n in lengths):
        raise ValueError(f"v36: expected four nonempty student responses, got {lengths}")
    if type(tokens) is not int or tokens not in (0, 64):
        raise ValueError(f"v36: expected a loss budget of 0 or 64, got {tokens!r}")
    if tokens > sum(lengths):
        raise ValueError(f"v36: need {tokens} distinct loss tokens, got {sum(lengths)} from {lengths}")
    counts = [0] * 4
    if tokens:
        while tokens:
            for i, n in enumerate(lengths):
                if counts[i] < n and tokens:
                    counts[i] += 1
                    tokens -= 1
    else:
        counts = lengths
    return [[(2 * j + 1) * n // (2 * k) for j in range(k)] for n, k in zip(lengths, counts)]


def gradient_sketch(parameters):
    """CountSketch in sorted adapter coordinates. The same map is used after restart.

    A local PCG64 maps each coordinate to a signed bucket. Accumulate in fp64
    on CPU to avoid nondeterministic GPU scatter and a dense projection matrix.
    """
    keys = sorted(parameters)
    layout = sha256_json(["v36-pcg64-lowbits", 36, WIDTH, [(k, list(parameters[k].shape)) for k in keys]])
    rng = np.random.PCG64(36)
    buckets = np.zeros(2 * WIDTH, dtype=np.float64)
    for key in keys:
        p = parameters[key]
        if p.grad is None:
            # The absent coordinates contribute zero, without shifting later coordinates.
            rng.advance(p.numel())
            continue
        for block in p.grad.detach().reshape(-1).split(_CHUNK):
            index = (rng.random_raw(block.numel()) & (2 * WIDTH - 1)).astype(np.intp)
            buckets += np.bincount(index, weights=block.float().cpu().numpy(), minlength=2 * WIDTH)
    sketch = buckets[:WIDTH] - buckets[WIDTH:]
    if not np.isfinite(sketch).all():
        raise RuntimeError("v36: nonfinite gradient sketch")
    return {"gradient_sketch": sketch.tolist(), "gradient_layout": layout}


class Step:
    """One sampled reverse-KL step. The ordinary row keeps its full-response statistics."""
    def __init__(self, config, samples, unit, identifier, objective):
        if objective != "rkl_sample":
            raise ValueError("v36: the loss measurement requires sampled reverse KL")
        self.lengths = [len(s["response_ids"]) for s in samples]
        self.positions = loss_positions(self.lengths, config["tokens"])
        self.estimates = []
        lang = language_of(unit)
        detector = identifier or LazyIdentifier()
        texts = [clean(body_text(s["text"])) for s in samples]
        english = [lid_ratio(text, "en", detector) for text in texts]
        target = english if lang == "en" else [lid_ratio(text, lang, detector) for text in texts]
        self.stats = {"english_r": english, "target_lid_r": target,
                      "no_letters": [int(s["score"]["r"] is None) for s in samples]}

    def loss(self, i, objective, record):
        if objective.shape != (self.lengths[i],) or record.shape != objective.shape:
            raise ValueError("v36: token losses do not match the sampled response")
        positions = self.positions[i]
        if len(positions) != self.lengths[i]:
            index = torch.tensor(positions, device=objective.device)
            objective = objective.index_select(0, index)
            record = record.index_select(0, index)
        self.estimates.append(record.detach().mean())
        return objective.mean()

    def finish(self, parameters):
        if len(self.estimates) != len(self.positions):
            raise ValueError("v36: missing sampled reverse-KL loss")
        estimate = sum(float(x) for x in self.estimates) / len(self.estimates)
        if not math.isfinite(estimate):
            raise RuntimeError("v36: nonfinite sampled reverse KL")
        counts = list(map(len, self.positions))
        return {**self.stats, "loss_tokens": sum(counts), "loss_tokens_per_response": counts,
                "loss_kl": estimate, "teacher_logprob_gap": -estimate, **gradient_sketch(parameters)}
