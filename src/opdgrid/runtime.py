"""Model runtime: load the student (with LoRA) and the frozen teacher, render prompts, sample with per-sequence
seeds, per-token log-probabilities and chunked full-vocabulary forward KL.

Placement: both models in bf16. One GPU: the teacher shares the student's GPU (teacher_offload: it sits on the CPU
and moves to the GPU only for its no-grad passes). Two GPUs (gpus=2, the large pairs of the size grid, e.g. a 14B
student with the 30B-A3B teacher): the student on cuda:0, the teacher on cuda:1. A teacher-only runtime
(load_student=False) loads the tokenizer and the teacher, for teacher-target generation. Full-vocabulary rows are never held for a whole sequence on the GPU: teacher
log-probabilities are computed `vocab_chunk` positions at a time and parked on the CPU, and the student side
recomputes its logits per chunk inside torch.utils.checkpoint, so only one [chunk, V] block lives at a time.

Sampling is temperature 1 without top-k/top-p (or greedy). Each sequence has its own torch.Generator seeded from a
stable_seed, and a token is drawn by the Gumbel-max rule on that generator's noise, so a sequence's sample does not
depend on which other sequences share its batch (needed for resumable runs and for shared rollout tags across arms).
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import lora
from .tasks import mass_rule, student_messages, teacher_messages, token_mask


def reduce_inference_batch(sample):
    """Retry independent seeded requests only. Leave optimizer batches and sample counts intact."""
    @wraps(sample)
    def bounded(self, network, prompts, seeds, **kwargs):
        batch = kwargs.pop("batch_seqs", 32)
        while True:
            try:
                return sample(self, network, prompts, seeds, batch_seqs=batch, **kwargs)
            except torch.cuda.OutOfMemoryError:
                if min(batch, len(prompts)) <= 1:
                    raise
            # Drop the failed traceback and cached tensors before the next forward pass.
            batch = max(1, min(len(prompts), batch) // 2)
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
            print(f"out of memory: retrying generation with {batch} sequences per batch", flush=True)
    return bounded


def _dtype(name):
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]


def tokenizer_fingerprint(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    return backend.to_str() if backend is not None else repr(tokenizer.get_vocab())


def truncate_logits(logits, top_k=None, top_p=None):
    """Design v15: logits outside the top-k and outside the top-p nucleus (smallest prefix of the sorted
    distribution whose mass reaches top_p; the most likely token always stays) set to -inf."""
    out = logits
    if top_k is not None and int(top_k) < out.shape[-1]:
        kth = out.topk(int(top_k), dim=-1).values[..., -1:]
        out = out.masked_fill(out < kth, float("-inf"))
    if top_p is not None and float(top_p) < 1:
        sorted_logits, order = out.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(-1)
        before = probs.cumsum(-1) - probs        # mass of the tokens ranked above
        drop = before >= float(top_p)
        drop[..., 0] = False
        mask = torch.zeros_like(drop).scatter(-1, order, drop)
        out = out.masked_fill(mask, float("-inf"))
    return out


def same_vocabulary(a, b):
    """Design v23: the two tokenizers give every id the same token (their merge lists may still differ)."""
    special = lambda t: {i: (str(x), x.special) for i, x in t.added_tokens_decoder.items()}  # noqa: E731
    return a.get_vocab() == b.get_vocab() and special(a) == special(b)


def text_config(network):
    c = network.config
    return c.get_text_config() if hasattr(c, "get_text_config") else c


def drop_towers(network):
    """Design v23: only text is used, so the image and audio parts of a multimodal checkpoint are removed (they hold
    memory, and their attention has q_proj / v_proj modules that the adapter would wrap)."""
    base = getattr(network, network.base_model_prefix, None)
    for name in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if getattr(base, name, None) is not None:
            setattr(base, name, None)


def output_rule(network):
    """Design v23: (divisor, cap) that a model family applies to its logits after the output matrix (Granite
    logits_scaling, Gemma final_logit_softcapping); None for the families without one."""
    c = text_config(network)
    divisor, cap = getattr(c, "logits_scaling", None), getattr(c, "final_logit_softcapping", None)
    return None if divisor in (None, 1, 1.0) and cap is None else (divisor or 1., cap)


def output_logits(h, weight, bias, rule=None):
    logits = F.linear(h, weight, bias)
    if rule is not None:
        divisor, cap = rule
        if divisor != 1:
            logits = logits / divisor
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
    return logits.float()


class Runtime:
    def __init__(self, models, settings, *, adapter_seed, load_teacher=True, load_student=True, gpus=1, frozen=None,
                 teacher_frozen=None, teacher_routes=None):
        """frozen: {"state": adapter state, "rank", "alpha"} of an earlier adapter kept frozen under the new one
        (design v4 capacity arms start from the handoff adapter; see lora.FrozenLoRA). teacher_frozen (design v15):
        the same for the teacher, whose base Linears get that adapter as frozen float32 buffers (the domain teacher);
        None = the base teacher. teacher_routes (design v22): {task id: the same dictionary} of several such adapters;
        the teacher carries one at a time and route_teacher(id) changes it."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.models, self.settings = models, settings
        device = settings.get("device", "auto")
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   ("cpu" if device == "auto" else device))
        dtype = _dtype(settings["dtype"] if self.device.type == "cuda" else settings.get("cpu_dtype", "float32"))
        local = settings.get("local_files_only", True)
        revisions = models.get("revisions") or {}

        def rev(name):  # pinned commit (configs/h100.json model_revisions); None = the cached default branch
            return revisions.get(name)

        if not (load_student or load_teacher):
            raise ValueError("nothing to load")
        first = models["student"] if load_student else models["teacher"]
        self.tokenizer = AutoTokenizer.from_pretrained(first, local_files_only=local, revision=rev(first))
        if models.get("template_from"):   # design v9: one chat template for a model family (see Context.runtime)
            source = AutoTokenizer.from_pretrained(models["template_from"], local_files_only=local,
                                                   revision=rev(models["template_from"]))
            self.tokenizer.chat_template = source.chat_template
        two = gpus >= 2 and self.device.type == "cuda" and torch.cuda.device_count() >= 2
        if gpus >= 2 and self.device.type == "cuda" and not two:
            raise RuntimeError("this task needs 2 GPUs; set CUDA_VISIBLE_DEVICES to two devices for its worker")
        self.teacher_device = torch.device("cuda", (self.device.index or 0) + 1) if two else self.device
        self.offload = bool(settings.get("teacher_offload", True)) and self.device.type == "cuda" and not two
        self.student = None
        self.teacher_template = None   # design v23: the teacher's own chat template, when it differs in format
        self.adapter_seed = adapter_seed
        if load_student:
            self.student = AutoModelForCausalLM.from_pretrained(models["student"], local_files_only=local, dtype=dtype,
                                                                revision=rev(models["student"]))
            drop_towers(self.student)
            self.student.to(self.device).eval()
            lora_cfg = settings["lora"]
            if frozen is not None:
                lora.attach_frozen(self.student, frozen["state"], rank=frozen["rank"], alpha=frozen["alpha"])
            lora.inject(self.student, targets=tuple(lora_cfg["targets"]), rank=lora_cfg["rank"],
                        alpha=lora_cfg["alpha"], seed=adapter_seed)
            self.initial_adapter = lora.adapter_state(self.student)
            if settings.get("gradient_checkpointing", True) and self.device.type == "cuda":
                self.student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.teacher = None
        if load_teacher:
            other = AutoTokenizer.from_pretrained(models["teacher"], local_files_only=local, revision=rev(models["teacher"]))
            if tokenizer_fingerprint(other) != tokenizer_fingerprint(self.tokenizer) and not (
                    models.get("same_vocabulary") and same_vocabulary(other, self.tokenizer)):
                raise ValueError("teacher and student tokenizers differ; full-vocabulary OPD needs a shared tokenizer")
            self.teacher = AutoModelForCausalLM.from_pretrained(models["teacher"], local_files_only=local, dtype=dtype,
                                                                 revision=rev(models["teacher"]))
            drop_towers(self.teacher)
            if models.get("teacher_own_template"):
                self.teacher_template = other.chat_template
            if teacher_routes:
                self.teacher_routes, self.teacher_route = teacher_routes, next(iter(teacher_routes))
                teacher_frozen = teacher_routes[self.teacher_route]
            if teacher_frozen is not None:
                lora.attach_frozen(self.teacher, teacher_frozen["state"], rank=teacher_frozen["rank"],
                                   alpha=teacher_frozen["alpha"])
            self.teacher.requires_grad_(False).eval()
            self.teacher.to("cpu" if self.offload else self.teacher_device)
        eos = {self.tokenizer.eos_token_id}
        config_eos = getattr((self.student or self.teacher).generation_config, "eos_token_id", None)
        eos |= set(config_eos if isinstance(config_eos, list) else [config_eos])
        for token in models.get("stop_tokens") or ():   # design v9: extra end-of-turn tokens of a model family
            ids = self.tokenizer.convert_tokens_to_ids(token)
            if isinstance(ids, int) and ids != self.tokenizer.unk_token_id:
                eos.add(ids)
        self.eos = sorted(e for e in eos if e is not None)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.eos[0]
        self.chunk = int(settings.get("vocab_chunk", 64))
        self.max_context = int(settings.get("max_context", 2048))
        self._masks = {}
        self.thinking = False   # design v11: set per task (Context.runtime); True renders with enable_thinking=True
        self._teacher_depth = 0  # nested teacher_ready() calls move the teacher only once

    # ------------------------------------------------------------ prompts
    def render(self, messages, template=None):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=bool(self.thinking),
                                                  **({"chat_template": template} if template else {}))
        return self.tokenizer.encode(text, add_special_tokens=False)

    def student_prompt(self, problem, extra_line=None):
        """extra_line (design v21 prompt comparison, evaluations only): one line after the instruction."""
        # design v40: a problem can carry its whole user message (reading questions, translated or no instruction)
        own = problem.get("user_message")
        messages = [{"role": "user", "content": own}] if own else student_messages(problem)
        if extra_line:
            messages = messages[:-1] + [dict(messages[-1], content=messages[-1]["content"] + "\n" + extra_line)]
        return self.render(messages)

    def teacher_prompt(self, problem, condition):
        own = problem.get("user_message")
        if own and condition != "T-def":
            raise ValueError(f"{problem['unit']}: no teacher prompt {condition}")
        return self.render([{"role": "user", "content": own}] if own else teacher_messages(problem, condition),
                           **({"template": self.teacher_template} if self.teacher_template else {}))

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def mask(self, kind):
        if kind not in self._masks:
            self._masks[kind] = token_mask(self.tokenizer, kind)
        return self._masks[kind]

    # ------------------------------------------------------------ devices and adapters
    @contextmanager
    def teacher_ready(self):
        if self.teacher is None:
            raise RuntimeError("runtime was built without a teacher")
        outer = self._teacher_depth == 0
        if self.offload and outer:
            self.teacher.to(self.teacher_device)
        self._teacher_depth += 1
        try:
            yield self.teacher
        finally:
            self._teacher_depth -= 1
            if self.offload and outer:
                self.teacher.to("cpu")
                torch.cuda.empty_cache()

    def route_teacher(self, id):
        """Design v22: put the adapter of training run `id` on the teacher (nothing to do when it carries it)."""
        if id not in self.teacher_routes:
            raise ValueError(f"{id}: not one of the teacher adapters of this runtime")
        if id != self.teacher_route:
            route = self.teacher_routes[id]
            lora.set_frozen(self.teacher, route["state"], rank=route["rank"], alpha=route["alpha"])
            self.teacher_route = id

    @contextmanager
    def initial_student(self):
        """The untrained student (adapters off)."""
        lora.set_enabled(self.student, False)
        try:
            yield self.student
        finally:
            lora.set_enabled(self.student, True)

    def reset_adapter(self, seed=None):
        """Fresh adapter (B = 0): with a seed, A is drawn from that seed; otherwise the construction-time A."""
        if seed is None:
            lora.load_adapter_state(self.student, self.initial_adapter)
        else:
            lora.reinitialise(self.student, seed)

    def parameters(self):
        return lora.adapter_parameters(self.student)

    def optimizer(self, lr):
        return torch.optim.AdamW(list(self.parameters().values()), lr=lr, weight_decay=0., betas=(.9, .999), eps=1e-8)

    def policy_hash(self):
        return lora.policy_hash(self.student)

    # ------------------------------------------------------------ sampling
    @reduce_inference_batch
    @torch.no_grad()
    def sample(self, network, prompts, seeds, *, max_new, greedy=False, batch_seqs=32, stats=False, temperature=None,
               top_p=None, top_k=None):
        """One response per (prompt, seed). Returns [{response_ids, truncated}] in input order.
        stats (design v13 probe): every row also carries entropy (mean entropy in nats of the next-token
        distribution at the produced positions), logprob (mean log-probability of the produced tokens) and top1
        (mean probability of the most likely token); the produced tokens are the same with and without stats.
        temperature (design v14 temperature probe): the logits are divided by it before sampling, and the stats are
        those of the distribution sampled from; None (every earlier call) leaves the logits as they are.
        top_k / top_p (design v15 recommended decoding): after the temperature, only the k most likely tokens and the
        smallest set of most likely tokens whose probability reaches top_p keep their logits (the others -inf); None
        (every earlier call) truncates nothing."""
        if temperature is not None and not 0 < float(temperature):
            raise ValueError("temperature must be positive")
        if top_p is not None and not 0 < float(top_p) <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if top_k is not None and int(top_k) < 1:
            raise ValueError("top_k must be at least 1")
        from transformers import DynamicCache

        if len(prompts) != len(seeds):
            raise ValueError("one seed per prompt")
        if prompts and max(map(len, prompts)) + max_new > self.max_context:
            raise ValueError("prompt + max_new exceeds max_context; no silent truncation")
        network.eval()
        device = next(network.parameters()).device
        eos = set(self.eos)
        out = [None] * len(prompts)
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        if prompts:
            batch_seqs = kv_batch_cap(network, device, max(map(len, prompts)) + max_new, batch_seqs)
        for start in range(0, len(order), batch_seqs):
            chunk = order[start:start + batch_seqs]
            rows = [prompts[i] for i in chunk]
            width = max(map(len, rows))
            ids = torch.tensor([[self.pad_id] * (width - len(p)) + list(p) for p in rows], device=device)
            mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in rows], device=device)
            position = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 1)
            generators = []
            for i in chunk:
                g = torch.Generator(device=device)
                g.manual_seed(int(seeds[i]) % (2 ** 63))
                generators.append(g)
            cache = DynamicCache()
            logits = network(input_ids=ids, attention_mask=mask, position_ids=position, past_key_values=cache,
                             use_cache=True, logits_to_keep=1).logits[:, -1].float()
            alive = list(range(len(chunk)))
            responses = [[] for _ in chunk]
            truncated = [False] * len(chunk)
            following = position[:, -1] + 1
            sums = [[0., 0., 0.] for _ in chunk] if stats else None
            for _ in range(max_new):
                if not torch.isfinite(logits).all():
                    raise RuntimeError("nonfinite logits during sampling")
                drawn = logits if temperature is None else logits / float(temperature)
                if top_k is not None or top_p is not None:
                    drawn = truncate_logits(drawn, top_k, top_p)
                if greedy:
                    token = drawn.argmax(-1)
                else:
                    noise = torch.stack([torch.rand(drawn.shape[-1], generator=generators[r], device=device)
                                         for r in alive])
                    exponential = -torch.log(noise.clamp_min(1e-20))
                    gumbel = -torch.log(exponential.clamp_min(1e-20))
                    token = (drawn.log_softmax(-1) + gumbel).argmax(-1)
                if stats:
                    logp = drawn.double().log_softmax(-1)
                    prob = logp.exp()
                    entropy = (-(prob * logp).sum(-1)).tolist()
                    chosen = logp.gather(-1, token[:, None])[:, 0].tolist()
                    top = prob.max(-1).values.tolist()
                    for k, r in enumerate(alive):
                        sums[r][0] += entropy[k]
                        sums[r][1] += chosen[k]
                        sums[r][2] += top[k]
                keep = []
                for k, (r, t) in enumerate(zip(alive, token.tolist())):
                    responses[r].append(t)
                    if t in eos:
                        continue
                    if len(responses[r]) >= max_new:
                        truncated[r] = True
                        continue
                    keep.append(k)
                if not keep:
                    break
                if len(keep) < len(alive):
                    index = torch.tensor(keep, device=device)
                    cache.batch_select_indices(index)
                    mask, token, following = mask[index], token[index], following[index]
                    alive = [alive[k] for k in keep]
                mask = torch.cat([mask, torch.ones(len(alive), 1, dtype=mask.dtype, device=device)], 1)
                logits = network(input_ids=token[:, None], attention_mask=mask, position_ids=following[:, None],
                                 past_key_values=cache, use_cache=True).logits[:, -1].float()
                following = following + 1
            del cache, logits
            for k, i in enumerate(chunk):
                out[i] = {"response_ids": responses[k], "truncated": truncated[k]}
                if stats:
                    n = max(1, len(responses[k]))
                    out[i].update(entropy=sums[k][0] / n, logprob=sums[k][1] / n, top1=sums[k][2] / n)
            if getattr(self, "on_batch", None) is not None:
                self.on_batch(start + len(chunk), len(order))
        return out

    # ------------------------------------------------------------ scoring passes
    def hidden(self, network, prompt_ids, response_ids):
        """Final hidden states at the positions that predict each response token: [T, H]."""
        if not response_ids:
            raise ValueError("empty response")
        tokens = torch.tensor([list(prompt_ids) + list(response_ids)], device=next(network.parameters()).device)
        base = getattr(network, network.base_model_prefix)
        states = base(input_ids=tokens, use_cache=False).last_hidden_state[0]
        start = len(prompt_ids) - 1
        return states[start:start + len(response_ids)]

    @staticmethod
    def _head(network):
        head = network.get_output_embeddings()
        return head.weight, head.bias

    @torch.no_grad()
    def teacher_logprobs(self, prompt_ids, response_ids, *, unit=None):
        """Teacher log-probabilities over the full vocabulary for every response position, as float32 CPU chunks,
        plus (with unit) the teacher probability mass on that unit's recorded token class (tasks.mass_rule)."""
        with self.teacher_ready() as teacher:
            states = self.hidden(teacher, prompt_ids, response_ids)
            weight, bias = self._head(teacher)
            rule = output_rule(teacher)
            chunks = []
            for s in range(0, states.shape[0], self.chunk):
                logits = output_logits(states[s:s + self.chunk], weight, bias, rule)
                chunks.append(logits.log_softmax(-1).cpu())
            del states
        logq = torch.cat(chunks)
        if unit is None:
            return logq, []
        kind, positions = mass_rule(unit)
        mask = self.mask(kind)
        width = min(mask.shape[0], logq.shape[1])
        rows = logq if positions is None else logq[:positions]
        mass = rows[:, :width][:, mask[:width]].exp().sum(-1)
        return logq, mass.tolist()

    def student_objective(self, prompt_ids, response_ids, teacher_logq, objective="fkl", advantage=None, weight=1.0):
        """Per-position loss (carries gradients) and per-position divergence record (no gradient) of one response.

        fkl         sum_v q (log q - log p): full-vocabulary forward KL(teacher || student) (design v3).
        rkl_full    sum_v p (log p - log q): full-vocabulary reverse KL(student || teacher), gradient through p.
        rkl_sample  Thinking Machines on-policy distillation: advantage a_t = log q(x_t) - log p(x_t) on the token
                    the student sampled (no gradient through a_t, discount 0), loss_t = -a_t log p(x_t). Its
                    expected gradient over x_t ~ p equals the gradient of rkl_full at that position; the record is
                    the one-sample reverse-KL estimate log p(x_t) - log q(x_t).
        rkl_sample_rew  design v7: rkl_sample plus the group-normalised strict reward advantage of this response
                    (`advantage`, the same A_hat as train.grpo_advantages), loss_t = -(a_t + weight * A_hat) log p(x_t).
                    Averaged over positions this is the rkl_sample loss plus weight x the rl_step loss; A_hat = 0
                    gives rkl_sample exactly. The record is the rkl_sample record.
        """
        if objective == "fkl":
            _, kl = self.student_logprob_and_kl(prompt_ids, response_ids, teacher_logq)
            return kl, kl.detach()
        if objective == "rkl_full":
            _, kl = self.student_logprob_and_kl(prompt_ids, response_ids, teacher_logq, reverse=True)
            return kl, kl.detach()
        if objective in ("rkl_sample", "rkl_sample_rew"):
            logp, _ = self.student_logprob_and_kl(prompt_ids, response_ids)
            tokens = torch.tensor(list(response_ids), device=logp.device)
            width = teacher_logq.shape[-1]
            if int(tokens.max()) >= width:
                raise ValueError("a sampled token is outside the teacher vocabulary")
            logq = teacher_logq.to(logp.device).float().gather(1, tokens[:, None]).squeeze(1)
            estimate = (logp.detach() - logq)
            # loss_t = -a_t log p(x_t) with a_t = log q - log p (detached) = estimate_t * log p(x_t)
            if objective == "rkl_sample":
                return estimate * logp, estimate
            if advantage is None:
                raise ValueError("rkl_sample_rew needs the reward advantage of the response")
            return (estimate - float(weight) * float(advantage)) * logp, estimate
        raise ValueError(f"unknown OPD objective {objective!r}")

    def student_logprob_and_kl(self, prompt_ids, response_ids, teacher_logq=None, reverse=False):
        """Student log-prob of each response token and, when teacher_logq is given, the per-position forward KL
        sum_v q(v) (log q(v) - log p(v)). Both carry gradients; computed per vocab_chunk positions with
        activation checkpointing."""
        states = self.hidden(self.student, prompt_ids, response_ids)
        weight, bias = self._head(self.student)
        rule = output_rule(self.student)
        tokens = torch.tensor(list(response_ids), device=self.device)
        logps, kls = [], []
        for s in range(0, states.shape[0], self.chunk):
            h = states[s:s + self.chunk]
            t = tokens[s:s + self.chunk]
            if teacher_logq is None:
                logps.append(checkpoint(_logp_chunk, h, weight, bias, t, rule, use_reentrant=False))
            else:
                q = teacher_logq[s:s + self.chunk].to(self.device)
                lp, kl = checkpoint(_logp_rkl_chunk if reverse else _logp_kl_chunk, h, weight, bias, t, q,
                                    rule, use_reentrant=False)
                logps.append(lp)
                kls.append(kl)
        return torch.cat(logps), (torch.cat(kls) if kls else None)

    @torch.no_grad()
    def sequence_logprob(self, network, prompt_ids, response_ids):
        states = self.hidden(network, prompt_ids, response_ids)
        weight, bias = self._head(network)
        rule = output_rule(network)
        tokens = torch.tensor(list(response_ids), device=states.device)
        return torch.cat([_logp_chunk(states[s:s + self.chunk], weight, bias, tokens[s:s + self.chunk], rule)
                          for s in range(0, states.shape[0], self.chunk)]).cpu()


def _logp_chunk(h, weight, bias, tokens, rule=None):
    logp = output_logits(h, weight, bias, rule).log_softmax(-1)
    return logp.gather(1, tokens[:, None]).squeeze(1)


def _logp_kl_chunk(h, weight, bias, tokens, logq, rule=None):
    logp = output_logits(h, weight, bias, rule).log_softmax(-1)
    width = min(logp.shape[-1], logq.shape[-1])
    kl = (logq[:, :width].exp() * (logq[:, :width] - logp[:, :width])).sum(-1)
    return logp.gather(1, tokens[:, None]).squeeze(1), kl


def _logp_rkl_chunk(h, weight, bias, tokens, logq, rule=None):
    logp = output_logits(h, weight, bias, rule).log_softmax(-1)
    width = min(logp.shape[-1], logq.shape[-1])
    if logp.shape[-1] > width:   # student rows beyond the teacher vocabulary (padding ids): renormalise over the
        lp = logp[:, :width].log_softmax(-1)   # shared part so p is a distribution on the teacher's support
    else:
        lp = logp
    kl = (lp.exp() * (lp - logq[:, :width].float())).sum(-1)
    return logp.gather(1, tokens[:, None]).squeeze(1), kl


def kv_batch_cap(network, device, tokens, batch_seqs, *, share=0.6):
    """Largest batch <= batch_seqs whose KV cache for `tokens` positions fits in `share` of the free memory of
    `device` (14B student, 1,024 new tokens: about 0.16 MB per token and sequence). CPU: unchanged."""
    import torch
    if device.type != "cuda":
        return batch_seqs
    c = text_config(network)
    layers = getattr(c, "num_hidden_layers", 0)
    heads = getattr(c, "num_key_value_heads", None) or getattr(c, "num_attention_heads", 0)
    dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    width = layers * heads * dim
    if getattr(c, "global_head_dim", None):   # Gemma 4: other heads in the full layers, the last layers keep no cache
        full = (getattr(c, "num_global_key_value_heads", None) or heads) if getattr(c, "attention_k_eq_v", False) else heads
        own = c.layer_types[:layers - (getattr(c, "num_kv_shared_layers", None) or 0)]
        width = sum(full * c.global_head_dim if k == "full_attention" else heads * dim for k in own)
    per_seq = 2 * width * 2 * tokens   # K and V, bf16
    if per_seq <= 0:
        return batch_seqs
    free, _ = torch.cuda.mem_get_info(device)
    free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)   # kept from the batch before
    return max(1, min(batch_seqs, int(share * free / per_seq)))
