"""Generation + scoring of a model on a set of problems (evaluation and teacher-target sampling).

Evaluation seeds: stable_seed(eval_seed, "eval", unit, id, j) for sample j, the same for every checkpoint, so all
cells are compared on the same items with the same sampler seeds.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import time

from .resume import saved_sample
from .records import response_rows, summarize, summarize_eval, write_rows
from .util import sha256_file, stable_seed, write_json


@contextmanager
def network(runtime, role):
    """role: "student" (current adapter), "initial" (adapters off) or "teacher"."""
    if role == "teacher":
        with runtime.teacher_ready() as teacher:
            yield teacher
    elif role == "initial":
        with runtime.initial_student() as student:
            yield student
    elif role == "student":
        yield runtime.student
    else:
        raise ValueError(role)


def _check_owner(runtime):
    """Stops a worker whose task another worker took over, before it writes over that worker's files."""
    guard = getattr(runtime, "guard", None)
    if guard is not None:
        guard()


def generate(runtime, problems, *, role, condition="T-def", samples, max_new, seed_fn, executor=None,
             identifier=None, batch_seqs=32, keep_ids=False, greedy=False, stats=False, partial=None, temperature=None,
             top_p=None, top_k=None, prompt_line=None):
    """runtime.thinking (design v11, set per task by Context.runtime): prompts are rendered with thinking on and
    the answer part of each response is scored (records.response_rows).
    greedy / stats (design v13 probe): argmax decoding; entropy, logprob and top1 of runtime.sample in every row.
    partial: file that keeps the finished batches, so a killed task continues (resume.py)."""
    thinking = bool(getattr(runtime, "thinking", False))
    prompts, seeds, owners = [], [], []
    for problem in problems:
        prompt = runtime.teacher_prompt(problem, condition) if role == "teacher" else \
            runtime.student_prompt(problem, prompt_line) if prompt_line else runtime.student_prompt(problem)
        for j in range(samples):
            prompts.append(prompt)
            seeds.append(seed_fn(problem, j))
            owners.append((problem, j))
    started = time.monotonic()
    with network(runtime, role) as model:
        more = {**({"greedy": True} if greedy else {}), **({"stats": True} if stats else {}),
                **({"temperature": float(temperature)} if temperature is not None else {}),
                **({"top_p": float(top_p)} if top_p is not None else {}),
                **({"top_k": int(top_k)} if top_k is not None else {})}
        if partial is None:
            outputs = runtime.sample(model, prompts, seeds, max_new=max_new, batch_seqs=batch_seqs, **more)
        else:
            outputs = saved_sample(runtime, model, prompts, seeds, path=partial, role=role, max_new=max_new,
                                   batch_seqs=batch_seqs, **more)
    generated = time.monotonic() - started
    texts = [runtime.decode(o["response_ids"]) for o in outputs]
    extras = [{"sample": j, **({"response_ids": o["response_ids"]} if keep_ids else {}),
               **({k: o[k] for k in ("entropy", "logprob", "top1")} if stats else {})}
              for (_, j), o in zip(owners, outputs)]
    rows = response_rows(texts, [p for p, _ in owners], response_ids=[o["response_ids"] for o in outputs],
                         truncated=[o["truncated"] for o in outputs], executor=executor, identifier=identifier,
                         extras=extras, **({"thinking": True} if thinking else {}))
    if len(rows) != len(owners):
        raise ValueError("incomplete response scoring")
    return rows, {"generation_s": generated, "seconds": time.monotonic() - started}


def evaluate(runtime, problems, *, role, eval_seed, samples, max_new, out_dir, name, executor=None, identifier=None,
             batch_seqs=32, ks=(1,), meta=None, condition=None, greedy=False, stats=False, temperature=None,
             top_p=None, top_k=None, prompt_line=None):
    """condition (design v13 teacher evaluation, role "teacher"): the teacher prompt; greedy / stats: design v13
    probe; temperature: design v14 temperature probe (logits / temperature). Left out, the call is the one of every
    earlier design."""
    more = {**({"condition": condition} if condition else {}), **({"greedy": True} if greedy else {}),
            **({"stats": True} if stats else {}), **({"temperature": temperature} if temperature is not None else {}),
            **({"top_p": top_p} if top_p is not None else {}), **({"top_k": top_k} if top_k is not None else {})}
    if prompt_line:   # design v21: one more instruction line for the student (prompt comparison)
        more["prompt_line"] = prompt_line
    partial = Path(out_dir) / f"{name}.partial.jsonl"
    resumed = partial.exists()                      # then `seconds` covers the last session only
    rows, seconds = generate(runtime, problems, role=role, partial=partial, samples=samples, max_new=max_new, executor=executor,
                             identifier=identifier, batch_seqs=batch_seqs,
                             seed_fn=lambda p, j: stable_seed(eval_seed, "eval", p["unit"], p["id"], j), **more)
    out_dir = Path(out_dir)
    _check_owner(runtime)
    raw = out_dir / f"{name}.rows.jsonl.gz"
    write_rows(raw, rows)
    summary = {**(meta or {}), "eval_seed": eval_seed, "samples": samples, "max_new_tokens": max_new,
               **seconds, "resumed": resumed, "rows_sha256": sha256_file(raw), **summarize_eval(rows, ks)}
    _check_owner(runtime)
    write_json(out_dir / f"{name}.json", summary)
    # In the shared queue, grid.execute owns cleanup after COMPLETE is durable.
    if getattr(runtime, "guard", None) is None:
        partial.unlink(missing_ok=True)
    return summary


def sample_teacher(runtime, problems, *, condition, samples, max_new, label, out_dir, name, executor=None,
                   identifier=None, batch_seqs=32):
    """Teacher samples for SFT targets; seeds depend on (label, condition, unit, id, j) only, so every student shares
    the same teacher samples."""
    partial = Path(out_dir) / f"{name}.partial.jsonl"
    rows, seconds = generate(runtime, problems, role="teacher", partial=partial, condition=condition, samples=samples,
                             max_new=max_new, executor=executor, identifier=identifier, batch_seqs=batch_seqs,
                             keep_ids=True,
                             seed_fn=lambda p, j: stable_seed(label, "teacher", condition, p["unit"], p["id"], j))
    out_dir = Path(out_dir)
    _check_owner(runtime)
    write_rows(out_dir / f"{name}.rows.jsonl.gz", rows)
    _check_owner(runtime)
    write_json(out_dir / f"{name}.json", {"condition": condition, "samples": samples, "max_new_tokens": max_new,
                                          **seconds, "summary": summarize(rows)})
    if getattr(runtime, "guard", None) is None:
        partial.unlink(missing_ok=True)
    return rows
