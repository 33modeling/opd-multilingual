"""opd-v27: sampled-token reverse KL to the teacher and to the student just before OPD."""
from __future__ import annotations

FIXED = {"weak": 0.25, "medium": 0.625, "full": 1.0}


def alpha(arm, index, steps):
    """Teacher weight at a zero-based update, spanning this run's entire problem budget."""
    if not 0 <= index < steps:
        raise ValueError("v27 update index outside the schedule")
    if arm in FIXED:
        return FIXED[arm]
    if arm not in ("up", "down") or steps < 2:
        raise ValueError("v27 needs a fixed arm or at least two updates for up/down")
    position = index if arm == "up" else steps - 1 - index
    return 0.25 + 0.75 * position / (steps - 1)


def reference_adapter(runtime, plan):
    """Called after loading the RL adapter and before restoring any in-progress OPD checkpoint."""
    from . import lora
    if plan.get("objective") != "rkl_sample" or not plan.get("start"):
        raise ValueError("v27 needs sampled reverse KL and the pre-OPD adapter")
    steps, arm = plan["steps"], plan["v27_arm"]
    for i, spec in enumerate(steps):
        if spec["v27_alpha"] != alpha(arm, i, len(steps)):
            raise ValueError(f"v27_alpha differs from the {arm} schedule at update {i}")
    return None if arm == "full" else lora.adapter_state(runtime.student)


def reference_logprobs(runtime, reference, prompt, samples):
    """Score the same sampled tokens in inference mode, restoring the trainable LoRA in place."""
    from . import lora
    student = runtime.student
    current, training = lora.adapter_state(student), student.training
    try:
        lora.load_adapter_state(student, reference)
        student.eval()
        return [runtime.sequence_logprob(student, prompt, s["response_ids"]) if s["response_ids"] else None
                for s in samples]
    finally:
        lora.load_adapter_state(student, current)
        student.train(training)


def mixed_objective(runtime, prompt, ids, teacher_logq, reference_logq, weight):
    """One student pass. The weighted log ratios are detached, as in Runtime.student_objective."""
    import torch
    if max(ids) >= teacher_logq.shape[-1]:
        raise ValueError("a sampled token is outside the teacher vocabulary")
    logp, _ = runtime.student_logprob_and_kl(prompt, ids)
    tokens = torch.tensor(ids, device=teacher_logq.device)
    teacher = teacher_logq.gather(1, tokens[:, None]).squeeze(1)
    teacher_kl = logp.detach() - teacher.detach().to(logp)
    reference_kl = logp.detach() - reference_logq.detach().to(logp)
    record = weight * teacher_kl + (1 - weight) * reference_kl
    return record * logp, record, float(teacher_kl.mean()), float(reference_kl.mean())
