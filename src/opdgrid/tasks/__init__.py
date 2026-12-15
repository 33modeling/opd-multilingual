"""One interface over the three task families, so runtime, training and evaluation do not branch on the domain.

  mgsm   MGSM / MSVAMP and the MGSM8KInstruct pool (code of the multilingual study, src/mlopd): prompts
         (tasks.mgsm_prompts), number scoring with native digits (tasks.mgsm_scoring), language identification
         (tasks.langid), SFT targets with the answer line rewritten to "#### N" (tasks.mgsm_targets).
  math   GSM8K and MATH subjects (code of the math-code study, mathcode/src/mcopd): tasks.mc_prompts,
         tasks.mc_scoring, tasks.mc_targets.
  code   MBPP, KodCode and HumanEval, scored by running the tests (tasks.codeexec).

Every score dict has strict (the RL reward), lenient (the primary accuracy), format and c:
  mgsm   format = a "####" line; c = the reasoning is not in the question's language (1 - language_match).
  math   format = a "####" line; c = a \\boxed{} answer.
  code   format = a ```python block; c = a docstring or comment in the code.
"""
from __future__ import annotations

from ..util import domain_of, language_of

TEACHER_CONDITIONS = ("T-def", "T-en")
_IDENTIFIERS = {}


def register_identifier(name, identifier):
    """Tests register a stub language identifier (the default backend is fastText lid.176)."""
    _IDENTIFIERS[name] = identifier


class LazyIdentifier:
    """Builds the fastText model only when a Latin-script language is scored."""

    def __init__(self, settings=None):
        self.settings, self.inner = settings or {}, None

    def predict(self, text):
        if self.inner is None:
            backend = self.settings.get("backend", "fasttext")
            if backend in _IDENTIFIERS:
                self.inner = _IDENTIFIERS[backend]
            elif backend == "fasttext":
                from .langid import default_identifier
                self.inner = default_identifier(self.settings.get("model_path"))
            else:
                raise ValueError(f"unknown language-ID backend {backend}")
        return self.inner.predict(text)


def unit_of(problem):
    """Problems carry their unit (an evaluation row of a math or code set carries the set name as its unit)."""
    return problem["unit"]


# ---------------------------------------------------------------- prompts
def student_messages(problem):
    if domain_of(unit_of(problem)) == "mgsm":
        from .mgsm_prompts import student_messages as f
        return f(problem["question"])
    from .mc_prompts import student_messages as f
    return f(_mc_view(problem))


def teacher_messages(problem, condition):
    """T-def = the student prompt (every domain). T-en (MGSM only) = the student prompt plus the system message
    "Write your reasoning in English, even when the question is in another language." """
    if condition not in TEACHER_CONDITIONS:
        raise ValueError(f"unknown teacher condition {condition}")
    if domain_of(unit_of(problem)) == "mgsm":
        from .mgsm_prompts import teacher_messages as f
        return f(problem["question"], condition)
    if condition != "T-def":
        raise ValueError(f"{condition} applies to MGSM units only")
    return student_messages(problem)


def _mc_view(problem):
    """The math-code modules read problem.get("set") or problem["unit"]; "set" of a math or code row is its unit."""
    return problem


# ---------------------------------------------------------------- thinking mode (design v11)
THINK_CLOSE = "</think>"   # Qwen3: a non-special added token, so it stays in the decoded text


def answer_part(text):
    """Thinking mode: the answer is the text after the last "</think>". A response without "</think>" (the
    thinking was cut off by the token limit) has no answer part: "" (wrong under both scorers)."""
    cut = text.rfind(THINK_CLOSE)
    return "" if cut < 0 else text[cut + len(THINK_CLOSE):]


def think_closed(text):
    return int(THINK_CLOSE in text)


def split_thinking(tokenizer, response_ids):
    """(thinking ids, answer ids) of a thinking-mode response, or None when it has no "</think>" or the split
    does not fall on a token boundary. The thinking ids end with "</think>" and the whitespace-only tokens after it
    (Qwen3 writes "</think>\n\n"), so the answer ids decode to the answer part without its leading whitespace."""
    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)
    ids = list(response_ids)
    text = decode(ids)
    cut = text.rfind(THINK_CLOSE)
    if cut < 0:
        return None
    cut += len(THINK_CLOSE)
    low, high = 0, len(ids)          # smallest k whose prefix text reaches the end of "</think>"
    while low < high:
        mid = (low + high) // 2
        if len(decode(ids[:mid])) >= cut:
            high = mid
        else:
            low = mid + 1
    k = low
    while k < len(ids):
        piece = decode(ids[k:k + 1])
        if not piece or piece.strip():   # "" = a special token (the final EOS), kept with the answer
            break
        k += 1
    head, tail = decode(ids[:k]), decode(ids[k:])
    if head + tail != text or not head.rstrip().endswith(THINK_CLOSE) or THINK_CLOSE in tail:
        return None
    return ids[:k], ids[k:]


# ---------------------------------------------------------------- scoring
def score_responses(texts, problems, *, executor=None, truncated=None, identifier=None):
    truncated = truncated or [False] * len(texts)
    out = [None] * len(texts)
    mc = [k for k, p in enumerate(problems) if domain_of(unit_of(p)) != "mgsm"]
    if mc:
        from .mc_scoring import score_responses as mc_score
        for k, s in zip(mc, mc_score([texts[k] for k in mc], [_mc_view(problems[k]) for k in mc], executor)):
            out[k] = s
    for k, problem in enumerate(problems):
        if out[k] is None:
            out[k] = score_mgsm(texts[k], problem, truncated=truncated[k], identifier=identifier)
    return out


def score_mgsm(text, problem, *, truncated=False, identifier=None):
    from .langid import language_metrics
    from .mgsm_scoring import score
    s = score(text, problem["gold"], truncated=truncated)
    language = language_of(unit_of(problem))
    lang = language_metrics(text, language, identifier=identifier or LazyIdentifier(),
                            lenient_correct=s["lenient_norm"])
    return {"strict": s["strict"], "lenient": s["lenient_norm"], "format": s["has_marker_line"],
            "c": 1 - lang["language_match"], "lenient_ascii": s["lenient_ascii"], "lenient_trim": s["lenient_trim"],
            "r": lang["r"], "language_match": lang["language_match"], "latin_letter_share": lang["latin_letter_share"],
            "language_consistent": lang.get("language_consistent")}


# ---------------------------------------------------------------- SFT targets and KL segments
def verified_target(tokenizer, samples, problem, eos_ids, *, executor=None, thinking=False):
    """First EOS-ended, lenient-correct sample, rewritten to the strict form and checked again (both studies' rule).
    thinking (design v11): the rule is applied to the answer part of each sample (after the last "</think>"); the
    target keeps the sample's thinking block in front of the rewritten answer ("think_tokens" = its length), since
    the SFT trains on the whole response. A sample without "</think>" is never a target."""
    if thinking:
        parts = [None if s["truncated"] else split_thinking(tokenizer, s["response_ids"]) for s in samples]
        inner = [{"response_ids": p[1], "truncated": False, "text": tokenizer.decode(p[1], skip_special_tokens=True)}
                 if p else {"response_ids": [], "truncated": True, "text": ""} for p in parts]
        target = verified_target(tokenizer, inner, problem, eos_ids, executor=executor)
        if target is None:
            return None
        think = parts[target["sample_index"]][0]
        return {**target, "response_ids": think + list(target["response_ids"]), "think_tokens": len(think)}
    if domain_of(unit_of(problem)) == "mgsm":
        from .mgsm_targets import verified_target as f
        return f(tokenizer, samples, problem["gold"], eos_ids)
    from .mc_targets import verified_target as f
    return f(tokenizer, samples, _mc_view(problem), eos_ids, executor)


def segments(tokenizer, response_ids, eos_ids, *, unit, first=16):
    domain = domain_of(unit)
    if domain == "mgsm":
        from .mgsm_targets import segments as f
        return f(tokenizer, response_ids, eos_ids, first=first)
    from .mc_targets import segments as f
    return f(tokenizer, response_ids, eos_ids, first=first, domain=domain)


def mass_rule(unit):
    """Teacher probability mass recorded per OPD response: MGSM = Latin-script tokens at the first 16 positions
    (English reasoning); math = tokens holding "boxed"; code = comment / docstring openers (all positions)."""
    domain = domain_of(unit)
    return {"mgsm": ("latin", 16), "math": ("math", None), "code": ("code", None)}[domain]


def token_mask(tokenizer, kind):
    import torch
    if kind == "latin":
        from .langid import latin_token_mask
        return latin_token_mask(tokenizer)
    pieces = ("boxed",) if kind == "math" else ("#", '"""', "'''")
    mask = torch.zeros(len(tokenizer), dtype=torch.bool)
    for i in range(len(tokenizer)):
        text = tokenizer.decode([i])
        if any(piece in text for piece in pieces):
            mask[i] = True
    return mask
