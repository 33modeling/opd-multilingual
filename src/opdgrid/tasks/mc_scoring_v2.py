"""Corrected scoring of math and code responses, version 2 (2026-12-25). It never replaces mc_scoring: the registered
scorer keeps the training reward and every registered result, and this one only scores saved responses again
(opdgrid.rescore), next to the registered numbers. What differs from mc_scoring:

  last expression (MATH)   a number inside the last math span no longer hides the span. v1 took the candidate that
           starts later, and a number inside "$\\frac{1}{8}$" always starts after the span, so the answer became "8".
           v2 leaves the numbers inside the last span out. The span's answer is what follows its last relation
           ("$3 \\cdot 6 = 18$" -> 18, "x \\approx 2.3" -> 2.3), and a number with a unit ("$5\\text{ cm}$") is the number.
           gsm8k keeps the last number of the text: its answers are single numbers.
  markdown (MATH)          asterisks and double underscores around an answer are removed ("#### **5**"). The strict
           rule of gsm8k is the number right after "####" and stays.
  thousands separator      "1{,}000" is read as 1,000.
  code     run by codeexec_v2: a program passes only when its tests were reached and the last one returned.
"""
from __future__ import annotations

import re

from ..util import domain_of
from . import mc_scoring as v1
from .mc_scoring import (MATH_SPAN_RE, NUMBER_RE, TOLERANCE, code_c, gsm8k_value, has_boxed,  # noqa: F401
                         has_marker_line, has_python_block, is_equiv, last_boxed, lenient_code, parse_gold, strict_code)

VERSION = 2
UNIT_RE = re.compile(r"(?:\\(?:text|textbf|textrm|mathrm|mbox)\s*\{[^{}]*\}|(?<=[\d\s~])(?:cm|mm|km|m|in|ft))"
                     r"(?:\s*\^\s*(?:\{\d\}|\d))?")
SPACE_RE = re.compile(r"\\[,;:! ]|~|\\quad|\\qquad")
RELATION_RE = re.compile(r"=|\\(?:approx|equiv|in|to|implies|[Rr]ightarrow|[Ll]ongrightarrow)(?![A-Za-z])")
PMOD_RE = re.compile(r"\\pmod\s*(?:\{[^{}]*\}|\S+)\s*$")
END_RE = re.compile(r"(?:(?<!\\)[\s.,;]|\\end\{\w+\*?\})+$")
MARKDOWN_RE = re.compile(r"^(?:\*+|__+)|(?:\*+|__+)$")


def _thousands(text):
    return re.sub(r"(?<=\d)\{,\}(?=\d)", ",", text)


def right_side(span):
    """What follows the last relation (=, \\approx, \\equiv, \\in, an arrow) outside braces, without a closing comma or period
    and without "\\pmod n"; the whole span when there is no relation or nothing follows it."""
    span = END_RE.sub("", span)
    cut = 0
    for match in RELATION_RE.finditer(span):
        before = span[:match.start()]
        if before.count("{") == before.count("}"):
            cut = match.end()
    return END_RE.sub("", PMOD_RE.sub("", span[cut:])).strip("& ") or span.strip()


def span_answer(span):
    side = right_side(span)
    bare = UNIT_RE.sub(" ", SPACE_RE.sub(" ", side)).strip()
    return bare if NUMBER_RE.fullmatch(bare) else side


def last_expression(text):
    """The last math span or the last number outside it, whichever comes later in the text."""
    span = None
    for span in MATH_SPAN_RE.finditer(text):
        pass
    number = None
    for match in NUMBER_RE.finditer(text):
        if span is None or not span.start() <= match.start() < span.end():
            number = match
    if span is not None and (number is None or span.start() > number.start()):
        return span_answer(next(g for g in span.groups() if g is not None))
    return number.group() if number else None


def clean_answer(answer):
    """v1's clean_answer with the markdown around the answer removed, at every layer ("**Answer:** $5$.")."""
    if answer is None:
        return None
    a = _thousands(answer)
    while True:
        b = v1.clean_answer(MARKDOWN_RE.sub("", a.strip()).strip())
        if b == a:
            return a
        a = b


def math_equal(answer, gold, unit):
    if answer is None:
        return False
    if unit == "gsm8k":
        return v1.math_equal(_thousands(answer), gold, unit)
    return is_equiv(clean_answer(answer), _thousands(gold))


def strict_math_answer(text, unit):
    if unit == "gsm8k":
        return v1.strict_math_answer(_thousands(text), unit)
    line = v1.marker_line(text)
    return None if line is None else clean_answer(line)


def lenient_math_answer(text, unit):
    """(answer, source) in v1's order: marker line, last box, last expression."""
    text = _thousands(text)
    answer, source = v1.lenient_math_answer(text, unit)
    if source == "expression" and unit != "gsm8k":
        answer = last_expression(text)
    return answer, source


def score_math(text, gold, unit):
    strict_answer = strict_math_answer(text, unit)
    lenient_answer, source = lenient_math_answer(text, unit)
    return {"strict": int(math_equal(strict_answer, gold, unit)), "lenient": int(math_equal(lenient_answer, gold, unit)),
            "c": int(has_boxed(text)), "format": int(has_marker_line(text)),
            "strict_answer": strict_answer, "lenient_answer": lenient_answer, "lenient_source": source}


def score_responses(texts, problems, executor=None):
    """v1's score_responses with score_math of this file and the executor of codeexec_v2."""
    out = [None] * len(texts)
    code = [k for k, p in enumerate(problems) if domain_of(p.get("set") or p["unit"]) == "code"]
    if code:
        if executor is None:
            from .codeexec_v2 import default_executor
            executor = default_executor()
        for k, s in zip(code, v1.score_responses([texts[k] for k in code], [problems[k] for k in code], executor)):
            out[k] = s
    for k, (text, problem) in enumerate(zip(texts, problems)):
        if out[k] is None:
            out[k] = score_math(text, problem["gold"], problem.get("set") or problem["unit"])
    return out
