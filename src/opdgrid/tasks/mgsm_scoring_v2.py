"""Corrected number scoring of MGSM responses, version 2 (2026-12-25). It never replaces mgsm_scoring: the registered
scorer keeps the training reward and every registered result, and this one only scores saved responses again
(opdgrid.rescore; the multilingual study's src/mlopd/scoring.py has the same rules as mgsm_scoring). What differs:

  grouping     the Indian digit grouping is read: the last group has three digits, the groups before it two
               ("1,14,200" and "১,১৪,২০০" = 114200). v1 had no reading for it and skipped to another number.
  exponents    the exponent of a unit is not a number: superscript digits, "㎡"-like signs, and "^2" or "^{2}" after a
               letter are removed first. NFKC turned "50 m²" into "50 m2", and the last number became 2.
  LaTeX        "1{,}000", "1\\,000" and "1\\!000" are one number; v1 read "000".
"""
from __future__ import annotations

import re
import unicodedata

from . import mgsm_scoring as v1
from .mgsm_scoring import MARKER, NUMBER_RE, _judge, has_marker_line, parse_gold, trim_unfinished_line

VERSION = 2
INDIAN = re.compile(r"[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}(?:\.[0-9]+)?")
LATEX_COMMA = re.compile(r"(?<=\d)(?:\{,\}|\\[,!])(?=\d)")
UNIT_POWER = re.compile(r"(?<=[^\W\d_])(\}?)\s*\^\s*(?:\{\s*[0-9]\s*\}|[0-9])")


def _unit_sign(ch):
    """"㎡" -> "m", "㎥" -> "m", "²" -> "" (NFKC gives "m2", "m3", "2"); every other character as it is."""
    kind = unicodedata.decomposition(ch)
    if kind.startswith("<super>") and ch.isdigit():
        return ""
    if kind.startswith("<square>"):
        flat = unicodedata.normalize("NFKC", ch)
        if flat[:1].isalpha():
            return flat.rstrip("0123456789")
    return ch


def normalize(text, *, native_digits=True):
    text = "".join(ch if ch.isascii() else _unit_sign(ch) for ch in text)
    text = LATEX_COMMA.sub(lambda m: "," if m.group() == "{,}" else "", text)
    return v1.normalize(UNIT_POWER.sub(r"\1", text), native_digits=native_digits)


def readings(number, *, dual=True):
    values = v1.readings(number, dual=dual)
    if dual and not values and INDIAN.fullmatch(number.lstrip("+-")):
        values = v1.readings(number.replace(",", ""))[:1]
    return values


def last_number(text, *, dual=True):
    for match in reversed(list(NUMBER_RE.finditer(text))):
        values = readings(match.group(), dual=dual)
        if values:
            return match.group(), values
    return None, []


def strict_number(text, *, dual=True):
    position = text.rfind(MARKER)
    match = re.match(r"\s*(" + NUMBER_RE.pattern + r")", text[position + len(MARKER):]) if position >= 0 else None
    return (match.group(1), readings(match.group(1), dual=dual)) if match else (None, [])


def score(text, gold, *, truncated=False):
    """The columns of v1.score; lenient_legacy and strict_legacy stay v1's (they reproduce the English record)."""
    gold_value = parse_gold(gold)
    norm = normalize(text)
    s_raw, s_values = strict_number(norm)
    l_raw, l_values = last_number(norm)
    strict, strict_dual = _judge(s_values, gold_value)
    lenient, lenient_dual = _judge(l_values, gold_value)
    _, a_values = last_number(normalize(text, native_digits=False), dual=False)
    _, t_values = last_number(normalize(trim_unfinished_line(text) if truncated else text))
    return {"strict": int(strict), "lenient_norm": int(lenient),
            "lenient_ascii": int(_judge(a_values, gold_value)[0]), "lenient_trim": int(_judge(t_values, gold_value)[0]),
            "lenient_legacy": v1.legacy_lenient(text, gold), "strict_legacy": v1.legacy_strict(text, gold),
            "strict_answer": s_raw, "lenient_answer": l_raw, "has_marker_line": int(has_marker_line(text)),
            "strict_dual_decided": int(strict_dual), "lenient_dual_decided": int(lenient_dual)}
