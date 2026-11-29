"""SFT targets from teacher samples, and the token segments of a response (convention positions, design §4 M2).

Target rule (design §3, an extension of the English record's stage_transition_campaign.teacher_target): the first
teacher sample in sampling order that ended with EOS and is lenient-correct, rewritten to the student's convention,
and strict-correct after the rewrite.
  math  the line holding the last "####" is replaced by "#### <gold>" (gsm8k: canonical number; MATH: the gold
        string); without such a line, "\\n\\n#### <gold>" is appended. Tokens before that line are kept verbatim,
        so a \\boxed{} in the body stays (the convention marker c is measured on the targets too).
  code  the response becomes one ```python block holding the lenient-extracted code (prose is dropped; docstrings
        and comments inside the code stay).
Items without such a sample get no target (no reference fallback); the number of such items is recorded.
"""
from __future__ import annotations

import io
import re
import tokenize
import unicodedata

from .mc_scoring import boxed_spans, fenced_blocks, gold_answer_text, lenient_code, score_responses
from ..util import domain_of

SEGMENTS = ("first", "answer", "boxed", "fence", "doc", "body", "eos")
CONVENTION_SEGMENTS = ("answer", "boxed", "fence", "doc")


def _prefixes(tokenizer, ids):
    return [tokenizer.decode(ids[:k], skip_special_tokens=True) for k in range(len(ids) + 1)]


def marker_line_start(text):
    """Character offset where the line holding the last "####" (NFKC-equivalent) starts."""
    norm = unicodedata.normalize("NFKC", text)
    position = norm.rfind("####")
    if position < 0:
        return None
    if len(norm) != len(text):
        line_index = norm[:position].count("\n")
        starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == "\n"]
        return starts[min(line_index, len(starts) - 1)]
    return norm.rfind("\n", 0, position) + 1


def rewrite_answer_line(tokenizer, response_ids, answer, eos_ids):
    """Math: return (new_ids, status). Truncated responses (no final EOS) are returned unchanged."""
    eos_ids = set(eos_ids)
    if not response_ids or response_ids[-1] not in eos_ids:
        return list(response_ids), "unchanged_truncated"
    eos, content = response_ids[-1], list(response_ids[:-1])
    text = tokenizer.decode(content, skip_special_tokens=True)
    line = "#### " + answer
    start = marker_line_start(text)
    if start is None:
        return content + tokenizer.encode("\n\n" + line, add_special_tokens=False) + [eos], "appended_marker"
    if text[start:].strip() == line:
        return list(response_ids), "already_canonical"
    prefixes = _prefixes(tokenizer, content)
    keep = max(k for k, p in enumerate(prefixes) if len(p) <= start and text.startswith(p))
    tail = text[len(prefixes[keep]):start] + line
    return content[:keep] + tokenizer.encode(tail, add_special_tokens=False) + [eos], "rewritten_marker"


def rewrite_code(tokenizer, response_ids, eos_ids):
    """Code: one ```python block around the lenient-extracted code. (new_ids, status)."""
    eos_ids = set(eos_ids)
    if not response_ids or response_ids[-1] not in eos_ids:
        return list(response_ids), "unchanged_truncated"
    text = tokenizer.decode(response_ids[:-1], skip_special_tokens=True)
    code, _ = lenient_code(text)
    if code is None:
        return list(response_ids), "no_code"
    block = "```python\n" + code.strip("\n") + "\n```"
    if text.strip() == block:
        return list(response_ids), "already_canonical"
    return tokenizer.encode(block, add_special_tokens=False) + [response_ids[-1]], "wrapped_code"


def verified_target(tokenizer, samples, problem, eos_ids, executor=None):
    """samples: [{response_ids, truncated, text}] in sampling order (scores are computed here)."""
    unit = problem.get("set") or problem["unit"]
    usable = [(k, s) for k, s in enumerate(samples) if not s["truncated"]]
    scores = score_responses([s["text"] for _, s in usable], [problem] * len(usable), executor)
    for (index, sample), sc in zip(usable, scores):
        if not sc["lenient"]:
            continue
        if domain_of(unit) == "math":
            ids, status = rewrite_answer_line(tokenizer, sample["response_ids"], gold_answer_text(problem["gold"], unit),
                                              eos_ids)
        else:
            ids, status = rewrite_code(tokenizer, sample["response_ids"], eos_ids)
        text = tokenizer.decode(ids, skip_special_tokens=True)
        if score_responses([text], [problem], executor)[0]["strict"]:
            return {"response_ids": ids, "sample_index": index, "status": status}
    return None


# ---------------------------------------------------------------- convention segments

def _doc_spans(code, offset):
    spans = [(offset + m.start(), offset + m.end()) for m in re.finditer(r'("""|\'\'\')[\s\S]*?(\1|$)', code)]
    try:
        lines = code.splitlines(True)
        starts = [0]
        for line in lines:
            starts.append(starts[-1] + len(line))
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type == tokenize.COMMENT:
                (row, col), (erow, ecol) = token.start, token.end
                spans.append((offset + starts[row - 1] + col, offset + starts[erow - 1] + ecol))
    except (tokenize.TokenError, IndentationError, SyntaxError, IndexError):
        for m in re.finditer(r"^[ \t]*#.*$", code, re.M):
            spans.append((offset + m.start(), offset + m.end()))
    return spans


def convention_spans(text, domain):
    """{label: [(start, end)]} character spans of the convention positions of a response."""
    out = {"answer": [], "boxed": [], "fence": [], "doc": []}
    if domain == "math":
        start = marker_line_start(text)
        if start is not None:
            end = text.find("\n", start)
            out["answer"].append((start, len(text) if end < 0 else end))
        out["boxed"] = [(a, b) for a, b, _ in boxed_spans(text)]
    else:
        for block in fenced_blocks(text):
            out["fence"].append(block["open_line"])
            if block["close_line"]:
                out["fence"].append(block["close_line"])
            out["doc"] += _doc_spans(block["code"], block["open_line"][1] + 1)
    return out


class _Lengths:
    """len(decode(ids[:k])) on demand (memoized), for binary searches over token boundaries."""
    def __init__(self, tokenizer, ids):
        self.tokenizer, self.ids, self.memo = tokenizer, ids, {0: 0}

    def __call__(self, k):
        if k not in self.memo:
            self.memo[k] = len(self.tokenizer.decode(self.ids[:k], skip_special_tokens=True))
        return self.memo[k]

    def first_ending_after(self, c):
        """Smallest token k whose end (L(k + 1)) is > c."""
        lo, hi = 0, len(self.ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if self(mid + 1) > c:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def last_starting_before(self, c):
        """Largest token k whose start (L(k)) is < c."""
        lo, hi = -1, len(self.ids) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self(mid) < c:
                lo = mid
            else:
                hi = mid - 1
        return lo


def segments(tokenizer, response_ids, eos_ids, *, first=16, domain="math"):
    """Segment label per response token: "first" (positions < first), "eos" (a final EOS token), then the
    convention labels "answer" (math: the last "####" line), "boxed" (math: \\boxed{...} spans), "fence" (code:
    the ``` lines), "doc" (code: docstrings and comments inside fenced blocks), else "body". A token takes the
    first label in that priority whose span it overlaps."""
    eos_ids = set(eos_ids)
    n = len(response_ids)
    labels = ["body"] * n
    content = list(response_ids)
    if content and content[-1] in eos_ids:
        labels[-1] = "eos"
        content = content[:-1]
    text = tokenizer.decode(content, skip_special_tokens=True)
    lengths = _Lengths(tokenizer, content)
    spans = convention_spans(text, domain)
    for label in reversed(CONVENTION_SEGMENTS):  # earlier labels in the priority overwrite later ones
        for a, b in spans[label]:
            if b <= a:
                continue
            for k in range(lengths.first_ending_after(a), lengths.last_starting_before(b) + 1):
                if 0 <= k < len(content):
                    labels[k] = label
    for k in range(min(first, n)):
        labels[k] = "first"
    return labels
