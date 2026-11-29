"""Scoring of math and code responses (design §2.2).

Math (gsm8k and the five MATH subjects)
  strict   the last line holding "####" gives the answer (the rest of that line) and it equals the gold. For gsm8k
           the answer is the number right after "####" (English record rule, with "$", "%" and thousands commas
           dropped); for MATH it is the rest of the line without "$" delimiters, a trailing period or a sole
           \\boxed{} around it.
  lenient  the answer is taken from the first source that exists, in this order: the last "####" line, the last
           \\boxed{} (or \\fbox{}), the last math span ($...$, \\(...\\), \\[...\\]) or number, whichever comes later
           in the text. It is compared with the gold the same way.
  c        c_box = the response holds a \\boxed{...} (the final answer written in a box).
  format   the response has a "####" line.
  Comparison: gsm8k by value (tolerance 1e-4); MATH by Hendrycks is_equiv (strip_string: newlines, "\\!", "\\\\",
  tfrac/dfrac -> frac, \\left/\\right, ^\\circ, "\\$", units after "\\text{ ", "\\%", leading "0" for ".5",
  "x = " prefixes of at most two characters, \\sqrt and \\frac braces, spaces, "0.5" -> \\frac{1}{2}, a/b ->
  \\frac{a}{b}), plus three additions recorded here: \\text{...} wrappers are unwrapped, a trailing period is
  dropped, and two strings that both read as numbers (integers, decimals, thousands commas, \\frac{a}{b}, a/b, with
  sign) are equal when their values are equal. No sympy.

Code (mbpp, kc-*, humaneval)
  strict   the response has a closed ```python (or ```py / ```python3) block and the first fenced block is that
           block and passes every test.
  lenient  the first fenced block (any language tag, or one left open at the end of a truncated response); without a
           fence, the response from its first line starting with "def", "class", "import" or "from ... import"
           (cut back to the longest prefix that compiles). It passes every test.
  c        c_doc = the first fenced block holds a docstring or a comment line.
  format   the response has a closed ```python block.
  Execution: codeexec.Executor (sandboxed, parallel); identical programs are executed once.
"""
from __future__ import annotations

from fractions import Fraction
import io
import re
import tokenize
import unicodedata

from ..util import domain_of

TOLERANCE = Fraction(1, 10000)
MARKER = "####"

# ================================================================ math: answer extraction

NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?|[-+]?\.\d+")
MATH_SPAN_RE = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)
FINAL_PREFIX_RE = re.compile(r"^(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:=]?\s*", re.I)


def marker_line(text):
    """The rest of the line after the last "####" (NFKC), or None."""
    norm = unicodedata.normalize("NFKC", text)
    position = norm.rfind(MARKER)
    if position < 0:
        return None
    return norm[position + len(MARKER):].split("\n", 1)[0].strip()


def has_marker_line(text):
    return any(line.lstrip().startswith(MARKER) for line in unicodedata.normalize("NFKC", text).splitlines())


def braced(text, start):
    """Content of the {...} group opening at text[start] == "{", or None when it is not closed."""
    depth = 0
    for k in range(start, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:k]
    return None


def boxed_spans(text):
    """[(start, end, content)] of every \\boxed{...} / \\fbox{...} (and "\\boxed 5")."""
    out = []
    for match in re.finditer(r"\\(?:boxed|fbox)\s*", text):
        k = match.end()
        if k < len(text) and text[k] == "{":
            content = braced(text, k)
            if content is not None:
                out.append((match.start(), k + len(content) + 2, content))
        elif match.group().startswith("\\boxed") and k < len(text):
            word = re.match(r"[^\s$]+", text[k:])
            if word:
                out.append((match.start(), k + word.end(), word.group()))
    return out


def last_boxed(text):
    spans = boxed_spans(text)
    return spans[-1][2] if spans else None


def has_boxed(text):
    return bool(boxed_spans(text))


def last_expression(text):
    """The later of the last math span and the last number in the text."""
    span = None
    for match in MATH_SPAN_RE.finditer(text):
        content = next(g for g in match.groups() if g is not None)
        span = (match.start(), content)
    number = None
    for match in NUMBER_RE.finditer(text):
        number = (match.start(), match.group())
    candidates = [c for c in (span, number) if c is not None]
    return max(candidates)[1] if candidates else None


def clean_answer(answer):
    """Line or box content -> answer string: "$" delimiters, a trailing period, "The final answer is" and a sole
    \\boxed{} around the whole answer are removed."""
    if answer is None:
        return None
    a = answer.strip()
    a = FINAL_PREFIX_RE.sub("", a)
    a = a.strip().rstrip(".").strip()
    if a.startswith("$") and a.endswith("$") and len(a) >= 2:
        a = a.strip("$").strip()
    a = re.sub(r"^\\\(|\\\)$", "", a).strip()
    spans = boxed_spans(a)
    if len(spans) == 1 and spans[0][0] == 0 and spans[0][1] == len(a):
        a = spans[0][2].strip()
    return a.rstrip(".").strip()


# ================================================================ math: equivalence

def _fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    for substr in substrs[1:]:
        new_str += "\\frac"
        if substr[:1] == "{":
            new_str += substr
            continue
        if len(substr) < 2:
            return string
        a, b = substr[0], substr[1]
        if b != "{":
            new_str += "{" + a + "}{" + b + "}" + substr[2:]
        else:
            new_str += "{" + a + "}" + b + substr[2:]
    return new_str


def _fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        a, b = int(a), int(b)
    except ValueError:
        return string
    return "\\frac{" + str(a) + "}{" + str(b) + "}" if string == f"{a}/{b}" else string


def _remove_right_units(string):
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        return splits[0] if len(splits) == 2 else string
    return string


def _fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[:1] not in ("{", ""):
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def _unwrap_text(string):
    out = string
    for command in ("\\text", "\\textbf", "\\mathrm", "\\mbox"):
        while True:
            k = out.find(command + "{")
            if k < 0:
                break
            content = braced(out, k + len(command))
            if content is None:
                break
            out = out[:k] + content + out[k + len(command) + len(content) + 2:]
    return out


def strip_string(string):
    """Hendrycks MATH strip_string, with the \\text{} unwrapping added after the unit removal."""
    string = string.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = _unwrap_text(string)
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if not string:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    return _fix_a_slash_b(string)


FRAC_RE = re.compile(r"^([-+]?)\\frac\{([-+]?\d+)\}\{([-+]?\d+)\}$")
PLAIN_RE = re.compile(r"^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?$")


def as_value(string):
    """Fraction for a numeric string (after strip_string), else None."""
    s = string.strip().rstrip(".")
    match = FRAC_RE.match(s)
    if match:
        sign, num, den = match.groups()
        if int(den) == 0:
            return None
        value = Fraction(int(num), int(den))
        return -value if sign == "-" else value
    if s and PLAIN_RE.match(s) and any(ch.isdigit() for ch in s):
        try:
            return Fraction(s.replace(",", ""))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def is_equiv(answer, gold):
    if answer is None or gold is None:
        return False
    a, g = strip_string(answer.strip().rstrip(".")), strip_string(gold.strip().rstrip("."))
    if a == g:
        return True
    va, vg = as_value(a), as_value(g)
    return va is not None and va == vg


def gsm8k_value(text):
    """The first number in an answer string (English record: "$", "%" and thousands commas ignored)."""
    if text is None:
        return None
    s = unicodedata.normalize("NFKC", text).replace("$", "").replace("%", "")
    match = NUMBER_RE.search(s)
    if not match:
        return None
    raw = match.group().replace(",", "")
    try:
        if "/" in raw:
            num, den = raw.split("/")
            return Fraction(int(num), int(den)) if int(den) else None
        return Fraction(raw)
    except (ValueError, ZeroDivisionError):
        return None


def parse_gold(gold):
    return Fraction(str(gold).strip().replace(",", ""))


def math_equal(answer, gold, unit):
    if answer is None:
        return False
    if unit == "gsm8k":
        value = gsm8k_value(answer)
        return value is not None and abs(value - parse_gold(gold)) <= TOLERANCE
    return is_equiv(clean_answer(answer), gold)


def strict_math_answer(text, unit):
    line = marker_line(text)
    if line is None:
        return None
    if unit == "gsm8k":
        match = re.match(r"\s*\$?\s*(" + NUMBER_RE.pattern + r")", unicodedata.normalize("NFKC", line))
        return match.group(1) if match else None
    return clean_answer(line)


def lenient_math_answer(text, unit):
    """(answer, source) from the first source that exists: marker line, last box, last expression."""
    line = marker_line(text)
    if line is not None:
        boxed = last_boxed(line)
        if boxed is not None:
            return boxed, "marker"
        if unit == "gsm8k":
            numbers = NUMBER_RE.findall(unicodedata.normalize("NFKC", line).replace("$", ""))
            return (numbers[0] if numbers else line), "marker"
        return line, "marker"
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed, "boxed"
    expression = last_expression(text)
    return expression, ("expression" if expression is not None else "none")


def score_math(text, gold, unit):
    strict_answer = strict_math_answer(text, unit)
    lenient_answer, source = lenient_math_answer(text, unit)
    return {"strict": int(math_equal(strict_answer, gold, unit)), "lenient": int(math_equal(lenient_answer, gold, unit)),
            "c": int(has_boxed(text)), "format": int(has_marker_line(text)),
            "strict_answer": strict_answer, "lenient_answer": lenient_answer, "lenient_source": source}


def canonical_number(value):
    """ASCII form used in rewritten gsm8k answer lines: integers without separators, otherwise a plain decimal."""
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    return f"{float(value):.6f}".rstrip("0").rstrip(".")


def gold_answer_text(gold, unit):
    """The answer written after "####" in rewritten SFT targets."""
    return canonical_number(parse_gold(gold)) if unit == "gsm8k" else str(gold).strip()


# ================================================================ code: extraction

FENCE_RE = re.compile(r"^[ \t]*```[ \t]*([\w+.#-]*)[^\n]*$", re.M)
PYTHON_TAGS = ("python", "py", "python3")
CODE_START_RE = re.compile(r"^(?:def |class |import |from \S+ import |async def |@)", re.M)


def fenced_blocks(text):
    """[{"tag", "code", "closed", "start", "end", "open_line", "close_line"}] in order. A fence left open at the
    end of the text gives a last block with closed False."""
    fences = list(FENCE_RE.finditer(text))
    blocks, k = [], 0
    while k < len(fences):
        opening = fences[k]
        if k + 1 < len(fences):
            closing = fences[k + 1]
            code = text[opening.end() + 1:closing.start()] if opening.end() < len(text) else ""
            blocks.append({"tag": opening.group(1).lower(), "code": code, "closed": True, "start": opening.start(),
                           "end": closing.end(), "open_line": (opening.start(), opening.end()),
                           "close_line": (closing.start(), closing.end())})
            k += 2
        else:
            blocks.append({"tag": opening.group(1).lower(), "code": text[opening.end() + 1:], "closed": False,
                           "start": opening.start(), "end": len(text), "open_line": (opening.start(), opening.end()),
                           "close_line": None})
            k += 1
    return blocks


def strict_code(text):
    blocks = fenced_blocks(text)
    if blocks and blocks[0]["closed"] and blocks[0]["tag"] in PYTHON_TAGS:
        return blocks[0]["code"]
    return None


def has_python_block(text):
    return any(b["closed"] and b["tag"] in PYTHON_TAGS for b in fenced_blocks(text))


def _compiles(code):
    try:
        compile(code, "<candidate>", "exec")
        return True
    except (SyntaxError, ValueError):
        return False


def unfenced_code(text):
    match = CODE_START_RE.search(text)
    if not match:
        return None
    lines = text[match.start():].split("\n")
    for end in range(len(lines), 0, -1):
        code = "\n".join(lines[:end]).rstrip()
        if code and _compiles(code):
            return code
    return "\n".join(lines)


def lenient_code(text):
    """(code, source): first fenced block, else unfenced code from the first def/class/import line."""
    blocks = fenced_blocks(text)
    if blocks:
        return blocks[0]["code"], "fence" if blocks[0]["closed"] else "open_fence"
    code = unfenced_code(text)
    return code, ("unfenced" if code is not None else "none")


def has_doc(code):
    """Docstring (a triple-quoted string) or a comment token in the code."""
    if not code:
        return False
    if '"""' in code or "'''" in code:
        return True
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type == tokenize.COMMENT and not token.string.startswith("#!"):
                return True
        return False
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return any(line.lstrip().startswith("#") for line in code.splitlines())


def code_c(text):
    blocks = fenced_blocks(text)
    return int(bool(blocks) and has_doc(blocks[0]["code"]))


# ================================================================ scoring entry points

def score_responses(texts, problems, executor=None):
    """One score dict per (text, problem). Code programs run in parallel through the executor."""
    out = [None] * len(texts)
    jobs, owners = [], []
    for k, (text, problem) in enumerate(zip(texts, problems)):
        unit = problem.get("set") or problem["unit"]
        if domain_of(unit) == "math":
            out[k] = score_math(text, problem["gold"], unit)
            continue
        s_code = strict_code(text)
        l_code, source = lenient_code(text)
        out[k] = {"strict": 0, "lenient": 0, "c": code_c(text), "format": int(has_python_block(text)),
                  "lenient_source": source, "exec_status": "no_code"}
        if l_code is not None:
            jobs.append((l_code, problem["tests"]))
            owners.append((k, "lenient"))
        if s_code is not None and s_code != l_code:
            jobs.append((s_code, problem["tests"]))
            owners.append((k, "strict"))
        elif s_code is not None:
            owners[-1] = (k, "both")
    if jobs:
        from .codeexec import default_executor
        results = (executor or default_executor()).run_many(jobs)
        for (k, which), result in zip(owners, results):
            if which in ("lenient", "both"):
                out[k]["lenient"] = result["passed"]
                out[k]["exec_status"] = result["status"]
            if which in ("strict", "both"):
                out[k]["strict"] = result["passed"]
    return out


def score(text, problem, executor=None):
    return score_responses([text], [problem], executor)[0]


def strict_rewards(problem, texts, executor=None):
    """RL reward (design §3: strict for both domains)."""
    return [s["strict"] for s in score_responses(texts, [problem] * len(texts), executor)]
