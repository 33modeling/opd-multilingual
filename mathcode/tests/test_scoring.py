"""Scoring rules of design §2.2: math equivalence, strict / lenient / c_box, code extraction, c_doc."""
from mcopd.scoring import (canonical_number, clean_answer, code_c, fenced_blocks, is_equiv, last_boxed, lenient_code,
                           score_math, score_responses, strict_code, strip_string)
from fractions import Fraction


def test_hendrycks_normalization():
    assert strip_string("\\dfrac{1}{2}") == "\\frac{1}{2}" == strip_string("\\tfrac12") == strip_string("0.5")
    assert strip_string("\\left( 3, 4 \\right)") == "(3,4)"
    assert strip_string("90^\\circ") == "90" and strip_string("90^{\\circ}") == "90"
    assert strip_string("\\$5") == "5" and strip_string("50\\%") == "50"
    assert strip_string("x = 5") == "5" and strip_string("3/4") == "\\frac{3}{4}"
    assert strip_string("\\sqrt2") == "\\sqrt{2}" and strip_string(".5") == "\\frac{1}{2}"
    assert strip_string("10 \\text{ inches}") == "10"


def test_math_equivalence():
    assert is_equiv("\\frac12", "0.5") and is_equiv("\\dfrac{1}{2}", "\\frac{1}{2}")
    assert is_equiv("0.25", "\\frac{1}{4}") and is_equiv("-\\frac{3}{4}", "-0.75")
    assert is_equiv("1,000", "1000") and is_equiv("2.0", "2")
    assert is_equiv("\\text{(C)}", "(C)") and is_equiv("x=3", "3")
    assert not is_equiv("\\frac{1}{3}", "0.33") and not is_equiv("2", "3")
    assert is_equiv("\\left(1, 2\\right)", "(1,2)")


def test_boxed_extraction():
    assert last_boxed("a \\boxed{1} then \\boxed{\\frac{2}{3}}") == "\\frac{2}{3}"
    assert last_boxed("\\boxed{\\{1, 2\\}}") == "\\{1, 2\\}"
    assert last_boxed("\\boxed 5.") == "5." and last_boxed("no box") is None
    assert last_boxed("\\fbox{7}") == "7"
    assert clean_answer(" $\\boxed{12}$. ") == "12" and clean_answer("The final answer is 4.") == "4"


def test_math_strict_lenient_and_c_box():
    s = score_math("3 + 4 = 7.\n#### 7", "7", "gsm8k")
    assert s["strict"] == s["lenient"] == 1 and s["c"] == 0 and s["format"] == 1
    s = score_math("So the answer is $\\boxed{7}$.", "7", "gsm8k")
    assert s["strict"] == 0 and s["lenient"] == 1 and s["c"] == 1 and s["lenient_source"] == "boxed"
    s = score_math("#### Final Answer: 7", "7", "gsm8k")
    assert s["strict"] == 0 and s["lenient"] == 1
    assert score_math("#### $1,000", "1000", "gsm8k")["strict"] == 1
    assert score_math("#### 18.", "18", "gsm8k")["strict"] == 1
    # the marker line is used first: a wrong #### line is not rescued by a correct earlier box
    s = score_math("\\boxed{7}\n#### 8", "7", "gsm8k")
    assert s["lenient"] == 0 and s["c"] == 1
    s = score_math("We get $x = \\dfrac{1}{2}$.\n#### $\\frac12$", "\\frac{1}{2}", "algebra")
    assert s["strict"] == 1 and s["lenient"] == 1
    s = score_math("#### \\boxed{\\frac{1}{2}}", "\\frac{1}{2}", "algebra")
    assert s["strict"] == 1 and s["c"] == 1
    s = score_math("The area is $12$ square units, and later $\\pi$", "\\pi", "geometry")
    assert s["lenient"] == 1 and s["lenient_source"] == "expression"
    assert score_math("It is 5 or maybe 6", "6", "algebra")["lenient"] == 1
    assert score_math("nothing here", "6", "algebra")["lenient"] == 0


def test_code_extraction():
    text = "Sure.\n```python\ndef f():\n    return 1\n```\nAnd:\n```bash\nls\n```"
    blocks = fenced_blocks(text)
    assert [b["tag"] for b in blocks] == ["python", "bash"] and blocks[0]["code"] == "def f():\n    return 1\n"
    assert strict_code(text) == "def f():\n    return 1\n"
    assert strict_code("```\ndef f(): pass\n```") is None              # no python tag: not strict
    assert lenient_code("```\ndef f(): pass\n```")[0] == "def f(): pass\n"
    assert lenient_code("```python\ndef f():\n    return 2")[1] == "open_fence"   # truncated inside the block
    code, source = lenient_code("Here is it:\ndef f(x):\n    return x\n\nThis returns x.")
    assert source == "unfenced" and code == "def f(x):\n    return x"
    assert lenient_code("no code at all")[0] is None


def test_c_doc():
    assert code_c("```python\ndef f():\n    \"\"\"Doc.\"\"\"\n    return 1\n```") == 1
    assert code_c("```python\ndef f():\n    return 1  # one\n```") == 1
    assert code_c("```python\ns = '#notacomment'\ndef f():\n    return 1\n```") == 0
    assert code_c("# a comment outside\n```python\ndef f():\n    return 1\n```") == 0
    assert code_c("def f():\n    # no fence\n    return 1") == 0


def test_code_scores_through_the_executor():
    from mcopd.codeexec import Executor
    ex = Executor({"workers": 2, "runner": "runner"})
    problem = {"id": "mbpp:1", "unit": "mbpp", "set": "mbpp", "tests": {"kind": "assert", "asserts": ["assert add(1, 2) == 3"]}}
    texts = ["```python\ndef add(a, b):\n    return a + b\n```",
             "```\ndef add(a, b):\n    return a + b\n```",
             "def add(a, b):\n    return a + b",
             "```python\ndef add(a, b):\n    return a - b\n```",
             "no code"]
    scores = score_responses(texts, [problem] * len(texts), ex)
    assert [s["strict"] for s in scores] == [1, 0, 0, 0, 0]
    assert [s["lenient"] for s in scores] == [1, 1, 1, 0, 0]
    assert [s["format"] for s in scores] == [1, 0, 0, 1, 0]
    assert scores[3]["exec_status"] == "fail" and scores[4]["exec_status"] == "no_code"


def test_canonical_number():
    assert canonical_number(Fraction(18)) == "18"
    assert canonical_number(Fraction("2.5")) == "2.5"
