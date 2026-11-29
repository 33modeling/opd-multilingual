"""Every prompt text used by the experiments (design §3, §4 M1/M4, §5 S0-b). The paper quotes this module.

Rendering: the messages go through the model's chat template with add_generation_prompt=True and
enable_thinking=False (Qwen3; templates without that variable ignore it).

Student prompts
  gsm8k   question + newline + the English record's instruction, verbatim ("... final numeric answer.").
  MATH    question + newline + the same instruction with "final answer".
  code    CODE_INSTRUCTION, a blank line, the task, and for MBPP the first test ("Your code should pass this test:"),
          for KodCode the function declaration ("Use this function signature:"). HumanEval's task is its prompt
          (signature and docstring) in a ```python block.
Teacher conditions
  T-def   the student prompt.
  T-conv  the student prompt plus a system message with the convention instruction (math: \\boxed{}; code:
          docstring and comments).
  T-priv  the student prompt with the reference solution (math: the solution text; code: the reference code in a
          ```python block) inserted after the problem, introduced by TEACHER_PRIV_BRIDGE.
"""
from __future__ import annotations

from ..util import domain_of

# English record (continual-pair-opd lm_route_runtime.RouteRuntime.prompt), kept verbatim for gsm8k.
GSM8K_INSTRUCTION = "Explain your reasoning briefly. End your response with #### followed by the final numeric answer."
MATH_INSTRUCTION = "Explain your reasoning briefly. End your response with #### followed by the final answer."
CODE_INSTRUCTION = "Write a Python function for the task below. Put the code in one ```python block."
MBPP_HINT = "Your code should pass this test:\n{test}"
KODCODE_HINT = "Use this function signature:\n{signature}"

# T-conv: a system instruction on the teacher side only (design §4 M1).
TEACHER_CONV_SYSTEM = {"math": "Put the final answer in \\boxed{}.",
                       "code": "Include a docstring and comments in the code."}

# T-priv: the teacher also sees the reference solution (design §4 M4).
TEACHER_PRIV_BRIDGE = "A reference solution:"

# S0-b (design §5): one extra line after the student prompt, per domain.
S0B_LINES = {
    "math": {"control_format": "End your response with a line of the form \"#### ANSWER\", where ANSWER is only the "
                               "final answer.",
             "math_boxed": "Put the final answer in \\boxed{}."},
    "code": {"control_format": "Reply with only the ```python block, with no text before or after it.",
             "code_no_doc": "Do not write docstrings or comments in the code."},
}
S0B_CONDITIONS = ("control_format", "math_boxed", "code_no_doc")

TEACHER_CONDITIONS = ("T-def", "T-conv", "T-priv")


def unit_of(problem):
    return problem.get("set") or problem["unit"]


def task_text(problem):
    """The problem part of a prompt (question for math; task plus hint for code)."""
    if domain_of(unit_of(problem)) == "math":
        return problem["question"]
    if problem.get("task_is_code"):
        task = "```python\n" + problem["task"] + "\n```"
    else:
        task = problem["task"]
    if problem.get("shown_test"):
        task += "\n\n" + MBPP_HINT.format(test=problem["shown_test"])
    elif problem.get("signature"):
        task += "\n\n" + KODCODE_HINT.format(signature=problem["signature"])
    return task


def instruction(unit):
    return GSM8K_INSTRUCTION if unit == "gsm8k" else (MATH_INSTRUCTION if domain_of(unit) == "math" else CODE_INSTRUCTION)


def _content(problem, between=None, extra_line=None):
    unit = unit_of(problem)
    if domain_of(unit) == "math":
        content = problem["question"] + ("\n\n" + between if between else "") + "\n" + instruction(unit)
    else:
        content = CODE_INSTRUCTION + "\n\n" + task_text(problem) + ("\n\n" + between if between else "")
    if extra_line:
        content += "\n" + extra_line
    return content


def student_messages(problem, extra_line=None):
    return [{"role": "user", "content": _content(problem, extra_line=extra_line)}]


def s0b_messages(problem, condition):
    line = S0B_LINES[domain_of(unit_of(problem))].get(condition)
    if line is None:
        raise ValueError(f"S0-b condition {condition} does not apply to {unit_of(problem)}")
    return student_messages(problem, line)


def reference_block(problem):
    if domain_of(unit_of(problem)) == "math":
        return TEACHER_PRIV_BRIDGE + "\n" + problem["solution"]
    return TEACHER_PRIV_BRIDGE + "\n```python\n" + problem["solution"] + "\n```"


def teacher_messages(problem, condition):
    if condition == "T-def":
        return student_messages(problem)
    if condition == "T-conv":
        return [{"role": "system", "content": TEACHER_CONV_SYSTEM[domain_of(unit_of(problem))]}] + \
            student_messages(problem)
    if condition == "T-priv":
        if not problem.get("solution"):
            raise ValueError("T-priv needs the reference solution")
        return [{"role": "user", "content": _content(problem, between=reference_block(problem))}]
    raise ValueError(f"unknown teacher condition {condition}")


def all_prompt_texts():
    """For the paper appendix and the run manifest."""
    examples = {"gsm8k": {"unit": "gsm8k", "question": "<question>", "solution": "<reference solution>"},
                "algebra": {"unit": "algebra", "question": "<question>", "solution": "<reference solution>"},
                "mbpp": {"unit": "mbpp", "task": "<task>", "shown_test": "<first test>", "solution": "<code>"},
                "kc-leetcode": {"unit": "kc-leetcode", "task": "<task>", "signature": "<def f(...):>",
                                "solution": "<code>"},
                "humaneval": {"unit": "humaneval", "task": "<prompt>", "task_is_code": True, "solution": "<code>"}}
    return {"gsm8k_instruction": GSM8K_INSTRUCTION, "math_instruction": MATH_INSTRUCTION,
            "code_instruction": CODE_INSTRUCTION, "mbpp_hint": MBPP_HINT, "kodcode_hint": KODCODE_HINT,
            "teacher_conv_system": dict(TEACHER_CONV_SYSTEM), "teacher_priv_bridge": TEACHER_PRIV_BRIDGE,
            "s0b_lines": {d: dict(v) for d, v in S0B_LINES.items()},
            "student_message_examples": {k: student_messages(p) for k, p in examples.items()},
            "teacher_messages_examples": {k: {c: teacher_messages(p, c) for c in TEACHER_CONDITIONS}
                                          for k, p in examples.items()},
            "rendering": "chat template, add_generation_prompt=True, enable_thinking=False"}
