"""CPU fixtures: a character-level tokenizer with a Qwen-like chat template, tiny random Qwen3 models and a fixture
dataset with two math units (gsm8k, algebra), two code units (mbpp, kc-leetcode) and HumanEval. Nothing is
downloaded."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

torch.set_num_threads(4)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")

UNITS = ("gsm8k", "algebra", "mbpp", "kc-leetcode")


def math_item(unit, split, k):
    a, b = 2 + k, 3 + (k % 5)
    if unit == "gsm8k":
        return {"id": f"gsm8k:{split}:{k}", "unit": "gsm8k", "domain": "math",
                "question": f"Tom has {a} apples and buys {b} more. How many apples does he have?",
                "gold": str(a + b), "solution": f"He has {a} + {b} = {a + b} apples.\n#### {a + b}"}
    return {"id": f"algebra:{split}:{k}", "unit": "algebra", "domain": "math", "question": f"What is $\\frac{{{a}}}{{{b}}} + 1$?",
            "gold": f"\\frac{{{a + b}}}{{{b}}}", "solution": f"We get $\\boxed{{\\frac{{{a + b}}}{{{b}}}}}$."}


def code_item(unit, split, k):
    if unit == "mbpp":
        return {"id": f"mbpp:{split}{k}", "unit": "mbpp", "domain": "code",
                "task": f"Write a function add(a, b) that returns a + b + {k}.", "shown_test": f"assert add(1, 2) == {3 + k}",
                "solution": f"def add(a, b):\n    return a + b + {k}",
                "tests": {"kind": "assert", "setup": "", "asserts": [f"assert add(1, 2) == {3 + k}", f"assert add(0, 0) == {k}"]}}
    if unit == "kc-leetcode":
        return {"id": f"kc-leetcode:{split}{k}", "unit": "kc-leetcode", "domain": "code",
                "task": f"Return a * b + {k}.", "signature": "def mul(a, b):", "entry_point": "mul",
                "solution": f"def mul(a, b):\n    \"\"\"Product plus {k}.\"\"\"\n    return a * b + {k}",
                "tests": {"kind": "pytest", "test": f"from solution import mul\n\ndef test_one():\n    assert mul(2, 3) == {6 + k}\n"}}
    prompt = f"def inc(x):\n    \"\"\"Return x + {k}.\"\"\"\n"
    return {"id": f"humaneval:{k}", "unit": "humaneval", "domain": "code", "task": prompt.rstrip(), "task_is_code": True,
            "solution": prompt + f"    return x + {k}", "entry_point": "inc",
            "tests": {"kind": "humaneval", "imports": "", "test": f"def check(candidate):\n    assert candidate(1) == {1 + k}\n",
                      "entry_point": "inc"}}


def make_item(unit, split, k):
    return math_item(unit, split, k) if unit in ("gsm8k", "algebra") else code_item(unit, split, k)


def make_tokenizer(path):
    """Character-level tokenizer (every token decodes to one valid ASCII character), with Qwen-style special tokens
    and chat template."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    chars = [chr(c) for c in range(32, 127)] + ["\n", "\t"]
    vocab = {"[UNK]": 0}
    for ch in chars:
        vocab.setdefault(ch, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(t, special=True) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   unk_token="[UNK]")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(path)
    return fast


def make_model(path, tokenizer, *, layers, seed):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=len(tokenizer) + 5, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         max_position_embeddings=1024, tie_word_embeddings=True,
                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    model = Qwen3ForCausalLM(config)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


def make_dataset(path, units=UNITS, pool=40, evaluation=4):
    items, pools = {}, {}
    for u in units:
        rows = [make_item(u, "train", k) for k in range(pool)]
        items.update({x["id"]: x for x in rows})
        pools[u] = sorted(x["id"] for x in rows)
    ev = {}
    for name in list(units) + ["humaneval"]:
        ev[name] = [{**make_item(name, "test", 10 + k), "set": name} for k in range(evaluation)]
    processed = {"units": {u: {"domain": "math" if u in ("gsm8k", "algebra") else "code", "pool": pools[u]}
                           for u in units}, "items": items, "eval": ev}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(processed, ensure_ascii=False))
    return processed


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    base = tmp_path_factory.mktemp("tiny")
    tokenizer = make_tokenizer(base / "tok")
    student = make_model(base / "student", tokenizer, layers=2, seed=1)
    teacher = make_model(base / "teacher", tokenizer, layers=3, seed=2)
    x_student = make_model(base / "x_student", tokenizer, layers=1, seed=3)
    x_teacher = make_model(base / "x_teacher", tokenizer, layers=2, seed=4)
    return {"base": base, "tokenizer": tokenizer, "student": str(student), "teacher": str(teacher),
            "x_student": str(x_student), "x_teacher": str(x_teacher)}


def smoke_overrides(tiny, data_path, runs="runs"):
    five = {"gsm8k": 5, "math": 5, "code": 5}
    return {
        "paths": {"data": str(data_path), "runs": runs},
        "units": list(UNITS),
        "model_pairs": {"main": {"student": tiny["student"], "teacher": tiny["teacher"]},
                        "x": {"student": tiny["x_student"], "teacher": tiny["x_teacher"]}},
        "runtime": {"device": "cpu", "cpu_dtype": "float32", "vocab_chunk": 7, "sample_batch": 4,
                    "max_context": 1024},
        "lengths": {"eval": five, "stage0": five, "targets": five, "rollout": five},
        "code": {"workers": 2, "runner": "runner", "timeout": 5.0},
        "splits": {"S0": 6, "F": 6, "U": 4, "pool_size": 40, "split_seed": 5},
        "seeds": {"grid": [1, 2], "grid_extra": [3, 4], "allocation": [5, 6], "washout": [7, 8], "x": [1, 2]},
        "train": {"checkpoint_every": 1, "handoff": {"updates": 2, "batch": 2, "extended_updates": 3},
                  "opd": {"updates": 2, "samples": 2, "segment_first": 2},
                  "rl": {"updates": 2, "samples": 2},
                  "sft_continue": {"updates": 2, "batch": 2}, "opd_mask": {"first": 2, "convention": True},
                  "allocation": {"updates": 4}, "washout_sft": {"updates": 2, "batch": 2}},
        "teacher_targets": {"samples": 2, "source": "reference"},
        "eval": {"samples": 2},
        "stage0": {"samples": 2, "shift_items": 2, "s0d_tags": ["r0", "r1"]},
        "gates": {"p_min": 0.0, "q_min": 0.0, "verified_min": 1, "format_ratio": 0.0, "min_units_for_m3": 3,
                  "range_min": -1.0, "rl_sd_max_pp": 1000.0, "rl_gsm8k_above_start": 0, "opd_sd_max_pp": 1000.0,
                  "teacher_c_gap": -1.0, "gap_manipulation": -1.0, "imprint_units_needed": 1, "gap_units_needed": 1,
                  "washout_sft_gap_pp": -1000.0, "washout_positive_pilots": 0, "washout_pilot_seeds": 2,
                  "m3_pilot_spread_pp": -1.0},
        "selection": {"m1_per_domain": 1, "m4_count": 2, "m5_group": 1, "b_per_domain": 1},
        "analysis": {"bootstrap": 200, "permutations": 500},
        "queue": {"min_free_gb": 0},
    }
