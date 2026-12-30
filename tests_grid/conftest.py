"""CPU fixtures for opdgrid: a character-level tokenizer, tiny random Qwen3 models saved under names that carry a
size (Qwen3-0.6B, Qwen3-1.7B, Qwen3-30B-A3B), an MGSM fixture (en, ru, zh) and a math-code fixture (gsm8k, mbpp).
Nothing is downloaded."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True, scope="session")
def gpu_lock_folder(tmp_path_factory):
    """run.sh keeps its GPU locks in /tmp of the node; the tests keep them in their own folder."""
    old = os.environ.get("OPD_LOCK_ROOT")
    os.environ["OPD_LOCK_ROOT"] = str(tmp_path_factory.mktemp("locks"))
    yield
    os.environ.pop("OPD_LOCK_ROOT") if old is None else os.environ.update(OPD_LOCK_ROOT=old)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
QUESTIONS = {
    "en": "Tom has {a} apples and buys {b} more. How many apples does he have?",
    "ru": "У Тома {a} яблок, и он покупает ещё {b}. Сколько яблок у него?",
    "zh": "汤姆有{a}个苹果，又买了{b}个。他有多少个苹果？",
}


class StubIdentifier:
    def predict(self, text):
        letters = [c for c in text if c.isalpha()]
        if not letters:
            return "unk"
        return "en" if sum(c.isascii() for c in letters) / len(letters) > 0.5 else "xx"


def make_tokenizer(path):
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    chars = [chr(c) for c in range(32, 127)] + ["\n", "\t", " "]
    for ch in "".join(QUESTIONS.values()) + "яблокигэтомлбыхьсзжцчшщюфпрёУСТОМА汤姆有个苹果又买了他多少所以一共是七":
        if ch not in chars:
            chars.append(ch)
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
    Qwen3ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


def make_mgsm(path, languages=("en", "ru", "zh"), pool=40, evaluation=4):
    items = {}
    for k in range(pool):
        a, b = 2 + k, 3 + (k % 5)
        items[f"train:{k}"] = {"id": f"train:{k}", "gold": str(a + b), "english_question": QUESTIONS["en"].format(a=a, b=b),
                               "questions": {l: QUESTIONS[l].format(a=a, b=b) for l in languages}}
    ev = {}
    for l in languages:
        ev[l] = [{"id": f"{s}:{k}", "set": s, "lang": l, "question": QUESTIONS[l].format(a=10 + k, b=1 + k),
                  "english_question": QUESTIONS["en"].format(a=10 + k, b=1 + k), "gold": str(11 + 2 * k)}
                 for s in ("mgsm", "msvamp") for k in range(evaluation)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"pool": sorted(items), "items": items, "eval": ev}, ensure_ascii=False))


def make_mathcode(path, pool=40, evaluation=4):
    def gsm(split, k):
        a, b = 2 + k, 3 + (k % 5)
        return {"id": f"gsm8k:{split}:{k}", "unit": "gsm8k", "domain": "math",
                "question": f"Tom has {a} apples and buys {b} more. How many apples does he have?",
                "gold": str(a + b), "solution": f"He has {a} + {b} = {a + b} apples.\n#### {a + b}"}

    def mbpp(split, k):
        return {"id": f"mbpp:{split}{k}", "unit": "mbpp", "domain": "code",
                "task": f"Write a function add(a, b) that returns a + b + {k}.", "shown_test": f"assert add(1, 2) == {3 + k}",
                "solution": f"def add(a, b):\n    return a + b + {k}",
                "tests": {"kind": "assert", "setup": "", "asserts": [f"assert add(1, 2) == {3 + k}"]}}
    items, units, ev = {}, {}, {}
    for name, make, domain in (("gsm8k", gsm, "math"), ("mbpp", mbpp, "code")):
        rows = [make("train", k) for k in range(pool)]
        items.update({x["id"]: x for x in rows})
        units[name] = {"domain": domain, "pool": sorted(x["id"] for x in rows)}
        ev[name] = [{**make("test", 10 + k), "set": name} for k in range(evaluation)]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"units": units, "items": items, "eval": ev}, ensure_ascii=False))


@pytest.fixture(scope="session")
def grid_env(tmp_path_factory):
    import torch
    torch.set_num_threads(4)
    from opdgrid.tasks import register_identifier
    register_identifier("stub", StubIdentifier())
    base = tmp_path_factory.mktemp("grid")
    tokenizer = make_tokenizer(base / "tok")
    models = {name: make_model(base / name, tokenizer, layers=layers, seed=seed)
              for name, layers, seed in (("Qwen3-0.6B", 1, 1), ("Qwen3-1.7B", 2, 2), ("Qwen3-30B-A3B", 3, 3))}
    make_mgsm(base / "mgsm.json")
    make_mathcode(base / "mathcode.json")
    return {"base": base, "tokenizer": tokenizer, "models": models}


OLMO_TEMPLATE = (
    "{% if messages[0]['role'] != 'system' %}<|im_start|>system\n%SYSTEM%<|im_end|>\n{% endif %}"
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def make_olmo_tokenizer(path, system):
    """Design v9: an OLMo-style tokenizer (eos <|endoftext|>, turn end <|im_end|>, pad <|pad|>) whose chat template
    adds a default system line when none is given (the 7B and 32B OLMo checkpoints ship different lines)."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    chars = [chr(c) for c in range(32, 127)] + ["\n", "\t", " "]
    for ch in "".join(QUESTIONS.values()) + "яблокигэтомлбыхьсзжцчшщюфпрёУСТОМА汤姆有个苹果又买了他多少所以一共是七":
        if ch not in chars:
            chars.append(ch)
    vocab = {"[UNK]": 0}
    for ch in chars:
        vocab.setdefault(ch, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(t, special=True) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>",
                                                                  "<|pad|>")])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|endoftext|>", pad_token="<|pad|>",
                                   unk_token="[UNK]")
    fast.chat_template = OLMO_TEMPLATE.replace("%SYSTEM%", system)
    fast.save_pretrained(path)
    return fast


def make_olmo_model(path, tokenizer, *, layers, seed):
    import torch
    from transformers import Olmo3Config, Olmo3ForCausalLM
    torch.manual_seed(seed)
    config = Olmo3Config(vocab_size=len(tokenizer) + 5, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
                         max_position_embeddings=1024, sliding_window=64, tie_word_embeddings=False,
                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    Olmo3ForCausalLM(config).save_pretrained(path)
    tokenizer.save_pretrained(path)
    return str(path)


@pytest.fixture(scope="session")
def olmo_env(grid_env):
    """Tiny OLMo 3 student and teacher (names carry the Hub names, so tag() and model_size() see 7B and 32B)."""
    base = grid_env["base"] / "olmo"
    student = make_olmo_model(base / "Olmo-3-7B-Instruct", make_olmo_tokenizer(base / "tok7", "SYSTEM-SEVEN"),
                              layers=1, seed=7)
    teacher = make_olmo_model(base / "Olmo-3.1-32B-Instruct", make_olmo_tokenizer(base / "tok32", "SYSTEM-32"),
                              layers=2, seed=32)
    return {"student": student, "teacher": teacher}


@pytest.fixture
def grid_overrides():
    return _grid_overrides


def _grid_overrides(env, runs):
    m = env["models"]
    six = {"mgsm": 6, "gsm8k": 6, "math": 6, "code": 6}
    return {
        "paths": {"mgsm_data": str(env["base"] / "mgsm.json"), "mathcode_data": str(env["base"] / "mathcode.json"),
                  "runs": str(runs)},
        "grid": {"students": [m["Qwen3-0.6B"], m["Qwen3-1.7B"]], "teachers": [m["Qwen3-1.7B"], m["Qwen3-30B-A3B"]],
                 "handoff_teacher": m["Qwen3-30B-A3B"], "units": ["mgsm-en", "mgsm-ru", "gsm8k", "mbpp"],
                 "seeds": [1, 2], "t_en": {"teacher": m["Qwen3-30B-A3B"], "units": ["mgsm-en", "mgsm-ru"]},
                 "active_params": {}},
        "runtime": {"device": "cpu", "vocab_chunk": 7, "sample_batch": 4, "teacher_sample_batch": 4,
                    "max_context": 1024},
        "lengths": {"rollout": 6, "eval": six, "targets": six},
        "splits": {"mgsm": {"split_seed": 5, "S0": 6, "F": 6, "U": 4},
                   "mathcode": {"split_seed": 5, "S0": 6, "F": 6, "U": 4}},
        "code": {"workers": 2, "runner": "runner", "timeout": 5.0},
        "langid": {"backend": "stub"},
        "train": {"checkpoint_every": 1, "rollout_budget": 8, "handoff": {"updates": 2, "batch": 2},
                  "opd": {"updates": 4, "samples": 2, "segment_first": 2},
                  "rl": {"updates": 4, "samples": 2, "dynamic_sampling": {"max_tries": 3, "stride": 1}}},
        "teacher_targets": {"samples": 2, "source": "reference"},
        "eval": {"samples": 2, "passk": {"samples": 4, "items": 2}},
        "queue": {"min_free_gb": 0},
    }
