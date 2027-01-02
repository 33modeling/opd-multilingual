"""Shared helpers: unit names and domains, deterministic seeds and draws, hashing, atomic JSON files.

Units of the size grid: MGSM languages ("mgsm-en", "mgsm-de", ...), math ("gsm8k" and the MATH subjects) and code
("mbpp" and the KodCode subsets). An evaluation set has the name of its unit (plus "humaneval").
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import time

L10 = ("en", "es", "fr", "de", "ru", "zh", "ja", "th", "sw", "bn")
NON_LATIN = ("ru", "zh", "ja", "th", "bn")
LATIN = ("en", "es", "fr", "de", "sw")
LANGUAGE_NAMES = {"en": "English", "es": "Spanish", "fr": "French", "de": "German", "ru": "Russian",
                  "zh": "Chinese", "ja": "Japanese", "th": "Thai", "sw": "Swahili", "bn": "Bengali"}
MGSM_UNITS = tuple(f"mgsm-{l}" for l in L10)
MATH_UNITS = ("gsm8k", "algebra", "prealgebra", "number_theory", "counting_and_probability", "geometry")
CODE_UNITS = ("mbpp", "kc-leetcode", "kc-algorithm", "kc-taco")
ALL_UNITS = MGSM_UNITS + MATH_UNITS + CODE_UNITS
GLOBAL = "gmgsm-"   # design v34: Global-MGSM languages (global_mgsm.py), never part of the lists above
READING, MORE_MATH = "belebele-", "gmath-"   # design v40 (v40_data.py)


def domain_of(unit):
    """"mgsm", "math" or "code" for a unit or an evaluation set name."""
    if unit in MGSM_UNITS or unit.startswith((GLOBAL, READING, MORE_MATH)):
        return "mgsm"
    if unit in MATH_UNITS:
        return "math"
    if unit in CODE_UNITS or unit == "humaneval":
        return "code"
    raise ValueError(f"unknown unit {unit}")


def language_of(unit):
    if domain_of(unit) != "mgsm":
        raise ValueError(f"{unit} is not an MGSM unit")
    return unit.split("-", 1)[1]


def length_group(unit):
    """Key of the per-unit token limits in the config: "mgsm", "gsm8k", "math" (MATH subjects) or "code"."""
    return "gsm8k" if unit == "gsm8k" else domain_of(unit)


def model_size(name):
    """Parameter count in billions read from a model name ("Qwen/Qwen3-30B-A3B" -> 30.0, "...-0.6B" -> 0.6)."""
    import re
    match = re.search(r"-E?(\d+(?:\.\d+)?)B(?:-|$)", name.split("/")[-1], re.IGNORECASE)
    if not match:
        raise ValueError(f"no size in model name {name}")
    return float(match.group(1))


def stable_seed(*parts):
    """Same rule as the English code (continual-pair-opd route_features.stable_seed): the first 8 hex digits of
    sha256(":".join(parts))."""
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def draw(names, size, seed, *tags, label="opdgrid"):
    """Seeded draw without replacement from the sorted names (English stage_data_campaign.draw with its own label).
    label "mlopd" / "mcopd" reproduces the splits of the two earlier studies."""
    left = sorted(names)
    if size > len(left):
        raise ValueError(f"{tags}: asked for {size}, only {len(left)}")
    return sorted(random.Random(stable_seed(seed, label, *tags)).sample(left, size))


def shuffled(names, seed, *tags, label="opdgrid"):
    left = sorted(names)
    random.Random(stable_seed(seed, label + "-order", *tags)).shuffle(left)
    return left


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_json(value):
    return sha256_bytes(canonical_json(value).encode())


def attempt_start(first, info):
    """Where the progress of this attempt began, written next to it: the time left of a resumed task cannot be read
    from all of its progress over the short time of this attempt."""
    if first is None or first.get("stage") != info.get("stage") or first.get("total") != info.get("total") \
            or info["done"] < first["done"]:
        return {k: info[k] for k in ("stage", "done", "total", "gpu_spent") if k in info} | {"time": time.time()}
    return first


def write_json(path, value):
    """Atomic write (tmp file + rename) so an interrupted task never leaves a half file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, sort_keys=False) + "\n")
    os.replace(tmp, path)
    return path


def read_json(path):
    return json.loads(Path(path).read_text())


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
