"""Data parsing (no pyarrow), pools, splits and the committed processed.json."""
import json
from pathlib import Path

from mcopd import data
from mcopd.util import T10, stable_seed

ROOT = Path(__file__).resolve().parents[1]


def test_stable_seed_matches_english_rule():
    import hashlib
    assert stable_seed(87, "x", 3) == int(hashlib.sha256(b"87:x:3").hexdigest()[:8], 16)


def test_item_parsers():
    g = data.gsm8k_item({"question": " Q ", "answer": "3 + 4 = <<3+4=7>>7\n#### 1,007"}, "train", 5)
    assert g["id"] == "gsm8k:train:5" and g["gold"] == "1007" and "<<" not in g["solution"]
    m = data.math_item({"problem": "P", "solution": "So $\\boxed{\\frac{1}{2}}$.", "level": "Level 2"}, "algebra",
                       "test", 3)
    assert m["gold"] == "\\frac{1}{2}" and m["id"] == "algebra:test:3"
    assert data.math_item({"problem": "P", "solution": "no box"}, "algebra", "train", 1) is None
    b = data.mbpp_item({"task_id": 11, "text": "Do it.", "code": "def f():\r\n\treturn 1",
                        "test_list": ["assert f() == 1", "assert f() != 2"], "test_setup_code": ""})
    assert b["shown_test"] == "assert f() == 1" and "\r" not in b["solution"] and b["tests"]["kind"] == "assert"
    h = data.humaneval_item({"task_id": "HumanEval/7", "prompt": "from typing import List\n\n\ndef f(x: List[int]):\n",
                             "canonical_solution": "    return x\n", "test": "def check(c):\n    pass\n", "entry_point": "f"})
    assert h["id"] == "humaneval:7" and h["tests"]["imports"] == "from typing import List"
    k = data.kodcode_item({"question_id": "Leetcode_1_I", "question": "Q", "solution": "def g(): pass",
                           "test": "def test_g():\n    assert g() is None\n",
                           "test_info": [{"function_declaration": "def g():", "function_name": "g"}]}, "kc-leetcode")
    assert k["tests"]["test"].startswith("from solution import *") and k["signature"] == "def g():"
    assert data.kodcode_test_file("from solution import g\n") == "from solution import g\n"


def test_third_party_imports_are_detected():
    item = {"solution": "import numpy as np\nimport os, re\nfrom collections import Counter\n",
            "tests": {"test": "import pytest\nfrom solution import f\n# from the docs\nfrom pandas.core import x\n"}}
    assert data.third_party_imports(item) == ["numpy", "pandas"]


def test_english_pool_rule():
    ids = [f"train:{i}" for i in range(3000)]
    pool = data.english_pool(ids)
    assert len(pool) == 1024 and pool == sorted(pool) and pool == data.english_pool(list(reversed(ids)))
    small = data.unit_pool([f"a:{i}" for i in range(50)], "a", size=100)
    assert len(small) == 50 and len(data.unit_pool([f"a:{i}" for i in range(500)], "a", size=100)) == 100


def test_splits_deterministic_disjoint_per_unit(tmp_path):
    from conftest import make_dataset
    make_dataset(tmp_path / "p.json", pool=60)
    ds = data.Dataset.load(tmp_path / "p.json")
    sizes = {"S0": 10, "F": 12, "U": 8}
    for unit in ds.units():
        a = ds.splits(1, unit, split_seed=9, sizes=sizes)
        assert a == ds.splits(1, unit, split_seed=9, sizes=sizes)
        b = ds.splits(2, unit, split_seed=9, sizes=sizes)
        assert a["S0"] == b["S0"] and a["F"] != b["F"]
        assert not (set(a["S0"]) & set(a["F"])) and not (set(a["F"]) & set(a["U"])) and not (set(a["S0"]) & set(a["U"]))
        assert all(ds.problem(x)["unit"] == unit for x in a["F"])
    assert ds.splits(1, "gsm8k", split_seed=9, sizes=sizes)["F"] != ds.splits(1, "algebra", split_seed=9, sizes=sizes)["F"]


def test_hf_endpoint_is_respected(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
    assert data.source_url("mbpp", "full/test-00000-of-00001.parquet").startswith(
        "https://hf-mirror.com/datasets/google-research-datasets/mbpp/resolve/4bb6404f")


def test_processed_data_matches_design():
    """The committed data/processed/processed.json: ten units, pools large enough for S0 + F + U, evaluation sets of
    design §2.1, the manifest hash, and no overlap between a KodCode pool and its evaluation set."""
    import hashlib
    processed = json.loads((ROOT / "data/processed/processed.json").read_text())
    manifest = json.loads((ROOT / "data/processed/manifest.json").read_text())
    assert hashlib.sha256((ROOT / "data/processed/processed.json").read_bytes()).hexdigest() == manifest["processed_sha256"]
    assert list(processed["units"]) == list(T10)
    cfg = json.loads((ROOT / "configs/default.json").read_text())["splits"]
    for unit, spec in processed["units"].items():
        assert len(spec["pool"]) >= cfg["S0"] + cfg["F"] + cfg["U"], unit
        assert all(processed["items"][x]["unit"] == unit for x in spec["pool"])
    ev = {k: len(v) for k, v in processed["eval"].items()}
    assert ev["gsm8k"] == 500 and ev["algebra"] == 500 and ev["counting_and_probability"] == 474
    assert ev["geometry"] == 479 and ev["mbpp"] == 500 and ev["kc-leetcode"] == 250 and ev["humaneval"] >= 160
    assert len(processed["units"]["gsm8k"]["pool"]) == 1024 and len(processed["units"]["mbpp"]["pool"]) == 474
    for unit in ("kc-leetcode", "kc-algorithm", "kc-taco"):
        assert not set(processed["units"][unit]["pool"]) & {r["id"] for r in processed["eval"][unit]}
    dropped = {d["id"] for d in manifest["reference_failures"]}
    stored = set(processed["items"]) | {r["id"] for v in processed["eval"].values() for r in v}
    assert not dropped & stored
