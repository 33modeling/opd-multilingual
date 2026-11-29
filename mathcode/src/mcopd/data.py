"""Data (design §2.1): pinned downloads, unit pools, per-seed splits, evaluation sets E_t, manifest.

Sources (Hugging Face dataset revisions pinned; the sha256 of every parquet file is checked after download and
written to the manifest; parquet needs pyarrow, which only `data build` imports):
  gsm8k        openai/gsm8k @ 740312ad, main/{train,test}. Gold = the number after "####".
  MATH         EleutherAI/hendrycks_math @ 21a56338, <subject>/{train,test} for algebra, prealgebra,
               number_theory, counting_and_probability, geometry. Gold = the content of the last \\boxed{} of the
               reference solution (the dataset has no separate answer field).
  mbpp         google-research-datasets/mbpp @ 4bb6404f, full/{train,validation,prompt,test}.
  humaneval    openai/openai_humaneval @ 7dce6050 (evaluation only).
  KodCode      KodCode/KodCode-Light-RL-10K @ dcf78a8b, data/train; subsets Leetcode, Algorithm, Taco.

Pools and evaluation sets (ids are "<unit>:<source id>"):
  gsm8k        pool = the English record's STAGE-TRANSITION pool (1024 train rows drawn with pool_seed 20261102);
               E = test rows 0..499.
  MATH subject pool = every train row of the subject (a seeded draw of pool_size when larger); E = test rows
               0..499 (all of them for counting_and_probability 474 and geometry 479).
  mbpp         pool = full train + validation + prompt (474); E = full test (500).
  kc-<subset>  E = 250 rows of the subset drawn with pool_seed ("kc-eval"); pool = the other rows of the subset.
  humaneval    E = all 164 problems (recorded next to mbpp and in the cross-domain evaluation G-x).
Code items whose reference solution does not pass our executor (codeexec.py) are dropped before the draws; MATH
items without a \\boxed{} in the solution are dropped. The manifest lists every dropped id with the reason.

Splits (per unit; design §2.1): S0 (128, drawn once with split_seed and shared by every seed), then F (64) and U
(128) drawn per seed from the rest of the unit pool. The three never overlap. Draw rule: util.draw (stable_seed).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import re
import urllib.request

from .util import EVAL_SETS, MATH_UNITS, T10, domain_of, draw, now, read_json, sha256_file, \
    sha256_json, stable_seed, write_json

HF_DEFAULT = "https://huggingface.co"
MATH_SUBJECTS = MATH_UNITS[1:]
KC_SUBSETS = {"kc-leetcode": "Leetcode", "kc-algorithm": "Algorithm", "kc-taco": "Taco"}
SOURCES = {
    "gsm8k": {"repo": "openai/gsm8k", "revision": "740312add88f781978c0658806c59bc2815b9866", "license": "MIT",
              "files": {"main/train-00000-of-00001.parquet": "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
                        "main/test-00000-of-00001.parquet": "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"}},
    "math": {"repo": "EleutherAI/hendrycks_math", "revision": "21a5633873b6a120296cce3e2df9d5550074f4a3", "license": "MIT",
             "files": {
                 "algebra/train-00000-of-00001.parquet": "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f",
                 "algebra/test-00000-of-00001.parquet": "0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5",
                 "prealgebra/train-00000-of-00001.parquet": "765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc",
                 "prealgebra/test-00000-of-00001.parquet": "301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc",
                 "number_theory/train-00000-of-00001.parquet": "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4",
                 "number_theory/test-00000-of-00001.parquet": "ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9",
                 "counting_and_probability/train-00000-of-00001.parquet": "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31",
                 "counting_and_probability/test-00000-of-00001.parquet": "c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966",
                 "geometry/train-00000-of-00001.parquet": "9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f",
                 "geometry/test-00000-of-00001.parquet": "98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a"}},
    "mbpp": {"repo": "google-research-datasets/mbpp", "revision": "4bb6404fdc6cacfda99d4ac4205087b89d32030c",
             "license": "CC-BY-4.0",
             "files": {"full/train-00000-of-00001.parquet": "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae",
                       "full/validation-00000-of-00001.parquet": "3f0ec060987432d99fe8fb409d31e6c67445b208a01741c5583517c80a10fe80",
                       "full/prompt-00000-of-00001.parquet": "a053e4bb85ceb77430ae80592addb4ca4dc6ba087592f9e04537800ee88b7431",
                       "full/test-00000-of-00001.parquet": "566fd53060ffba5766dace1d1e2f4c38906781526de222b0dfbdbc325b696c77"}},
    "humaneval": {"repo": "openai/openai_humaneval", "revision": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
                  "license": "MIT",
                  "files": {"openai_humaneval/test-00000-of-00001.parquet": "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6"}},
    "kodcode": {"repo": "KodCode/KodCode-Light-RL-10K", "revision": "dcf78a8bbba9a613b596ce993c4921a38687dfcc",
                "license": "CC-BY-NC-4.0",
                "files": {"data/train-00000-of-00001.parquet": "cd777b078dd700d7e87c2f42ae2cb1d28de91625da92066fffda219eb9193c93"}},
}
ENGLISH_POOL_SEED, ENGLISH_POOL_SIZE = 20261102, 1024
EVAL_LIMIT, KC_EVAL = 500, 250


# ---------------------------------------------------------------- download

def source_url(source, filename):
    spec = SOURCES[source]
    endpoint = os.environ.get("HF_ENDPOINT", HF_DEFAULT).rstrip("/")
    return f"{endpoint}/datasets/{spec['repo']}/resolve/{spec['revision']}/{filename}"


def fetch(source, filename, cache):
    """Download one pinned file into cache/<source>/<revision[:12]>/<filename> and check its sha256."""
    spec = SOURCES[source]
    path = Path(cache) / source / spec["revision"][:12] / filename
    expected = spec["files"][filename]
    if path.exists() and sha256_file(path) == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = source_url(source, filename)
    tmp = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "mcopd-data/0.1"})
    with urllib.request.urlopen(request, timeout=600) as response, open(tmp, "wb") as handle:
        while block := response.read(1 << 20):
            handle.write(block)
    digest = sha256_file(tmp)
    if digest != expected:
        tmp.unlink()
        raise ValueError(f"{url}: sha256 {digest} differs from the pinned {expected}")
    os.replace(tmp, path)
    return path


def fetch_all(cache):
    return {source: {name: fetch(source, name, cache) for name in spec["files"]} for source, spec in SOURCES.items()}


def read_parquet(path):
    import pyarrow.parquet as pq  # only `data build` needs pyarrow
    return pq.read_table(path).to_pylist()


# ---------------------------------------------------------------- parsing (pure functions, tested without pyarrow)

CALC_RE = re.compile(r"<<[^<>]*>>")


def gsm8k_gold(answer):
    from .scoring import canonical_number, parse_gold
    return canonical_number(parse_gold(answer.rsplit("####", 1)[1].strip()))


def gsm8k_item(row, split, index):
    solution = CALC_RE.sub("", row["answer"]).strip()
    return {"id": f"gsm8k:{split}:{index}", "unit": "gsm8k", "domain": "math", "question": row["question"].strip(),
            "gold": gsm8k_gold(row["answer"]), "solution": solution}


def math_item(row, subject, split, index):
    """None when the solution has no \\boxed{} (no gold)."""
    from .scoring import last_boxed
    gold = last_boxed(row["solution"])
    if gold is None or not gold.strip():
        return None
    return {"id": f"{subject}:{split}:{index}", "unit": subject, "domain": "math", "question": row["problem"].strip(),
            "gold": gold.strip(), "solution": row["solution"].strip(), "level": row.get("level")}


def _listish(value):
    if isinstance(value, str):
        import ast
        return list(ast.literal_eval(value))
    return list(value or [])


def mbpp_item(row):
    asserts = [t.strip() for t in _listish(row["test_list"])]
    return {"id": f"mbpp:{row['task_id']}", "unit": "mbpp", "domain": "code", "task": row["text"].strip(),
            "shown_test": asserts[0], "solution": row["code"].replace("\r\n", "\n").strip(),
            "tests": {"kind": "assert", "setup": (row.get("test_setup_code") or "").replace("\r\n", "\n").strip(),
                      "asserts": asserts}}


def prompt_imports(prompt):
    """Top-level import lines of a HumanEval prompt (put in front of the candidate code, which may leave them out)."""
    return "\n".join(l for l in prompt.splitlines() if re.match(r"(import |from \S+ import )", l))


def humaneval_item(row):
    number = row["task_id"].split("/")[1]
    return {"id": f"humaneval:{number}", "unit": "humaneval", "domain": "code", "task": row["prompt"].rstrip(),
            "task_is_code": True, "solution": (row["prompt"] + row["canonical_solution"]).rstrip(),
            "entry_point": row["entry_point"],
            "tests": {"kind": "humaneval", "imports": prompt_imports(row["prompt"]), "test": row["test"],
                      "entry_point": row["entry_point"]}}


def kodcode_test_file(test):
    """KodCode test files import the candidate with `from solution import f`; about a quarter of them call the
    function without that line (the candidate is expected in the namespace), so `from solution import *` is put in
    front of those."""
    if re.search(r"^\s*(from solution import|import solution)", test, re.M):
        return test
    return "from solution import *\n\n" + test


def kodcode_item(row, unit):
    info = row["test_info"][0] if row.get("test_info") else {}
    return {"id": f"{unit}:{row['question_id']}", "unit": unit, "domain": "code", "task": row["question"].strip(),
            "signature": (info.get("function_declaration") or "").strip(), "entry_point": info.get("function_name"),
            "solution": row["solution"].strip(), "tests": {"kind": "pytest", "test": kodcode_test_file(row["test"])}}


def english_pool(train_ids, seed=ENGLISH_POOL_SEED, size=ENGLISH_POOL_SIZE):
    """English record stage_data_campaign.draw_pool, unchanged (ids "train:i")."""
    return sorted(random.Random(stable_seed(seed, "stage-data-pool")).sample(sorted(train_ids), size))


def unit_pool(ids, unit, size=ENGLISH_POOL_SIZE, seed=ENGLISH_POOL_SEED):
    ids = sorted(ids)
    return ids if len(ids) <= size else draw(ids, size, seed, "pool", unit)


ALLOWED_MODULES = {"solution", "pytest"}


def third_party_imports(item):
    """Top-level modules imported by a code item's reference solution or tests that are not in the standard library
    (such items are dropped, so that the data does not depend on what the executing interpreter has installed)."""
    import sys
    text = item["solution"] + "\n" + item["tests"].get("test", "") + "\n" + item["tests"].get("setup", "")
    names = set(re.findall(r"^\s*from\s+([A-Za-z_]\w*)[\w.]*\s+import\b", text, re.M))
    names |= set(re.findall(r"^\s*import\s+([A-Za-z_]\w*)(?:[\w.]*)\s*(?:,|as\b|$)", text, re.M))
    return sorted(n for n in names if n not in sys.stdlib_module_names and n not in ALLOWED_MODULES)


def check_references(items, executor):
    """Run every code item's reference solution; returns {id: result}."""
    code = [x for x in items if x["domain"] == "code"]
    results = executor.run_many([(x["solution"], x["tests"]) for x in code])
    return {x["id"]: r for x, r in zip(code, results)}


# ---------------------------------------------------------------- build

def parse_all(files):
    """{"gsm8k": {"train": [...], "test": [...]}, subject: {...}, "mbpp": {...}, "humaneval": [...], "kodcode": [...]}."""
    out = {}
    g = {split: read_parquet(files["gsm8k"][f"main/{split}-00000-of-00001.parquet"]) for split in ("train", "test")}
    out["gsm8k"] = {split: [gsm8k_item(r, split, k) for k, r in enumerate(rows)] for split, rows in g.items()}
    dropped = []
    for subject in MATH_SUBJECTS:
        out[subject] = {}
        for split in ("train", "test"):
            rows = read_parquet(files["math"][f"{subject}/{split}-00000-of-00001.parquet"])
            items = []
            for k, r in enumerate(rows):
                item = math_item(r, subject, split, k)
                if item is None:
                    dropped.append({"id": f"{subject}:{split}:{k}", "reason": "no \\boxed{} in the solution"})
                else:
                    items.append(item)
            out[subject][split] = items
    out["mbpp"] = {split: [mbpp_item(r) for r in read_parquet(files["mbpp"][f"full/{split}-00000-of-00001.parquet"])]
                   for split in ("train", "validation", "prompt", "test")}
    out["humaneval"] = [humaneval_item(r) for r in
                        read_parquet(files["humaneval"]["openai_humaneval/test-00000-of-00001.parquet"])]
    kc = read_parquet(files["kodcode"]["data/train-00000-of-00001.parquet"])
    out["kodcode"] = {unit: [kodcode_item(r, unit) for r in kc if r["subset"] == subset]
                      for unit, subset in KC_SUBSETS.items()}
    return out, dropped


def assemble(parsed, *, reference_results, pool_size=ENGLISH_POOL_SIZE, pool_seed=ENGLISH_POOL_SEED):
    """From parsed items and the reference-solution results to (processed, report)."""
    failed = {i for i, r in reference_results.items() if not r["passed"]}
    keep = lambda items: [x for x in items if x["id"] not in failed]  # noqa: E731
    units, items, evaluation = {}, {}, {}
    gsm_train = {x["id"].split(":", 1)[1]: x for x in parsed["gsm8k"]["train"]}
    pool = ["gsm8k:" + x for x in english_pool(gsm_train, pool_seed, ENGLISH_POOL_SIZE)]
    units["gsm8k"] = pool
    items.update({x: gsm_train[x.split(":", 1)[1]] for x in pool})
    evaluation["gsm8k"] = parsed["gsm8k"]["test"][:EVAL_LIMIT]
    for subject in MATH_SUBJECTS:
        train = {x["id"]: x for x in parsed[subject]["train"]}
        units[subject] = unit_pool(train, subject, pool_size, pool_seed)
        items.update({x: train[x] for x in units[subject]})
        evaluation[subject] = [x for x in parsed[subject]["test"] if int(x["id"].rsplit(":", 1)[1]) < EVAL_LIMIT]
    mbpp_pool = keep(parsed["mbpp"]["train"] + parsed["mbpp"]["validation"] + parsed["mbpp"]["prompt"])
    units["mbpp"] = sorted(x["id"] for x in mbpp_pool)
    items.update({x["id"]: x for x in mbpp_pool})
    evaluation["mbpp"] = keep(parsed["mbpp"]["test"])
    for unit in KC_SUBSETS:
        rows = {x["id"]: x for x in keep(parsed["kodcode"][unit])}
        e = draw(rows, KC_EVAL, pool_seed, "kc-eval", unit)
        evaluation[unit] = [rows[x] for x in e]
        units[unit] = unit_pool(sorted(set(rows) - set(e)), unit, pool_size, pool_seed)
        items.update({x: rows[x] for x in units[unit]})
    evaluation["humaneval"] = keep(parsed["humaneval"])
    for name, rows in evaluation.items():
        evaluation[name] = [{**x, "set": name} for x in rows]
    processed = {"units": {u: {"domain": domain_of(u), "pool": units[u]} for u in T10}, "items": items,
                 "eval": {s: evaluation[s] for s in EVAL_SETS}}
    report = {"pool": {u: len(units[u]) for u in T10}, "eval": {s: len(evaluation[s]) for s in EVAL_SETS},
              "reference_failures": sorted([{"id": i, "status": reference_results[i]["status"],
                                             "detail": reference_results[i]["detail"]} for i in failed],
                                           key=lambda d: d["id"])}
    by_unit = {}
    for d in report["reference_failures"]:
        by_unit[d["id"].split(":", 1)[0]] = by_unit.get(d["id"].split(":", 1)[0], 0) + 1
    report["reference_failures_per_unit"] = by_unit
    report["reference_checked"] = len(reference_results)
    return processed, report


def build(cache, out, *, pool_size=ENGLISH_POOL_SIZE, executor_settings=None, log=print):
    """Download (or reuse) the pinned files, check every code reference solution with the executor, and write
    out/processed.json plus out/manifest.json."""
    from .codeexec import Executor
    files = fetch_all(cache)
    parsed, math_dropped = parse_all(files)
    executor = Executor(executor_settings)
    code_items = [x for u in ("mbpp",) for s in parsed["mbpp"].values() for x in s] + parsed["humaneval"] \
        + [x for rows in parsed["kodcode"].values() for x in rows]
    results = {}
    for x in code_items:
        modules = third_party_imports(x)
        if modules:
            results[x["id"]] = {"passed": 0, "status": "non_stdlib_import", "detail": ", ".join(modules)}
    runnable = [x for x in code_items if x["id"] not in results]
    log(f"checking {len(runnable)} reference solutions ({executor.describe(public=True)}); "
        f"{len(results)} items import modules outside the standard library")
    results.update(check_references(runnable, executor))
    processed, report = assemble(parsed, reference_results=results, pool_size=pool_size)
    report["math_dropped"] = math_dropped
    out = Path(out)
    write_json(out / "processed.json", processed)
    manifest = {"created": now(), "hf_endpoint": os.environ.get("HF_ENDPOINT", HF_DEFAULT),
                "sources": {s: {"repo": spec["repo"], "revision": spec["revision"], "license": spec["license"],
                                "files": {n: {"sha256": sha256_file(p), "bytes": Path(p).stat().st_size}
                                          for n, p in files[s].items()}}
                            for s, spec in SOURCES.items()},
                "executor": executor.describe(public=True), **report,
                "processed_sha256": sha256_file(out / "processed.json"),
                "processed_content_sha256": sha256_json(processed)}
    write_json(out / "manifest.json", manifest)
    return processed, manifest


# ---------------------------------------------------------------- experiment-side access

class Dataset:
    """Read-only view of processed.json (real data or a test fixture with the same schema)."""

    def __init__(self, processed, *, path=None):
        self.raw = processed
        self.path = path
        self.items = processed["items"]
        self.eval = processed["eval"]
        self.pools = {u: list(v["pool"]) for u, v in processed["units"].items()}
        self.sha256 = sha256_json(processed)

    @classmethod
    def load(cls, path):
        return cls(read_json(path), path=str(path))

    def units(self):
        return [u for u in T10 if self.pools.get(u)]

    def problem(self, item_id, unit=None):
        item = self.items[item_id]
        if unit is not None and item["unit"] != unit:
            raise ValueError(f"{item_id} belongs to {item['unit']}, not {unit}")
        return {**item, "set": None}

    def problems(self, ids, unit=None):
        return [self.problem(x, unit) for x in ids]

    def eval_problems(self, name, limit=None):
        rows = [dict(r) for r in self.eval[name]]
        return rows[:limit] if limit else rows

    def eval_lookup(self, name, item_id):
        for r in self.eval[name]:
            if r["id"] == item_id:
                return dict(r)
        raise KeyError(item_id)

    def splits(self, seed, unit, *, split_seed, sizes):
        """sizes: {"S0": 128, "F": 64, "U": 128}. S0 is shared (split_seed); F and U depend on seed."""
        pool = self.pools[unit]
        s0 = draw(pool, sizes["S0"], split_seed, "S0", unit)
        rest = sorted(set(pool) - set(s0))
        f = draw(rest, sizes["F"], seed, "F", unit)
        u = draw(sorted(set(rest) - set(f)), sizes["U"], seed, "U", unit)
        return {"S0": s0, "F": f, "U": u}
