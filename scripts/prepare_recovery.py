"""Freeze disjoint E1/E3 question schedules without queuing a training run.

Only source IDs and hashes are exported. Reads the same pinned inputs and
splits as the shared multilingual experiment. Does not read any model scores.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mlopd.data import SOURCES, parse_parallel, parallel_pool, fetch
from opdgrid.data import Dataset
from opdgrid.grid import tag
from opdgrid.receipt import read_complete
from opdgrid.util import read_json, sha256_file, sha256_json, shuffled
from opdgrid.v22 import languages

BN = "mgsm-bn"
SEEDS = (581, 591, 601, 611, 621, 631, 641, 651)
STUDENT = "Qwen/Qwen3-1.7B"
TEACHER = "Qwen/Qwen3-30B-A3B"


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def raw_inputs(cache, download):
    paths = {}
    for key in ("gsm8k_train", "mgsm8kinstruct"):
        src = SOURCES[key]
        (name, digest), = src["files"].items()
        path = (fetch(key, name, cache) if download else
                Path(cache) / key / src["revision"][:12] / name)
        if sha256_file(path) != digest:
            raise ValueError(f"{key}: digest mismatch")
        paths[key] = path
    train = [json.loads(row) for row in paths["gsm8k_train"].read_text().splitlines() if row.strip()]
    problems, report = parse_parallel(paths["mgsm8kinstruct"].read_text().splitlines(), train)
    return problems, report, {k: sha256_file(p) for k, p in paths.items()}


def eligible(items, rejected, data):
    # Exclude both entire original pools, including unused and dev rows.
    # IDs differ between the English and multilingual datasets.
    blocked = set(data.mgsm["pool"])
    texts = set()
    for item in data.mc["units"]["gsm8k"]["pool"]:
        source = item.removeprefix("gsm8k:")
        if not source.startswith("train:") or source not in items:
            raise ValueError(f"unknown GSM8K source {item}")
        blocked.add(source)
        texts.add(norm(data.mc["items"][item]["question"]))
    for key in blocked:
        texts.add(norm(items[key]["english_question"]))
        texts.update(norm(q) for q in items[key]["questions"].values())
    for rows in data.mgsm["eval"].values():
        for row in rows:
            texts.update([norm(row["question"]), norm(row["english_question"])])
    texts.update(norm(r["question"]) for r in data.mc["eval"]["gsm8k"])
    candidates = []
    for key, row in sorted(items.items()):
        if key in blocked or not row["complete"] or row["gsm8k_index"] in rejected:
            continue
        en, bn = norm(row["english_question"]), norm(row["questions"]["bn"])
        if not en or not bn or en == bn or not any("\u0980" <= ch <= "\u09ff" and ch.isalpha() for ch in bn):
            continue
        if en in texts or bn in texts:
            continue
        texts.update((en, bn))
        candidates.append(key)
    return candidates


def schedules(pool, seeds):
    if len(set(pool)) != len(pool) or len(pool) < 25 * len(seeds):
        raise ValueError("need 25 distinct fresh sources per seed")
    remaining = sorted(pool)
    for seed in seeds:
        order = shuffled(remaining, seed, "recovery-bn-v1")[:25]
        remaining = sorted(set(remaining) - set(order))
        five = [q for epoch in range(5) for q in shuffled(order[:5], seed, "five", epoch)]
        yield seed, {"e1_sft": order, "e1_opd": order, "e3_one": [order[0]] * 25, "e3_five": five}


def blind_key():
    """Provisional allocation. Privately re-key and shuffle before showing any responses."""
    problems = [x for b in ("mgsm", "msvamp")
                for x in shuffled([f"{b}:{i}" for i in range(100)], 581, "blind", b)[:30]]
    seeds = shuffled(SEEDS, 581, "rater-seeds")
    rows = [{"source": q, "seed": seeds[k % 8], "sample": (k + k // 8) % 4, "arm": arm}
            for k, q in enumerate(shuffled(problems, 581, "blind-order"))
            for arm in ("rl", "e1_sft", "e1_opd")]
    for attempt in range(200):
        order = [rows[i] for i in shuffled(range(len(rows)), 581, "mask", attempt)]
        if all(a["source"] != b["source"] for a, b in zip(order, order[1:])):
            return [dict(row, blind_id=f"B{i:03}") for i, row in enumerate(order, 1)]
    raise ValueError("no blinded permutation")


def verify_parents(design, runs):
    """Verify adapter bytes and the RLVR handoff chain, without loading weights."""
    design["parents_verified"] = False
    for key, info in design["seed_plans"].items():
        base = Path(runs) / "grid"
        ref = f"handoff/{tag(STUDENT)}/s{key}"
        parent = f"v22/rl/{tag(STUDENT)}/s{key}"
        if info["reference"] != ref or info["parent"] != parent:
            raise ValueError("unexpected parent ID")
        start, end = [read_complete(base / name, name) for name in (ref, parent)]
        if not start or not end:
            raise ValueError(f"missing checkpoint for seed {key}")
        for name, record in [(ref, start), (parent, end)]:
            if (record.get("skipped") or not record.get("final_policy_hash")
                    or sha256_file(base / name / "adapter.pt") != record["adapter_sha256"]):
                raise ValueError(f"unverified adapter {name}")
        train = read_json(base / parent / "plan.json")
        if (sha256_json(train) != end["plan_hash"] or train["student"] != STUDENT
                or train["seed"] != int(key) or train["kind"] != "rl"
                or train["start"]["task"] != ref or train["start"]["sha256"] != start["adapter_sha256"]
                or end["start_policy_hash"] != start["final_policy_hash"]):
            raise ValueError("parent does not match SFT checkpoint")
        info.update(reference_hash=start["adapter_sha256"], parent_hash=end["adapter_sha256"])
    design["parents_verified"] = True


def plan(cache, download=False):
    grid = read_json(ROOT / "configs/grid.json")
    v = read_json(ROOT / "configs/v22.json")["v22"]
    if (tuple(v["seeds"]) != SEEDS or v["students"] != [STUDENT] or len(languages(v)) != 8
            or v["eval"]["language_limit"] != 200 or grid["eval"]["samples"] != 4
            or grid["lengths"]["eval"]["mgsm"] != 768 or grid["grid"]["handoff_teacher"] != TEACHER):
        raise ValueError("shared model, teacher or evaluation design changed")
    paths = [ROOT / grid["paths"][name] for name in ("mgsm_data", "mathcode_data")]
    data = Dataset.load(*paths, splits=grid["splits"])
    if not data.mgsm or not data.mc:
        raise ValueError("processed data are required")
    items, report, pinned = raw_inputs(cache, download)
    if (parallel_pool(items)[0] != data.mgsm["pool"] or
            any(items[k] != data.mgsm["items"][k] for k in data.mgsm["pool"])):
        raise ValueError("processed multilingual pool differs from pinned sources")
    available = eligible(items, set(report["english_question_mismatch"]), data)
    eval_hashes = {}
    for lang in languages(v):
        rows = data.eval_problems(lang, 200)
        expected = {f"{b}:{i}" for b in ("mgsm", "msvamp") for i in range(100)}
        if len(rows) != 200 or set(r["id"] for r in rows) != expected:
            raise ValueError(f"evaluation IDs changed for {lang}")
        eval_hashes[lang] = sha256_json(rows)
    arms = {}
    for seed, order in schedules(available, SEEDS):
        end = f"{tag(STUDENT)}/s{seed}"
        arms[str(seed)] = {
            "parent": f"v22/rl/{end}", "reference": f"handoff/{end}",
            "eval_prefixes": {"sft": f"v22/start/{end}", "rl": f"v22/rl/{end}/eval"},
            "orders": order,
            "items_sha256": sha256_json([items[q] for q in order["e1_sft"]]),
        }
    used = {q for arm in arms.values() for q in arm["orders"]["e1_sft"]}
    probe = shuffled(sorted(set(available) - used), 581, "probe")
    if len(probe) < 96:
        raise ValueError("insufficient independent probe items")
    return {
        "rating_allocation": blind_key(),
        "probes": {"update": probe[:32], "validation": probe[32:96]},
        "status": "design_only", "parents_verified": False,
        "student": STUDENT, "teacher": TEACHER, "primary": BN,
        "seed_plans": arms, "eligible_sources": len(available),
        "sources": pinned, "processed": {str(p.relative_to(ROOT)): sha256_file(p) for p in paths},
        "config": {key: sha256_file(ROOT / f"configs/{key}.json") for key in ("grid", "v22")},
        "evaluation": {"items_sha256": eval_hashes, "samples": 4, "max_tokens": 768,
                       "thinking": False, "temperature": 1, "seed": grid["eval"]["eval_seed"]},
        "training": {"fresh_candidates_per_visit": 4, "student_rollout_cap": grid["lengths"]["rollout"],
                     "teacher_target_cap": grid["lengths"]["targets"]["mgsm"],
                     "sft": "mean_token_ce_per_verified_solution_then_mean, skip_empty_without_replacement",
                     "opd": "rkl_sample", "optimizer": "fresh", "lr": grid["train"]["lr"],
                     "clip": grid["train"]["clip"], "lora": grid["runtime"]["lora"],
                     "save_every_updates": 5, "save_final": True},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="fetch two pinned public sources if absent")
    parser.add_argument("--runs", type=Path, help="also check the original adapters under runs-grid")
    args = parser.parse_args()
    design = plan(args.cache, args.download)
    if args.runs:
        verify_parents(design, args.runs)
    print(json.dumps(design, indent=2, sort_keys=True))
