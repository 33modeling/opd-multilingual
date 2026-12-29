"""Audit v18 checkpoints, replay gates and export disjoint training and evaluation ledgers."""

import argparse
import csv
import hashlib
import math
import re
import subprocess
from pathlib import Path

import torch

from . import train, v18
from . import v18_lid as lid
from . import v18_teacher as teach
from .data import Dataset
from .records import read_rows
from .tasks import langid, score_responses
from .tasks.mgsm_scoring_v2 import score
from .util import L10, read_json, read_jsonl, sha256_file, sha256_json, write_json


def check(ok, where):
    if not ok:
        raise ValueError(f"v18 audit failed: {where}")


def verify_policy(path, expected, plan_hash=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    sha = hashlib.sha256()
    for name, tensor in sorted(state["adapter"].items()):
        sha.update(name.encode())
        sha.update(tensor.detach().float().contiguous().numpy().tobytes())
    check(
        sha.hexdigest() == state["policy_hash"] == expected
        and (plan_hash is None or state["plan_hash"] == plan_hash),
        f"{path} policy",
    )


def points(done, settings, folder):
    end, every = settings["updates"], settings["every"]
    check(0 < every <= 25 and done["updates"] == end and done["snapshot_every"] == every, folder)
    expected = set(range(every, end + 1, every))
    check(set(done["update_snapshots"]) == {str(i) for i in expected}, f"{folder} snapshot coverage")
    result = {}
    for k in sorted(expected):
        saved = done["update_snapshots"][str(k)]
        check(
            saved["step"] == k and sha256_file(folder / f"adapter@u{k}.pt") == saved["adapter_sha256"],
            f"{folder} checkpoint {k}",
        )
        verify_policy(folder / f"adapter@u{k}.pt", saved["policy_hash"], done["plan_hash"])
        result[k] = saved["policy_hash"]
    check(
        sha256_file(folder / "adapter.pt") == done["adapter_sha256"]
        and result.get(end, done["final_policy_hash"]) == done["final_policy_hash"],
        f"{folder} final",
    )
    verify_policy(folder / "adapter.pt", done["final_policy_hash"], done["plan_hash"])
    result[end] = done["final_policy_hash"]
    return result


def verify_scores(rows, problems, identifier):
    expected = score_responses(
        [r["text"] for r in rows], problems, truncated=[r["truncated"] for r in rows], identifier=identifier
    )
    for r, sc in zip(rows, expected, strict=True):
        check(all(r[k] == sc[k] for k in ("r", "strict", "language_match", "lenient")), "score replay")


def evaluation(folder, step, policy, m, problems, identifier):
    settings = m["settings"]
    info = read_json(folder / f"heldout-{step}.json")
    raw = folder / f"heldout-{step}.rows.jsonl.gz"
    check(
        info["sha256"] == sha256_file(raw)
        and info["policy"] == policy
        and info["step"] == step
        and info["eval_seed"] == settings["eval_seed"]
        and info["sample_count"] == settings["samples"]
        and info["eval_cap"] == settings["eval_cap"]
        and info["panel"] == m["heldout"] == sha256_json(problems)
        and info["seconds"] > 0,
        raw,
    )
    rows = read_rows(raw)
    panel = [(p, j) for p in problems for j in range(settings["samples"])]
    check(
        [(r["unit"], r["set"], r["id"], r["sample"]) for r in rows]
        == [(p["unit"], p["set"], p["id"], j) for p, j in panel],
        f"{raw} panel",
    )
    verify_scores(rows, [p for p, _ in panel], identifier)
    for r, (problem, _) in zip(rows, panel, strict=True):
        v2 = score(r["text"], problem["gold"], truncated=r["truncated"])
        check((r["strict_v2"], r["lenient_v2"]) == (v2["strict"], v2["lenient_norm"]), f"{raw} v2")
        r["whole"] = int(lid.whole(identifier, r["text"])[0] == r["unit"][5:])
        r["joint"] = int(r["strict"] and r["language_match"] and not r["truncated"])
        r["joint_whole"] = int(r["strict"] and r["whole"] and not r["truncated"])
    return rows, info


METRICS = (
    "strict",
    "lenient",
    "strict_v2",
    "lenient_v2",
    "language_match",
    "joint",
    "whole",
    "joint_whole",
    "truncated",
    "tokens",
)


def summarize(rows):
    return dict(n=len(rows), **{k: sum(r[k] for r in rows) / len(rows) for k in METRICS})


def verify_update(folder, plan, step, row, data, identifier):
    arm = plan["arm"]
    spec = plan["steps"][step]
    source = folder / "rollouts" / (spec["item"].replace("/", "_") + ".json")
    raw = read_json(source)
    samples = raw["samples"]
    check(
        raw["plan_hash"] == sha256_json(plan)
        and row["step"] == step
        and row["arm"] == arm
        and all(raw[k] == spec[k] == row[k] for k in ("unit", "item"))
        and row["responses"] == len(samples) == 4,
        source,
    )
    verify_scores(
        [dict(s["score"], text=s["text"], truncated=s["truncated"]) for s in samples],
        [data.problem(spec["item"], spec["unit"])] * 4,
        identifier,
    )
    check(
        row["strict_rewards"] == [s["score"]["strict"] for s in samples]
        and row["language_ok"] == [s["score"]["language_match"] for s in samples]
        and row["r"] == [s["score"]["r"] for s in samples]
        and row["response_tokens"] == [len(s["response_ids"]) for s in samples]
        and row["truncated"] == [s["truncated"] for s in samples]
        and row["reward_mean"] == sum(row["rewards"]) / 4
        and row["seconds"] > 0
        and all(math.isfinite(row[k]) for k in ("seconds", "gradient_norm", "loss")),
        f"{source} rewards",
    )
    if arm in v18.ARMS:
        rewards, _, _, advantage = v18.signals(samples, arm, plan["seed"], spec)
    else:
        pure = arm in ("opd", "opd-project")
        rewards = row["strict_rewards"]
        advantage = torch.zeros(4) if pure else train.grpo_advantages(rewards)
        check(row["strict_in_objective"] == (not pure), f"{source} objective")
    check(
        row["rewards"] == rewards
        and row["advantages"] == advantage.tolist()
        and row["zero_advantage"] == int(not advantage.any()),
        f"{source} advantages",
    )
    chosen = []
    if arm in teach.DECISIONS:
        chosen, values = lid.classify(
            arm, samples, spec["unit"][5:], spec.get("reference"), identifier, plan["lid_model"]
        )
        check(
            values == row["decision_scores"]
            and row["reference"] == spec.get("reference")
            and 0 <= row["decision_ms"] <= row["lid_replay_ms"],
            f"{source} decision",
        )
    elif arm in teach.ARMS:
        chosen = teach.select(arm, row["r"], plan["seed"], spec, spec.get("calls"))
    if arm in teach.ARMS + teach.DECISIONS:
        check(
            row["selected"] == chosen
            and row["rewards"] == row["strict_rewards"]
            and row["teacher_input_tokens"]
            == sum(row["prompt_tokens"] + row["response_tokens"][i] for i in chosen)
            and 0 <= row["teacher_seconds"] <= row["seconds"]
            and bool(row["teacher_seconds"]) == bool(chosen),
            f"{source} teacher accounting",
        )
    for i, s in enumerate(samples):
        check(("teacher_logp" in s) == ("opd_delta" in s) == (i in chosen), f"{source} unexpected teacher")
        if i in chosen:
            check(
                len(s["teacher_logp"]) == len(s["opd_delta"]) == len(s["response_ids"])
                and all(math.isfinite(v) for v in s["teacher_logp"] + s["opd_delta"])
                and math.isclose(
                    row["opd_mean_delta"][i],
                    sum(s["opd_delta"]) / len(s["opd_delta"]),
                    abs_tol=1e-6,
                    rel_tol=1e-5,
                ),
                f"{source} teacher scores",
            )
    return sha256_file(source)


def identity(m):
    return {
        **{k: v for k, v in m.items() if k not in ("settings", "lid_model", "code")},
        "settings": {k: v for k, v in m["settings"].items() if k != "arms"},
    }


def verify_code(head, recorded):
    # A cross-revision comparison is only reproducible if each runner really
    # matches its declared Git commit. Compare every recorded source digest.
    check(re.fullmatch("[0-9a-f]{40}", head), "source revision")
    for name, expected in recorded.items():
        check(not Path(name).is_absolute() and ".." not in Path(name).parts, name)
        raw = subprocess.check_output(["git", "show", f"{head}:src/opdgrid/{name}"])
        check(hashlib.sha256(raw).hexdigest() == expected, f"source file {name} at {head}")


def replay_gate(root, reference, model, identifier, m):
    """Score identical RL-only outputs. This replay cannot measure downstream accuracy."""
    observations = []
    for step in m["steps"]:
        item = step["item"]
        target = step["unit"][5:]
        teacher = reference["references"][item]["lang"]
        samples = read_json(root / "rl" / "rollouts" / (item.replace("/", "_") + ".json"))["samples"]
        groups = [("question", target, "question-decision"), ("teacher", teacher, "teacher-decision")]
        for source, lang, arm in groups:
            _, fixed = lid.classify("teacher-ratio", samples, target, lang, identifier, model)
            _, learned = lid.classify(arm, samples, target, lang, identifier, model)
            for j, (a, b) in enumerate(zip(fixed, learned, strict=True)):
                guess = lid.whole(identifier, samples[j]["text"])[0]
                observations.append(
                    dict(
                        item=item,
                        question=target,
                        teacher=teacher,
                        sample=j,
                        strict=samples[j]["score"]["strict"],
                        reference=source,
                        language=lang,
                        ratio=a,
                        decision_logit=b,
                        whole_language=guess,
                        fixed=int(a < langid.MATCH_THRESHOLD) if a is not None else None,
                        decision=int(b > model["cutoff"]) if b is not None else None,
                        whole=int(guess != lang) if guess and lang in L10 else None,
                    )
                )
    return observations


def export(roots, out, *, require_all=True, cross_revision=False, only=None):
    cfg = read_json("configs/grid.json")
    data = Dataset.load(cfg["paths"]["mgsm_data"], splits=cfg["splits"])
    identifier = langid.default_identifier()
    training, curve, languages, results, eval_rows, provenance = [], [], [], {}, [], []
    base = read_json(roots[0] / "manifest.json")
    settings = base["settings"]
    n = settings["updates"]
    problems = [p for lang in L10 for p in data.eval_problems("mgsm-" + lang, settings["holdout_per_language"])]
    initial_hash = None
    gate_hash = None
    runner = {}
    locations = {}
    for root in roots:
        m = read_json(root / "manifest.json")
        check(
            identity(m) == identity(base)
            and sha256_file(identifier.path) == m["lid"]
            and data.sha256 == m["dataset"]
            and sha256_json(cfg) == m["grid"]
            and sha256_json(read_json(root / "lexicon.json")) == m["lexicon"],
            root,
        )
        for file, digest in m["code"].items():
            if not cross_revision or file not in ("v18_run.py", "v18_teacher.py"):
                check(runner.setdefault(file, digest) == digest, f"different model code: {file}")
        if "lid_model" in m:
            gate_hash = gate_hash or m["lid_model"]
            check(gate_hash == m["lid_model"], "mixed decision models")
        verify_policy(root / "initial.pt", m["policy"])
        initial, initial_info = evaluation(root, 0, m["policy"], m, problems, identifier)
        initial_hash = initial_hash or sha256_json(initial)
        check(initial_hash == sha256_json(initial), "initial generations differ")
        origin = dict(
            head=read_json(root / "source.json")["head"],
            manifest=sha256_json(m),
            initial=sha256_file(root / "initial.pt"),
            initial_eval=initial_info,
            code=m["code"],
            setup=read_json(root / "setup.json") if (root / "setup.json").exists() else None,
            arms={},
        )
        if cross_revision:
            verify_code(origin["head"], m["code"])
        provenance.append(origin)
        for arm in m["settings"]["arms"]:
            if only is not None and arm not in only:
                continue
            folder = root / arm
            if not (folder / "plan.json").exists():
                continue
            locations[arm] = root
            check(arm not in results, f"duplicate {arm}")
            plan, done = (read_json(folder / f) for f in ("plan.json", "COMPLETE.json"))
            updates = read_jsonl(folder / "updates.jsonl")
            previous = arm in teach.AFTER
            start = results["opd"]["policy"] if previous else m["policy"]
            steps = m["second"] if previous else m["steps"]
            check(
                arm == plan["arm"]
                and plan["manifest"] == sha256_json(m)
                and done["plan_hash"] == sha256_json(plan)
                and done["start_policy_hash"] == start
                and len(plan["steps"]) == len(updates) == n
                and done["responses"] == 4 * n
                and all(all(s[k] == v for k, v in x.items()) for s, x in zip(plan["steps"], steps, strict=True))
                and sum(r["seconds"] for r in updates) == done["train_seconds"],
                f"{folder} plan",
            )
            if previous:
                check(plan["start"]["sha256"] == origin["arms"]["opd"]["final"], "OPD handoff")
            if arm == "random":
                other = read_jsonl(root / "mismatch" / "updates.jsonl")
                check(
                    [s["calls"] for s in plan["steps"]] == [len(r["selected"]) for r in other], "matched counts"
                )
            if arm in teach.DECISIONS:
                check(sha256_json(plan["lid_model"]) == m["lid_model"], "gate calibration")
            refs, seconds = {}, 0.0
            if arm.startswith("teacher-"):
                ref = read_json(root / "references.json")
                check(
                    ref["manifest"] == plan["manifest"] and sha256_json(ref) == plan["reference_hash"],
                    "reference",
                )
                refs, seconds = ref["references"], ref["seconds"]
                check(len(refs) == n and seconds > 0, "reference count")
                if ref.get("resumed"):
                    seconds = None   # earlier sessions were not timed
                for s in plan["steps"]:
                    x = refs[s["item"]]
                    check(
                        x["unit"] == s["unit"]
                        and x["lang"] == s["reference"] == lid.whole(identifier, x["text"])[0],
                        "reference language",
                    )
            evidence = origin["arms"][arm] = dict(
                plan=done["plan_hash"],
                final=done["adapter_sha256"],
                snapshots={k: v["adapter_sha256"] for k, v in done["update_snapshots"].items()},
                journal=sha256_file(folder / "updates.jsonl"),
                rollouts=[],
                evaluations={},
            )
            for i, row in enumerate(updates):
                evidence["rollouts"].append(verify_update(folder, plan, i, row, data, identifier))
                training.append(dict(row, update=i + 1))
            endpoints = points(done, settings, folder)
            start_folder = root / "opd" if previous else root
            for k, policy in [(0, start), *endpoints.items()]:
                if k == 0 and not previous:
                    rows, info = initial, initial_info
                else:
                    rows, info = evaluation(
                        folder if k else start_folder, k or n, policy, m, problems, identifier
                    )
                evidence["evaluations"][k] = info
                label = dict(arm=arm, update=k, cumulative_update=k + n if previous else k)
                curve.append(
                    dict(
                        label,
                        policy=policy,
                        eval_seconds=None if info.get("resumed") else info["seconds"],
                        **summarize(rows),
                    )
                )
                for lang in L10:
                    languages.append(
                        dict(label, lang=lang, **summarize([r for r in rows if r["unit"] == "mgsm-" + lang]))
                    )
                for row in rows:
                    eval_rows.append(
                        dict(label, **{key: row[key] for key in ("unit", "id", "sample", "r", *METRICS)})
                    )
            prefix = results["opd"] if previous else {}
            results[arm] = dict(
                curve[-1],
                train_seconds=done["train_seconds"],
                ref_seconds=seconds,
                ref_count=len(refs),
                ref_tokens=sum(v["prompt_tokens"] + v["tokens"] for v in refs.values()),
                ref_other=sum(v["lang"] != v["unit"][5:] for v in refs.values()),
                total_train_and_ref_s=None if seconds is None else
                    done["train_seconds"] + seconds + prefix.get("train_seconds", 0.0),
                teacher_sequences=prefix.get("teacher_sequences", 0)
                + sum(len(r.get("selected", [])) for r in updates),
                teacher_tokens=prefix.get("teacher_tokens", 0)
                + sum(r.get("teacher_input_tokens", 0) for r in updates),
                teacher_seconds=prefix.get("teacher_seconds", 0.0)
                + sum(r.get("teacher_seconds", 0.0) for r in updates),
                decision_ms=sum(r.get("decision_ms", 0.0) for r in updates),
                zero_advantage=sum(r["zero_advantage"] for r in updates),
            )
    required = only or (teach.ARMS + teach.DECISIONS if "teacher" in base else settings["arms"])
    check(
        results and (not require_all or set(results) == set(required)),
        f"missing {set(required) - set(results)}",
    )
    replay = []
    if "rl" in locations and "teacher-decision" in locations:
        rr = locations["teacher-decision"]
        replay = replay_gate(
            locations["rl"],
            read_json(rr / "references.json"),
            read_json(rr / "teacher-decision" / "plan.json")["lid_model"],
            identifier,
            base,
        )
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("summary", list(results.values())),
        ("heldout", curve),
        ("by_language", languages),
        ("heldout_responses", eval_rows),
        ("gate_replay", replay),
    ]:
        if not rows:
            (out / f"{name}.csv").unlink(missing_ok=True)
            continue
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    from .util import write_jsonl

    write_jsonl(out / "training.jsonl", training)
    write_json(out / "provenance.json", dict(runs=provenance, design=identity(base), decision=gate_hash))
    print(len(results), "arms,", len(training), "updates,", len(curve), "fixed held-out points")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--subset", action="store_true", help="allow a deliberately incomplete arm set")
    cli.add_argument(
        "--cross-revision",
        action="store_true",
        help="allow reviewed runner/teacher extensions and verify saved code against local Git history",
    )
    args = cli.parse_args()
    export(args.runs, args.out, require_all=not args.subset, cross_revision=args.cross_revision)
