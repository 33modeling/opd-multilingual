"""Standalone matched v18 experiments. Does not read or alter the worker queue."""
import argparse
import os
from pathlib import Path
import random
import subprocess

import torch
import transformers

from . import train, v18
from .data import Dataset
from .measure import generate
from .records import write_rows
from .runtime import Runtime
from .tasks.langid import default_identifier
from .tasks.mgsm_scoring_v2 import score
from .util import (L10, read_json, sha256_json, sha256_file, stable_seed, write_json)


def schedule(data, seed, n):
    split = data.splits(seed, "mgsm-en")
    items = list(split["U"])
    if (not 0 < n <= len(items) or n % len(L10) or len(set(items)) != len(items)
            or set(items).intersection(split["S0"] + split["F"])):
        raise ValueError("need disjoint splits and whole language blocks")
    rng = random.Random(stable_seed("v18", seed))
    rng.shuffle(items)
    order = []
    for _ in range(n // len(L10)):
        order.extend(rng.sample(L10, len(L10)))
    return [{"method": "rl", "item": item, "unit": "mgsm-" + lang, "cycle": 0}
            for item, lang in zip(items, order)]


def immutable(path, obj):
    if path.exists():
        if read_json(path) != obj:
            raise ValueError(f"experiment identity mismatch at {path}")
    else:
        write_json(path, obj)


def evaluate(rt, holdout, settings, identifier, folder, policy, step):
    stem = f"heldout-{step}"
    info, raw = folder / (stem + ".json"), folder / (stem + ".rows.jsonl.gz")
    check = dict(policy=policy, step=step, sample_count=settings["samples"],
                 eval_cap=settings["eval_cap"], panel=sha256_json(holdout), eval_seed=settings["eval_seed"])
    if info.exists():
        prev = read_json(info)
        if any(prev[k] != v for k, v in check.items()) or sha256_file(raw) != prev["sha256"]:
            raise ValueError("stale heldout evaluation")
        return
    if rt.policy_hash() != policy:
        raise ValueError("evaluation policy differs from checkpoint")
    rows, timing = generate(rt, holdout, role="student", samples=settings["samples"],
                            max_new=settings["eval_cap"], batch_seqs=settings["batch"],
                            identifier=identifier, partial=folder / (stem + ".partial.jsonl"),
                            seed_fn=lambda p, j: stable_seed(settings["eval_seed"], "eval", p["unit"], p["id"], j))
    gold = {(p["unit"], p["id"]): p["gold"] for p in holdout}
    for r in rows:
        corrected = score(r["text"], gold[r["unit"], r["id"]], truncated=r["truncated"])
        r.update(strict_v2=corrected["strict"], lenient_v2=corrected["lenient_norm"])
    write_rows(raw, rows)
    write_json(info, dict(**check, **timing, sha256=sha256_file(raw)))
    (folder / (stem + ".partial.jsonl")).unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("pilot", "study"), required=True)
    p.add_argument("--model", type=Path, required=True, help="local Qwen3 model directory")
    p.add_argument("--out", type=Path, required=True, help="dedicated output outside runs-grid")
    p.add_argument("--seed", type=int)
    p.add_argument("--start", type=Path, help="completed same-seed grid SFT or OPD task folder for study")
    p.add_argument("--arms", nargs="+", choices=v18.ARMS)
    a = p.parse_args()
    root = a.out.resolve()
    if root.is_relative_to(Path("runs-grid").resolve()) or root.is_relative_to(Path("src").resolve()):
        p.error("use a separate experiment folder")
    profile = a.profile
    cfg = read_json("configs/grid.json")
    experiment = read_json("configs/v18.json")
    settings = {k: v for k, v in experiment.items() if not isinstance(v, dict)}
    settings.update(experiment[profile])
    seed = a.seed if a.seed is not None else settings.get("seed")
    if profile == "study" and (seed is None or not a.start):
        p.error("study requires a grid start and seed")
    if profile == "pilot" and (a.start or seed != settings["seed"]):
        p.error("pilot uses the frozen seed and a fresh adapter")
    arms = a.arms or settings["arms"]
    if len(set(arms)) != len(arms) or set(arms) - set(settings["arms"]):
        p.error("invalid or repeated arms")
    start = None
    model = a.model.resolve()
    files = {f.name: sha256_file(f) for f in sorted(model.iterdir())
             if f.suffix in (".safetensors", ".json", ".txt") and f.name != "SOURCE.json"}
    if not any(k.endswith(".safetensors") for k in files):
        p.error("no local model weights")
    if a.start:
        init = read_json(a.start / "COMPLETE.json")
        plan = read_json(a.start / "plan.json")
        if (plan["seed"] != seed or plan["kind"] not in ("handoff", "opd")
                or plan["student"].split("/")[-1] != model.name or sha256_json(plan) != init["plan_hash"]):
            p.error("incompatible grid start")
        start = dict(adapter=str((a.start / "adapter.pt").resolve()), sha256=init["adapter_sha256"],
                     plan_hash=init["plan_hash"], kind=plan["kind"])
    torch.manual_seed(seed)
    adapter_seed = stable_seed(seed, "adapter")
    rt = Runtime({"student": str(model)}, dict(cfg["runtime"], vocab_chunk=settings["chunk"]),
                 adapter_seed=adapter_seed, load_teacher=False)
    data = Dataset.load(cfg["paths"]["mgsm_data"], splits=cfg["splits"])
    identifier = default_identifier()
    words = v18.lexicon(data, rt.tokenizer)
    steps = schedule(data, seed, settings["updates"])
    panel = [p for lang in L10 for p in data.eval_problems("mgsm-" + lang, settings["holdout_per_language"])]
    if len(panel) != len(L10) * settings["holdout_per_language"]:
        raise ValueError("incomplete holdout panel")
    train.start_adapter(rt, {"start": start, "adapter_seed": adapter_seed})
    manifest = dict(profile=profile, seed=seed, model=model.name, files=files, start=start, settings=settings,
                    policy=rt.policy_hash(), dataset=data.sha256, lexicon=sha256_json(words),
                    heldout=sha256_json(panel), steps=steps, torch=str(torch.__version__),
                    transformers=transformers.__version__, lid=sha256_file(os.environ["MLOPD_LID_MODEL"]),
                    device=torch.cuda.get_device_name(rt.device) if rt.device.type == "cuda" else "cpu",
                    code={f.name: sha256_file(f) for f in Path("src/opdgrid").glob("*.py")
                          if f.name in ("v18.py", "v18_run.py", "train.py", "runtime.py", "measure.py")},
                    grid=sha256_json(cfg))
    immutable(root / "manifest.json", manifest)
    immutable(root / "lexicon.json", words)
    immutable(root / "source.json", read_json(root / "source.json") if (root / "source.json").exists()
              else {"head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()})
    print("v18", profile, seed, rt.device, "fixed held-out items", len(panel), flush=True)
    base = root / "initial.pt"
    if not base.exists():
        train.save_adapter(base, rt, {"step": 0})
    train.load_adapter(base, rt)
    if rt.policy_hash() != manifest["policy"]:
        raise ValueError("initial checkpoint differs")
    evaluate(rt, panel, settings, identifier, root, manifest["policy"], 0)
    for arm in arms:
        print("training", arm, flush=True)
        folder = root / arm
        plan = dict(kind="rl", seed=seed, student=model.name, arm=arm, start=start, adapter_seed=adapter_seed,
                    manifest=sha256_json(manifest), checkpoint_every=1, snapshot_every=settings["every"],
                    lr=settings["lr"], clip=cfg["train"]["clip"], steps=steps, sample_batch=settings["batch"],
                    rollout_budget=4 * len(steps), rollout={"samples": 4, "tag": "r0", "max_new": settings["train_cap"]})
        immutable(folder / "plan.json", plan)
        labels = v18.cue_vector(words, rt._head(rt.student)[0].shape[0], seed, arm == "shuffle")
        done = v18.MultilingualUnit(rt, data, plan, folder, identifier=identifier, labels=labels).run()
        if done["plan_hash"] != sha256_json(plan) or done["start_policy_hash"] != manifest["policy"]:
            raise ValueError("unmatched start")
        for k in sorted(set(map(int, done["update_snapshots"])) | {done["updates"]}):
            final = k == done["updates"]
            item = done if final else done["update_snapshots"][str(k)]
            saved = train.load_adapter(folder / ("adapter.pt" if final else f"adapter@u{k}.pt"), rt,
                                       sha256=item["adapter_sha256"])
            if saved["plan_hash"] != done["plan_hash"]:
                raise ValueError("checkpoint plan mismatch")
            evaluate(rt, panel, settings, identifier, folder, saved["policy_hash"], k)
        print("completed", arm, done["updates"], "steps", done["responses"], "rollouts", flush=True)


if __name__ == "__main__":
    main()
