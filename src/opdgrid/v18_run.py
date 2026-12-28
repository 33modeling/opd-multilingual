"""Shared v18 training and holdout engine for the grid and small local regression fixtures."""
import argparse
import importlib.metadata
import math
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import transformers

from . import train, v18, v18_lid
from . import v18_teacher as teach
from .data import Dataset
from .measure import generate
from .records import write_rows
from .runtime import Runtime
from .tasks.langid import default_identifier
from .tasks.mgsm_scoring_v2 import score
from .util import L10, read_json, sha256_file, sha256_json, stable_seed, write_json


def is_handoff(plan):
    # build_plan serializes the initial handoff as SFT. Later SFT stages
    # also use that kind, but continue a previous adapter.
    return (plan.get("kind") in ("sft", "handoff")
            and not any(key in plan for key in ("start", "sft_stage", "frozen")))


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
            for item, lang in zip(items[:n], order, strict=True)]


def teacher_arms(with_model):
    return [*teach.ARMS, *(teach.DECISIONS if with_model else ())]


def model_name(model):
    # HF snapshots are named after a revision inside models--org--repo/snapshots.
    repo = model.parent.parent.name
    if model.parent.name == "snapshots" and repo.startswith("models--"):
        return repo.rsplit("--", 1)[-1]
    return model.name


def validate_lid(model, data, lid_hash):
    weights = [*model["coef"], model["cutoff"], model["intercept"]]
    ids = data.splits(0, "mgsm-en")["S0"]
    if (model["data"] != data.sha256 or model["lid"] != lid_hash or len(weights) != 11
            or not all(math.isfinite(x) for x in weights)
            or model["fit_ids"] != ids[:128] or model["tune_ids"] != ids[128:192]
            or model["test_ids"] != ids[192:] or len(set(ids)) != 256):
        raise ValueError("decision model, features or calibration split mismatch")


def immutable(path, obj):
    if path.exists():
        if read_json(path) != obj:
            raise ValueError(f"experiment identity mismatch at {path}")
    else:
        write_json(path, obj)


ENVIRONMENT = ("code", "torch", "transformers", "classifier", "device")


def keep_manifest(path, manifest):
    """The manifest of a seed, written by its first arm. Its arms start hours or days apart, on other nodes and after
    a git pull: code, package versions and GPU name may differ and are recorded per arm (environment.json). Everything
    that defines the experiment must be the same. Returns the stored manifest, whose hash every plan carries."""
    if not path.exists():
        write_json(path, manifest)
        return manifest
    stored = read_json(path)
    differ = sorted(k for k in {*stored, *manifest} - set(ENVIRONMENT) if stored.get(k) != manifest.get(k))
    if differ:
        raise ValueError(f"experiment identity mismatch at {path}: {', '.join(differ)}")
    return stored


def record_environment(path, manifest):
    """Code and machine of every session that trained or evaluated this arm."""
    now = {k: manifest[k] for k in ENVIRONMENT if k in manifest}
    past = read_json(path) if path.exists() else []
    if now not in past:
        write_json(path, [*past, now])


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
    partial = folder / (stem + ".partial.jsonl")
    resumed = partial.exists() and partial.stat().st_size > 0
    rows, timing = generate(rt, holdout, role="student", samples=settings["samples"],
                            max_new=settings["eval_cap"], batch_seqs=(settings.get("runtime") or {}).get("sample_batch", settings["batch"]),
                            identifier=identifier, partial=partial,
                            seed_fn=lambda p, j: stable_seed(settings["eval_seed"], "eval", p["unit"], p["id"], j))
    gold = {(p["unit"], p["id"]): p["gold"] for p in holdout}
    for r in rows:
        corrected = score(r["text"], gold[r["unit"], r["id"]], truncated=r["truncated"])
        r.update(strict_v2=corrected["strict"], lenient_v2=corrected["lenient_norm"])
    if getattr(rt, "guard", None):
        rt.guard()
    write_rows(raw, rows)
    write_json(info, dict(**check, **timing, resumed=resumed, sha256=sha256_file(raw)))
    (folder / (stem + ".partial.jsonl")).unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("pilot", "study", "screen", "confirm"), required=True)
    p.add_argument("--model", type=Path, required=True, help="local Qwen3 model directory")
    p.add_argument("--out", type=Path, required=True, help="dedicated output outside runs-grid")
    p.add_argument("--seed", type=int)
    p.add_argument("--start", type=Path, help="completed same-seed grid SFT or OPD task folder for study")
    p.add_argument("--arms", nargs="+", choices=v18.ARMS + teach.ARMS + teach.DECISIONS)
    p.add_argument("--lid-model", type=Path, help="add the teacher/reference decision comparison")
    p.add_argument("--teacher", type=Path)
    p.add_argument("--swap", action="store_true", help="park frozen student weights for teacher scoring")
    a = p.parse_args()
    teaching = a.profile in ("screen", "confirm")
    if teaching != bool(a.teacher) or (a.swap and not teaching):
        p.error("screen and confirm require --teacher, other profiles are student-only")
    if teaching:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    begin = time.perf_counter()
    root = a.out.resolve()
    if root.is_relative_to(Path("runs-grid").resolve()) or root.is_relative_to(Path("src").resolve()):
        p.error("use a separate experiment folder")
    profile = a.profile
    cfg = read_json("configs/grid.json")
    experiment = read_json("configs/v18-teacher.json" if teaching else "configs/v18.json")
    settings = {k: v for k, v in experiment.items() if not isinstance(v, dict)}
    settings.update(experiment[profile])
    if teaching:
        settings["arms"] = teacher_arms(bool(a.lid_model))
    elif a.lid_model:
        p.error("--lid-model requires screen or confirm")
    seed = a.seed if a.seed is not None else settings.get("seed")
    if profile in ("study", "confirm") and (seed is None or not a.start):
        p.error(f"{profile} requires a grid start and seed")
    if profile in ("pilot", "screen") and (a.start or seed != settings["seed"]):
        p.error(f"{profile} uses the frozen seed and a fresh adapter")
    arms = a.arms or settings["arms"]
    if len(set(arms)) != len(arms) or set(arms) - set(settings["arms"]):
        p.error("invalid or repeated arms")
    for arm in arms:
        need = "opd" if arm in teach.AFTER else "mismatch" if arm == "random" else None
        if need and need not in arms[:arms.index(arm)] and not (root/need/"COMPLETE.json").is_file():
            p.error(f"run {need} before {arm}")
    start = None
    model = a.model.resolve()
    files = {f.name: sha256_file(f) for f in sorted(model.iterdir())
             if f.suffix in (".safetensors", ".json", ".txt") and f.name != "SOURCE.json"}
    if not any(k.endswith(".safetensors") for k in files):
        p.error("no local model weights")
    if a.start:
        init = read_json(a.start / "COMPLETE.json")
        plan = read_json(a.start / "plan.json")
        if (plan["seed"] != seed or (not is_handoff(plan) and plan["kind"] != "opd")
                or plan["student"].split("/")[-1] != model_name(model) or sha256_json(plan) != init["plan_hash"]
                or init["adapter_sha256"] != sha256_file(a.start/"adapter.pt")):
            p.error("incompatible grid start")
        start = dict(adapter=str((a.start / "adapter.pt").resolve()), sha256=init["adapter_sha256"],
                     plan_hash=init["plan_hash"], kind=plan["kind"])
    torch.manual_seed(seed)
    adapter_seed = stable_seed(seed, "adapter")
    models = {"student": str(model)}
    if teaching:
        models["teacher"] = str(a.teacher.resolve())
        teacher_files = {f.name: sha256_file(f) for f in sorted(a.teacher.iterdir())
                         if f.suffix in (".safetensors", ".json", ".txt") and f.name != "SOURCE.json"}
    rt = Runtime(models, dict(cfg["runtime"], vocab_chunk=settings["chunk"]),
                 adapter_seed=adapter_seed, load_teacher=teaching)
    data = Dataset.load(cfg["paths"]["mgsm_data"], splits=cfg["splits"])
    identifier = default_identifier()
    run_study(rt, data, identifier, root, settings, cfg, seed, start, arms, model_name(model), files,
              teacher=model_name(a.teacher.resolve()) if teaching else None,
              teacher_files=teacher_files if teaching else None, swap=a.swap, lid_path=a.lid_model,
              profile=profile, begin=begin)


def run_study(rt, data, identifier, root, settings, cfg, seed, start, arms, student, files, *,
              teacher, teacher_files, swap, lid_path, profile, begin, guard=None):
    teaching = teacher is not None
    adapter_seed = stable_seed(seed, "adapter")
    words = v18.lexicon(data, rt.tokenizer)
    steps = schedule(data, seed, settings["updates"])
    panel = [p for lang in L10 for p in data.eval_problems("mgsm-" + lang, settings["holdout_per_language"])]
    if len(panel) != len(L10) * settings["holdout_per_language"]:
        raise ValueError("incomplete holdout panel")
    train.start_adapter(rt, {"start": start, "adapter_seed": adapter_seed})
    manifest = dict(profile=profile, seed=seed, model=student, files=files, start=start, settings=settings,
                    policy=rt.policy_hash(), dataset=data.sha256, lexicon=sha256_json(words),
                    heldout=sha256_json(panel), steps=steps, torch=str(torch.__version__),
                    transformers=transformers.__version__, lid=sha256_file(os.environ["MLOPD_LID_MODEL"]),
                    device=torch.cuda.get_device_name(rt.device) if rt.device.type == "cuda" else "cpu",
                    code={f.name: sha256_file(f) for f in Path("src/opdgrid").glob("*.py")
                          if f.name in ("v18.py", "v18_run.py", "train.py", "runtime.py", "measure.py")},
                    grid=sha256_json(cfg))
    if teaching:
        try:
            classifier = importlib.metadata.version("fasttext-wheel")
        except importlib.metadata.PackageNotFoundError:
            classifier = importlib.metadata.version("fasttext")
        manifest.update(teacher=teacher, teacher_files=teacher_files, swap=swap,
                        classifier=classifier,
                        second=schedule(data, seed, 2*len(steps))[len(steps):])
        manifest["code"]["v18_teacher.py"] = sha256_file("src/opdgrid/v18_teacher.py")
        if not (root / "setup.json").exists():
            write_json(root / "setup.json", {"seconds": time.perf_counter()-begin})
    for name in ("data.py", "resume.py", "lora.py", "records.py", "util.py", "v17.py",
                 "tasks/__init__.py", "tasks/langid.py", "tasks/mgsm_scoring.py", "tasks/mgsm_scoring_v2.py"):
        manifest["code"][name] = sha256_file(Path("src/opdgrid") / name)
    if lid_path:
        lid_model = read_json(lid_path)
        validate_lid(lid_model, data, manifest["lid"])
        manifest["code"]["v18_lid.py"] = sha256_file("src/opdgrid/v18_lid.py")
        manifest["lid_model"] = sha256_json(lid_model)
    if guard is not None:
        manifest["code"]["v18_grid.py"] = sha256_file("src/opdgrid/v18_grid.py")
    current, manifest = manifest, keep_manifest(root / "manifest.json", manifest)
    if lid_path:
        immutable(root / "lid-model.json", lid_model)
    immutable(root / "lexicon.json", words)
    if not (root / "source.json").exists():
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                               stderr=subprocess.DEVNULL).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            revision = None  # Source archive. Keep the manifest's exact file digests.
        immutable(root / "source.json", {"head": revision})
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
        record_environment(folder / "environment.json", current)
        plan = dict(kind="rl", seed=seed, student=student, arm=arm, start=start, adapter_seed=adapter_seed,
                    manifest=sha256_json(manifest), checkpoint_every=1, snapshot_every=settings["every"],
                    lr=settings["lr"], clip=cfg["train"]["clip"], steps=steps, sample_batch=settings["batch"],
                    rollout_budget=4 * len(steps), rollout={"samples": 4, "tag": "r0", "max_new": settings["train_cap"]})
        expected_start = manifest["policy"]
        if teaching:
            plan["swap"] = swap
            if arm in teach.DECISIONS:
                plan["lid_model"] = lid_model
                if arm.startswith("teacher-"):
                    panel_ref = v18_lid.reference_panel(rt, data, manifest, identifier, root/"references.json")
                    plan["reference_hash"] = sha256_json(panel_ref)
                    plan["steps"] = [dict(x, reference=panel_ref["references"][x["item"]]["lang"]) for x in steps]
            if arm == "random":
                from .util import read_jsonl
                source = root / "mismatch"
                if not (source / "COMPLETE.json").exists():
                    raise ValueError("run mismatch before matched random")
                rows = read_jsonl(source / "updates.jsonl")
                if [(x["item"], x["unit"]) for x in rows] != [(x["item"], x["unit"]) for x in steps]:
                    raise ValueError("invalid reference schedule")
                plan["steps"] = [dict(x, calls=len(y["selected"])) for x, y in zip(steps, rows, strict=True)]
            if arm in teach.AFTER:
                source = root / "opd"
                prev = read_json(source / "COMPLETE.json")
                expected_start = prev["final_policy_hash"]
                plan["start"] = dict(adapter=str(source / "adapter.pt"), sha256=prev["adapter_sha256"], task="opd")
                plan["steps"] = manifest["second"]
        immutable(folder / "plan.json", plan)
        labels = v18.cue_vector(words, rt._head(rt.student)[0].shape[0], seed, arm == "shuffle")
        unit = teach.TeacherUnit if teaching else v18.MultilingualUnit
        done = unit(rt, data, plan, folder, identifier=identifier, labels=labels, guard=guard).run()
        if done["plan_hash"] != sha256_json(plan) or done["start_policy_hash"] != expected_start:
            raise ValueError("unmatched start")
        from .v18_report import points
        for k, expected in points(done, settings, folder).items():
            final = k == done["updates"]
            item = done if final else done["update_snapshots"][str(k)]
            saved = train.load_adapter(folder / ("adapter.pt" if final else f"adapter@u{k}.pt"), rt,
                                       sha256=item["adapter_sha256"])
            if saved["plan_hash"] != done["plan_hash"] or saved["policy_hash"] != expected:
                raise ValueError("checkpoint plan mismatch")
            evaluate(rt, panel, settings, identifier, folder, saved["policy_hash"], k)
        print("completed", arm, done["updates"], "steps", done["responses"], "rollouts", flush=True)


if __name__ == "__main__":
    main()
