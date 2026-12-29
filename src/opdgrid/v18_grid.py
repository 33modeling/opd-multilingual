"""v18 tasks in the existing worker queue. Import torch only inside a worker."""

import csv
import time
from pathlib import Path

from .util import read_json, read_jsonl, sha256_file, sha256_json, write_json

OUTPUTS = (
    "training.jsonl",
    "heldout.csv",
    "by_language.csv",
    "heldout_responses.csv",
    "summary.csv",
    "provenance.json",
)
AFTER = ("opd-then-rl", "opd-then-project")


def design():
    config = read_json(Path(__file__).resolve().parents[2] / "configs/v18-teacher.json")
    return {**{k: v for k, v in config.items() if not isinstance(v, dict)}, **config["confirm"]}


def experiment(ctx, existing=None):
    from .grid import eval_hours, size_factor, tag, task

    v = ctx.cfg["v18"]
    student, teacher = v["student"], v["teacher"]
    arms, seeds = v["arms"], v["seeds"]
    if len(set(arms)) != 12 or len(arms) != 12 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("invalid v18 arms or seeds")
    known = None if existing is None else {t["id"] for t in existing}
    settings = design()
    per_eval = eval_hours(
        ctx.cfg, student, "mgsm-en", settings["samples"], 10 * settings["holdout_per_language"]
    )
    out = []
    for seed in seeds:
        handoff = f"handoff/{tag(student)}/s{seed}"
        if known is not None and handoff not in known:
            raise ValueError(f"missing v18 SFT start: {handoff}")
        prefix = f"v18/{tag(student)}/{tag(teacher)}/s{seed}"
        for arm in arms:
            # rl owns the initial evaluation. Only teacher-ratio generates teacher references.
            parents = {"random": "mismatch", "teacher-decision": "teacher-ratio", **dict.fromkeys(AFTER, "opd")}
            parent = parents.get(arm, "rl")
            deps = [handoff] if arm == "rl" else [handoff, f"{prefix}/{parent}"]
            if arm != "rl" and parent not in arms[: arms.index(arm)]:
                raise ValueError(f"v18 {parent} must precede {arm}")
            cost = (
                ctx.cfg["estimates_hours"]["opd_128"]
                * settings["updates"]
                / 128
                * size_factor(ctx.cfg, student)
            )
            periods = (settings["updates"] + settings["every"] - 1) // settings["every"]
            out.append(
                task(
                    f"{prefix}/{arm}",
                    "v18",
                    "v18",
                    deps=deps,
                    hours=cost + per_eval * (periods + int(arm == "rl")),
                    student=student,
                    teacher=teacher,
                    seed=seed,
                    arm=arm,
                    handoff=handoff,
                )
            )
    return out


def execute(ctx, t, out):
    from . import v18_report, v18_run
    from .data import Dataset
    from .grid import PAIR
    from .tasks.langid import default_identifier

    begin = time.perf_counter()
    v, p = ctx.cfg["v18"], t["params"]
    arm, seed = p["arm"], p["seed"]
    if v["arms"] != v18_run.teacher_arms(True):
        raise ValueError("v18 config differs from the implemented conditions")
    cfg = read_json("configs/grid.json")
    source = ctx.runs / PAIR / p["handoff"]
    init, plan = read_json(source / "COMPLETE.json"), read_json(source / "plan.json")
    if (
        plan["seed"] != seed
        or not v18_run.is_handoff(plan)
        or plan["student"] != p["student"]
        or init["plan_hash"] != sha256_json(plan)
        or init["adapter_sha256"] != sha256_file(source / "adapter.pt")
    ):
        raise ValueError(f"v18 incompatible handoff: {p['handoff']}")
    start = dict(
        adapter=str(source / "adapter.pt"),
        sha256=init["adapter_sha256"],
        plan_hash=init["plan_hash"],
        kind="handoff",
    )
    gate = Path(v["gate"])
    if sha256_json(read_json(gate)) != v["gate_sha256"]:
        raise ValueError("wrong v18 language classifier")
    data = Dataset.load(cfg["paths"]["mgsm_data"], splits=cfg["splits"])
    root = out.parent / "artifacts"
    if arm != "rl" and not (root / "heldout-0.json").exists():
        raise ValueError("v18 missing shared initial evaluation")
    if arm == "teacher-decision" and not (root / "references.json").exists():
        raise ValueError("v18 missing shared teacher references")
    rt = ctx.runtime(student=p["student"], teacher=p["teacher"], gpus=1)
    settings = dict(design(), arms=v["arms"], chunk=rt.chunk, runtime=rt.settings)

    def weights(name):
        revision = rt.models.get("revisions", {}).get(name)
        if revision:
            return {"repo": name, "revision": revision}
        files = {f.name: sha256_file(f) for f in Path(name).glob("*.safetensors")}
        if not files:
            raise ValueError(f"missing pinned v18 weights for {name}")
        return files

    def guard():
        ctx.still_mine()
        return False

    ctx.report(stage=f"v18 {arm}")
    v18_run.run_study(
        rt,
        data,
        default_identifier(),
        root,
        settings,
        cfg,
        seed,
        start,
        [arm],
        p["student"].split("/")[-1],
        weights(p["student"]),
        teacher=p["teacher"].split("/")[-1],
        teacher_files=weights(p["teacher"]),
        swap=False,
        lid_path=gate,
        profile="confirm",
        begin=begin,
        guard=guard,
    )
    ctx.still_mine()
    ctx.report(stage="v18 audit")
    # Include the predecessor for cost and policy checks. Publish only this arm's series in the grid report.
    only = {arm}
    if arm in AFTER:
        only.add("opd")
    if arm == "teacher-decision":
        only.add("rl")
    folder = out / "verified"
    results = v18_report.export([root], folder, only=only)
    with (folder / "heldout.csv").open() as stream:
        curve = [row for row in csv.DictReader(stream) if row["arm"] == arm]
    journal = [r for r in read_jsonl(folder / "training.jsonl") if r["arm"] == arm]
    training = [
        dict(
            update=r["update"],
            strict_batch=sum(r["strict_rewards"]) / r["responses"],
            language_batch=sum(r["language_ok"]) / r["responses"],
            opd_queries=len(r["selected"]),
            seconds=r["seconds"],
        )
        for r in journal
    ]
    verify_series(training, curve, settings)
    digests = {f.name: sha256_file(f) for f in folder.iterdir() if f.is_file()}
    ctx.still_mine()
    return dict(
        arm=arm,
        seed=seed,
        summary=results[arm],
        heldout_curve=curve,
        training_batches=training,
        digests=digests,
        source=read_json(root / "source.json")["head"],
        elapsed_seconds=time.perf_counter() - begin,
    )


def verify_series(training, heldout, settings):
    n, interval = settings["updates"], settings["every"]
    expected = sorted(set(range(0, n + 1, interval)) | {n})
    if (
        not 0 < interval <= 25
        or [r["update"] for r in training] != list(range(1, n + 1))
        or [int(r["update"]) for r in heldout] != expected
    ):
        raise ValueError("incomplete v18 training or held-out series")


def report(ctx, records=False):
    """Read only published task results. In-flight journals are never counted as measurements."""
    if not ctx.cfg.get("v18"):
        raise ValueError("missing v18 config")
    tasks = experiment(ctx)
    rows, pending = [], []
    for t in tasks:
        done = ctx.complete(t["id"])
        if records and not done and (ctx.dir(t) / "COMPLETE.json").exists():
            raise ValueError(f"stale v18 task: {t['id']}")
        if not done or done.get("skipped"):
            pending.append(t["id"])
            continue
        folder = ctx.dir(t)
        if (
            done["arm"] != t["params"]["arm"]
            or done["seed"] != t["params"]["seed"]
            or not set(OUTPUTS) <= set(done["digests"])
        ):
            raise ValueError(f"inconsistent v18 task: {t['id']}")
        verify_series(done["training_batches"], done["heldout_curve"], design())
        if records:
            for name, digest in done["digests"].items():
                if sha256_file(folder / "verified" / name) != digest:
                    raise ValueError(f"stale v18 {name} for {t['id']}")
        rows.append(done)
    payload = dict(expected=len(tasks), finished=len(rows), pending=pending, results=rows)
    path = ctx.runs / "analysis" / "v18.json"
    if not records:
        write_json(path, payload)
    print(f"== design v18 language selection: {len(rows)}/{len(tasks)} verified conditions")
    print("seed arm strict% lenient% language% joint% scored teacher_tokens train+reference_s")
    for row in rows:
        s = row["summary"]
        print(
            row["seed"],
            row["arm"],
            *(f"{100 * s[k]:.2f}" for k in ("strict", "lenient", "language_match", "joint")),
            s["teacher_sequences"],
            s["teacher_tokens"],
            f"{s['total_train_and_ref_s']:.2f}" if s["total_train_and_ref_s"] is not None else "unmeasured",
        )
    if records:
        print("verified training journals and fixed held-out curves:", len(rows))
    return payload
