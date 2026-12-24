import csv
from itertools import product
from pathlib import Path

import pytest
import torch

from opdgrid import train, v18_calibration, v18_lid, v18_report, v18_run, v18_teacher
from opdgrid.util import (
    L10,
    read_json,
    read_jsonl,
    sha256_file,
    sha256_json,
    write_json,
)


def test_design_list_and_gate_integrity():
    assert v18_run.teacher_arms(False) == list(v18_teacher.ARMS)
    assert v18_run.teacher_arms(True) == [*v18_teacher.ARMS, *v18_teacher.DECISIONS]
    assert len(set(v18_run.teacher_arms(True))) == 12
    assert v18_run.model_name(Path("/cache/models--Qwen--Qwen3-1.7B/snapshots/rev")) == "Qwen3-1.7B"

    class Data:
        sha256 = "data"

        def splits(self, *args):
            return {"S0": list(range(256))}

    m = dict(
        coef=[0.0] * 9,
        intercept=0.0,
        cutoff=0.8,
        fit_ids=list(range(128)),
        tune_ids=list(range(128, 192)),
        test_ids=list(range(192, 256)),
        data="data",
        lid="lid",
    )
    v18_run.validate_lid(m, Data(), "lid")
    for invalid in (dict(coef=[0.0]), dict(intercept=float("inf")), dict(test_ids=m["tune_ids"])):
        with pytest.raises(ValueError, match="calibration"):
            v18_run.validate_lid(dict(m, **invalid), Data(), "lid")
    pairs = list(product(m["test_ids"], L10, L10))
    preds = [a != b for _, a, b in pairs]
    metrics = v18_lid.metrics([dict(mismatch=v) for v in preds], preds)
    keys = ("decision", "ratio-50", "whole")
    result = dict(
        model_hash=sha256_json(m),
        cases=pairs,
        predictions=dict.fromkeys(keys, preds),
        results=dict.fromkeys(keys, dict(pooled=metrics)),
    )
    assert v18_calibration.audit(m, result)["comparisons"]["whole"]["ci95"] == [0.0, 0.0]
    with pytest.raises(ValueError):
        v18_calibration.audit(m, dict(result, cases=pairs[::-1]))


def test_real_teacher_resume_and_curve_export(grid_env, tmp_path, monkeypatch):
    """Only token sampling and the language detector are fixtures. Real LoRA and teacher forward."""
    from opdgrid.runtime import Runtime

    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _teacher_trial(grid_env, tmp_path, monkeypatch, Runtime)
    finally:
        torch.set_num_threads(old_threads)


def _teacher_trial(grid_env, root, patch, Runtime):
    class Mini:
        sha256 = "fixture"

        def problem(self, item, unit):
            return dict(question="Compute.", gold="2", unit=unit, id=item, set="mgsm")

        def eval_problems(self, unit, count):
            return [self.problem("mgsm:0", unit)]

    class LID:
        path = root / "lexicon.json"

        def predict(self, text):
            return "fr" if "Deux" in text else "en"

    rt = Runtime(
        {"student": grid_env["models"]["Qwen3-0.6B"], "teacher": grid_env["models"]["Qwen3-1.7B"]},
        {
            "device": "cpu",
            "dtype": "float32",
            "vocab_chunk": 3,
            "max_context": 128,
            "lora": {"targets": ["q_proj", "v_proj"], "rank": 4, "alpha": 8},
        },
        adapter_seed=11,
        load_teacher=True,
    )
    data, detector = Mini(), LID()
    patch.setattr(rt, "student_prompt", lambda p: [4, 5])
    patch.setattr(
        rt, "decode", lambda ids: ["Two.\n#### 2", "Deux.\n#### 2", "One.\n#### 1", "#### 1"][ids[0] - 7]
    )
    patch.setattr(
        rt,
        "sample",
        lambda model, prompts, seeds, **kw: [
            dict(response_ids=[7 + i % 4, 4, 5], truncated=False) for i in range(len(seeds))
        ],
    )
    patch.setattr(v18_report.Dataset, "load", lambda *a, **kw: data)
    patch.setattr(v18_report.langid, "default_identifier", lambda: detector)
    patch.setattr(v18_lid, "whole", lambda id, text: (id.predict(text), {}))
    words = {"en": [7], "fr": [8]}
    write_json(root / "lexicon.json", words)
    write_json(root / "setup.json", dict(seconds=1.0))
    write_json(root / "source.json", dict(head="fixture"))
    labels = torch.full((rt._head(rt.student)[0].shape[0],), -1)
    labels[7:9] = torch.tensor([0, 2])
    arm = "mismatch"
    settings = dict(
        updates=50, every=25, samples=1, eval_cap=3, eval_seed=98, batch=10, holdout_per_language=1, arms=[arm]
    )
    problems = [data.eval_problems("mgsm-" + lang, 1)[0] for lang in L10]
    steps = [dict(item=f"train:{i}", unit="mgsm-en") for i in range(50)]
    m = dict(
        settings=settings,
        heldout=sha256_json(problems),
        steps=steps,
        teacher="tiny",
        policy=rt.policy_hash(),
        dataset=data.sha256,
        grid=sha256_json(read_json("configs/grid.json")),
        lid=sha256_file(detector.path),
        lexicon=sha256_json(words),
        code={},
    )
    write_json(root / "manifest.json", m)
    train.save_adapter(root / "initial.pt", rt, {"step": 0})
    v18_run.evaluate(rt, problems, settings, detector, root, m["policy"], 0)
    plan = dict(
        kind="rl",
        seed=1,
        adapter_seed=11,
        steps=steps,
        lr=1e-4,
        rollout_budget=200,
        rollout={"samples": 4, "max_new": 3},
        snapshot_every=25,
        checkpoint_every=1,
        swap=False,
        arm=arm,
        manifest=sha256_json(m),
    )

    def make(path):
        return v18_teacher.TeacherUnit(rt, data, plan, path, identifier=detector, labels=labels)

    folder = root / arm
    unit = make(folder)
    original = unit._checkpoint

    def stop(optimizer, k):
        original(optimizer, k)
        if k == 26:
            raise InterruptedError

    patch.setattr(unit, "_checkpoint", stop)
    with pytest.raises(InterruptedError):
        unit.run()
    done = make(folder).run()
    control = make(root / "control").run()
    assert control["final_policy_hash"] == done["final_policy_hash"]
    assert control["update_snapshots"]["25"]["policy_hash"] == done["update_snapshots"]["25"]["policy_hash"]
    for k, policy in v18_report.points(done, settings, folder).items():
        train.load_adapter(folder / f"adapter@u{k}.pt", rt)
        v18_run.evaluate(rt, problems, settings, detector, folder, policy, k)
    dest = root / "reports"
    results = v18_report.export([root], dest, require_all=False)
    assert results[arm]["teacher_sequences"] == 50
    updates = read_jsonl(dest / "training.jsonl")
    assert [r["update"] for r in updates] == list(range(1, 51))
    assert all(r["selected"] == [1] and r["strict_rewards"] == [1, 1, 0, 0] for r in updates)
    with (dest / "heldout.csv").open() as f:
        assert [int(x["update"]) for x in csv.DictReader(f)] == [0, 25, 50]
    with pytest.raises(ValueError, match="accounting"):
        v18_report.verify_update(folder, plan, 0, dict(updates[0], selected=[0]), data, detector)
    with pytest.raises(ValueError, match="coverage"):
        v18_report.points(dict(done, update_snapshots={}), settings, folder)
    (folder / "adapter@u25.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint"):
        v18_report.points(done, settings, folder)


def test_all_arms_default_and_cached_replay(grid_env, tmp_path, monkeypatch):
    """Run the public CLI twice, with tiny networks and controlled bilingual token streams."""
    import sys

    from opdgrid.runtime import Runtime

    class Detector:
        path = tmp_path / "detector"

        def predict(self, text):
            return "fr" if "Deux" in text else "en"

    Detector.path.write_bytes(b"mock")
    identifier = Detector()
    monkeypatch.setenv("MLOPD_LID_MODEL", str(Detector.path))
    monkeypatch.setattr(v18_run, "default_identifier", lambda: identifier)
    monkeypatch.setattr(v18_report.langid, "default_identifier", lambda: identifier)
    orig_version = v18_run.importlib.metadata.version
    monkeypatch.setattr(
        v18_run.importlib.metadata,
        "version",
        lambda name: "test" if name == "fasttext-wheel" else orig_version(name),
    )
    monkeypatch.setattr(v18_run.v18, "lexicon", lambda *_: {lang: [7 + i] for i, lang in enumerate(L10)})
    monkeypatch.setattr(
        v18_lid, "whole", lambda detector, text: (detector.predict(text), {detector.predict(text): 1.0})
    )
    monkeypatch.setattr(Runtime, "student_prompt", lambda self, p: [4, 5])
    monkeypatch.setattr(
        Runtime,
        "decode",
        lambda self, ids: ["Two.\n#### 2", "Deux.\n#### 2", "One.\n#### 1", "#### 1"][ids[0] - 7],
    )
    monkeypatch.setattr(
        Runtime,
        "sample",
        lambda self, network, prompts, seeds, **kw: [
            dict(response_ids=[7 + i % 4, 4, 5], truncated=False) for i in range(len(seeds))
        ],
    )
    cfg = read_json("configs/grid.json")
    data = v18_run.Dataset.load(cfg["paths"]["mgsm_data"], splits=cfg["splits"])
    ids = data.splits(0, "mgsm-en")["S0"]
    model = dict(
        coef=[-1.0] + [0.0] * 8,
        intercept=0.5,
        cutoff=0.0,
        fit_ids=ids[:128],
        tune_ids=ids[128:192],
        test_ids=ids[192:],
        data=data.sha256,
        lid=sha256_file(Detector.path),
    )
    write_json(tmp_path / "gate.json", model)
    out = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v18_run",
            "--profile",
            "screen",
            "--out",
            str(out),
            "--model",
            str(grid_env["models"]["Qwen3-0.6B"]),
            "--teacher",
            str(grid_env["models"]["Qwen3-1.7B"]),
            "--lid-model",
            str(tmp_path / "gate.json"),
        ],
    )
    old_threads = torch.get_num_threads()
    old_det = torch.are_deterministic_algorithms_enabled()
    old_backends = [
        x()
        for x in (
            torch.backends.cuda.flash_sdp_enabled,
            torch.backends.cuda.mem_efficient_sdp_enabled,
            torch.backends.cuda.cudnn_sdp_enabled,
        )
    ]
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    try:
        v18_run.main()
        initial = sha256_file(out / "references.json")
        v18_run.main()
        assert sha256_file(out / "references.json") == initial
        results = v18_report.export([out], tmp_path / "report")
        assert set(results) == set(v18_teacher.ARMS + v18_teacher.DECISIONS)
        assert results["opd-then-rl"]["cumulative_update"] == 20
        assert results["random"]["teacher_sequences"] == results["mismatch"]["teacher_sequences"]
        assert results["teacher-decision"]["ref_count"] == 10
        assert results["teacher-ratio"]["ref_seconds"] == results["teacher-decision"]["ref_seconds"]
        assert results["question-decision"]["ref_seconds"] == 0.0
        assert len(read_jsonl(tmp_path / "report/training.jsonl")) == 120
        with (tmp_path / "report/gate_replay.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 80
        with pytest.raises(ValueError, match="duplicate"):
            v18_report.export([out, out], tmp_path / "other")
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_det)
        for f, value in zip(
            (
                torch.backends.cuda.enable_flash_sdp,
                torch.backends.cuda.enable_mem_efficient_sdp,
                torch.backends.cuda.enable_cudnn_sdp,
            ),
            old_backends,
            strict=True,
        ):
            f(value)
