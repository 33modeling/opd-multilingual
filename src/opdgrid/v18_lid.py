"""Cheap learned language agreement, evaluated by parallel ID on development questions only."""
import argparse
import os
from pathlib import Path
import time

import numpy as np

from .data import Dataset
from .tasks import langid
from .util import L10, read_json, sha256_file, sha256_json, write_json


def text_body(text):
    return " ".join(langid.clean(langid.body_text(text)).split())


def whole(lid, text):
    body = text_body(text)
    if not any(c.isalpha() for c in body):
        return None, {}
    scores = lid.model.f.predict(body, 10, 0., "strict")
    scores = {label.removeprefix("__label__"): float(p) for p, label in scores}
    return max(scores, key=scores.get, default=None), scores


def features(lid, text, target):
    body = text_body(text)
    top, probs = whole(lid, text)
    if top is None or target not in L10:
        return None
    ratio = langid.ratio_of(body, target, lid)
    if ratio is None:
        return None
    p = probs.get(target, 0.)
    other = max((v for k, v in probs.items() if k != target), default=0.)
    return [ratio, p, other, float(top == target), float(target in ("ja", "zh")),
            float(target in langid.LATIN), min(len(body), 100)/100., ratio*p, ratio*other]


def decide(lid, text, lang, model):
    x = features(lid, text, lang)
    if x is None:
        return None
    return float(model["intercept"] + sum(a*b for a, b in zip(model["coef"], x)))


def cases(dataset, ids, lid):
    for i in ids:
        for src in L10:
            text = dataset.problem(i, "mgsm-"+src)["question"]
            for tgt in L10:
                x = features(lid, text, tgt)
                if x is None:
                    raise ValueError(f"no language signal on {i} {src}")
                yield dict(id=i, source=src, target=tgt, mismatch=int(src != tgt), x=x)


def fit(rows):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=1., class_weight="balanced", random_state=0, max_iter=500)
    clf.fit([r["x"] for r in rows], [r["mismatch"] for r in rows])
    return dict(coef=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]))


def score_rows(rows, model):
    x = np.array([r["x"] for r in rows])
    return x @ model["coef"] + model["intercept"]


def metrics(rows, pred):
    y = np.array([r["mismatch"] for r in rows], dtype=bool)
    pred = np.array(pred, dtype=bool)
    wrong_call = int((~y & pred).sum())
    missed = int((y & ~pred).sum())
    return dict(same=int((~y).sum()), different=int(y.sum()), false_calls=wrong_call, missed=missed,
                balanced_error=float((wrong_call / (~y).sum() + missed / y.sum())/2))


def run(root):
    cfg = read_json("configs/grid.json")
    data = Dataset.load(cfg["paths"]["mgsm_data"], splits=cfg["splits"])
    ids = data.splits(0, "mgsm-en")["S0"]
    if len(ids) != 256 or len(set(ids)) != 256:
        raise ValueError("expected 256 source questions")
    lid = langid.default_identifier()
    # Split before forming ordered language pairs. No translations of a test ID in fit or tuning.
    begun = time.perf_counter()
    sets = [list(cases(data, part, lid)) for part in (ids[:128], ids[128:192], ids[192:])]
    training, validation, test = sets
    model = fit(training)
    z = score_rows(validation, model)
    thresholds = np.linspace(-10., 10., 401)
    cutoff = min(thresholds, key=lambda c: (metrics(validation, z > c)["balanced_error"], abs(c)))
    model.update(cutoff=float(cutoff), data=data.sha256, lid=sha256_file(os.environ["MLOPD_LID_MODEL"]),
                 fit_ids=ids[:128], tune_ids=ids[128:192], test_ids=ids[192:])
    methods = {f"ratio-{k}": [r["x"][0] < k/100 for r in test] for k in (30, 50, 70, 90)}
    methods["whole"] = [not r["x"][3] for r in test]
    methods["decision"] = (score_rows(test, model) > cutoff).tolist()
    summary = {}
    for method, pred in methods.items():
        summary[method] = {"pooled": metrics(test, pred), "by_target": {}}
        for tgt in L10:
            pairs = [(r, y) for r, y in zip(test, pred) if r["target"] == tgt]
            summary[method]["by_target"][tgt] = metrics([r for r, _ in pairs], [y for _, y in pairs])
    write_json(root/"lid-model.json", model)
    write_json(root/"lid-test.json", dict(model_hash=sha256_json(model), results=summary,
                                          total_seconds=time.perf_counter()-begun, predictions=methods,
                                          cases=[(r["id"], r["source"], r["target"]) for r in test]))
    for k, v in summary.items():
        print(k, v["pooled"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)


def classify(arm, samples, problem_lang, reference, lid, model):
    """Frozen before reading any teacher token score for these samples."""
    target = problem_lang if arm == "question-decision" else reference
    if arm not in ("question-decision", "teacher-decision", "teacher-ratio"):
        raise ValueError("invalid decision arm")
    if arm == "teacher-ratio":
        values = [langid.language_metrics(s["text"], target, identifier=lid)["r"] if target in L10 else None
                  for s in samples]
        return [i for i, x in enumerate(values) if x is not None and x < langid.MATCH_THRESHOLD], values
    values = [decide(lid, s["text"], target, model) for s in samples]
    return [i for i, x in enumerate(values) if x is not None and x > model["cutoff"]], values


def reference_panel(rt, data, manifest, lid, path):
    """One generated teacher answer per training input. Never labels held-out evaluations."""
    import torch
    from .resume import saved_sample
    from .v18_teacher import teacher_device
    from .util import stable_seed

    key = sha256_json(manifest)
    steps = manifest["steps"]
    seeds = [stable_seed("v18-language", manifest["seed"], s["item"], s["unit"]) for s in steps]
    if path.exists():
        panel = read_json(path)
        refs = panel["references"]
        if (panel["manifest"] != key or len(refs) != len(steps)
                or any(refs.get(s["item"], {}).get("seed") != seed
                       or refs[s["item"]]["unit"] != s["unit"] for s, seed in zip(steps, seeds))):
            raise ValueError("stale cached references")
        return panel
    partial = path.with_name(f"{path.stem}.{key}.partial.jsonl")
    resumed = partial.exists() and partial.stat().st_size > 0
    cap = manifest["settings"]["train_cap"]
    started = time.perf_counter()
    prompts = [rt.student_prompt(data.problem(s["item"], s["unit"])) for s in steps]
    with teacher_device(rt, manifest["swap"]) as teacher:
        generated = saved_sample(rt, teacher, prompts, seeds, max_new=cap, batch_seqs=2,
                                 role="teacher", path=partial)
    if rt.device.type == "cuda":
        torch.cuda.synchronize(rt.device)
    refs = {}
    for s, output, seed, prompt in zip(steps, generated, seeds, prompts):
        answer = rt.decode(output["response_ids"])
        code, _ = whole(lid, answer)
        refs[s["item"]] = dict(unit=s["unit"], lang=code, text=answer, seed=seed, prompt_tokens=len(prompt),
                                tokens=len(output["response_ids"]), truncated=output["truncated"])
    panel = dict(manifest=key, references=refs, seconds=time.perf_counter()-started)
    if resumed:
        panel["resumed"] = True   # seconds covers only the final session
    if getattr(rt, "guard", None):
        rt.guard()
    write_json(path, panel)
    partial.unlink(missing_ok=True)
    return panel
