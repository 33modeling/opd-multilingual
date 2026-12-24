"""Check decision calibration and compare paired errors by resampling original question IDs."""

import argparse
from itertools import chain, product
from pathlib import Path

import numpy as np

from .util import L10, read_json, sha256_json, write_json
from .v18_lid import metrics


def audit(model, result):
    parts = [model[k + "_ids"] for k in ("fit", "tune", "test")]
    if (
        list(map(len, parts)) != [128, 64, 64]
        or len(set(chain.from_iterable(parts))) != 256
        or sha256_json(model) != result["model_hash"]
    ):
        raise ValueError("overlap or wrong model")
    cases = list(product(parts[2], L10, L10))
    if cases != list(map(tuple, result["cases"])):
        raise ValueError("incomplete or reordered parallel questions")
    rows = [dict(mismatch=int(a != b)) for _, a, b in cases]
    truth = np.array([r["mismatch"] for r in rows], dtype=bool)
    scores = {}
    for method, pred in result["predictions"].items():
        if len(pred) != len(cases) or metrics(rows, pred) != result["results"][method]["pooled"]:
            raise ValueError("invalid predictions or error counts")
        err = np.array(pred, dtype=bool) != truth
        scores[method] = 0.5 * (err[truth].reshape(64, 90).mean(1) + err[~truth].reshape(64, 10).mean(1))
    draws = np.random.default_rng(781).integers(64, size=(20000, 64))
    comparisons = {}
    for name in ("ratio-50", "whole"):
        diff = scores["decision"] - scores[name]
        comparisons[name] = dict(
            delta=float(diff.mean()),
            ci95=np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist(),
            better=int((diff < 0).sum()),
            worse=int((diff > 0).sum()),
            tied=int((diff == 0).sum()),
        )
    return dict(
        seed=781,
        resamples=len(draws),
        unit="original_ID",
        score="decision minus comparator, balanced error",
        comparisons=comparisons,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    root = cli.parse_args().root
    report = audit(read_json(root / "lid-model.json"), read_json(root / "lid-test.json"))
    print(report)
    write_json(root / "paired.json", report)
