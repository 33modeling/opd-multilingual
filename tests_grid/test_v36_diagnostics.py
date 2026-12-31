"""Synthetic per-update checks of the opd-v36 training diagnostics."""
import json

import pytest

from opdgrid.v36_diagnostics import diagnostics


def batch(arm, seed=581, step=1, **fields):
    row = dict(arm=arm, seed=seed, update=step, series="train_batch", status="measured", item=f"train:{step}")
    return {**row, **fields}


def endpoint(arm, seed, r):
    return dict(arm=arm + "-32", seed=seed, series="endpoint", unit="mgsm-bn", status="measured", r=r)


def sketch(x, y):
    return [x, y] + [0.] * 4094


def test_training_averages_updates_then_seeds_and_keeps_rates_as_fractions():
    rows = [
        batch("matched-es", r=[0., 1., None, 0.5], english_r=[0., .5, None, 1.], target_lid_r=[1., .5, None, 0.],
              no_letters=[0, 0, 1, 0], truncated=[0, 1, 0, 0], response_tokens=[16, 60, 8, 28], loss_tokens=64,
              loss_tokens_per_response=[16, 20, 8, 20], prompt_tokens=20, teacher_prompt_tokens=21,
              kl_mean=-.5, loss_kl=-.25, teacher_logprob_gap=.25, gradient_norm=2.),
        batch("matched-es", step=2, r=[1., None, None, None], kl_mean=0, gradient_norm=0),
        batch("matched-es", seed=591, step=2, r=[0., 0., 0., 0.], kl_mean=1),
        batch("es", r=[None] * 4, response_tokens=[12] * 4, kl_mean=.5),
        batch("resume-es", seed=601, r=[1.] * 4),
        batch("matched-es", step=3, status="invalid", kl_mean=100.),
        endpoint("matched-es", 581, 97.),
    ]
    result = diagnostics(iter(rows))
    arm = result["training"]["matched-es"]
    assert set(arm["by_seed"]) == {"581", "591"} and "resume-es" not in result["training"]
    assert arm["first"]["r"] == .5 and arm["by_seed"]["591"]["first"]["r"] is None
    assert arm["mean"]["r"] == .375 and arm["mean"]["kl_mean"] == .375
    assert arm["mean"]["gradient_norm"] == 2 and arm["missing_updates"]["gradient_norm"] == 63
    a = arm["by_seed"]["581"]
    assert a["updates"] == 2 and a["missing_updates"]["r"] == 30
    assert a["mean"]["response_tokens"] == 28 and a["mean"]["prompt_tokens"] == 20
    assert a["mean"]["teacher_prompt_tokens"] == 21 and a["mean"]["loss_tokens"] == 64
    assert a["mean"]["loss_tokens_per_response"] == 16
    assert a["mean"]["truncated"] == a["mean"]["no_letters"] == .25
    assert a["mean"]["target_lid_r"] == a["mean"]["english_r"] == .5
    assert a["mean"]["loss_kl"] == -.25 and a["mean"]["teacher_logprob_gap"] == .25
    old = result["training"]["es"]["mean"]
    assert old["r"] is old["english_r"] is old["loss_kl"] is old["teacher_logprob_gap"] is None
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_projection_pairs_require_same_item_layout_seed_and_update():
    rows = []
    default = {"gradient_layout": "a", "gradient_sketch": sketch(3., 0.), "gradient_norm": 5}
    for step, change in enumerate((
        {"gradient_sketch": sketch(3., 4.)}, {"gradient_sketch": sketch(-1., 0.)}, {"gradient_sketch": sketch(0., 1.)},
        {"gradient_layout": "b"}, {"gradient_layout": None}, {"gradient_sketch": None}, {"gradient_norm": 0.},
        {"gradient_sketch": sketch(0., 0.)}, {"gradient_sketch": sketch(1., float("nan"))},
        {"gradient_sketch": [3., 4.]}, {"item": "other"}, {"item": None}, {"gradient_norm": None},
        {"seed": 591}, {"update": 16},
    ), 1):
        rows += [batch("matched-en", step=step, **default), batch("matched-es", step=step, **default) | change]
    rows += [batch("matched-zh", step=2, **default), batch("matched-ja", step=2, **default),
             batch("en", **default), batch("es", **default)]
    result = diagnostics(rows)
    gradients = result["gradient_cosine"]
    assert len(gradients) == 12 and gradients["es vs en"]["mean"] == 1
    pair = gradients["matched-es vs matched-en"]
    assert pair["first"] == pytest.approx(.6)
    assert pair["mean"] == pytest.approx((.6 - 1 + 0) / 3)
    assert pair["by_seed"]["581"]["pairs"] == 3 and pair["by_seed"]["581"]["missing_updates"] == 29
    assert pair["by_seed"]["591"]["pairs"] == 0 and pair["by_seed"]["591"]["mean"] is None
    assert gradients["matched-ja vs matched-zh"]["first"] is None
    assert gradients["matched-ja vs matched-zh"]["mean"] == 1
    assert "gradient_sketch" not in json.dumps(result, allow_nan=False)


def test_bengali_association_uses_complete_paired_problems_per_predictor():
    rows = []
    for seed in range(1, 7):
        for step in range(1, 33):
            rows.append(batch("matched-en", seed, step, response_tokens=[30] * 4, kl_mean=1., gradient_norm=2.,
                              english_r=[1.] * 4))
            if (seed, step) != (4, 2):
                rows.append(batch("matched-es", seed, step, response_tokens=[30 + seed] * 4, kl_mean=1. - seed,
                                  gradient_norm=2., english_r=[1. - seed/10] * 4 if (seed, step) != (2, 2) else None))
        if seed == 5:
            rows[-1]["item"] = "other"
        rows += [endpoint("matched-es", seed, 50 + 2*seed), endpoint("matched-en", seed, 50)]
    rows.append(endpoint("matched-es", 6, 20))   # duplicate endpoint invalidates the whole cell
    rows += [dict(endpoint("matched-en", 1, 80), unit="mgsm-de"), dict(endpoint("matched-es", 1, 80), arm="matched-es-8")]
    result = diagnostics(reversed(rows))["bengali_association"]
    block = result["matched-es minus matched-en"]
    seeds, c = block["by_seed"], block["correlations"]
    assert seeds["1"]["bengali_r_pp"] == 2 and seeds["3"]["response_tokens"] == 3
    assert seeds["4"]["response_tokens"] is seeds["5"]["response_tokens"] is seeds["6"]["bengali_r_pp"] is None
    assert c["response_tokens"]["pairs"] == 3 and c["response_tokens"]["pearson"] == pytest.approx(1.)
    assert c["kl_mean"]["pearson"] == pytest.approx(-1.)
    assert c["gradient_norm"] == {"pairs": 3, "pearson": None}
    assert c["english_r"] == {"pairs": 2, "pearson": None}
    assert c["loss_kl"] == {"pairs": 0, "pearson": None}
    assert result["es minus en"]["correlations"]["response_tokens"]["pairs"] == 0


def test_duplicate_or_missing_batches_never_fill_missing_measurements():
    rows = [batch("en", gradient_norm=4), batch("en", gradient_norm=5), batch("es", status="missing"),
            batch("en", step=0, gradient_norm=4), batch("en", step=33, gradient_norm=4)]
    r = diagnostics(rows)
    assert r == diagnostics(reversed(rows))
    assert r["training"]["en"]["mean"]["gradient_norm"] is None
    assert r["training"]["es"]["by_seed"]["581"]["updates"] == 0
    assert diagnostics([])["gradient_cosine"]["es vs en"]["first"] is None
