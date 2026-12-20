import numpy as np
import pytest
import torch

from rescue_delta import difference
from rescue_delta_score import ALL, DELTA, evaluate, matched_changes
from rescue_v3 import validate_pair
from rescue_v3_score import MODELS, PLAN, decision, paired


def test_subtracting_the_control_cancels_shared_drift_and_rejects_changed_buffers():
    stock = {"weight": torch.tensor([5.0, -2.0]), "counter": torch.tensor(3)}
    control = {**stock, "weight": torch.tensor([9.0, -3.0])}
    treated = {**stock, "weight": torch.tensor([9.0, -1.0])}
    merged = difference(stock, treated, control)
    torch.testing.assert_close(merged["weight"], torch.tensor([5.0, 0.0]))
    with pytest.raises(ValueError, match="buffer"):
        difference(stock, {**treated, "counter": torch.tensor(4)}, control)


def test_fixed_fp_diagnostic_does_not_break_ties_and_counts_lost_strokes():
    truth = np.array([True, True, True, True, True, False, False])
    stock = [100, 99, 98, 90, 12, 93, 80]
    tied = [100, 100, 91, 80, 99, 91, 91]
    scores = np.array([stock, tied, stock, tied], "u2")
    result = matched_changes(truth, scores)
    assert result["stock_fp"] == 1 and result["stock_tp"] == 4
    assert result["models"]["delta"] == {"fp": 0, "rescued": 1, "lost": 2, "net": -1}
    scores[1, -2:] = 65535
    assert matched_changes(truth, scores)["models"]["uncertain"]["rescued"] == 0


def test_difference_decision_uses_only_the_separate_scrolls():
    rows = [
        {
            "sid": sid,
            "model": m,
            "ap": 0.8 if m == "delta" and sid in DELTA["views"] else 0.7,
            "auc": 0.9,
            "fpr": 0.12,
        }
        for sid in {**PLAN["views"], **DELTA["views"]}
        for m in ALL
    ]
    assert evaluate(rows)["passes"]
    next(
        r for r in rows if r["sid"] == "z11_hand_strokes_v1" and r["model"] == "delta"
    )["fpr"] = 0.13
    assert not evaluate(rows)["passes"]


def test_no_label_flips_or_training_on_empty_ct_with_matched_class_counts():
    ct = np.ones((2, 17, 128, 128), "u1")
    m = np.zeros((2, 2, 128, 128), "u1")
    m[:, 0, 0, :4] = [2, 1, 0, 0]
    m[:, 1, 0, :4] = [0, 0, 2, 1]
    validate_pair(ct, m)
    m[1, 1, 0, :4] = [1, 0, 2, 0]
    with pytest.raises(ValueError, match="flip"):
        validate_pair(ct, m)
    m[1, 1, 0, :4] = [0, 0, 2, 1]
    ct[0, :, 0, 2] = 0
    with pytest.raises(ValueError, match="missing CT"):
        validate_pair(ct, m)
    m[0, 1, 0, 2] = 0
    m[1, 1, 0, 4] = 2
    with pytest.raises(ValueError, match="quotas"):
        validate_pair(ct, m)


def test_full_resolution_scores_preserve_ties_and_global_block_origin():
    label = np.array([[1, 2, 0, 2, 1]], "u1")
    scores = np.array(
        [[0, 65535, 65535, 0], [400, 400, 400, 400], [65535, 0, 0, 65535]], "u2"
    )
    metrics, intervals = paired(label, [0, 510], scores, np.random.default_rng(4))
    np.testing.assert_allclose(metrics["ap"], [1, 0.5, 0.5])
    np.testing.assert_allclose(metrics["fpr"], [0, 1, 1])
    assert intervals["blocks"] == 2
    np.testing.assert_allclose(intervals["ap_delta_95"]["base"], [-0.5, -0.5])
    np.testing.assert_allclose(intervals["ap_delta_95"]["uncertain"], [0, 0])
    four = np.vstack([scores, scores[0]])
    _, stats = paired(
        label, [0, 510], four, np.random.default_rng(3), [*MODELS, "delta"]
    )
    np.testing.assert_allclose(stats["ap_delta_95"]["opposing_fine"], [0.5, 0.5])
    _, one = paired(label, [0, 0], scores, np.random.default_rng(4))
    assert one["ap_delta_95"] is None
    with pytest.raises(ValueError, match="supervised pixel"):
        paired(label, [0, 510], scores[:, :-1], np.random.default_rng(4))


def test_object_loss_or_excessive_fpr_cannot_hide_behind_overlapping_views():
    rows = [
        {
            "sid": sid,
            "model": model,
            "ap": 0.72 if model == "opposing_fine" else 0.71,
            "auc": 0.8,
            "fpr": 0.2,
        }
        for sid in PLAN["views"]
        for model in MODELS
    ]
    assert decision(rows)["recommend"]
    row = next(r for r in rows if r["sid"] == "w058" and r["model"] == "opposing_fine")
    row["ap"] = 0.695
    assert not decision(rows)["recommend"]
    row["ap"] = 0.72
    row["fpr"] = 0.23
    assert not decision(rows)["recommend"]
    with pytest.raises(ValueError, match="incomplete"):
        decision(rows[:-1])
