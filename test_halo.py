import numpy as np
import pytest
import torch

from halo import layout, window
from halo_build import footprint, neighborhoods
from halo_score import MODELS, decision
from rescue_v3 import center
from v3_reader import transform


def test_window_requires_each_neighbor_and_uses_the_native_row_column_order():
    tiles = [(r * 128, c * 128) for r in range(3) for c in range(3)]
    legal = set(tiles)
    assert neighborhoods(tiles, legal) == {(128, 128): tiles}
    assert not neighborhoods(tiles, legal - {(0, 256)})
    index = np.arange(9).reshape(1, 3, 3)
    origins = np.array(tiles)
    centers = np.array([[128, 128]])
    layout(centers, origins, index)
    with pytest.raises(ValueError, match="misaligned"):
        layout(centers, origins, index.transpose(0, 2, 1))
    with pytest.raises(ValueError, match="index"):
        layout(centers, origins, index - 1)
    d = {
        "tiles": index,
        "ct": np.broadcast_to(
            np.arange(9, dtype="u1")[:, None, None, None], (9, 17, 128, 128)
        ),
    }
    field = window(d, 0)
    np.testing.assert_array_equal(field[16, ::128, ::128], np.arange(9).reshape(3, 3))
    assert (field[:, 128:256, 128:256] == 4).all()


def test_high_corner_can_veto_an_otherwise_complete_slab():
    grid = np.full((8, 8, 3), 100, dtype="f4")
    grid[-1, -1, 2] = 3701.5
    lo, hi = footprint(grid, 0, 0)
    assert lo[0] == 91 and hi[0] == 3712
    grid[-1, -1, 2] = 3702.25
    with pytest.raises(ValueError, match="bounds"):
        footprint(grid, 0, 0)


def test_only_the_transformed_center_can_affect_supervision_or_anchor():
    x = (
        torch.arange(384 * 384, dtype=torch.float32)
        .reshape(1, 1, 384, 384)
        .requires_grad_()
    )
    mask = x[0, 0, 128:256, 128:256]
    for code in range(8):
        torch.testing.assert_close(center(transform(x, code)), transform(mask, code))
    center(x).sum().backward()
    assert x.grad.sum() == 128**2 and center(x.grad).min() == 1
    assert torch.equal(center(mask[None, None]), mask)


def test_one_seed_or_object_cannot_hide_a_loss():
    views = {"a": "1", "b": "1", "c": "2", "d": "3", "e": "4"}
    rows = [
        {
            "sid": sid,
            "model": model,
            "ap": 0.8 if model.startswith("384_opposing_fine") else 0.7,
            "auc": 0.8,
            "fpr": 0.1,
        }
        for sid in views
        for model in MODELS
    ]
    assert decision(rows, views)["recommend"]
    for row in rows:
        if row["sid"] == "e" and row["model"] == "base":
            row["ap"] = 0.81
    result = decision(rows, views)
    assert result["context_helpful"] and not result["recommend"]
    for row in rows:
        if row["model"] == "384_opposing_fine-137":
            row["ap"] = 0.69
    assert not decision(rows, views)["context_helpful"]
    with pytest.raises(ValueError, match="incomplete"):
        decision(rows[:-1], views)
