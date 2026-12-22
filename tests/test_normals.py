import numpy as np
import pyarrow as pa
import pytest

from normals import attach, match
from profile_probe import redraw


def test_ragged_points_keep_published_order_and_normal_sign(tmp_path):
    site = "0009B_2_3_4"
    spec = {site: {"index": [2, 3, 4], "segments": ["a", "b"]}}
    xyz = np.array([[13, 17, 20.5], [3, 5, 7], [8, 11, 12]], "f4")
    np.savez(
        tmp_path / (site + ".npz"),
        xyz=xyz,
        normal=np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], "f4"),
        segment=[0, 1, 0],
        y=[1, 0, 1],
    )
    coords = pa.array(
        [[[263, 389, 515]], [[268, 395, 520], [276.5, 401, 525]]],
        type=pa.list_(pa.list_(pa.float32(), 3)),
    )
    trial = pa.table(
        {
            "points_zyx": coords,
            "scribble_id": [site + ":b:no_ink", site + ":a:ink"],
            "label": ["no_ink", "ink"],
        }
    )
    enriched, data = attach(trial, spec, tmp_path)
    assert enriched["normals_zyx"].to_pylist() == [[[-1, 0, 0]], [[0, 1, 0], [0, 0, 1]]]
    assert data["voxel_zyx"].tolist() == [[7, 5, 3], [12, 11, 8], [20, 17, 13]]
    assert data["ink"].tolist() == [0, 1, 1]
    assert data["point_id"].tolist() == [1, 2, 0]
    with pytest.raises(ValueError, match="voxel collision"):
        attach(pa.concat_tables([trial, trial]), spec, tmp_path)


def test_draws_match_each_stratum_even_if_no_points_survive():
    weights = np.array([4, 0, 1, 2, 0, 0, 0, 4, 4, 4, 4], "u1")
    groups = [np.arange(4), np.arange(4, 7), np.arange(7, 11)]
    for seed in range(8):
        uniform, soft = redraw(weights, groups, seed)
        for ids in groups:
            assert uniform[ids].sum() == soft[ids].sum()
        assert not (uniform | soft)[weights == 0].any()
        assert soft[weights == 4].all()


def test_no_nearest_neighbor_fallback_for_unknown_or_ambiguous_points():
    xyz = np.ones((1, 3), "f4")
    with pytest.raises(ValueError, match="not in"):
        match(xyz, np.nextafter(xyz, np.float32(2)))
    with pytest.raises(ValueError, match="duplicate"):
        match(np.repeat(xyz, 2, axis=0), xyz)
