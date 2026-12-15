import numpy as np
import pytest

import score
from blocks import cells, interpolate, shift
from canvases import permitted, register
from mask_check import area_at
from pairs import match, snap
from score import binary, decision


def test_never_connect_across_missing_mesh_node():
    y, x = np.indices((2, 3))
    xyz = np.stack([100 + x * 20, 200 + y * 20, 30 + 0 * x], axis=-1).astype("f4")
    xyz[0, 2] = -1
    where, corners = cells(xyz)
    assert where.tolist() == [[0, 0]]
    p, n, area = interpolate(corners, np.array([[0.25, 0.75]]))
    np.testing.assert_allclose(p, [[115, 205, 30]])
    np.testing.assert_allclose(n, [[0, 0, 1]])
    assert area[0] == 400


def test_map_from_registered_native_back_to_area_resize():
    info = {"native_hw": [1000, 2000], "fine_hw": [4000, 6000]}
    fine = np.array([2000, 3000])
    ratio = np.array([0.25, 1 / 3])
    native = (fine + 10.5) * ratio - 10.5
    resized = (fine + 0.5) * ratio - 0.5
    np.testing.assert_allclose(native + shift(info), resized)


def test_register_drops_unsupported_edges_without_wrapping_or_creating_blanks():
    source = np.ones((40, 40), dtype="u1")
    source[11, 14] = 3
    source[12, 15] = 0
    source[7, 8] = 0
    valid = np.ones((2, 2), bool)
    valid[0, 1] = False
    result = register(source, valid, [7.2, 7.6])
    assert result[4, 6] == 2 and result[5, 7] == 0 and result[7, 8] == 0
    assert result[22, 5] == 1 and result[5, 22] == 0
    assert not result[-7:].any() and not result[:, -8:].any()


def test_exclusion_uses_whole_quad_not_just_vertices_at_its_origin():
    y, x = np.indices((3, 3))
    xyz = np.stack([120 + 20 * x, 40 + 20 * y, 120 + 20 * y], axis=-1).astype("f4")
    assert not permitted(xyz, 128, None).any()
    assert not permitted(xyz, 256, {(1, 0, 1)})[0, 0]
    assert permitted(xyz, 256, {(2, 0, 1)})[0, 0]


def test_teacher_area_at_uneven_resize():
    a = np.arange(120, dtype="u1").reshape(10, 12)
    result = area_at(a, np.array([[0, 1, 2], [0, 1, 3]]), (3, 4))
    np.testing.assert_allclose(
        result, [a[:4, :3].mean(), a[3:7, 3:6].mean(), a[6:10, 9:].mean()]
    )


def test_reject_duplicate_and_intervening_layer():
    ct = np.full((64, 64, 64), 30, "u1")
    ct[:, :, 10:16] = 160
    ct[:, :, 22:28] = 160
    ct[:, :, 36:42] = 160
    p = np.array([[10, 32, 32], [22, 32, 32], [36, 32, 32]], "f4")
    n = np.tile([1.0, 0.0, 0.0], (3, 1))
    fitted, _, ok = snap(ct, p, n)
    assert ok.all()
    ij, _ = match(ct, fitted, n, np.arange(3))
    assert (0, 1) in set(map(tuple, ij)) and (0, 2) not in set(map(tuple, ij))
    ij, dup = match(ct, np.vstack([p[0], p[0] + [0.5, 0, 0], p[1]]), n, np.arange(3))
    assert dup.tolist() == [True, True, False] and not len(ij)


def test_missing_or_constant_evidence_is_not_a_label():
    ct = np.full((40, 40, 40), 110, "u1")
    _, _, ok = snap(ct, np.array([[20, 20, 20]]), np.array([[0, 1, 0]]))
    assert not ok[0]


def test_reference_panel_keeps_ignored_pixels_distinct(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(score, "OUT", tmp_path)
    data = {
        "shape": (1, 3),
        "pixel": np.arange(3),
        "label": np.array([-1, 0, 1], dtype="i1"),
    }
    score.draw({"scroll": "control", "segment": "strip"}, data, {"reference": None})
    with Image.open(tmp_path / "strip.png") as im:
        row = np.array(im)[26, :3]
    assert row[0, 2] > row[0, 0] and not row[1].any() and np.all(row[2] == 255)


def test_ties_are_neither_wins_nor_silent_exclusions():
    metric = binary(np.array([1, 0, 1, 0]), np.array([0.8, 0.8, 0.5, 0.2]))
    assert metric["auc"] == pytest.approx(0.625)
    assert metric["ap"] == pytest.approx((0.5 + 2 / 3) / 2)
    with pytest.raises(ValueError, match="both classes"):
        binary(np.array([0]), np.array([0.2]))
    stat = decision(np.array([[3, 3], [3, 0], [2, 1], [1, 1], [1, 0]]))
    assert (
        stat["recall"] == 1
        and stat["fpr"] == pytest.approx(0.6)
        and stat["ordering"] == pytest.approx(0.8)
    )
