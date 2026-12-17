import numpy as np
import pytest

from gap_sampling import gap_mask, triples
from gap_score import decision

ORIGIN = np.array([128, 256, 384], "i4")
# Parent rows: local ZYX, normal along +Z (1) or -Z (-1), ink (1) or blank (0). Each
# group owns a 32-cube cell; steps are signed along the oriented normal.
PARENTS = np.array(
    [
        # Ink 0 passes a 12 two voxels from an anchor beyond the cube face (-6), a 3 next
        # to a masked 0 (-4, -3) and a 5 next to an 81 (+3), then takes the first of two
        # 60s (+5, next to an 80 and 2.83 voxels from an anchor). Blank 1 has 60 at +5.
        [7, 10, 10, 1, 1],
        [7, 10, 20, 1, 0],
        # Equal gray and step split by the z=32 cell face (2, 3), or one cell at +3 and
        # -3 (4, 5): no pairs.
        [28, 80, 80, 1, 1],
        [29, 80, 88, 1, 0],
        [104, 40, 100, 1, 1],
        [104, 40, 110, 1, 0],
        # Facing ink 6 and blank 7 share their darkest voxel, so both fall back to -3.
        [40, 100, 40, 1, 1],
        [46, 100, 40, -1, 0],
        # Ink 8 reaches z=74 at +3 and +4 (73.5 and 74.5 round even) and keeps +3. It is
        # also ink 9's darkest, so 9 is dropped, not paired with blank 11 at -3.
        [70.5, 20, 70, 1, 1],
        [77, 20, 70, -1, 1],
        [71, 20, 80, 1, 0],
        [77, 20, 90, -1, 0],
        # Inks 12, 13 and blanks 14-16 all at +4; ink 17's +4 offset is a rounded anchor.
        [10, 100, 100, 1, 1],
        [10, 110, 100, 1, 1],
        [10, 120, 100, 1, 0],
        [10, 120, 110, 1, 0],
        [10, 110, 110, 1, 0],
        [10, 100, 110, 1, 1],
    ],
    "f4",
)
EXTRA = [[-1, 10, 10], [12, 12, 12], [14, 100, 110]]  # anchors besides the parents


def scene():
    # Elsewhere 61..80: too bright to sample, never a veto.
    ct = np.random.default_rng(0).integers(61, 81, (128, 128, 128), dtype=np.uint8)
    ct[1, 10, 10], ct[3, 10, 10], ct[4, 10, 10], ct[10, 10, 10] = 12, 3, 0, 5
    ct[10, 11, 10], ct[12, 10, 11] = 81, 80
    ct[12, 10, 10] = ct[13, 10, 10] = ct[12, 10, 20] = 60
    ct[31, 80, 80] = ct[32, 80, 88] = 20
    ct[107, 40, 100] = ct[101, 40, 110] = 25
    ct[43, 100, 40], ct[37, 100, 40], ct[49, 100, 40] = 10, 15, 15
    ct[74, 20, 70] = ct[74, 20, 80] = 10
    ct[80, 20, 70] = ct[80, 20, 90] = 20
    ct[14, [100, 110, 120, 120, 110], [100, 100, 100, 110, 110]] = 40
    return ct


def test_triples_pair_darkest_checked_offsets_within_cell_and_signed_step():
    ct = scene()
    local, y = PARENTS[:, :3], PARENTS[:, 4].astype("u1")
    xyz = (local + ORIGIN).astype("f4")
    n = np.outer(PARENTS[:, 3], [1, 0, 0]).astype("f4")
    anchors = np.vstack([local, EXTRA]).astype("f4")
    rng = np.random.default_rng(17122026)
    parent, voxel, gray, step = triples(ct, xyz, n, y, anchors, ORIGIN, rng)
    # Blind, blank and ink columns: each its parent's offset at the shared step, rounded
    # to even, in one 32-cube cell, never on a rounded anchor and never reused.
    assert voxel.dtype == np.uint8 and voxel.shape == (len(step), 3, 3)
    np.testing.assert_array_equal(y[parent], np.tile([1, 0, 1], (len(step), 1)))
    offset = np.rint(xyz[parent] + step[:, None, None] * n[parent]) - ORIGIN
    np.testing.assert_array_equal(voxel, offset)
    assert (voxel // 32 == voxel[:, :1] // 32).all()
    np.testing.assert_array_equal(gray, ct[tuple(np.moveaxis(voxel, -1, 0))])
    known = set(map(tuple, np.rint(anchors).astype(int).tolist()))
    for column in voxel.transpose(1, 0, 2).tolist():
        used = set(map(tuple, column))
        assert len(used) == len(column) and not used & known
    found = sorted(zip(parent[:, 2].tolist(), parent[:, 1].tolist(), step.tolist()))
    assert found[:3] == [(0, 1, 5), (6, 7, -3), (8, 10, 3)]  # (ink, blank, step)
    (i, b, s), (j, c, t) = found[3:]
    assert (i, j, s, t) == (12, 13, 4, 4) and {b, c} <= {14, 15, 16}
    # Rounded anchors and reuse leave each cell and step only its checked inks' voxels.
    assert sorted(voxel[:, 0].tolist()) == sorted(voxel[:, 2].tolist())


def test_crossing_one_gray_bin_drops_the_whole_triple():
    ct = np.full((128,) * 3, 70, "u1")
    anchors = np.array([[10, 8, 8], [10, 8, 22]], "f4")
    n = np.array([[1, 0, 0], [1, 0, 0]], "f4")
    ct[14, 8, 8] = 47
    for value, pairs in [(40, 1), (48, 0)]:
        ct[14, 8, 22] = value
        p, v, gray, step = triples(
            ct,
            anchors + ORIGIN.astype("f4"),
            n,
            np.array([1, 0]),
            anchors,
            ORIGIN,
            np.random.default_rng(17),
        )
        assert p.shape == gray.shape == (pairs, 3)
        assert v.shape == (pairs, 3, 3)
        assert step.tolist() == [4] * pairs


def test_gap_mask_keeps_dark_voxels_with_six_known_neighbors_and_clearance():
    ct = np.full((8, 9, 10), 70, "u1")  # too bright to keep, never a veto
    ct[2, 2, 2], ct[2, 2, 3], ct[2, 2, 6] = 60, 80, 61
    ct[2, 6, 2], ct[2, 7, 2], ct[5, 2, 2], ct[5, 2, 1], ct[5, 2, 6] = 50, 81, 50, 0, 0
    ct[5, 6, 2] = ct[5, 6, 6] = ct[0, 4, 4] = ct[1, 4, 9] = ct[7, 4, 4] = 40
    anchors = np.array([[5, 7.5, 4], [5, 6, 8.4]], "f4")
    voxel = np.array(
        [
            [2, 2, 2],  # 60 beside an 80
            [2, 2, 6],  # 61
            [5, 6, 2],  # anchor exactly 2.5 away
            [2, 6, 2],  # beside an 81
            [5, 2, 2],  # beside a masked 0
            [5, 2, 6],  # masked 0
            [5, 6, 6],  # anchor 2.4 away
            [0, 4, 4],  # on a cube face
            [1, 4, 9],  # on a cube face
            [-1, 4, 4],  # outside, would wrap to a 40
            [8, 4, 4],  # outside
            [2, 2, 2],  # repeats answer in place
            [5, 2, 6],
        ]
    )
    mask = gap_mask(ct, voxel, anchors)
    np.testing.assert_array_equal(mask, [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0])
    empty = gap_mask(ct, voxel[:0], anchors)
    assert mask.dtype == empty.dtype == bool and empty.shape == (0,)


def test_groups_key_cells_by_site_and_crops_stay_inside_the_cube():
    pytest.importorskip("torch")
    import gap_reader

    # Edge coordinates 0, 31, 32, 95, 96 and 127, then random rows sharing cells.
    edges = [[0, 31, 32], [95, 96, 127], [127, 127, 127], [31, 0, 63], [96, 95, 0]]
    edges += [[1, 2, 33], [31, 31, 32]]
    rng = np.random.default_rng(64)
    site = np.concatenate([[2, 0, 326, 2, 0, 2, 0], rng.choice([0, 2, 326], 500)])
    voxel = np.vstack([edges, rng.integers(0, 128, (500, 3))]).astype("u1")
    key, by_cell = gap_reader.groups(site.astype("i2"), voxel)
    np.testing.assert_array_equal(key[:7], [129, 47, 20927, 129, 56, 129, 1])
    assert sorted(by_cell) == np.unique(key).tolist()
    for k, rows in by_cell.items():
        np.testing.assert_array_equal(rows, np.flatnonzero(key == k))
    lo = np.array([0, 24, 56, 80])  # 8 voxels before each cell, clamped to 0..128-48
    for z, y, x in np.ndindex(4, 4, 4):
        origin = gap_reader.crop_origin(326 * 64 + 16 * z + 4 * y + x)
        np.testing.assert_array_equal(origin, lo[[z, y, x]])


def test_query_samples_native_voxels_on_the_stride_two_lattice_of_any_crop():
    torch = pytest.importorskip("torch")
    from reader import query

    # Native XYZ; logit i covers voxels 2i and 2i + 1, so voxel p sits at p / 2 - 1/4.
    xyz = torch.tensor([[[17.3, 5.6, 30.25], [0.5, 46.5, 9.0]]])
    for size in (48, 128):  # gap crop and legacy block
        r = torch.arange(size // 2, dtype=torch.float32)
        z, y, x = torch.meshgrid(r, r, r, indexing="ij")
        want = (xyz / 2 - 0.25) @ torch.tensor([1.0, 2.0, 4.0])
        got = query((x + 2 * y + 4 * z)[None, None], xyz)
        torch.testing.assert_close(got, want, rtol=0, atol=1e-4)
        # The legacy dense path upsamples to the whole crop; edges clamp the same way.
        shape = (1, 1) + (size // 2,) * 3
        logits = torch.rand(shape, generator=torch.Generator().manual_seed(size))
        dense = torch.nn.functional.interpolate(
            logits, size=size, mode="trilinear", align_corners=False
        )[0, 0]
        v = torch.tensor([[0, 0, 0], [size - 1] * 3, [3, size - 2, 17]])
        got = query(logits, v[None].float())[0]
        torch.testing.assert_close(
            got, dense[v[:, 2], v[:, 1], v[:, 0]], rtol=0, atol=1e-5
        )


def scroll(ap=(0.6, 0.61, 0.62, 0.65), gain=(0.02, 0.02, 0.02), error=0.0, lost=0.0):
    """One object's all-pair scores: seed-mean AP for none, blind, blank and ink; ink
    minus none AP in seeds 42, 93 and 117; and in every seed, ink's rise in
    blank-partner errors and loss of both-ink recovery against none."""
    arms = {}
    for arm, mean in zip(("none", "blind", "blank", "ink"), ap):
        aps = [0.5 + g for g in gain] if arm == "ink" else [0.5] * 3
        harm = {
            "neighbor_error": error if arm == "ink" else 0.0,
            "both_recovered": lost if arm == "none" else 0.0,
        }
        arms[arm] = {
            seed: {"ap": value, **harm}
            for seed, value in zip(("42", "93", "117", "mean"), [*aps, mean])
        }
    return {"all_pairs": arms}


@pytest.mark.parametrize(
    ("a", "b", "recommend"),
    [
        (scroll(), scroll(), True),
        # Equal scroll weight: seed 93 gains more on 0841 than it loses on 1447.
        (scroll(gain=(0.02, 0.03, -0.02)), scroll(gain=(0.02, -0.01, -0.02)), True),
        # A seed tied with none is no advantage, leaving one of three.
        (scroll(gain=(0.02, 0.0, -0.02)), scroll(gain=(0.02, 0.0, -0.02)), False),
        # One reversal on 1447 vetoes though the equal-scroll mean still favours ink.
        (scroll((0.6, 0.61, 0.62, 0.7)), scroll((0.66, 0.61, 0.62, 0.65)), False),
        (scroll((0.6, 0.61, 0.62, 0.7)), scroll((0.6, 0.66, 0.62, 0.65)), False),
        (scroll((0.6, 0.61, 0.62, 0.7)), scroll((0.6, 0.61, 0.65, 0.65)), False),
        # At most 0.01 more blank-partner errors or less both-ink recovery per object.
        (scroll(), scroll(error=0.01), True),
        (scroll(), scroll(error=0.011), False),
        (scroll(), scroll(lost=0.01), True),
        (scroll(), scroll(lost=0.011), False),
    ],
)
def test_decision_needs_ink_ahead_on_both_objects_in_two_seeds_without_harm(
    a, b, recommend
):
    out = decision({"0841": a, "1447": b})
    assert out["recommend"] is recommend and bool(out["failures"]) is not recommend
