import io

import numpy as np
import pytest

from matched_offline import compact, expand

HALF = 4
SOURCE = np.random.default_rng(841).integers(0, 256, (20, 19, 22), dtype=np.uint8)
# (pair, A/B, ZYX) centres in stored order. In the first cell pair 2's B repeats
# pair 4's A and the other windows partly overlap; the two cells overlap in space.
CENTRES = np.array(
    [
        [[5, 9, 7], [8, 12, 8]],
        [[11, 10, 12], [14, 8, 13]],
        [[13, 11, 16], [9, 7, 11]],
        [[7, 13, 9], [6, 10, 12]],
        [[9, 7, 11], [12, 9, 14]],
    ],
    "i4",
)


def cell(*ids):
    """(ids, (lo, hi)) with the tight window box matched_ct.plan builds."""
    ids = np.array(ids)
    c = CENTRES[ids]
    return ids, (c.min((0, 1)) - HALF, c.max((0, 1)) + HALF + 1)


def window(centre):
    return tuple(slice(c - HALF, c + HALF + 1) for c in centre)


def voxels(ids):
    """A cell's window union, sliced straight from SOURCE, as C-order bytes."""
    touched = np.zeros(SOURCE.shape, bool)
    for centre in CENTRES[ids].reshape(-1, 3):
        touched[window(centre)] = True
    return SOURCE[touched].tobytes()


# Disjoint, interleaved, unsorted ids; the list is out of id and z order. Both
# tight boxes have odd lows, (5, 3, 7) and (1, 5, 3), and corners no window touches.
CELLS = [cell(4, 1, 2), cell(3, 0)]
PATCHES = np.array([[SOURCE[window(c)] for c in pair] for pair in CENTRES])
PACKED = b"".join(voxels(ids) for ids, _ in CELLS)


def test_compact_writes_each_cells_touched_voxels_once_in_c_order():
    stream = io.BytesIO()
    compact(CENTRES, CELLS, PATCHES, stream)
    assert stream.getvalue() == PACKED


def test_expand_restores_every_window_in_stored_pair_and_endpoint_order():
    out = ~PATCHES  # differs from the answer at every voxel
    expand(CENTRES, CELLS, io.BytesIO(PACKED), out)
    np.testing.assert_array_equal(out, PATCHES)


@pytest.mark.parametrize(
    "data", [PACKED[:-1], PACKED + b"\0"], ids=["short", "trailing"]
)
def test_expand_rejects_a_missing_or_excess_byte(data):
    with pytest.raises(ValueError):
        expand(CENTRES, CELLS, io.BytesIO(data), np.zeros_like(PATCHES))
