import io

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sample_spiral")
bench = pytest.importorskip("spiral_bench")
score = bench.score
_read = pytest.importorskip("spiral_slice")._read


def test_off_model_gap_never_becomes_a_jump_and_each_line_has_its_own_median():
    turns = np.array([0, 0, 0, 0.25, 5, -1, 10, 10.5, 10])
    metrics, (first, last) = score(turns, [6])
    assert first["n025"] == 3 and first["n05"] == 4
    assert last["n025"] == last["n05"] == 2
    assert metrics["f025"] == 5 / 8 and metrics["f025_cens"] == 5 / 9
    assert metrics["jumps"] == 0 and metrics["off_model"] == 1


def test_matching_kernels_in_a_mirrored_frame_do_not_pass():
    # FR20 s1, first line: the tensor hash is identical for CW and ACW.
    reference = {
        "points": 3079,
        "scored": 3051,
        "f025": 1613 / 3051,
        "f05": 2548 / 3051,
    }
    mirrored = {"points": 3079, "scored": 1160, "f025": 125 / 1160, "f05": 239 / 1160}
    with pytest.raises(ValueError, match="published"):
        bench.check_reference(mirrored, reference)


def test_broken_range_is_not_a_shorter_lattice():
    with pytest.raises(OSError, match="truncated"):
        _read(io.BytesIO(b"xy"), memoryview(bytearray(3)))
