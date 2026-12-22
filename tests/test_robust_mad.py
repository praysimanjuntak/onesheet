import numpy as np
import pytest

from robust_mad import robust_u8


def test_histogram_matches_clipped_float64_mad_and_unclipped_fallback():
    rng = np.random.default_rng(231)
    for a in (
        np.array([237], dtype="u1"),
        np.array([10, 10, 10, 12, 255], dtype="u1"),
        np.arange(256, dtype="u1")[::-1],
        rng.integers(0, 81, (17, 128, 171), dtype="u1")[:, :, 10:138],
        rng.integers(0, 256, (3, 39, 39), dtype="u1"),
    ):
        raw = a.astype("f8") / 255.0
        x = np.clip(raw, *np.percentile(raw, [1, 99]))
        center = np.median(x)
        scale = 1.4826 * np.median(abs(x - center)) or raw.std() or 1.0
        expected = ((x - center) / scale).astype("f4")
        np.testing.assert_array_equal(robust_u8(a).view("u4"), expected.view("u4"))


@pytest.mark.parametrize("tile", [np.array([], dtype="u1"), np.zeros(16, dtype="u2")])
def test_never_quantize_other_input_types(tile):
    with pytest.raises(ValueError, match="uint8"):
        robust_u8(tile)
