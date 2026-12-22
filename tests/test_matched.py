import numpy as np
import pytest

import matched_ct
from ct_boxes import assemble
from matched_ct import patches
from matched_labels import choose


def site(blank, ink, gained, lost):
    pairs = np.repeat(
        np.array([[0, 0], [1, 1], [0, 1], [1, 0]], "u1"), [blank, ink, gained, lost], 0
    )
    return np.random.default_rng(3).permutation(pairs).T


def ct_at(lo, shape):
    z, y, x = np.ogrid[tuple(slice(a, a + n) for a, n in zip(lo, shape, strict=True))]
    return ((3 * z + 5 * y + 7 * x) % 256).astype("u1")


def test_choose_keeps_every_change_and_samples_128_of_each_unchanged_class():
    original, registered = site(blank=300, ink=129, gained=6, lost=4)
    selected = choose(original, registered, np.random.default_rng(160621))
    assert selected.dtype == bool and selected.shape == original.shape
    changed = original != registered
    assert selected[changed].all()
    for cls in (0, 1):
        assert selected[~changed & (original == cls)].sum() == 128
    swapped = choose(registered, original, np.random.default_rng(160621))
    np.testing.assert_array_equal(swapped, selected)
    reseeded = choose(original, registered, np.random.default_rng(160622))
    assert (reseeded != selected).any()


def test_choose_draws_blank_then_ink_from_one_stream_only_above_the_cap():
    rng = np.random.default_rng(160621)
    assert choose(*site(blank=128, ink=128, gained=3, lost=2), rng).all()
    original, registered = site(blank=200, ink=300, gained=5, lost=7)
    selected = choose(original, registered, rng)
    fresh = np.random.default_rng(160621)
    for cls in (0, 1):
        same = (original == cls) & (registered == cls)
        alone = choose(original[same], registered[same], fresh)
        np.testing.assert_array_equal(selected[same], alone)


def test_patches_are_native_windows_at_the_nearest_even_voxel_across_seams():
    def chunk(key):
        return ct_at(np.multiply(key, 128), (128, 128, 128))

    # Z crosses the chunk seam at 128 and X the one at 256. The even origin keeps
    # local half-even rounding equal to the global nearest-even sample.
    lo = np.array([116, 40, 252])
    ct = assemble((lo, lo + [24, 21, 15]), chunk)
    local = np.array([[13.5, 10.5, 7.49], [8.5, 11.51, 5.5]], "f4")
    windows = patches(ct, local)
    assert windows.dtype == np.uint8
    centers = lo + np.array([[14, 10, 7], [8, 12, 6]])
    np.testing.assert_array_equal(windows, [ct_at(c - 4, (9, 9, 9)) for c in centers])


def test_bad_reconstruction_leaves_existing_evaluation_input_intact(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(matched_ct, "HOME", tmp_path)
    path = tmp_path / "0841.npy"
    prior = ct_at((0, 0, 0), (9, 9, 9))
    np.save(path, prior)
    with (
        pytest.raises(ValueError, match="digest"),
        matched_ct.output("0841", prior.shape, expected=matched_ct.digest(path)) as out,
    ):
        out[:] = prior
        out[4, 4, 4] ^= 1
    np.testing.assert_array_equal(np.load(path), prior)
    assert not (tmp_path / "0841.tmp.npy").exists()


def test_patches_reject_any_window_beyond_the_volume_instead_of_wrapping():
    ct = ct_at((0, 0, 0), (12, 13, 14))
    edges = np.array([[3.6, 8.4, 3.5], [7.4, 3.6, 9.4]], "f4")
    np.testing.assert_array_equal(
        patches(ct, edges), [ct[:9, -9:, :9], ct[-9:, :9, -9:]]
    )
    for axis, size in enumerate(ct.shape):
        for outside in (3.4, size - 4.4):
            bad = edges.copy()
            bad[1, axis] = outside
            with pytest.raises(ValueError):
                patches(ct, bad)
