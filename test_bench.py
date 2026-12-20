import numpy as np
import pytest
from PIL import Image

from bench import pixels, prediction, score
from bench_data import pick
from bench_onnx import recall_counts
from bench_precision import differences


def test_raw_recall_keeps_score_ties_and_does_not_impute_correlation():
    y = np.array([True, True, True, True, True, False, False])
    p = np.array([0.99, 0.97, 0.91, 0.75, 0.75, 0.75, 0.01])
    assert recall_counts(y, p) == {"threshold": 0.75, "tp": 5, "fp": 1, "ties": 3}
    assert differences(np.ones_like(p), p, y)["pearson"] is None
    changed = p.copy()
    changed[~y] = 1
    assert differences(p, changed, y)["mae"] == 0


def test_mini_prefers_mixed_support_then_earlier_native_position():
    label = np.ones((384, 1152), "u1")
    label[64:192, 448:704] = 2
    label[64:192, 832:1088] = 2
    assert pick(label, [(0, 768), (0, 0), (0, 384)]) == (64, 448)
    with pytest.raises(ValueError, match="both classes"):
        pick(label, [(0, 0)])


def test_integer_and_float_scores_respect_unknown_areas_and_indivisible_ties():
    label = np.array([[0, 2, 1, 1, 2]], "u1")
    keep = label > 0
    im = np.array([[255, 254, 127, 0, 127]], "u1")
    for arr in [im, im.astype("u2") * 257, im / 255]:
        result = score(label[keep], pixels(arr, keep))
        assert result["ap"] == pytest.approx(0.5 + 1 / 3)
        assert result["auc"] == 0.875
        assert result["fpr"] == 0.5
    for bad in (im.T, im[None], im.astype(float), im * np.nan, im.astype("i4")):
        with pytest.raises(ValueError):
            pixels(bad, keep)


def test_no_guessing_between_two_predictions_or_silently_scoring_a_palette(tmp_path):
    arr = np.array([[7, 190, 65533]], "u2")
    Image.fromarray(arr).save(tmp_path / "a.png")
    np.testing.assert_array_equal(prediction(tmp_path, "a"), arr)
    np.save(tmp_path / "a.npy", arr)
    with pytest.raises(ValueError, match="exactly one"):
        prediction(tmp_path, "a")
    with pytest.raises(ValueError, match="exactly one"):
        prediction(tmp_path, "absent")
    Image.new("P", (3, 1)).save(tmp_path / "b.png")
    with pytest.raises(ValueError, match="grayscale"):
        prediction(tmp_path, "b")
