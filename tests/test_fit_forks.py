import numpy as np

from fit_forks import steps
from fork_budget import compare


def test_crossing_zero_is_not_a_turn():
    theta = 2 * np.pi * np.array([[0.99, 0.01, 0.01], [0.01, 0.99, 0.99]])
    radius = np.array([[100.0, 100.4, 120.4], [100.0, 99.6, 79.6]])
    np.testing.assert_allclose(steps(radius, theta, 20), [[0, 1], [0, 1]], atol=1e-6)


def test_ct_first_keeps_original_coverage_and_counts_harm():
    truth = np.zeros(6, int)
    scores = np.array(
        [[0.1, 0.2], [0.2, 0.1], [0.2, 0.1], [0.2, 0.1], [np.nan, 0.9], [0.2, 0.2]]
    )
    ct = np.array([[1, 0], [0, 1], [1, 1], [0, 0], [0, 1], [0, 1]])
    result = compare(truth, np.ones(6, int), ct, scores)
    assert result["available"] == 4 and result["baseline_errors"] == 3
    assert result["changed_to_wrong"] == 1 and result["changed_to_correct"] == 1
    assert result["ct_first_errors"] == 3
