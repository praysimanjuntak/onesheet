"""Post-hoc: let the competitors abstain too. Keep all choices and line groups fixed."""

import json
from pathlib import Path

import numpy as np

from forks import ROOT


def compare(truth, line, ct, values):
    valid = np.isfinite(values).all(1) & (values[:, 0] != values[:, 1])
    decided = valid & (ct[:, 0] != ct[:, 1])
    ids = np.flatnonzero(valid)
    margin = np.abs(values[ids, 0] - values[ids, 1])
    chosen = ids[np.argsort(-margin, kind="stable")[: decided.sum()]]
    matched = np.zeros(len(line), bool)
    matched[chosen] = True
    wrong = values.argmin(1) != truth
    ours = ct.argmin(1) != truth
    _, group = np.unique(line, return_inverse=True)
    rng = np.random.default_rng(2212)
    n = int(group.max()) + 1
    draws = rng.integers(n, size=(10000, n))

    def resample(mask):
        return np.bincount(group, weights=mask, minlength=n)[draws].sum(1)

    delta = resample(matched & wrong) / resample(matched) - resample(
        decided & ours
    ) / resample(decided)
    # Same coverage: CT replaces the existing call only on an unambiguous fork.
    fallback = np.where(decided, ours, wrong) & valid
    change = (resample(valid & wrong) - resample(fallback)) / resample(valid)
    return {
        "available": int(valid.sum()),
        "baseline_errors": int((wrong & valid).sum()),
        "ct_first_errors": int(fallback.sum()),
        "changed_to_correct": int((decided & wrong & ~ours).sum()),
        "changed_to_wrong": int((decided & ~wrong & ours).sum()),
        "ct_first_gain_pp_line_interval": np.percentile(100 * change, [2.5, 97.5])
        .round(3)
        .tolist(),
        "budget": int(decided.sum()),
        "ct_errors": int((decided & ours).sum()),
        "baseline_errors_same_queries": int((decided & wrong).sum()),
        "baseline_errors_best_margin": int((matched & wrong).sum()),
        "overlap": int((decided & matched).sum()),
        "baseline_minus_ct_pp_line_interval": np.percentile(100 * delta, [2.5, 97.5])
        .round(3)
        .tolist(),
    }


if __name__ == "__main__":
    with np.load(ROOT / "scores.npz") as data:
        report = {
            k: compare(data["truth"], data["line"], data["ct"], data[k])
            for k in ("nearest", "windcon", "wsm")
        }
    print(report)
    Path("results/fork-budget.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
