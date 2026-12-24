"""Does a trace's health, the share of it the cutter keeps, tell which traces lie on one sheet?"""

import numpy as np
from scipy.stats import rankdata

HEALTHY = 0.8
SICK = 0.05  # more wrong pairs than this and a trace counts as sick


def report(health, size, weight, wrong, family, draws=4000):
    """Wrong pairs by health, one entry per trace. `weight` is how often the fitter draws it, `family` its source."""
    health, size, weight, wrong = map(np.asarray, (health, size, weight, wrong))
    groups, at = np.unique(family, return_inverse=True)
    pick = np.random.default_rng(2212).integers(len(groups), size=(draws, len(groups)))
    all_, healthy = np.ones(len(health), bool), health >= HEALTHY

    def drawn(which):
        top, bottom = (
            np.bincount(at[which], x[which], len(groups))[pick].sum(1)
            for x in (weight * wrong, weight)
        )
        return top / np.maximum(bottom, 1e-9)

    classes = {
        "all": all_,
        "healthy, 0.8 or more": healthy,
        "0.5 to 0.8": (health >= 0.5) & ~healthy,
        "below 0.5": health < 0.5,
    }
    sick = wrong > SICK
    rank, n = rankdata(-health), sick.sum()
    difference = np.percentile(drawn(healthy) - drawn(all_), [2.5, 97.5])
    result = {
        "by_health": {
            name: {
                "traces": int(m.sum()),
                "area": float(size[m].sum() / size.sum()),
                "wrong_pairs": float(np.average(wrong[m], weights=weight[m])),
                "interval_95": np.percentile(drawn(m), [2.5, 97.5]).tolist(),
                "sick": float(sick[m].mean()),
            }
            for name, m in classes.items()
            if m.any()
        },
        "wrong_pairs_by_tenth": [
            float(np.average(wrong[m], weights=weight[m])) if m.any() else None
            for m in (np.minimum(health * 10, 9).astype(int) == i for i in range(10))
        ],
        "healthy minus all, 95% interval": difference.tolist(),
        "auc_sick": float((rank[sick].sum() - n * (n + 1) / 2) / (n * (~sick).sum())),
        "auc_sick_by_size_alone": float(
            (rankdata(size)[sick].sum() - n * (n + 1) / 2) / (n * (~sick).sum())
        ),
    }
    share = {k: v["wrong_pairs"] for k, v in result["by_health"].items()}
    result["passed"] = bool(
        share["healthy, 0.8 or more"] <= share["all"] / 2
        and difference[1] < 0
        and result["auc_sick"] >= 0.75
    )
    return result
