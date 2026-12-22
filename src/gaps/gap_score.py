"""Score the four gap arms on all v0.4 Duet pairs; evaluation labels are read only here."""

import json
import math

import numpy as np
import pyarrow.parquet as pq

from duet import LABELS, PACK, SCROLLS
from duet_score import bootstrap
from gap_data import HOME, PLAN, PROTOCOL
from matched_score import SUMMARY, replay
from pack import write_json
from score import OUT, write_csv
from sources import digest

ARMS = PLAN["arms"]
SEEDS = [str(s) for s in PLAN["seeds"]]
COMPARATORS = [arm for arm in ARMS if arm != "ink"]
LIMIT = 0.01 + 1e-12  # inclusive 0.01 tolerance; the slack only absorbs float rounding


def paired(table, runs, top):
    """Ink minus each comparator on the seed-mean logits, same block draws for all arms."""
    draws = {
        arm: bootstrap(table, runs[arm]["mean"], PLAN["bootstrap_seed"]) for arm in ARMS
    }
    result = {}
    for arm in COMPARATORS:
        result[arm] = {}
        for k in ("neighbor_error", "both_recovered"):
            delta = draws["ink"][k] - draws[arm][k]
            finite = delta[np.isfinite(delta)]
            result[arm][k] = {
                "difference": top["ink", "mean"][k] - top[arm, "mean"][k],
                "p025_p975": np.quantile(finite, [0.025, 0.975]).tolist()
                if len(finite)
                else None,
                "draws": len(finite),
            }
    return result


def gain(scrolls, seed):
    """Equal-scroll mean all-pairs AP of ink minus that of none."""
    ink, none = (
        float(np.mean([s["all_pairs"][arm][seed]["ap"] for s in scrolls.values()]))
        for arm in ("ink", "none")
    )
    return ink - none


def macro(scrolls, seed):
    """Equal-scroll means of the threshold-free all-pairs metrics."""
    means = {
        arm: {
            k: float(np.mean([s["all_pairs"][arm][seed][k] for s in scrolls.values()]))
            for k in ("ap", "auc")
        }
        for arm in ARMS
    }
    return means | {"ap_difference": means["ink"]["ap"] - means["none"]["ap"]}


def validate(scrolls):
    """Raise unless both objects hold finite rule metrics for each arm, seed and mean."""
    seeds = {*SEEDS, "mean"}
    if set(scrolls) != set(SCROLLS):
        raise ValueError("expected both test objects")
    for data in scrolls.values():
        runs = data["all_pairs"]
        if set(runs) != set(ARMS) or any(set(r) != seeds for r in runs.values()):
            raise ValueError("expected all arms and seeds plus mean")
        for r in runs.values():
            for row in r.values():
                for k in ("ap", "neighbor_error", "both_recovered"):
                    v = row.get(k)
                    if v is None or not math.isfinite(v):
                        raise ValueError(f"missing or non-finite {k}")


def decision(scrolls):
    """The locked rule on all-pairs summaries at 80% recall; malformed input raises.

    Seed-mean ink AP must beat none, blind and blank on each object, the equal-scroll
    AP gain over none must be positive for at least two seeds, and on each object
    blank-partner errors may rise and both-ink recovery fall by at most 0.01.
    """
    validate(scrolls)
    failures, checks = [], {}
    for obj in SCROLLS:
        mean = {arm: r["mean"] for arm, r in scrolls[obj]["all_pairs"].items()}
        ink, none = mean["ink"], mean["none"]
        ap_gain = {arm: ink["ap"] - mean[arm]["ap"] for arm in COMPARATORS}
        rise = ink["neighbor_error"] - none["neighbor_error"]
        loss = none["both_recovered"] - ink["both_recovered"]
        checks[obj] = {
            "ap_gain": ap_gain,
            "neighbor_error_increase": rise,
            "both_recovered_loss": loss,
        }
        for arm, delta in ap_gain.items():
            if delta <= 0:
                failures.append(f"{obj}: ink AP not above {arm}")
        if rise > LIMIT:
            failures.append(f"{obj}: blank-partner errors rose more than 0.01")
        if loss > LIMIT:
            failures.append(f"{obj}: both-ink recovery fell more than 0.01")
    positive = sum(gain(scrolls, s) > 0 for s in SEEDS)
    if positive < 2:
        failures.append(
            f"equal-scroll AP gain over none positive for {positive} of {len(SEEDS)} seeds"
        )
    return {
        "recommend": not failures,
        "failures": failures,
        "positive_seeds": positive,
        "checks": checks,
    }


def main():
    rows, scrolls = [], {}
    names = sorted(f"{arm}-{s}" for arm in ARMS for s in SEEDS)
    for obj in SCROLLS:
        path = HOME / f"{obj}-logits.npz"
        with np.load(path) as f:
            if sorted(f.files) != names:
                raise ValueError(f"expected exactly the logits {names}: {path.name}")
            runs = {arm: {s: f[f"{arm}-{s}"] for s in SEEDS} for arm in ARMS}
        # Every prediction is fixed before the official labels are opened.
        labels = PACK / f"{obj}.parquet"
        if digest(labels) != LABELS[obj]:
            raise ValueError(f"expected the official v0.4 Duet labels: {labels.name}")
        table = pq.read_table(labels)
        for by_seed in runs.values():
            if any(
                p.dtype != np.float32
                or p.shape != (table.num_rows, 2)
                or not np.isfinite(p).all()
                for p in by_seed.values()
            ):
                raise ValueError(f"expected finite float32 (pairs, 2): {path.name}")
            by_seed["mean"] = np.mean([by_seed[s] for s in SEEDS], axis=0, dtype="f8")
        top = replay(obj, table, runs, rows)
        scrolls[obj] = {
            **{k: top["none", "mean"][k] for k in ("pairs", "mixed", "both", "blank")},
            "labels_sha256": LABELS[obj],
            "logits_sha256": digest(path),
            "all_pairs": {
                arm: {s: {k: top[arm, s][k] for k in SUMMARY} for s in (*SEEDS, "mean")}
                for arm in ARMS
            },
            "paired_bootstrap": paired(table, runs, top),
        }
        print(obj, "seed-mean AP", {arm: top[arm, "mean"]["ap"] for arm in ARMS})
    result = {
        "protocol_sha256": digest(PROTOCOL),
        "primary": {
            "endpoint": "equal-scroll mean all-endpoint AP of the seed-mean logits, "
            "ink minus none",
            **macro(scrolls, "mean"),
        },
        "seeds": {s: macro(scrolls, s) for s in SEEDS},
        "scrolls": scrolls,
        "decision": decision(scrolls) | {"rule": PLAN["decision"]},
    }
    write_csv("gap-transfer.csv", rows)
    write_json(OUT / "gap-transfer.json", result)
    print(json.dumps({k: result[k] for k in ("primary", "decision")}, indent=2))


if __name__ == "__main__":
    main()
