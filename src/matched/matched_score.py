"""Score the matched reader on all v0.4 Duet pairs; evaluation labels are read only here."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from duet import LABELS, PACK, SCROLLS
from duet_score import bootstrap, columns, evaluate, strata
from pack import write_json
from score import OUT, binary, write_csv
from sources import ROOT, digest

HOME = ROOT / "matched"
PROTOCOL = Path(__file__).with_name("matched_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())
ARMS = PLAN["arms"]
SEEDS = [str(s) for s in PLAN["seeds"]]
FIELDS = (
    "target",
    "stratum",
    "cut",
    "ap",
    "auc",
    "neighbor_error",
    "both_recovered",
    "blank_pair_error",
    "achieved",
    "order",
    "narrow_recall",
    "pairs",
    "mixed",
    "both",
    "blank",
    "positives",
    "narrow",
)
SUMMARY = (
    "ap",
    "auc",
    "order",
    "cut",
    "neighbor_error",
    "both_recovered",
    "blank_pair_error",
    "achieved",
    "narrow_recall",
)


def replay(obj, table, runs, rows):
    """Append every seed and seed-mean row; return the all-pairs rows at 80% recall."""
    y = columns(table, "ink").astype(bool)
    groups = strata(table)
    top = {}
    for arm, by_seed in runs.items():
        for seed, p in by_seed.items():
            auc = {
                k: binary(y[m].ravel(), p[m].ravel())["auc"]
                if y[m].any() and not y[m].all()
                else None
                for k, m in groups.items()
            }
            for r in evaluate(table, p):
                r["auc"] = auc[r["stratum"]]
                rows.append(
                    dict(scroll=obj, arm=arm, seed=seed, **{k: r[k] for k in FIELDS})
                )
                if r["target"] == 0.8 and r["stratum"] == "all":
                    top[arm, seed] = rows[-1]
    return top


def paired(table, runs, top):
    """Registered minus original on the seed-mean logits, same block draws for both."""
    draws = {
        arm: bootstrap(table, runs[arm]["mean"], PLAN["bootstrap_seed"]) for arm in ARMS
    }
    result = {}
    for k in ("neighbor_error", "both_recovered"):
        delta = draws["registered"][k] - draws["original"][k]
        finite = delta[np.isfinite(delta)]
        result[k] = {
            "difference": top["registered", "mean"][k] - top["original", "mean"][k],
            "p025_p975": np.quantile(finite, [0.025, 0.975]).tolist()
            if len(finite)
            else None,
            "draws": len(finite),
        }
    return result


def macro(scrolls, seed):
    """Equal-scroll means of the threshold-free all-pairs metrics."""
    means = {
        arm: {
            k: float(np.mean([s["all_pairs"][arm][seed][k] for s in scrolls.values()]))
            for k in ("ap", "auc")
        }
        for arm in ARMS
    }
    return means | {
        "ap_difference": means["registered"]["ap"] - means["original"]["ap"]
    }


def main():
    rows, scrolls, failures = [], {}, []
    for obj in SCROLLS:
        path = HOME / f"{obj}-logits.npz"
        with np.load(path) as f:
            runs = {arm: {s: f[f"{arm}-{s}"] for s in SEEDS} for arm in ARMS}
        for by_seed in runs.values():
            by_seed["mean"] = np.mean([by_seed[s] for s in SEEDS], axis=0, dtype="f8")
        # Every prediction is fixed before the official labels are opened.
        labels = PACK / f"{obj}.parquet"
        if digest(labels) != LABELS[obj]:
            raise ValueError(f"expected the official v0.4 Duet labels: {labels.name}")
        table = pq.read_table(labels)
        top = replay(obj, table, runs, rows)
        a, b = top["original", "mean"], top["registered", "mean"]
        checks = {
            "ap_gain": b["ap"] - a["ap"],
            "neighbor_error_increase": b["neighbor_error"] - a["neighbor_error"],
            "both_recovered_loss": a["both_recovered"] - b["both_recovered"],
        }
        failed = [
            text
            for text, bad in (
                ("registered AP not higher", checks["ap_gain"] <= 0),
                (
                    "blank-neighbor errors rose more than 0.01",
                    checks["neighbor_error_increase"] > 0.01,
                ),
                (
                    "both-ink recovery fell more than 0.01",
                    checks["both_recovered_loss"] > 0.01,
                ),
            )
            if bad
        ]
        failures += [f"{obj}: {text}" for text in failed]
        scrolls[obj] = {
            **{k: a[k] for k in ("pairs", "mixed", "both", "blank")},
            "labels_sha256": LABELS[obj],
            "logits_sha256": digest(path),
            "all_pairs": {
                arm: {s: {k: top[arm, s][k] for k in SUMMARY} for s in (*SEEDS, "mean")}
                for arm in ARMS
            },
            "paired_bootstrap": paired(table, runs, top),
            "checks": checks,
            "passes": not failed,
        }
        print(obj, "seed-mean AP", {arm: top[arm, "mean"]["ap"] for arm in ARMS})
    result = {
        "protocol_sha256": digest(PROTOCOL),
        "primary": {
            "endpoint": "equal-scroll mean all-endpoint AP of the seed-mean logits",
            **macro(scrolls, "mean"),
        },
        "seeds": {s: macro(scrolls, s) for s in SEEDS},
        "operating_point": "one cutoff per scroll at 80% recall of all ink endpoints, "
        "ties kept; ap, auc and order are threshold-free",
        "bootstrap": "registered minus original, seed-mean logits; 1000 draws "
        f"of 256-voxel cubic blocks, seed {PLAN['bootstrap_seed']} for both arms, "
        "80% cutoff refit per draw; 2.5 and 97.5 percentiles",
        "scrolls": scrolls,
        "decision": {
            "recommend_followup": not failures,
            "failures": failures,
            "rule": PLAN["decision"],
        },
    }
    write_csv("matched-transfer.csv", rows)
    write_json(OUT / "matched-transfer.json", result)
    print(json.dumps({k: result[k] for k in ("primary", "decision")}, indent=2))


if __name__ == "__main__":
    main()
