"""v0.16 against v0.15 on SwitchBench: same cutoffs, silent where the normals cannot be trusted."""

import json
from pathlib import Path

import numpy as np

from bridge import HOME
from slip import between, kept_steps, trusted
from slip_field import lasagna
from slip_score import load
from sources import digest
from step_score import PROTOCOL as STEP
from step_score import Trace, official

PLAN = Path(__file__).with_name("trust_protocol.json")


def main():
    from tools.switchbench_kit.scoring import cap_selection

    bench, _, released = load()
    counted = cap_selection(bench, 3, 20260925)
    strata = json.loads(
        (
            HOME / "switch/results/switchbench_natural_v1_leaderboard/strata_sf.json"
        ).read_text()
    )
    old, new, judged = {}, {}, {}
    for name, points, normals, density in lasagna(bench.geometry):
        old[name] = kept_steps(points, normals, density)
        sure = trusted(points, normals) & np.isfinite(density)
        new[name] = between(old[name], sure)
        judged[name] = int(sure.sum()), int(np.isfinite(points).all(2).sum())
    subsets = {
        k: sorted(
            {
                e["patch"]
                for t in ("events", "negatives")
                for e in bench.raw[t]
                if e["subset"] == k and e["status"] == "confirmed"
            }
        )
        for k in ("v0", "new")
    }
    subsets["pooled"] = sorted(bench.patches)
    result = {"protocol_sha256": digest(PLAN)}
    for tier, cutoff in json.loads(STEP.read_text())["cutoffs"].items():
        for subset, names in subsets.items():
            before, rows, _ = official(bench, old, cutoff, names, strata)
            after, _, markers = official(bench, new, cutoff, names, strata, rows)
            # Added after the test, for the write-up: v0.11 loosened to as many false alarms.
            trace, loose = Trace(bench, released, names, counted), 8.0
            while (
                trace.count("false", loose, np.ones(len(names), int))
                > after["false_alarms"]
            ):
                loose = round(loose + 0.1, 1)
            control, rows, _ = official(bench, released, loose, names, strata)
            result.setdefault(tier, {})[subset] = {
                "v0.15": before,
                "v0.16": after,
                "v0.11_at_equal_false_alarms": {"cutoff": loose, **control},
                "v0.16_against_v0.11": official(
                    bench, new, cutoff, names, strata, rows
                )[0],
            }
            if subset == "pooled":
                (HOME / f"switch/trust-{tier}.json").write_text(
                    json.dumps(markers) + "\n"
                )
            for label, r in (("v0.15", before), ("v0.11", control), ("v0.16", after)):
                print(
                    tier, subset, label, r["hits"], "of", r["events"], "false",
                    r["false_alarms"], r["fa_per_100mm"], "abrupt", r["abrupt"],
                    "gradual", r["gradual"], "markers", r["alarms"], flush=True,
                )  # fmt: skip
    seen, total = np.array(list(judged.values())).sum(0)
    result["judged_share"] = round(float(seen / total), 4)
    was, now = (result["strict"]["new"][k] for k in ("v0.15", "v0.16"))
    result["pass"] = bool(
        now["hits"] >= was["hits"] - 3 and now["false_alarms"] < was["false_alarms"]
    )
    print("judged", result["judged_share"], "PASS", result["pass"])
    Path("results/trust.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
