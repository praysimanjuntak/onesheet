"""Compare two published operating points with the same SwitchBench scorer and split."""

import json
from pathlib import Path

import numpy as np

from bridge import HOME
from slip_followup import PROTOCOL, group
from sources import fetch


def main():
    from tools.switchbench_kit.alarms import from_xyz
    from tools.switchbench_kit.corpus import load_benchmark
    from tools.switchbench_kit.scoring import score

    root = HOME / "switch"
    bench = load_benchmark(
        root / "results/switchbench_natural_v1_events.json", root / "patches"
    )
    if bench.geometry_check != "match":
        raise ValueError("incompatible geometry")
    url = "https://raw.githubusercontent.com/mstege/sheetfit/71e7d31fa714a8119192948318ae5bdae11d989d/results/switchbench/sheetfit_frozen_alarms.json"
    ref = fetch(
        url,
        root / "sheetfit.json",
        "26b734911f8ac8bb216a5b0a181a4af52b9c57d7c72453a32722003a6bc8c4e4",
    )
    strata = json.loads(
        (root / "results/switchbench_natural_v1_leaderboard/strata_sf.json").read_text()
    )
    cutoff = json.loads(Path("results/slip-followup.json").read_text())["chosen"]
    markers = {
        "sheetfit": json.loads(ref.read_text())["alarms"],
        "onesheet": json.loads((root / f"alarms-{cutoff}.json").read_text()),
    }
    subsets = {
        "pooled": set(bench.patches),
        "new": {
            e["patch"]
            for t in ("events", "negatives")
            for e in bench.raw[t]
            if e["subset"] == "new" and e["status"] == "confirmed"
        },
    }
    result = {
        "chosen": cutoff,
        "comparator": url,
        "thresholds": json.loads(PROTOCOL.read_text())["thresholds"],
    }
    baseline = None
    for name, mapping in markers.items():
        scored = score(bench, from_xyz(bench, mapping, name))
        summary = {k: group(scored, v, baseline, strata) for k, v in subsets.items()}
        if baseline is None:
            baseline = {r["patch"]: r for r in scored["patches"]}
        # Sensitivity only: order can alter the kit's greedy false-alarm de-duplication.
        counts = {k: [] for k in subsets}
        for seed in range(11):
            rng = np.random.default_rng(seed)
            ordered = {
                k: (sorted(v) if seed == 0 else rng.permutation(v).tolist())
                for k, v in sorted(mapping.items())
            }
            trial = score(bench, from_xyz(bench, ordered), bootstrap=1)
            for k, sub in subsets.items():
                counts[k].append(
                    sum(
                        q["false_alarms"] for q in trial["patches"] if q["patch"] in sub
                    )
                )
        for k, series in counts.items():
            summary[k]["xyz_sorted_fa"] = series[0]
            summary[k]["fa_over_10_permutations"] = [min(series[1:]), max(series[1:])]
        result[name] = summary
        print(name, summary)
    Path("results/sheetfit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
