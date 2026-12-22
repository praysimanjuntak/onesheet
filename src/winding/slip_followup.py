"""Retrospective control: choose the integral cutoff on v0 negatives only."""

import hashlib
import json
from pathlib import Path

import numpy as np

from bridge import HOME
from slip import alarms
from slip_score import cuts, load
from sources import digest

PROTOCOL = Path(__file__).with_suffix(".json")


def paired(rows, baseline):
    # Resample independent units of the scorer (patches), not overlapping row runs.
    out = {}
    for key, num, den, scale in [
        ("recall_pp", "hits", "events", 100),
        ("fa_per_100mm", "false_alarms", "negative_mm", 100),
    ]:
        both = [
            (r[num] - baseline[r["patch"]][num], r[den]) for r in rows if r[den] > 0
        ]
        diff, support = np.array(both).T
        rng = np.random.default_rng(20260925)
        sample = rng.integers(len(diff), size=(10000, len(diff)))
        delta = scale * diff[sample].sum(1) / support[sample].sum(1)
        out[key] = [
            round(float(v), 4)
            for v in (
                scale * diff.sum() / support.sum(),
                *np.percentile(delta, [2.5, 97.5]),
            )
        ]
    return out


def group(report, patches, baseline, strata):
    events = [r for r in report["events"] if r["counted"] and r["patch"] in patches]
    rows = [r for r in report["patches"] if r["patch"] in patches]
    length = sum(r["negative_mm"] for r in rows)
    count = sum(r["false_alarms"] for r in rows)
    data = {
        "patches": len(rows),
        "hits": sum(r["hit"] for r in events),
        "events": len(events),
        "alarms": sum(r["alarms"] for r in rows),
        "false_alarms": count,
        "negative_mm": round(length, 3),
        "fa_per_100mm": round(100 * count / length, 4),
    }
    for kind in ["abrupt", "gradual"]:
        subset = [
            r
            for r in events
            if strata.get(r["patch"] + "|" + ",".join(map(str, r["xyz"]))) == kind
        ]
        data[kind] = [sum(r["hit"] for r in subset), len(subset)]
    if baseline:
        data["delta_and_patch_interval"] = paired(rows, baseline)
    return data


def main():
    from tools.switchbench_kit.alarms import from_xyz, load_alarms
    from tools.switchbench_kit.scoring import score

    plan = json.loads(PROTOCOL.read_text())
    bench, raw, maps = load()
    root = HOME / "switch"
    board = root / "results/switchbench_natural_v1_leaderboard"
    doctor = board / "alarms/tifxyz-doctor_any-cue__default.json"
    strata = board / "strata_sf.json"
    if (
        hashlib.sha256(raw).hexdigest() != plan["normals_sha256"]
        or digest(doctor) != plan["doctor_sha256"]
        or digest(strata) != plan["strata_sha256"]
    ):
        raise ValueError("changed normals or comparator files")
    strata = json.loads(strata.read_text())
    reference = score(bench, load_alarms(doctor, bench))
    baseline = {r["patch"]: r for r in reference["patches"]}
    subsets = {
        k: {
            e["patch"]
            for t in ["events", "negatives"]
            for e in bench.raw[t]
            if e["status"] == "confirmed" and e["subset"] == k
        }
        for k in ["v0", "new"]
    }
    if subsets["v0"] & subsets["new"] or (subsets["v0"] | subsets["new"]) != set(
        bench.patches
    ):
        raise ValueError("ambiguous patch split")
    subsets["pooled"] = set(bench.patches)
    control = {k: group(reference, v, None, strata) for k, v in subsets.items()}
    report = {
        "protocol_sha256": digest(PROTOCOL),
        "doctor": control,
        "v0_calibration": {},
    }
    chosen = None
    for threshold in plan["thresholds"]:
        if chosen and threshold != 20:
            continue
        markers = {
            k: alarms(bench.geometry[k], v, threshold).tolist() for k, v in maps.items()
        }
        result = score(bench, from_xyz(bench, markers, "OneSheet"))
        if not chosen:
            fa = sum(
                r["false_alarms"]
                for r in result["patches"]
                if r["patch"] in subsets["v0"]
            )
            report["v0_calibration"][str(threshold)] = fa
            if fa <= control["v0"]["false_alarms"]:
                chosen = threshold
        if threshold in (chosen, 20):
            item = {k: group(result, v, baseline, strata) for k, v in subsets.items()}
            item["cuts"] = cuts(bench, result, maps, threshold)
            item["official"] = {
                k: result[k] for k in ("recall", "false_alarms", "coverage")
            }
            report[str(threshold)] = item
            (root / f"alarms-{threshold}.json").write_text(
                json.dumps(markers, allow_nan=False) + "\n"
            )
            (root / f"score-{threshold}.json").write_text(
                json.dumps(result, allow_nan=False) + "\n"
            )
    report["chosen"] = chosen
    Path("results/slip-followup.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("v0 counts:", report["v0_calibration"], "selected:", chosen)
    for name in dict.fromkeys(["doctor", "20", str(chosen)]):
        if name in report:
            print(
                name,
                report[name]["new"],
                report[name]["pooled"],
                report[name].get("cuts"),
            )


if __name__ == "__main__":
    main()
