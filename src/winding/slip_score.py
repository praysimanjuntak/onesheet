"""Official SwitchBench scores plus direct cuts along confirmed transitions/runs."""

import hashlib
import json
from pathlib import Path

import numpy as np

from bridge import HOME
from slip import alarms, confidence
from slip_field import PLAN, decode, field
from sources import digest


def section(scores, a, b):
    """Edges in the interval, independent of which direction the rater walked."""
    i, j = a
    k, l = b
    if i == k:
        return scores[0][i, min(j, l) : max(j, l)]
    if j == l:
        return scores[1][min(i, k) : max(i, k), j]
    raise ValueError("expected grid row or column")


def cuts(bench, metrics, maps, threshold):
    changes = []
    for row in metrics["events"]:
        if row["counted"]:
            event = bench.raw["events"][row["event_index"]]
            changes.append(
                [
                    np.any(
                        section(maps[row["patch"]], t["rc_a"], t["rc_b"]) >= threshold
                    )
                    for t in event["transitions"]
                ]
            )
    clean = bench.confirmed_negatives()
    splits = [
        np.count_nonzero(section(maps[n.patch], n.rc0, n.rc1) >= threshold)
        for n in clean
    ]
    return {
        "transitions": sum(map(len, changes)),
        "severed": int(np.sum(list(map(sum, changes)))),
        "events_cut_any": sum(map(any, changes)),
        "events_cut_all": sum(map(all, changes)),
        "clean_runs": len(clean),
        "clean_runs_split": int(np.count_nonzero(splits)),
        "clean_run_edges_cut": int(sum(splits)),
        "clean_run_mm_intact": round(
            sum(q.length_mm for q, c in zip(clean, splits) if not c), 3
        ),
    }


def load():
    from tools.switchbench_kit.corpus import load_benchmark

    base = HOME / "switch"
    bench = load_benchmark(
        base / "results/switchbench_natural_v1_events.json", base / "patches"
    )
    if (
        bench.sha256 != json.loads(PLAN.read_text())["corpus_sha256"]
        or bench.geometry_check != "match"
    ):
        raise ValueError("unexpected event corpus or geometry")
    raw = field(bench.geometry)
    maps = {}
    start = 0
    for name, points in bench.geometry.items():
        mask = np.isfinite(points).all(2)
        normals = np.full(points.shape, np.nan, "f4")
        stop = start + int(mask.sum())
        normals[mask] = decode(raw[start:stop])
        maps[name] = confidence(points, normals)
        start = stop
    if start != len(raw):
        raise ValueError("vertices differ from normal sample count")
    return bench, raw, maps


def main():
    from tools.switchbench_kit import alarms as kit
    from tools.switchbench_kit.scoring import score

    base = HOME / "switch"
    bench, raw, maps = load()
    result = {
        "protocol_sha256": digest(PLAN),
        "normals_sha256": hashlib.sha256(raw).hexdigest(),
        "vertices": len(raw),
        "with_normal": int(raw.any(1).sum()),
        "primary": 10,
    }
    for t in (10, 8, 12, 16):
        markers = {k: alarms(bench.geometry[k], v, t).tolist() for k, v in maps.items()}
        scored = score(bench, kit.from_xyz(bench, markers, "OneSheet"))
        (base / f"alarms-{t}.json").write_text(
            json.dumps(markers, allow_nan=False) + "\n"
        )
        (base / f"score-{t}.json").write_text(
            json.dumps(scored, allow_nan=False) + "\n"
        )
        if t == 10:
            result["corpus"] = scored["corpus"]
            result["settings"] = scored["settings"]
        record = {
            k: scored[k] for k in ("recall", "false_alarms", "coverage", "detector")
        }
        record["cuts"] = cuts(bench, scored, maps, t)
        result[str(t)] = record
        print(
            t,
            record["recall"]["hits"],
            record["false_alarms"]["per_100mm"],
            record["cuts"],
            flush=True,
        )
    Path("results/slip.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
