"""Bound the PhaseSnap label drop that interpolating unaccepted quads could return.

Counts corner patterns only; makes no labels and does not claim candidates are useful.
"""

import csv
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr

from sources import digest, fetch

PROTOCOL = Path(__file__).with_name("frontier_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())
HOME = Path("data/frontier")
RESULTS = Path("results")
RULES = {"conservative": [15], "broad": [10, 15]}  # 5 * accepted + switched corners
KEPT = 20


def corner_counts(ok, switched):
    """Accepted and switched corners of every interior quad of a node grid."""
    ok, switched = np.asarray(ok), np.asarray(switched)
    if ok.ndim != 2 or ok.shape != switched.shape or min(ok.shape) < 2:
        raise ValueError(f"need equal grids of 2x2 nodes or more: {ok.shape}, {switched.shape}")
    if ok.dtype != bool or switched.dtype != bool:
        raise ValueError("corner flags must be boolean")

    def count(a):
        return a[:-1, :-1].astype(np.uint8) + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:]

    return count(ok), count(switched)


def samples(path, H, W, F):
    """PhaseSnap's cov weight of every node cell, and all supervised canvas px."""
    canvas = zarr.open_array(path, mode="r")
    if canvas.shape != (H * F, W * F) or F % 4:
        raise ValueError(f"canvas {canvas.shape} does not fit grid {H}x{W} x {F}")
    cells, px, rows = np.zeros((H, W), np.uint8), 0, 25 * F
    for r in range(0, H * F, rows):
        a = canvas[r : r + rows]
        px += np.count_nonzero(a)
        s = a[2::4, 2::4] > 0  # run_segment's sup4: DS 4, offset 2
        cells[r // F : (r + rows) // F] = s.reshape(-1, F // 4, W, F // 4).sum((1, 3))
    return cells, px


def segment(item):
    key = f"{item['scroll']}/{item['seg']}"
    pins, home = PLAN["segments"][key], HOME / key

    def get(name, url):
        return fetch(url, home / name, pins[name.removeprefix("supervision/")])

    rep = json.loads(get("report.json", PLAN["hf"] + key + "/report.json").read_text())
    if (rep["scroll"], rep["seg"]) != (item["scroll"], item["seg"]):
        raise ValueError(f"{key}: report.json names {rep['scroll']}/{rep['seg']}")
    (H, W), F, um, n = rep["grid"], rep["F"], rep["label_um"], rep["nodes"]
    ok, sw = (
        tifffile.imread(get(name, PLAN["hf"] + f"{key}/{name}"))
        for name in ("qc_ok.tif", "qc_switched.tif")
    )
    for a in (ok, sw):
        if a.shape != (H, W) or a.dtype != np.uint8 or a.max() > 1:
            raise ValueError(f"{key}: qc map is not 0/1 on the {H}x{W} grid")
    ok, sw = ok == 1, sw == 1
    if (
        (ok & sw).any()
        or ok.sum() / n != rep["nodes_ok"]
        or sw.sum() / n != rep["nodes_switched"]
    ):
        raise ValueError(f"{key}: qc maps differ from report.json")
    accepted, switched = corner_counts(ok, sw)
    code = accepted.astype(np.uint16) * 5 + switched
    for name in ("zarr.json", "c/0/0"):
        url = PLAN["s3"] + rep["label_prefix"] + "supervision.zarr/0/" + name
        get("supervision/" + name, url)
    cells, px = samples(home / "supervision", H, W, F)
    k = (F // 4) ** 2 + 1  # a cell holds 0 .. (F/4)^2 samples
    joint = np.bincount((code * k + cells[:-1, :-1]).ravel(), minlength=25 * k)
    quads, weight = joint.reshape(25, k).sum(1), joint.reshape(25, k) @ np.arange(k)
    sup, cov = item["sup_cm2"], rep["coverage_labelled_px"]
    total, dropped = int(cells.sum()), rep["hygiene"]["reduced_px_dropped"]
    if abs(weight[KEPT] / total - cov) > 5e-5 + dropped / (total - dropped) + 1e-12:
        raise ValueError(f"{key}: samples do not reproduce cov {cov}")
    node = (F * um / 1e4) ** 2
    drop = (sup + 0.005) * (1 - cov + 5e-5)
    row = {
        "scroll": item["scroll"],
        "seg": item["seg"],
        "H": H,
        "W": W,
        "F": F,
        "label_um": um,
        "sup_cm2": sup,
        "cov": cov,
        "cov_samples": weight[KEPT] / total,
        "drop_cm2": sup * (1 - cov),
        "drop_max_cm2": drop,
        "edge_cm2": (total - weight.sum()) * sup / total,
        "sampled_cm2": total * (4 * um / 1e4) ** 2,
        "pixel_cm2": px * (um / 1e4) ** 2,
        "kept_quads": int(quads[KEPT]),
    }
    for rule, codes in RULES.items():
        row[f"{rule}_quads"] = int(quads[codes].sum())
        row[f"nominal_{rule}_cm2"] = row[f"{rule}_quads"] * node
        row[f"ceiling_{rule}_cm2"] = min(row[f"nominal_{rule}_cm2"], drop)
        # supervision-sampled upper bound: rounding and hygiene allowances, not a px count
        row[f"sample_upper_{rule}_cm2"] = (
            (sup + 0.005) * weight[codes].sum() / (total - dropped)
        )
    area = weight.reshape(5, 5) * sup / total
    return row, quads.reshape(5, 5), weight.reshape(5, 5), area


def main():
    inventory = json.loads(
        fetch(
            PLAN["github"] + "inventory_27.json",
            HOME / "inventory.json",
            PLAN["inventory"],
        ).read_text()
    )
    published = json.loads(
        fetch(
            PLAN["github"] + "results.json", HOME / "results.json", PLAN["results"]
        ).read_text()
    )
    keys = [f"{i['scroll']}/{i['seg']}" for i in inventory]
    if keys != list(PLAN["segments"]) or len(keys) != 27:
        raise ValueError("inventory differs from the protocol")
    claimed = {(s["scroll"], s["seg"]): s for s in published["segments"]}
    rows, patterns, area = [], [], np.zeros((5, 5))
    for item in inventory:
        row, quads, weight, cm2 = segment(item)
        claim = claimed[item["scroll"], item["seg"]]
        if (claim["sup_cm2"], claim["cov"]) != (row["sup_cm2"], row["cov"]):
            raise ValueError(f"{item['seg']}: results.json differs")
        rows.append(row)
        patterns.append(
            {"seg": item["seg"], "quads": quads.tolist(), "samples": weight.tolist()}
        )
        area += cm2
        print(
            f"{item['scroll']:<12}{item['seg'][:30]:<31}drop {row['drop_cm2']:6.3f}"
            f"  3of4 ceiling {row['ceiling_conservative_cm2']:6.3f}"
            f" sample upper {row['sample_upper_conservative_cm2']:6.3f}"
            f"  2+ ceiling {row['ceiling_broad_cm2']:6.3f}"
            f" sample upper {row['sample_upper_broad_cm2']:6.3f}",
            flush=True,
        )
    sup = [r["sup_cm2"] for r in rows]
    if (
        abs(np.average([r["cov"] for r in rows], weights=sup) - published["total"]["cov"])
        > 1e-12
        or round(sum(sup), 1) != published["total"]["sup_cm2"]
    ):
        raise ValueError("results.json totals differ")

    def total(key):
        return round(sum(r[key] for r in rows), 4)

    report = {
        "protocol_sha256": digest(PROTOCOL),
        "target_cm2": PLAN["target_cm2"],
        "published": {
            "sup_cm2": total("sup_cm2"),
            "drop_share": round(1 - published["total"]["cov"], 6),
            "drop_cm2": total("drop_cm2"),
            "drop_max_cm2": total("drop_max_cm2"),
            "sampled_cm2": total("sampled_cm2"),
            "pixel_cm2": total("pixel_cm2"),
        },
        "edge_cm2": total("edge_cm2"),
        "pattern_cm2": np.round(area, 4).tolist(),
    }
    for rule in RULES:
        ceiling, upper = total(f"ceiling_{rule}_cm2"), total(f"sample_upper_{rule}_cm2")
        report[rule] = {
            "quads": sum(r[f"{rule}_quads"] for r in rows),
            "nominal_cm2": total(f"nominal_{rule}_cm2"),
            "ceiling_cm2": ceiling,
            "sample_upper_cm2": upper,
            "reachable": bool(min(ceiling, upper) >= PLAN["target_cm2"]),
        }
    report["segments"] = patterns
    with (RESULTS / "frontier.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "frontier.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "segments"}))


if __name__ == "__main__":
    main()
