"""Frozen whole-component evaluation on previously unused mesh IDs; no refitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cuts import HOME, INDEX, PATCHES, read_scores
from piece_data import MANIFEST, OTHER, SCORES, other_sources
from piece_io import patch
from piece_restore import RESULT
from piece_score import choice, combine, outcomes, proposals, report, shifted
from piece_witness import Band, witness
from pieces import endpoints, footprint, quad_mask, select
from sources import digest, fetch, mesh
from split_mesh import LABELS, RULE

PLAN = Path(__file__).with_name("coverage_protocol.json")
AREA = Path("results/pieces-area.json")


def mass(labels):
    q = quad_mask(labels)
    sizes = np.bincount(labels[:-1, :-1][q].astype(int, copy=False))[1:]
    return {
        "quads": int(sizes.sum()),
        "pieces": int((sizes > 0).sum()),
        "squares": int(sizes @ sizes),
        "draw_mass": float(np.sqrt(sizes).sum()),
    }


def area_report(rows):
    total = sum(x["raw"]["quads"] for x in rows)
    result = {}
    for key in rows[0]:
        values = combine([x[key] for x in rows])
        weighted = sum(
            r[key]["squares"] / r["raw"]["quads"] for r in rows if r["raw"]["quads"]
        )
        result[key] = {
            "quads": values["quads"],
            "pieces": values["pieces"],
            "retained": round(values["quads"] / total, 6),
            "same_piece": round(weighted / total, 6),
            "draw_mass": round(values["draw_mass"], 4),
        }
    return result


def external_names(groups):
    return [name for group in groups.values() for name in group]


def geometry(names, meta):
    for name in names:
        root = PATCHES if meta[name]["cohort"] == "switch" else OTHER
        grid = patch(root / name, name, meta[name]["files"])
        yield name, grid, footprint(grid)


def match(meta, groups):
    from cuts import PACK

    reports = {}
    for label, names in [
        ("switch", list(json.loads(INDEX.read_text())["patches"])),
        ("external", external_names(groups)),
    ]:
        rows = []
        with (
            np.load(PACK if label == "switch" else SCORES) as scores,
            np.load(LABELS) as masks,
        ):
            for name, _, base in geometry(names, meta):
                valid, maps = read_scores(scores, name)
                vals = endpoints(maps)
                labels = masks[name]
                row = {"raw": mass(base), "restore": mass(labels)}
                for t in range(8, 21):
                    row[f"direct{t}"] = mass(select(base & valid, vals, t, t))
                rows.append(row)
        reports[label] = area_report(rows)
    ext = reports["external"]
    goal = ext["restore"]["quads"]
    cutoff = min(range(8, 21), key=lambda t: abs(ext[f"direct{t}"]["quads"] - goal))
    reports.update(
        {
            "matched": cutoff,
            "freeze_sha256": digest(RESULT),
            "protocol_sha256": digest(PLAN),
            "manifest_sha256": digest(MANIFEST),
        }
    )
    AREA.write_text(json.dumps(reports, indent=2) + "\n")
    print("Locked by area", cutoff, ext["restore"], ext[f"direct{cutoff}"])


def charts():
    cfg = json.loads(Path(__file__).with_name("strokes_protocol.json").read_text())
    url = (
        json.loads(Path(__file__).with_name("bridge_protocol.json").read_text())[
            "source"
        ]
        + cfg["reference"]
    )
    hashes = hashlib.sha256()
    grids = []
    for band in cfg["bands"]:
        path = HOME / cfg["reference"] / band
        for axis in "xyz":
            file = axis + ".tif"
            fetch(url + band + "/" + file, path / file)
            hashes.update((digest(path / file) + "\n").encode())
        grids.append(mesh(path))
    if hashes.hexdigest() != cfg["bands_sha256_chain"]:
        raise ValueError("reference charts changed")
    return grids


def guarded(pairs, far):
    a, b, bad = pairs
    stride = (b - a) // 8
    dist = far.ravel()
    keep = dist[a - stride] & dist[b + stride]
    for k in range(9):
        keep &= dist[a + stride * k]
    return a[keep], b[keep], bad[keep]


def count_windows(mask):
    return sum(
        int(np.lib.stride_tricks.sliding_window_view(g, 11, axis=1).all(-1).sum())
        for g in (mask, mask.T)
        if g.shape[1] >= 11
    )


def score_patch(labels, base, pairs):
    row = combine([outcomes(labels, *p) for p in pairs])
    row.update(quads=int(quad_mask(labels).sum()), pieces=int(labels.max()))
    row["shifted_removed"] = sum(shifted(base, labels, *p) for p in pairs)
    return row


def evaluate(meta, groups):
    area = json.loads(AREA.read_text())
    if (
        area["manifest_sha256"] != digest(MANIFEST)
        or area["freeze_sha256"] != digest(RESULT)
        or area["protocol_sha256"] != digest(PLAN)
    ):
        raise ValueError("area selection or inputs changed")
    t = area["matched"]
    reference = charts()
    bands = [Band(g) for g in reference]
    vertex_tree = cKDTree(
        np.vstack([g[(g > 0).all(2) & np.isfinite(g).all(2)] for g in reference])
    )
    scored = json.loads(INDEX.read_text())["patches"]
    old_tree = cKDTree(
        np.vstack([x[np.isfinite(x).all(2)] for _, x, _ in geometry(scored, meta)])
    )
    docs = {
        "protocol_sha256": digest(PLAN),
        "area_sha256": digest(AREA),
        "matched": t,
        "rule": list(RULE),
    }
    records = {}
    remote = {}
    copies = []
    windows = {}
    per_band = np.zeros((len(bands), 2), np.int64)
    with np.load(SCORES) as scores, np.load(LABELS) as masks:
        for name, xyz, base in geometry(external_names(groups), meta):
            points = xyz[base]
            far = np.zeros_like(base)
            far[base] = old_tree.query(points, distance_upper_bound=100.000001)[0] > 100
            windows[name] = (count_windows(base), count_windows(far))
            if (
                len(points)
                and (
                    vertex_tree.query(points, distance_upper_bound=1.000001)[0] <= 1
                ).mean()
                >= 0.8
            ):
                copies.append(name)
            pairs = [witness(b, xyz, base) for b in bands]
            for j, (_, _, bad) in enumerate(pairs):
                per_band[j] += [len(bad), int(bad.sum())]
            outside = [guarded(p, far) for p in pairs]
            valid, maps = read_scores(scores, name)
            records[name] = {}
            remote[name] = {}
            for key, labels in proposals(base, valid, maps, [choice()], [RULE]):
                if key.startswith("restore") and not np.array_equal(
                    masks[name], labels
                ):
                    raise ValueError("evaluated labels differ from delivered ones")
                records[name][key] = score_patch(labels, base, pairs)
                remote[name][key] = score_patch(labels, base, outside)
            key = f"direct{t}"
            if key not in records[name]:
                labels = select(base & valid, endpoints(maps), t, t)
                records[name][key] = score_patch(labels, base, pairs)
                remote[name][key] = score_patch(labels, base, outside)
            if len(records) % 100 == 0:
                print("Measured", len(records), flush=True)
    totals = {}
    for name, v in records.items():
        lin = name.split("_region_")[0]
        totals[lin] = totals.get(lin, 0) + v["raw"]["bad"]
    biggest = max(totals, key=totals.get)
    docs.update(
        {
            "lineages_with_bad": sum(bool(x) for x in totals.values()),
            "largest_lineage": biggest,
            "largest_bad": totals[biggest],
            "near_copies": copies,
            "band_judged_bad": per_band.tolist(),
        }
    )
    subsets = {
        "external": list(records),
        **groups,
        "outside100": list(records),
        "no_legacy": groups["overlap"] + groups["random"],
        "without_largest": [n for n in records if n.split("_region_")[0] != biggest],
        "without_near_copies": [n for n in records if n not in copies],
    }
    for group, keys in subsets.items():
        data = remote if group == "outside100" else records
        res = report({n: data[n] for n in keys}, RULE, "restore", t)
        res["possible_intervals"] = sum(
            windows[n][int(group == "outside100")] for n in keys
        )
        res["lineages_with_bad"] = len(
            {n.split("_region_")[0] for n in keys if data[n]["raw"]["bad"]}
        )
        docs[group] = res
        print(
            group,
            res["lineages_with_bad"],
            res["possible_intervals"],
            res["methods"]["restore6-16"],
        )
    Path("results/pieces-external.json").write_text(
        json.dumps(docs, indent=2, allow_nan=False) + "\n"
    )
    (HOME / "trials.json").write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("area", "evaluate"))
    args = cli.parse_args()
    info = json.loads(MANIFEST.read_text())
    if (
        digest(RESULT) != json.loads(PLAN.read_text())["freeze_sha256"]
        or digest(LABELS) != info["sha256"]
        or digest(SCORES) != info["external_scores_sha256"]
    ):
        raise ValueError("unexpected rule, labels or source scores")
    (match if args.stage == "area" else evaluate)(info["patches"], other_sources())
