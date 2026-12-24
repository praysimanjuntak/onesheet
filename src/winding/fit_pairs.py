"""How many of the point pairs a fit draws from a patch lie on different sheets?

Villa draws a patch with probability area^0.5 and compares points inside it. So every piece's share of
wrong pairs, judged against the reviewed bands, is weighed by the square root of its area.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import health
from cuts import INDEX as CUTS
from cuts import PACK, read_scores
from fit_pieces import clean
from piece_data import MANIFEST, SCORES, other_sources
from piece_external import external_names, geometry
from piece_turns import angles, offsets
from pieces import endpoints, footprint, quad_mask, restore, select, tiled
from slip_field import lasagna
from sources import digest
from split_external import references
from split_mesh import RULE

PLAN = Path(__file__).with_name("fit_protocol.json")


def arms(xyz, normals, rho, valid, was):
    base = footprint(xyz)
    seen = base & valid
    cores = select(seen, endpoints(was), *RULE)
    return base, {
        "raw": base.astype(np.int32),
        "v0.12": restore(seen, was, cores, RULE[1]),
        "tiles": tiled(base),
        "first recipe": clean(xyz, normals, rho, was, weak=0.4, strong=0, least=100),
        "clean": clean(xyz, normals, rho, was),
    }


def judged(labels, quads, found):
    """Per piece with at least 20 matched quads: draw weight, share of wrong pairs, quads."""
    ids = np.where(quad_mask(labels), labels[:-1, :-1], 0)
    size = np.bincount(ids.ravel(), minlength=int(labels.max()) + 1)
    size[0] = 0
    rows = []
    for where, turn in found:
        piece = ids[quads][where]
        for q in np.unique(piece[piece > 0]):
            share = np.unique(turn[piece == q], return_counts=True)[1]
            if share.sum() >= 20:
                share = share / share.sum()
                rows.append((np.sqrt(size[q]), 1 - share @ share, size[q]))
    return int(size.sum()), rows


def main(cohort):
    meta = json.loads(MANIFEST.read_text())["patches"]
    if cohort == "development":
        names, pack = list(json.loads(CUTS.read_text())["patches"]), PACK
    else:
        names, pack = external_names(other_sources()), SCORES
    grids = {n: xyz for n, xyz, _ in geometry(names, meta)}
    bands, turns, axis, _ = references()
    area, small, rows, over, kept = {}, {}, {}, set(), {}
    with np.load(pack) as scores:
        for name, xyz, normals, rho in lasagna(grids):
            base, made = arms(xyz, normals, rho, *read_scores(scores, name))
            quads, found = quad_mask(base), []
            centres, lift = angles(xyz, quads, axis) if quads.any() else (None, None)
            if lift is not None:
                found = [
                    offsets(b, t, centres, lift[quads]) for b, t in zip(bands, turns)
                ]
                found = [f for f in found if len(f[0])]
            for key, labels in made.items():
                size, seen = judged(labels, quads, found)
                kept[name, key] = size
                area[key] = area.get(key, 0) + size
                if quads.sum() < 5000:
                    small[key] = small.get(key, 0) + size
                rows.setdefault(key, []).extend((name, *r) for r in seen)
                if seen:
                    over.add(name)
    lineage = sorted({n.split("_region_")[0] for n in over})
    pick = np.random.default_rng(2212).integers(
        len(lineage), size=(10000, len(lineage))
    )
    result, share = {}, {}
    for key, r in rows.items():
        names_, weight, wrong, size = zip(*r)
        weight, wrong, size = map(np.array, (weight, wrong, size))
        total = np.zeros((len(lineage), 2))
        group = [lineage.index(n.split("_region_")[0]) for n in names_]
        np.add.at(total, group, np.column_stack((weight * wrong, weight)))
        top, bottom = total[pick].sum(1).T
        share[key] = top / np.maximum(bottom, 1e-9)
        result[key] = {
            "area_kept": round(area[key] / area["raw"], 4),
            "area_kept_under_5000_quads": round(small[key] / small["raw"], 4),
            "wrong_pairs_drawn": round(float(weight @ wrong / weight.sum()), 5),
            "interval_95": np.percentile(share[key], [2.5, 97.5]).round(5).tolist(),
            "typical_piece_side_quads": round(
                float(np.sqrt(weight @ size / weight.sum())), 1
            ),
            "judged_pieces": len(r),
        }
        print(key, json.dumps(result[key]))
    raw = result["raw"]["wrong_pairs_drawn"]
    for key in ("first recipe", "clean"):
        gain = {
            k: np.percentile(share[key] - share[k], [2.5, 97.5]).round(5).tolist()
            for k in ("raw", "v0.12", "tiles", "first recipe")
            if k != key
        }
        result[key] |= {
            "minus_interval_95": gain,
            "pass": bool(
                result[key]["wrong_pairs_drawn"] <= raw / 2
                and gain["raw"][1] < 0
                and gain["tiles"][1] < 0
            ),
        }
        print(key, json.dumps(gain), "PASS", result[key]["pass"])
    traces = sorted(over)
    seen = [np.array([r[1:3] for r in rows["raw"] if r[0] == n]) for n in traces]
    size = np.array([kept[n, "raw"] for n in traces])
    done = {
        "protocol_sha256": digest(PLAN),
        "meshes": len(names),
        "meshes_judged": len(over),
        "lineages_judged": len(lineage),
        "arms": result,
        "health": health.report(
            np.array([kept[n, "clean"] for n in traces]) / size,
            size,
            [s[:, 0].sum() for s in seen],
            [np.average(s[:, 1], weights=s[:, 0]) for s in seen],
            [n.split("_region_")[0] for n in traces],
        ),
    }
    path = Path("results/fit-pairs.json")
    whole = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(whole | {cohort: done}, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=("development", "external"))
    main(cli.parse_args().cohort)
