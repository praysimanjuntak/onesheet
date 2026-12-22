"""Does the new splitter crop better pieces than v0.12 on 796 meshes outside development?"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bridge import HOME
from cuts import INDEX as CUTS
from cuts import PACK, read_scores
from piece_data import MANIFEST, SCORES, other_sources
from piece_external import charts, external_names, geometry, guarded, score_patch
from piece_score import combine
from piece_turns import PLAN as TURNS
from piece_turns import angles, offsets, pair_mass
from piece_witness import Band, witness
from pieces import endpoints, footprint, quad_mask, restore, select, separate
from slip import either, kept_steps
from slip_field import lasagna
from sources import digest, fetch
from split_mesh import LABELS, RULE

PLAN = Path(__file__).with_name("split_protocol.json")
QUAD_CM2 = (20 * 9.6e-4) ** 2


def arms(xyz, normals, rho, old, plan):
    """Label maps of every compared rule on one mesh."""
    base = footprint(xyz)
    valid, was = old
    seen = base & valid
    known = seen & np.isfinite(rho)
    stay = kept_steps(xyz, normals, rho)
    new = either(stay, was)
    cores = select(seen, endpoints(was), *RULE)
    out = {
        "raw": base,
        "v0.12": restore(seen, was, cores, RULE[1]),
        "cutoff 12": select(seen, endpoints(was), 12, 12),
        "new": separate(known, new, 1),
        "same splitter, v0.11 only": separate(seen, was, 19),
        "same splitter, v0.15 only": separate(known, stay, 11.9),
    }
    for cutoff in plan["area_cutoffs"]:
        out[f"new at {cutoff}"] = separate(known, new, cutoff)
    return base, out


def references():
    protocol = json.loads(TURNS.read_text())
    path = fetch(protocol["axis"], HOME / "axis-paris.json", protocol["axis_sha256"])
    points = json.loads(path.read_text())["control_points"]
    axis = np.array(sorted([[p[k] for k in "xyz"] for p in points], key=lambda p: p[2]))
    grids = charts()
    turns = [angles(g, quad_mask((g > 0).all(2)), axis)[1] for g in grids]
    if any(t is None for t in turns):
        raise ValueError("reference chart has inconsistent winding")
    vertices = np.vstack([g[(g > 0).all(2) & np.isfinite(g).all(2)] for g in grids])
    return [Band(g) for g in grids], turns, axis, cKDTree(vertices)


def whole(labels, quads, matches):
    ids = np.where(quad_mask(labels), labels[:-1, :-1], 0)[quads].astype(np.int32)
    mass = combine([pair_mass(ids[p], k) for p, k in matches])
    return {k: mass[k] for k in ("same_joined", "bad_joined")}


def share(rows, key, field, total):
    top, bottom = sum(r[key][field] for r in rows), sum(r["raw"][total] for r in rows)
    return top / bottom if bottom else None


def summary(records, sizes):
    """Pooled measures of every arm."""
    rows = list(records.values())
    whole_rows = [r["whole"] for r in rows if r["whole"]]
    short = [r["short"] for r in rows]
    area = sum(r["raw"]["quads"] for r in short)
    out = {}
    for key in short[0]:
        total = {k: sum(r[key][k] for r in short) for k in short[0][key]}
        pieces = np.sort(np.concatenate([sizes[n][key] for n in records]))
        half = np.searchsorted(pieces.cumsum(), pieces.sum() / 2)
        removed = share(whole_rows, key, "bad_joined", "bad_joined")
        out[key] = {
            "area_kept": round(total["quads"] / area, 6),
            "pieces": total["pieces"],
            "median_piece_cm2": round(float(np.median(pieces)) * QUAD_CM2, 3),
            "half_the_area_in_pieces_over_cm2": round(
                float(pieces[half]) * QUAD_CM2, 2
            ),
            "short_conflicts": total["bad"],
            "blocked": total["bad"] - total["bad_joined"],
            "both_sides_kept_apart": total["bad_separated"],
            "short_links_kept": round(total["good_joined"] / max(total["good"], 1), 6),
            "expected_blocked_if_shifted": round(total["shifted_removed"], 1),
            "whole_patch_support_kept": round(
                share(whole_rows, key, "same_joined", "same_joined"), 6
            ),
            "whole_patch_conflict_removed": None
            if removed is None
            else round(1 - removed, 6),
        }
    return out


def paired(records, key, ref):
    """New minus reference by source lineage, percentage points with 95% intervals."""
    lineages = {}
    for name, r in records.items():
        s, w = r["short"], r["whole"]
        row = [
            s[ref]["bad_joined"] - s[key]["bad_joined"],
            s["raw"]["bad"],
            s[key]["bad_separated"] - s[ref]["bad_separated"],
            s["raw"]["bad"],
            s[key]["good_joined"] - s[ref]["good_joined"],
            s["raw"]["good"],
        ] + (
            [
                w[ref]["bad_joined"] - w[key]["bad_joined"],
                w["raw"]["bad_joined"],
                w[key]["same_joined"] - w[ref]["same_joined"],
                w["raw"]["same_joined"],
            ]
            if w
            else [0, 0, 0, 0]
        )
        group = name.split("_region_")[0]
        lineages[group] = lineages.get(group, 0) + np.array(row, float)
    values = np.array(list(lineages.values()))
    out = {}
    for i, label in enumerate(
        (
            "blocked",
            "both_sides_kept_apart",
            "short_links_kept",
            "whole_patch_conflict_removed",
            "whole_patch_support_kept",
        )
    ):
        x = values[values[:, 2 * i + 1] > 0, 2 * i : 2 * i + 2]
        if not len(x):
            continue
        draw = np.random.default_rng(2212).integers(len(x), size=(10000, len(x)))
        top, bottom = x[draw].sum(1).T
        out[label] = {
            "lineages": len(x),
            "better_worse_tied": [
                int((x[:, 0] > 1e-9).sum()),
                int((x[:, 0] < -1e-9).sum()),
                int((abs(x[:, 0]) <= 1e-9).sum()),
            ],
            "gain_pp": [
                round(float(100 * v), 3)
                for v in (
                    x[:, 0].sum() / x[:, 1].sum(),
                    *np.percentile(top / bottom, [2.5, 97.5]),
                )
            ],
        }
    return out


def main(cohort):
    plan = json.loads(PLAN.read_text())
    meta = json.loads(MANIFEST.read_text())["patches"]
    if cohort == "development":
        groups, pack = {"switch": list(json.loads(CUTS.read_text())["patches"])}, PACK
    else:
        groups, pack = other_sources(), SCORES
    names = external_names(groups)
    grids = {n: xyz for n, xyz, _ in geometry(names, meta)}
    bands, turns, axis, near_reference = references()
    scored = json.loads(CUTS.read_text())["patches"]
    developed = cKDTree(
        np.vstack([x[np.isfinite(x).all(2)] for _, x, _ in geometry(scored, meta)])
    )
    records, far_records, sizes, copies = {}, {}, {}, []
    with np.load(pack) as scores, np.load(LABELS) as delivered:
        for name, xyz, normals, rho in lasagna(grids):
            base, made = arms(xyz, normals, rho, read_scores(scores, name), plan)
            if not np.array_equal(made["v0.12"], delivered[name]):
                raise ValueError(f"v0.12 labels differ from the released ones: {name}")
            points = xyz[base]
            far = np.zeros_like(base)
            far[base] = developed.query(points, distance_upper_bound=100.001)[0] > 100
            touch = near_reference.query(points, distance_upper_bound=1.001)[0] <= 1
            if len(points) and touch.mean() >= 0.8:
                copies.append(name)
            pairs = [witness(b, xyz, base) for b in bands]
            outside = [guarded(p, far) for p in pairs]
            quads = quad_mask(base)
            mass = None
            if quads.any():
                centres, lift = angles(xyz, quads, axis)
                if lift is not None:
                    found = [
                        offsets(b, t, centres, lift[quads])
                        for b, t in zip(bands, turns)
                    ]
                    found = [(p, k) for p, k in found if len(p)]
                    if found:
                        mass = {k: whole(v, quads, found) for k, v in made.items()}
            records[name] = {
                "short": {k: score_patch(v, base, pairs) for k, v in made.items()},
                "whole": mass,
            }
            far_records[name] = {
                "short": {k: score_patch(v, base, outside) for k, v in made.items()},
                "whole": mass,
            }
            sizes[name] = {
                k: np.bincount(v[:-1, :-1][quad_mask(v)].astype(int))[1:]
                for k, v in made.items()
            }
            if len(records) % 100 == 0:
                print("measured", len(records), flush=True)
    everything = summary(records, sizes)
    goal = everything["v0.12"]["area_kept"]
    match = min(
        (f"new at {c}" for c in plan["area_cutoffs"]),
        key=lambda k: abs(everything[k]["area_kept"] - goal),
    )
    conflicts = {}
    for name, r in records.items():
        group = name.split("_region_")[0]
        conflicts[group] = conflicts.get(group, 0) + r["short"]["raw"]["bad"]
    largest = max(conflicts, key=conflicts.get)
    subsets = {
        "all": names,
        **(groups if len(groups) > 1 else {}),
        "no_legacy": groups.get("overlap", []) + groups.get("random", []),
        "without_largest_lineage": [
            n for n in names if n.split("_region_")[0] != largest
        ],
        "without_near_copies": [n for n in names if n not in copies],
    }
    result = {
        "protocol_sha256": digest(PLAN),
        "cohort": cohort,
        "meshes": len(names),
        "area_matched_cutoff": match,
        "largest_lineage": largest,
        "near_copies_of_reference": copies,
        "subsets": {
            k: summary({n: records[n] for n in v}, sizes)
            for k, v in subsets.items()
            if v
        },
        "over_100_voxels_from_development": summary(far_records, sizes),
        "against": {
            ref: paired(records, "new", ref)
            for ref in (
                "v0.12",
                "cutoff 12",
                "same splitter, v0.11 only",
                "same splitter, v0.15 only",
            )
        },
        "area_matched_against_v0.12": paired(records, match, "v0.12"),
    }
    ours, theirs = everything["new"], everything["v0.12"]
    gain = result["against"]["v0.12"]
    checks = {
        "whole_patch_conflict_gain_above_zero": gain["whole_patch_conflict_removed"][
            "gain_pp"
        ][1]
        > 0,
        "apart_gain_above_zero": gain["both_sides_kept_apart"]["gain_pp"][1] > 0,
        "more_lineages_better_than_worse": np.subtract(
            *gain["whole_patch_conflict_removed"]["better_worse_tied"][:2]
        ).item()
        > 0,
    }
    for field in ("whole_patch_support_kept", "area_kept", "short_links_kept"):
        checks[field + "_not_lower"] = ours[field] >= theirs[field]
    if cohort == "external":
        small = result["subsets"]["no_legacy"]
        checks["no_legacy_blocked_not_lower"] = (
            small["new"]["blocked"] >= small["v0.12"]["blocked"]
        )
    result["checks"], result["pass"] = checks, all(checks.values())
    target = "split-external" if cohort == "external" else "split-development"
    Path(f"results/{target}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for key, row in everything.items():
        print(key, json.dumps(row), flush=True)
    print(json.dumps(gain, indent=1), json.dumps(checks), "PASS", result["pass"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=("development", "external"))
    main(cli.parse_args().cohort)
