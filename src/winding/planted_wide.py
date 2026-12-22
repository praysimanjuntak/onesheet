"""PHerc1667 with enough data: whole curated windings, then smaller planted windows."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from planted import MM, interval, judge, plant, unit, winding
from slip import facing
from slip_field import SCANS, lasagna
from sources import digest

PLAN = Path(__file__).with_name("trust_extension.json")
TOOLS = ("v0.16", "v0.15", "v0.11")


def heights(source, other):
    """Signed distance along each vertex normal to the neighbour, NaN where it is unclear."""
    normals, neighbour = unit(source), unit(other)
    known, ok = np.isfinite(neighbour).all(2), np.isfinite(normals).all(2)
    vertices, facings = other[known], neighbour[known]
    gap, k = cKDTree(vertices).query(source[ok], distance_upper_bound=60)
    near = np.isfinite(gap)
    p, n = source[ok][near], normals[ok][near]
    q, m = vertices[k[near]], facings[k[near]]
    same = (n * m).sum(1)
    t = ((q - p) * m).sum(1) / np.where(same, same, 1)
    side = np.linalg.norm(q - p - t[:, None] * n, axis=1)
    good = (abs(same) > 0.8) & (side <= 25) & (abs(t) >= 4) & (abs(t) <= 60)
    row = np.full(len(near), np.nan)
    row[near] = np.where(good, t, np.nan)
    out = np.full(ok.shape, np.nan)
    out[ok] = row
    return normals, out


def corners(height, size, rng, count):
    """Random non-overlapping windows whose neighbour is clear and on one side throughout."""
    free = []
    for sign in (1, -1):
        c = np.pad((np.sign(height) == sign).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        n = c[size:, size:] - c[:-size, size:] - c[size:, :-size] + c[:-size, :-size]
        free.append(np.argwhere(n == size * size))
    taken = []
    for i, j in rng.permutation(np.concatenate(free)):
        if all(abs(i - a) >= size or abs(j - b) >= size for a, b in taken):
            taken.append((int(i), int(j)))
            if len(taken) == count:
                break
    return taken


def main():
    plan = json.loads(PLAN.read_text())
    scroll, scan = plan["scroll"], plan["scan"]
    grids = {
        name.split("-")[1][1:4]: winding(scroll, scan, name)
        for name in plan["windings"]
    }
    whole, markers = {}, {}
    # Some windings reach a few slices past the public normals. Those vertices count as not
    # judged, and their area is left out.
    top = np.array(SCANS[scroll][0])[::-1] * 4 - 4
    for key, grid in grids.items():
        valid = np.isfinite(grid).all(2)
        inside = np.where((grid < top).all(2)[..., None], grid, np.nan)
        for _, points, normals, density in lasagna({key: inside}, scroll):
            marks, judged = judge(points, normals, density)
        whole[key] = {
            "area_cm2": round(
                float(np.nansum(np.linalg.norm(facing(inside), axis=2)) * 9.6e-4**2), 2
            ),
            "vertices": int(valid.sum()),
            "judged": round(judged * valid.size),
            **{t: len(marks[t]) for t in TOOLS},
        }
        markers[key] = marks["v0.16"].tolist()
        print(key, whole[key], flush=True)
    total = {k: sum(r[k] for r in whole.values()) for k in next(iter(whole.values()))}
    spec, rng = plan["planted"], np.random.default_rng(plan["planted"]["seed"])
    size = spec["size"]
    meshes, seams, owners, jump = {}, {}, {}, []
    for a, b in spec["pairs"]:
        a, b = f"{a:03}", f"{b:03}"
        normals, height = heights(grids[a], grids[b])
        for i, j in corners(height, size, rng, spec["windows_per_pair"]):
            box, key = np.s_[i : i + size, j : j + size], f"{a}>{b}/{i}-{j}"
            jump.append(abs(height[box]).mean())
            for steps in spec["steps"]:
                meshes[f"{key}/{steps}"], seams[f"{key}/{steps}"] = plant(
                    grids[a][box],
                    normals[box],
                    height[box],
                    steps,
                    len(owners) % 2 == 0,
                )
            owners[key] = "-".join(sorted((a, b)))
    print(len(owners), "planted windows", flush=True)
    marks = {
        key: judge(points, normals, density)[0]
        for key, points, normals, density in lasagna(meshes, scroll)
    }
    found = {
        t: {
            str(steps): interval(
                [
                    bool(len(marks[f"{k}/{steps}"][t]))
                    and cKDTree(seams[f"{k}/{steps}"])
                    .query(marks[f"{k}/{steps}"][t])[0]
                    .min()
                    <= MM
                    for k in owners
                ],
                list(owners.values()),
            )
            for steps in spec["steps"]
        }
        for t in TOOLS
    }
    rate = {t: round(total[t] / total["area_cm2"], 3) for t in TOOLS}
    share, bar = total["judged"] / total["vertices"], plan["pass"]
    result = {
        "protocol_sha256": digest(PLAN),
        "whole_windings": {
            "windings": len(whole),
            "area_cm2": round(total["area_cm2"], 1),
            "judged_share": round(share, 4),
            "markers_per_cm2": rate,
            "each": whole,
        },
        "planted": {
            "windows": len(owners),
            "neighbouring_pairs": len(set(owners.values())),
            "median_jump_voxels": round(float(np.median(jump)), 2),
            "found_by_transition_vertices": found,
        },
        "pass": {
            "judged": share >= bar["judged"],
            "found": found["v0.16"]["2"][0] >= bar["found"],
            "clean": rate["v0.16"] <= bar["clean_per_cm2"],
        },
    }
    Path("results/planted-wide.json").write_text(json.dumps(result, indent=2) + "\n")
    Path("data/winding/markers-1667.json").write_text(json.dumps(markers) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
