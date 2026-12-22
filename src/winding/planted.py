"""Plant a jump between curated neighbouring windings. Does the checker see it on other scrolls?"""

import io
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from slip import between, confidence, facing, kept_steps, ranked, trusted
from slip_bands import load as bands
from slip_field import OPEN, SCANS, lasagna
from sources import digest, session

PLAN = Path(__file__).with_name("trust_protocol.json")
SIZE = 40
MM = 1000 / 9.6  # level-2 voxels


def winding(scroll, scan, segment):
    """Every fourth vertex of a 2.4-micron winding mesh, in level-2 voxels."""
    path = SCANS[scroll][1] / f"{segment}.npy"
    if not path.exists():
        folder = (
            f"{scroll}/segments/{segment}/mesh/{segment[:14]}-on-{scan}-2.399um.tifxyz/"
        )
        axes = []
        for axis in "xyz":
            with session().get(OPEN + folder + axis + ".tif", timeout=(10, 180)) as r:
                r.raise_for_status()
                axes.append(tifffile.imread(io.BytesIO(r.content))[::4, ::4])
        xyz = np.stack(axes, 2, dtype="f4")
        xyz[(xyz <= 0).all(2) | (xyz == -1).any(2)] = np.nan
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, xyz / 4)
    return np.load(path).astype("f8")


def unit(points):
    normal = facing(points)
    return normal / np.linalg.norm(normal, axis=2, keepdims=True)


def full_windows(xyz, rng):
    """Corners of all fully valid windows, in random order."""
    ok = np.isfinite(unit(xyz)).all(2)
    c = np.pad(ok.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    n = c[SIZE:, SIZE:] - c[:-SIZE, SIZE:] - c[SIZE:, :-SIZE] + c[:-SIZE, :-SIZE]
    return rng.permutation(np.argwhere(n == SIZE * SIZE))


def across(points, normals, tree, vertices, others, ahead=0):
    """Signed distance along each normal to the neighbouring winding, or None.

    `ahead` starts the search that far along the normal, to pick one of two neighbours.
    """
    p, n = points.reshape(-1, 3), normals.reshape(-1, 3)
    gap, k = tree.query(p + ahead * n, distance_upper_bound=60)
    if not np.isfinite(gap).all():
        return None
    q, m = vertices[k], others[k]
    facing_same = (n * m).sum(1)
    t = ((q - p) * m).sum(1) / np.where(facing_same, facing_same, 1)
    side = np.linalg.norm(q - p - t[:, None] * n, axis=1)
    good = (abs(facing_same) > 0.8) & (side <= 25) & (abs(t) >= 4) & (abs(t) <= 60)
    if not good.all() or abs(np.sign(t).sum()) != len(t):
        return None
    return t.reshape(points.shape[:2])


def plant(points, normals, distance, steps, along_rows):
    """Leave the sheet at the middle and reach its neighbour after `steps` vertices."""
    ramp = np.zeros(len(points))
    middle = len(points) // 2
    ramp[middle + steps :] = 1
    ramp[middle : middle + steps] = np.arange(1, steps + 1) / (steps + 1)
    share = ramp[None, :] if along_rows else ramp[:, None]
    moved = points + (distance * share)[..., None] * normals
    a, b = middle - 1, middle + steps
    seam = moved[:, [a, b]].mean(1) if along_rows else moved[[a, b]].mean(0)
    return moved, seam


def draw(name, source, other, rng, count, same_mesh):
    """Clean windows and their planted versions."""
    normals, neighbour = unit(source), unit(other)
    known = np.isfinite(neighbour).all(2)
    tree = None if same_mesh else cKDTree(other[known])
    out = {}
    for i, j in full_windows(source, rng)[:2000]:
        box = np.s_[i : i + SIZE, j : j + SIZE]
        if any(abs(i - a) < SIZE and abs(j - b) < SIZE for _, a, b, *_ in out.values()):
            continue
        ok = known
        if same_mesh:
            # The next turn of the same band, never this window's own surroundings.
            low, high = (
                source[box].reshape(-1, 3).min(0) - 60,
                source[box].reshape(-1, 3).max(0) + 60,
            )
            ok = known & ((source >= low) & (source <= high)).all(2)
            ok[max(i - SIZE, 0) : i + 2 * SIZE, max(j - SIZE, 0) : j + 2 * SIZE] = False
            if not ok.any():
                continue
            tree = cKDTree(source[ok])
        distance = across(
            source[box], normals[box], tree, other[ok], neighbour[ok], 8 * same_mesh
        )
        if distance is None:
            continue
        out[f"{name}/{i}-{j}"] = name, i, j, source[box], normals[box], distance
        if len(out) == count:
            break
    return out


def judge(points, normals, density):
    kept, sure = kept_steps(points, normals, density), trusted(points, normals)
    return {
        "v0.16": ranked(points, between(kept, sure), 12.82)[0],
        "v0.15": ranked(points, kept, 12.82)[0],
        "v0.11": ranked(points, confidence(points, normals), 19)[0],
    }, float((sure & np.isfinite(density)).mean())


def interval(values, groups):
    """Mean with a 95% interval over redrawn winding pairs."""
    values, groups = np.array(values, float), np.array(groups)
    parts = [values[groups == g] for g in np.unique(groups)]
    pick = np.random.default_rng(2212).integers(len(parts), size=(10000, len(parts)))
    total, count = np.array([[p.sum(), len(p)] for p in parts])[pick].sum(1).T
    return [
        round(float(v), 4)
        for v in (values.mean(), *np.percentile(total / count, [2.5, 97.5]))
    ]


def main():
    plan = json.loads(PLAN.read_text())["planted"]
    result = {"protocol_sha256": digest(PLAN), "scrolls": {}}
    for scroll, spec in plan["scrolls"].items():
        rng = np.random.default_rng(1223)
        chosen = {}
        if scroll == "PHercParis4":
            for band, grid in bands()[0].items():
                chosen |= draw(band, grid, grid, rng, spec["windows"], True)
        else:
            for a, b in spec["pairs"]:
                one, two = (winding(scroll, spec["scan"], s) for s in (a, b))
                name = f"{a.split('-')[1][:4]}>{b.split('-')[1][:4]}"
                chosen |= draw(name, one, two, rng, spec["windows"], False)
        print(scroll, len(chosen), "windows", flush=True)
        meshes, seams = {}, {}
        for k, (key, (_, _, _, points, normals, distance)) in enumerate(chosen.items()):
            meshes[key + "/clean"] = points
            for steps in plan["steps"]:
                made = plant(points, normals, distance, steps, k % 2 == 0)
                meshes[f"{key}/{steps}"], seams[f"{key}/{steps}"] = made
        marks, seen = {}, {}
        for key, points, normals, density in lasagna(meshes, scroll):
            marks[key], seen[key] = judge(points, normals, density)
        owners = [v[0] for v in chosen.values()]
        area = (
            np.array(
                [
                    np.linalg.norm(facing(v[3]), axis=2)[1:-1, 1:-1].mean()
                    * (SIZE - 1) ** 2
                    for v in chosen.values()
                ]
            )
            * 9.6e-4**2
        )
        row = {
            "windows": len(chosen),
            "pairs": len(set(owners)),
            "median_jump_voxels": round(
                float(np.median([abs(v[5]).mean() for v in chosen.values()])), 2
            ),
            "judged_share": interval([seen[k + "/clean"] for k in chosen], owners),
        }
        for tool in ("v0.16", "v0.15", "v0.11"):
            clean = np.array([len(marks[k + "/clean"][tool]) for k in chosen])
            found = {}
            for steps in plan["steps"]:
                hits = []
                for k in chosen:
                    m, s = marks[f"{k}/{steps}"][tool], seams[f"{k}/{steps}"]
                    hits.append(bool(len(m)) and cKDTree(s).query(m)[0].min() <= MM)
                found[str(steps)] = interval(hits, owners)
            row[tool] = {
                "clean_markers": int(clean.sum()),
                "clean_markers_per_cm2": round(float(clean.sum() / area.sum()), 3),
                "clean_windows_marked": int((clean > 0).sum()),
                "planted_found_by_transition_vertices": found,
            }
        ours, bar = row["v0.16"], plan["pass"]
        row["pass"] = {
            "judged": row["judged_share"][0] >= bar["judged"],
            "found": ours["planted_found_by_transition_vertices"]["2"][0]
            >= bar["found"],
            "clean": ours["clean_markers_per_cm2"] <= bar["clean_per_cm2"],
        }
        result["scrolls"][scroll] = row
        print(scroll, json.dumps(row, indent=1), flush=True)
    Path("results/planted.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
