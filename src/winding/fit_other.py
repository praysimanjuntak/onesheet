"""Does the same recipe clean traces on PHerc0139 and PHerc1667? Jumps planted between curated windings."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from fit_pieces import clean
from pieces import footprint, quad_mask, tiled
from planted import draw, interval, plant, winding
from planted_wide import corners, heights
from slip_bands import load as bands
from slip_field import SCANS, lasagna
from slip_pair import height
from sources import digest

HERE = Path(__file__).parent
PLAN = HERE / "fit_protocol.json"
WHOLE = {"PHerc0139": ("20260102150214", ["20260126000000-w045_2026012619"])}


def windows():
    """scroll -> key -> (points, normals, distance to the neighbour, pair), as those tests drew them."""
    plan = json.loads((HERE / "trust_protocol.json").read_text())["planted"]["scrolls"]
    for scroll in ("PHercParis4", "PHerc0139"):
        spec, rng, chosen = plan[scroll], np.random.default_rng(1223), {}
        if scroll == "PHercParis4":
            for band, grid in bands()[0].items():
                chosen |= draw(band, grid, grid, rng, spec["windows"], True)
        else:
            for a, b in spec["pairs"]:
                one, two = (winding(scroll, spec["scan"], s) for s in (a, b))
                name = f"{a.split('-')[1][:4]}>{b.split('-')[1][:4]}"
                chosen |= draw(name, one, two, rng, spec["windows"], False)
        yield scroll, {k: (v[3], v[4], v[5], v[0]) for k, v in chosen.items()}
    plan = json.loads((HERE / "trust_extension.json").read_text())
    scroll, spec = plan["scroll"], plan["planted"]
    grids = {
        n.split("-")[1][1:4]: winding(scroll, plan["scan"], n) for n in plan["windings"]
    }
    WHOLE[scroll] = plan["scan"], plan["windings"]
    size, rng, chosen = spec["size"], np.random.default_rng(spec["seed"]), {}
    for a, b in spec["pairs"]:
        a, b = f"{a:03}", f"{b:03}"
        normals, height = heights(grids[a], grids[b])
        for i, j in corners(height, size, rng, spec["windows_per_pair"]):
            box = np.s_[i : i + size, j : j + size]
            chosen[f"{a}>{b}/{i}-{j}"] = (
                grids[a][box],
                normals[box],
                height[box],
                "-".join(sorted((a, b))),
            )
    yield scroll, chosen


def wrong(labels, side):
    """Draw weight times wrong-pair share, and draw weight, summed over the pieces."""
    size = np.bincount(
        np.where(quad_mask(labels), labels[:-1, :-1], 0).ravel(),
        minlength=int(labels.max()) + 1,
    )
    total = np.zeros(2)
    for q in np.unique(labels[(labels > 0) & (side >= 0)]):
        share = np.bincount(side[(labels == q) & (side >= 0)], minlength=2)
        share = share / share.sum()
        total += np.sqrt(size[q]) * np.array([1 - share @ share, 1])
    return total, int(size[1:].sum())


def real_slip():
    """PHerc0139 w046 copies w045 except for one area on the next sheet. Looked at after the planted test."""
    spec = json.loads((HERE / "trust_protocol.json").read_text())["natural"]
    copy, control = (
        winding("PHerc0139", spec["scan"], spec[k]) for k in ("slipped", "control")
    )
    away = abs(height(copy, control))
    label, _ = ndi.label(away >= spec["changed_voxels"])
    size = np.bincount(label.ravel())
    size[0] = 0
    next_sheet = size[label] >= spec["changed_vertices"]
    side = np.where(next_sheet, 1, np.where(away < spec["changed_voxels"], 0, -1))
    out = {"vertices": [int((side == s).sum()) for s in (0, 1)]}
    for name, points, normals, rho in lasagna(
        {"slipped": copy, "control": control}, "PHerc0139"
    ):
        if name == "slipped":
            base = footprint(points)
            raw = int(quad_mask(base).sum())
            for arm, labels in (
                ("raw", base.astype(np.int32)),
                ("tiles", tiled(base)),
                ("clean", clean(points, normals, rho)),
            ):
                total, kept = wrong(labels, side)
                out[arm] = {
                    "wrong_pairs_drawn": round(float(total[0] / total[1]), 4),
                    "area_kept": round(kept / raw, 3),
                    "pieces": len(np.unique(labels)) - 1,
                }
    return out


def main():
    rule = json.loads(PLAN.read_text())["other_scrolls"]
    result = {"protocol_sha256": digest(PLAN), "scrolls": {}}
    for scroll, chosen in windows():
        meshes, sides = {}, {}
        for k, (key, (points, normals, distance, _)) in enumerate(chosen.items()):
            middle = len(points) // 2
            for steps in (0, 2, 4):
                name = f"{key}/{steps}"
                meshes[name], _ = plant(points, normals, distance, steps, k % 2 == 0)
                line = np.full(len(points), -1)
                line[:middle], line[middle + steps :] = 0, 1
                line = np.broadcast_to(line, points.shape[:2])
                sides[name] = line if k % 2 == 0 else line.T
        rows = {}
        for name, points, normals, rho in lasagna(meshes, scroll):
            base = footprint(points)
            for arm, labels in (
                ("raw", base.astype(np.int32)),
                ("tiles", tiled(base)),
                ("clean", clean(points, normals, rho)),
            ):
                rows.setdefault((name[-1], arm), []).append(
                    (*wrong(labels, sides[name]), chosen[name[:-2]][3])
                )
        row = {"windows": len(chosen), "pairs": len({v[3] for v in chosen.values()})}
        for (steps, arm), r in rows.items():
            top, bottom = np.sum([x[0] for x in r], 0)
            row.setdefault(f"jump over {steps} vertices", {})[arm] = {
                "wrong_pairs_drawn": round(float(top / bottom), 4) if bottom else 0.0,
                "windows_with_a_mixed_piece": interval(
                    [x[0][0] > 0.05 * max(x[0][1], 1e-9) for x in r], [x[2] for x in r]
                ),
                "area_kept": round(
                    sum(x[1] for x in r) / sum(x[1] for x in rows[steps, "raw"]),
                    3,
                ),
            }
        if scroll in WHOLE:
            scan, names = WHOLE[scroll]
            top = np.array(SCANS[scroll][0])[::-1] * 4 - 4
            kept, all_, pieces = 0, 0, 0
            for n in names:
                grid = winding(scroll, scan, n)
                grid = np.where((grid < top).all(2)[..., None], grid, np.nan)
                for _, points, normals, rho in lasagna({n: grid}, scroll):
                    labels = clean(points, normals, rho)
                    # Every part of a curated winding counts, not only its largest one.
                    all_ += int(quad_mask(np.isfinite(points).all(2)).sum())
                    kept += int(quad_mask(labels).sum())
                    pieces += len(np.unique(labels)) - 1
            two = row["jump over 2 vertices"]
            row |= {
                "curated_area_kept": round(kept / all_, 4),
                "curated_windings": len(names),
                "curated_pieces": pieces,
                "pass": bool(
                    two["clean"]["wrong_pairs_drawn"]
                    <= rule["wrong_pairs_against_raw"] * two["raw"]["wrong_pairs_drawn"]
                    and kept / all_ >= rule["curated_area_kept"]
                ),
            }
        result["scrolls"][scroll] = row
        print(scroll, json.dumps(row, indent=1), flush=True)
    result["real_slip_PHerc0139"] = real_slip()
    print(json.dumps(result["real_slip_PHerc0139"], indent=1))
    Path("results/fit-other.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
