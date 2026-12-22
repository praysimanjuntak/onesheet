"""PHerc0332: does the team's fit change winding where the checker marks a held-back patch?"""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sample_spiral import get_theta
from scipy.spatial import cKDTree

from fast_spiral import fast_transform
from piece_io import read_grid
from slip import kept_steps, ranked, stays
from slip_field import HELD, lasagna
from sources import digest, fetch
from spiral_slice import END, HOME, MODELS, SOURCE, START, public_fit

PLAN = json.loads(HELD.read_text())
CUTOFFS = json.loads(HELD.with_name("step_protocol.json").read_text())["cutoffs"]
BINS = (0, 4, 8, CUTOFFS["review"], CUTOFFS["strict"], 16, np.inf)


def satisfied(seed):
    """Published satisfied and total area of each held-back patch."""
    path = fetch(
        f"{SOURCE['root']}fr20/results/s{seed}/scores_trim.json",
        HOME / f"fr20-s{seed}.json",
        MODELS["fr20"]["score"][seed - 1],
    )
    rows = json.loads(path.read_text())["held_patches"]["patches"]
    return {k: (v["satisfied_area"], v["frozen_area"]) for k, v in rows.items()}


def patches(names):
    def get(job):
        return fetch(
            SOURCE["root"] + PLAN["patches"] + "/".join(job),
            HOME.joinpath("held", *job),
        )

    files = ("meta.json", "x.tif", "y.tif", "z.tif")
    with ThreadPoolExecutor(6) as pool:
        paths = list(pool.map(get, [(n, f) for n in names for f in files]))
    chain = hashlib.sha256("".join(map(digest, paths)).encode()).hexdigest()
    return {n: read_grid(HOME / "held" / n, rewrite=False) for n in names}, chain


def turning(transform, pitch, xyz):
    """Windings gained across every edge, rows then columns; NaN outside the model."""
    known = np.isfinite(xyz).all(2) & (xyz[..., 2] >= START + 2)
    known &= xyz[..., 2] < END - 2
    zyx = torch.from_numpy(np.ascontiguousarray(xyz[known][:, ::-1], "f4"))
    spiral = torch.cat([transform(part) for part in zyx.split(4096)])
    theta, yx = get_theta(spiral[:, 1:])
    angle, radius = np.full((2, *known.shape), np.nan)
    angle[known] = theta.numpy() / (2 * np.pi)
    radius[known] = torch.linalg.norm(yx, dim=1).numpy() / pitch

    def along(r, a):
        turn = np.diff(a, axis=1)
        return abs(stays(np.diff(r, axis=1) - (turn - np.rint(turn))))

    return along(radius, angle), along(radius.T, angle.T).T


def quiet_edges(xyz, maps, markers):
    """Edges the checker can judge that lie at least 160 voxels from every review marker."""
    middle = (xyz[:, :-1] + xyz[:, 1:]) / 2, (xyz[:-1] + xyz[1:]) / 2
    masks = [m > 0 for m in maps]
    if len(markers):
        tree = cKDTree(markers)
        for mask, points in zip(masks, middle):
            mask[mask] = tree.query(points[mask])[0] >= 160
    return masks


def interval(statistic, n):
    """Point estimate and 95% interval over redrawn patches."""
    rng = np.random.default_rng(20260925)
    draws = [
        statistic(np.bincount(rng.integers(n, size=n), minlength=n))
        for _ in range(10000)
    ]
    return [
        round(float(v), 4)
        for v in (statistic(np.ones(n, int)), *np.nanpercentile(draws, [2.5, 97.5]))
    ]


def stratified(value, marked, stratum):
    """Mean marked-minus-unmarked difference, weighted by marked patches per stratum."""
    groups = [(stratum == s) for s in np.unique(stratum)]

    def statistic(weight):
        gaps = []
        for group in groups:
            a, b = weight * (group & marked), weight * (group & ~marked)
            if a.sum() and b.sum():
                gaps.append((a.sum(), a @ value / a.sum() - b @ value / b.sum()))
        return np.average([g for _, g in gaps], weights=[n for n, _ in gaps])

    return statistic


def main():
    areas = {s: satisfied(s) for s in (1, 2)}
    names = sorted(areas[1])
    if len(names) != 597 or names != sorted(areas[2]):
        raise ValueError("unexpected held-back patches")
    grids, chain = patches(names)
    found, sizes, covered, pitch = {}, [], [], []
    for name, xyz, normals, rho in lasagna(grids, "PHerc0332"):
        known = np.isfinite(xyz).all(2)
        covered.append((known & np.isfinite(rho) & np.isfinite(normals).all(2)).sum())
        sizes.append(known.sum())
        for axis in (0, 1):
            step = np.linalg.norm(np.diff(xyz, axis=axis), axis=2)
            pitch.append(step[np.isfinite(step)])
        maps = kept_steps(xyz, normals, rho)
        found[name] = maps, ranked(xyz, maps, CUTOFFS["review"]), np.nanmedian(1 / rho)
    edge, share = np.median(np.concatenate(pitch)), sum(covered) / sum(sizes)
    print(f"median edge {edge:.2f} voxels, {share:.1%} of vertices covered", flush=True)
    if not 19 <= edge <= 21 or share < 0.9:
        raise SystemExit("not applicable: different pitch or missing fields")
    strict = {k: r[1] >= CUTOFFS["strict"] for k, (_, r, _) in found.items()}
    marked = np.array([strict[k].any() for k in names])
    size = np.array([areas[1][k][1] for k in names])
    spacing = np.array([found[k][2] for k in names])
    tercile = [
        np.searchsorted(np.quantile(v, [1 / 3, 2 / 3]), v) for v in (size, spacing)
    ]
    result = {
        "protocol_sha256": digest(HELD),
        "geometry_sha256_chain": chain,
        "median_edge_voxels": round(float(edge), 3),
        "vertices_covered": round(float(share), 4),
        "median_spacing_voxels": round(float(np.median(spacing)), 2),
        "patches": len(names),
        "marked_patches": int(marked.sum()),
        "strict_markers": int(sum(map(np.count_nonzero, strict.values()))),
        "area_cm2": round(float(size.sum()) * 9.596e-4**2, 1),
    }
    for seed in (1, 2):
        model, _ = public_fit("fr20", seed)
        transform, width = fast_transform(model), model.get_dr_per_winding().item()
        hits, base, owner, score, jump = [], [], [], [], []
        with torch.inference_mode():
            for k, name in enumerate(names):
                maps, (xyz, _, edges), _ = found[name]
                turns = turning(transform, width, grids[name])
                quiet = quiet_edges(grids[name], maps, xyz)
                for m, t in zip(maps, turns):
                    seen = (m > 0) & np.isfinite(t)
                    score.append(m[seen])
                    jump.append(t[seen] >= 0.5)
                for axis, i, j in edges[strict[name]]:
                    here = turns[axis][i, j]
                    rest = turns[axis][quiet[axis] & np.isfinite(turns[axis])]
                    if np.isfinite(here) and len(rest):
                        hits.append(here >= 0.5)
                        base.append((rest >= 0.5).mean())
                        owner.append(k)
        hits, base, owner = map(np.array, (hits, base, owner))
        score, jump = np.concatenate(score), np.concatenate(jump)
        value = np.array([areas[seed][k][0] / areas[seed][k][1] for k in names])
        place = np.digitize(score, BINS) - 1

        def excess(weight, hits=hits, base=base, owner=owner):
            return np.average(hits - base, weights=weight[owner] + 1e-12)

        result[f"seed_{seed}"] = {
            "test_a_satisfied_share_gap": interval(
                stratified(value, marked, tercile[0] * 3 + tercile[1]), len(names)
            ),
            "satisfied_share_marked_unmarked": [
                round(float(value[m].mean()), 4) for m in (marked, ~marked)
            ],
            "test_b_excess": interval(excess, len(names)),
            "markers_judged": len(hits),
            "markers_with_half_a_winding": round(float(hits.mean()), 4),
            "quiet_edges_with_half_a_winding": round(float(base.mean()), 4),
            "by_score": [
                [
                    BINS[b],
                    int((place == b).sum()),
                    round(float(jump[place == b].mean()), 4),
                ]
                for b in range(len(BINS) - 1)
                if (place == b).any()
            ],
        }
        print(seed, json.dumps(result[f"seed_{seed}"]), flush=True)
        del model, transform
    both = [result["seed_1"], result["seed_2"]]
    result["go_on_to_training_patches"] = all(
        r["test_a_satisfied_share_gap"][2] < 0 for r in both
    )
    result["offer_for_pherc0332"] = all(
        r["markers_with_half_a_winding"] >= 0.5 and r["test_b_excess"][1] > 0
        for r in both
    )
    Path("results/held.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: v for k, v in result.items() if "seed" not in k}, indent=1))


if __name__ == "__main__":
    main()
