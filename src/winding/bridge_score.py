"""Evaluate CT-only link decisions against the team's same/adjacent point collections."""

import json
from pathlib import Path

import numpy as np

from bridge import HOME, PLAN, features, inside, links
from ray_steps import ray_steps
from sources import digest, fetch


def references(plan):
    xyz, pairs, positive, region = [], [], [], []
    for kind in ("same", "relative"):
        key = kind + "_windings.json"
        path = fetch(plan["source"] + key, HOME / key, plan["sha256"][key])
        doc = json.loads(path.read_text())
        for c in doc["collections"].values():
            pts = [
                pt
                for _, pt in sorted(c["points"].items(), key=lambda item: int(item[0]))
            ]
            if len(pts) < 2:
                continue
            if kind == "same":
                ij = np.column_stack((np.arange(len(pts) - 1), np.arange(1, len(pts))))
            else:
                wind = np.array([pt["wind_a"] for pt in pts])
                i, j = np.triu_indices(len(pts), 1)
                ij = np.column_stack((i, j))[np.abs(wind[i] - wind[j]) == 1]
            zs = [pt["p"][2] for pt in pts]
            region.extend(
                [1 if min(zs) >= 12128 else -1 if max(zs) < 11872 else 0] * len(ij)
            )
            positive.extend([kind == "same"] * len(ij))
            pairs.append(ij + len(xyz))
            xyz.extend(pt["p"] for pt in pts)
    return np.asarray(xyz), np.vstack(pairs), np.array(positive), np.array(region)


def summary(blocks, ct, rays):
    available = np.isfinite(rays)
    index = np.unique(blocks[available], axis=0, return_inverse=True)[1].ravel()
    accepted = rays[available] < 0.5
    ours = ct[available]
    result = {
        "total": len(ct),
        "ct_join": int(ct.sum()),
        "blocks": len(np.unique(blocks, axis=0)),
        "supported": len(ours),
        "ct_common": int(ours.sum()),
        "ray_common": int(accepted.sum()),
    }
    if len(ours):
        counts = np.bincount(index)
        delta = np.bincount(index, weights=ours.astype(int) - accepted)
        rng = np.random.default_rng(2212)
        sample = rng.integers(len(counts), size=(2000, len(counts)))
        diff = delta[sample].sum(1) / counts[sample].sum(1)
        result["common_blocks"] = len(counts)
        result["ct_minus_ray_pp_95"] = (
            np.percentile(diff * 100, [2.5, 97.5]).round(3).tolist()
        )
    return result


def main():
    plan = json.loads(PLAN.read_text())
    xyz, pairs, same, region = references(plan)
    edges = xyz[pairs]
    delta = edges[:, 1] - edges[:, 0]
    d, ok = np.linalg.norm(delta, axis=1), inside(delta)
    blocks = (edges.mean(1) // 512).astype(int)
    checksum = "2cf43e37e72c0539b866526c46cc5fa34b067db525c6d55cae5850578a80dbd5"
    axis, strength = features(xyz, HOME / "paris.npz", checksum=checksum)
    ct = links(xyz, pairs, axis, strength)
    field = "winding_inference/"
    rays = ray_steps(
        edges,
        HOME / field,
        plan["source"] + field,
        plan["sha256"][field + "manifest.json"],
    )
    result = {"protocol_sha256": digest(PLAN), "cutouts_sha256": checksum}
    for kind, mask in (("same", same), ("adjacent", ~same)):
        result[kind] = {}
        for label, use in {
            "all": np.ones(len(edges), bool),
            "eligible": ok,
            "tight": ok & (d < 15),
            "matched": (d >= 18) & (d <= 21),
            "low": ok & (region == -1),
            "high": ok & (region == 1),
        }.items():
            sel = mask & use
            result[kind][label] = summary(blocks[sel], ct[sel], rays[sel])
            result[kind][label]["distance_only"] = int(ok[sel].sum())
        print(kind, result[kind]["eligible"])
    np.savez(
        HOME / "paris_scores.npz",
        pairs=pairs,
        same=same,
        ct_join=ct,
        proxy=rays,
        region=region,
    )
    Path("results/bridge.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
