"""Official Paris4 inputs on the same meshes. The two kinds of evidence are not interchangeable."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bridge import HOME
from bridge import PLAN as BRIDGE
from cuts import read_scores
from piece_data import MANIFEST, SCORES, other_sources
from piece_external import external_names, geometry
from piece_witness import Band
from pieces import endpoints, quad_mask, select
from ray_steps import ray_steps
from sources import digest, fetch, session
from split_mesh import LABELS

PLAN = Path(__file__).with_name("input_checks.json")
PAIRS = HOME / "ray-pairs.npz"


def intervals(points):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    loc = np.arange(0, d[-1], 20)
    xyz = np.column_stack([np.interp(loc, d, v) for v in points.T])
    return np.stack((xyz[:-8:4], xyz[8::4]), axis=1)


def fiber_points(plan):
    base = plan["source"] + "eval_fibers/"
    folder = HOME / "eval_fibers"
    response = session().get(base, timeout=45)
    response.raise_for_status()
    keys = sorted(re.findall(r'href="([^"/]+\.json)"', response.text))
    with ThreadPoolExecutor(4) as pool:
        files = list(pool.map(lambda key: fetch(base + key, folder / key), keys))
    sha = hashlib.sha256(
        "".join(k.name + ":" + digest(k) + "\n" for k in files).encode()
    ).hexdigest()
    if sha != json.loads(PLAN.read_text())["fibers_sha256"]:
        raise ValueError("the evaluation fiber collection has changed")
    pairs = []
    explicit = []
    for path in files:
        doc = json.loads(path.read_text())
        space = doc.get("vc_open_data_coordinate_space")
        if space not in (None, "PHercParis4/20260411134726@L0"):
            raise ValueError("unexpected fiber frame")
        pts = doc["line_points"]
        if len(pts) >= 2:
            pairs.append(intervals(np.asarray(pts, dtype=float) / 4))
            explicit.append(space is not None)
    return (
        np.vstack(pairs),
        np.repeat(np.arange(len(pairs)), list(map(len, pairs))),
        np.array(explicit),
    )


def decisions(target, bad, methods):
    target["supported_intervals"] = int((~bad).sum())
    target["conflicting_intervals"] = int(bad.sum())
    for key, keep in methods.items():
        target[key] = {
            "supported_kept": int(keep[~bad].sum()),
            "conflicting_joined": int(keep[bad].sum()),
        }


def fibers(plan):
    pairs, lines, explicit = fiber_points(plan)
    covered = []
    ids = []
    joined = []
    tree = cKDTree(pairs[:, 0])
    meta = json.loads(MANIFEST.read_text())["patches"]
    with np.load(LABELS) as labels, np.load(SCORES) as scores:
        for key, xyz, base in geometry(external_names(other_sources()), meta):
            p = xyz[base]
            if not p.size:
                continue
            lo, hi = p.min(0) - 4, p.max(0) + 4
            indices = np.array(
                tree.query_ball_point((lo + hi) / 2, (hi - lo).max() / 2, p=np.inf), int
            )
            ends = pairs[indices]
            ix = indices[((ends >= lo) & (ends <= hi)).all((1, 2))]
            if not len(ix):
                continue
            band = Band(np.where(base[..., None], xyz, np.nan))
            uv = band.project(pairs[ix].reshape(-1, 3)).reshape(-1, 2, 2)
            take = np.linalg.norm(uv[:, 0] - uv[:, 1], axis=1) <= 16
            ij = np.minimum(uv[take].astype(int), np.array(base.shape) - 2)
            ok = quad_mask(base)[ij[:, :, 0], ij[:, :, 1]].all(1)
            if not ok.any():
                continue
            covered.extend([key] * int(ok.sum()))
            ids.append(ix[take][ok])
            a, b = ij[ok].transpose(1, 2, 0)
            valid, maps = read_scores(scores, key)
            direct = select(base & valid, endpoints(maps), 12, 12)
            calls = []
            for lab in (direct, labels[key]):
                q = np.where(quad_mask(lab), lab[:-1, :-1], 0)
                left, right = q[tuple(a)], q[tuple(b)]
                calls.append((left != 0) & (left == right))
            joined.append(np.column_stack(calls))
    ix = np.concatenate(ids)
    d, r = np.vstack(joined).T

    def summary(frame):
        keep = frame[lines[ix]]
        return {
            "files": int(frame.sum()),
            "sampled_pairs": int(frame[lines].sum()),
            "source_patches": len(np.unique(np.asarray(covered)[keep])),
            "distinct_fibers": len(np.unique(lines[ix[keep]])),
            "distinct_intervals": len(np.unique(ix[keep])),
            "patch_interval_matches": int(keep.sum()),
            "direct12_kept": int(d[keep].sum()),
            "restore_kept": int(r[keep].sum()),
        }

    return {"explicit": summary(explicit), "all": summary(np.ones_like(explicit))}


def rays(plan):
    with np.load(PAIRS) as data:
        xyz, bad, ours, cut = [data[k] for k in ("xyz", "bad", "ours", "cut")]
    edges = np.stack((xyz[:, :-1], xyz[:, 1:]), axis=2)
    root = "winding_inference/"
    dv = ray_steps(
        edges.reshape(-1, 2, 3),
        HOME / root,
        plan["source"] + root,
        plan["sha256"][root + "manifest.json"],
    ).reshape(-1, 8)
    common = np.isfinite(dv).all(1)
    max_step = dv[common].max(1)
    n = int(np.sum(common & ~bad & ours))
    sorted_good = np.sort(max_step[~bad[common]])
    cutoff = float(sorted_good[n - 1]) if n else -1.0
    result = {
        "sample_sha256": digest(PAIRS),
        "sample_size": len(xyz),
        "sample_conflicts": int(bad.sum()),
        "common": int(common.sum()),
        "matched_max_step": cutoff,
    }
    decisions(
        result,
        bad[common],
        {
            "max_lt_half": max_step < 0.5,
            "sum_lt_half": dv[common].sum(1) < 0.5,
            "matched_max": max_step <= cutoff,
            "direct12": cut[common],
            "restore": ours[common],
        },
    )
    return result


if __name__ == "__main__":
    cfg = json.loads(BRIDGE.read_text())
    measured = {"protocol_sha256": digest(PLAN), "fibers": fibers(cfg)}
    print("Fiber retention:", measured["fibers"])
    measured["rays"] = rays(cfg)
    print("Paired ray controls:", measured["rays"])
    Path("results/pieces-inputs.json").write_text(
        json.dumps(measured, indent=2, allow_nan=False) + "\n"
    )
