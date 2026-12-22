"""Recover broken PHerc0332 links with real adjacent-turn distractors, not synthetic noise."""

import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bridge import HOME, features, links
from ray_steps import ray_steps
from sources import digest, fetch

ROOT = HOME / "0332"
PROTOCOL = Path(__file__).with_name("forks_protocol.json")


def candidates(xyz, turns, step=28):
    """Anchor, true successor, and length-matched forward choice one turn away."""
    if len(xyz) <= step:
        return np.empty((0, 3, 3))
    start = np.arange(0, len(xyz) - step, 32)
    near = cKDTree(xyz).query_ball_point(xyz[start], 32, return_sorted=True)
    a = np.repeat(start, list(map(len, near)))
    c = np.concatenate(near)
    gap = np.abs(turns[c] - turns[a])
    ok = (gap >= 0.95) & (gap <= 1.05)
    a, c = a[ok], c[ok]
    u, v = xyz[a + step] - xyz[a], xyz[c] - xyz[a]
    du, dv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    err = np.abs(du - dv)
    ok = (
        (np.minimum(du, dv) >= 6)
        & (du <= 32)
        & (err <= 0.75)
        & (np.einsum("ij,ij->i", u, v) > 0)
    )
    take = np.flatnonzero(ok)
    order = take[np.lexsort((c[take], err[take], a[take]))]
    best = order[np.unique(a[order], return_index=True)[1]]
    choices = xyz[np.column_stack((a[best], a[best] + step, c[best]))]
    vox = np.rint(choices).astype(int)
    valid = np.all((vox.min(1) - 9) // 128 == (vox.max(1) + 9) // 128, axis=1)
    return choices[valid]


def sample_blocks(choices, rng):
    blocks = np.unique(
        np.rint(choices[:, 0]).astype(int) // 128, axis=0, return_inverse=True
    )[1].ravel()
    for k in rng.permutation(np.unique(blocks))[:5]:
        yield choices[rng.permutation(np.flatnonzero(blocks == k))[:4]]


def sample_order(groups, rng):
    forks = np.vstack(groups)
    swap = rng.integers(2, size=len(forks)).astype(bool)
    forks[swap, 1:] = forks[swap, 1:][:, ::-1]
    return forks, swap.astype(int)


def sample(plan):
    root = plan["root"]
    umb = fetch(
        root + "umbilicus/umbilicus.json", ROOT / "umbilicus.json", plan["axis_sha256"]
    )
    data = sorted(json.loads(umb.read_text())["control_points"], key=lambda p: p["z"])
    x, y, z = np.array([[p[k] for k in "xyz"] for p in data]).T
    first, last = plan["seq_range"]

    def line(seq):
        key = plan["lines"].format(seq=seq)
        return fetch(root + key, ROOT / "lines" / Path(key).name)

    with ThreadPoolExecutor(4) as pool:
        files = list(pool.map(line, range(first, last + 1)))
    if (
        hashlib.sha256("".join(map(digest, files)).encode()).hexdigest()
        != plan["line_sha256_chain"]
    ):
        raise ValueError("unexpected PHerc0332 reference lines")
    rng = np.random.default_rng(2212)
    groups, lines = [], []
    for seq, path in enumerate(files, first):
        pts = json.loads(path.read_text())["line_points"]
        xyz = np.array([p["position"] if isinstance(p, dict) else p for p in pts]) / 4
        dx = xyz[:, 0] - np.interp(xyz[:, 2], z, x)
        dy = xyz[:, 1] - np.interp(xyz[:, 2], z, y)
        choices = candidates(xyz, np.unwrap(np.arctan2(dy, dx)) / (2 * np.pi))
        for group in sample_blocks(choices, rng):
            groups.append(group)
            lines.extend([seq] * len(group))
    forks, truth = sample_order(groups, rng)
    return forks, np.array(lines), truth


def store(plan, name):
    url, checksum = plan[name]
    archive = fetch(url, ROOT / Path(url).name, checksum)
    dest = ROOT / (
        "PHerc0332_whole_scroll_ray_store/store_core230"
        if name == "windcon"
        else "store_wsm_core230"
    )
    with tarfile.open(archive) as tar:
        for item in tar:
            if item.isfile() and item.name.startswith(
                str(dest.relative_to(ROOT)) + "/"
            ):
                tar.extract(item, ROOT, filter="data")
    return dest


def main():
    plan = json.loads(PROTOCOL.read_text())
    forks, line, truth = sample(plan)
    n = len(forks)
    xyz = forks.reshape(-1, 3)
    pairs = np.array([[0, 1], [0, 2]]) + 3 * np.arange(n)[:, None, None]
    pairs = pairs.reshape(-1, 2)
    edges = xyz[pairs]
    axis, strength = features(xyz, ROOT / "forks.npz", plan["ct"])
    ct = links(xyz, pairs, axis, strength).reshape(n, 2)
    lengths = np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1).reshape(n, 2)
    scores = {"nearest": lengths, "ct": (~ct).astype(int)}
    for key in ["windcon", "wsm"]:
        scores[key] = ray_steps(edges, store(plan, key)).reshape(n, 2)
    ids = np.arange(n)
    common = np.all(
        [np.isfinite(s).all(1) & (s[:, 0] != s[:, 1]) for s in scores.values()], axis=0
    )
    results = {
        "protocol_sha256": digest(PROTOCOL),
        "queries": n,
        "lines": len(np.unique(line)),
        "blocks": len(np.unique(xyz[::3].astype(int) // 128, axis=0)),
        "median_length_mismatch": float(np.median(abs(lengths[:, 0] - lengths[:, 1]))),
        "false_branch_pass": int(ct[ids, 1 - truth].sum()),
        "true_branch_pass": int(ct[ids, truth].sum()),
        "both_pass": int(ct.all(1).sum()),
        "neither_pass": int((~ct).all(1).sum()),
        "common_decided": int(common.sum()),
    }
    for name, s in scores.items():
        decided = np.isfinite(s).all(1) & (s[:, 0] != s[:, 1])
        good = (s.argmin(1) == truth) & decided
        results[name] = {
            "decided": int(decided.sum()),
            "correct": int(good.sum()),
            "wrong": int((~good & decided).sum()),
            "correct_common": int(good[common].sum()),
        }
    np.savez(ROOT / "scores.npz", truth=truth, line=line, **scores)
    Path("results/forks.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(results)


if __name__ == "__main__":
    main()
