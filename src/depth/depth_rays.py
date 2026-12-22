"""Reconstruct half-voxel normal profiles from only the public OneSheet sites."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from requests import RequestException

from pack import PACK, write_json
from pairs import profile
from sources import ROOT, digest, verified_block

HOME = ROOT / "depth"
RAYS = HOME / "rays"
GRID = np.arange(-12, 13, dtype="f4") / 2


def sites():
    return json.loads((PACK / "provenance.json").read_text())["sites"]


def sample_path(s):
    return PACK / s["split"] / "samples" / (s["site"] + ".npz")


def trace(ct, xyz, normal):
    if xyz.min() < 6 or xyz.max() > 121:
        raise ValueError("incomplete trilinear ray support")
    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-5)
    return np.rint(profile(ct, xyz, normal, GRID) * 256).astype("<u2")


def generate(site):
    dest = RAYS / (site["site"] + ".npy")
    if not dest.exists():
        ct = verified_block(site)
        with np.load(sample_path(site)) as f:
            rays = trace(ct, f["xyz"], f["normal"])
        tmp = dest.with_suffix(".tmp.npy")
        np.save(tmp, rays)
        tmp.replace(dest)
    return digest(dest)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--workers", type=int, default=6)
    opts = args.parse_args()
    RAYS.mkdir(parents=True, exist_ok=True)
    rows = sites()
    hashes, errors = {}, []
    with ThreadPoolExecutor(opts.workers) as pool:
        jobs = {pool.submit(generate, r): r["site"] for r in rows}
        for job in as_completed(jobs):
            key = jobs[job]
            try:
                hashes[key] = job.result()
            except RequestException as exc:
                errors.append(key)
                print(key, exc, flush=True)
                continue
            if len(hashes) % 50 == 0:
                print(len(hashes), "of", len(rows), flush=True)
    if errors:
        raise RuntimeError(
            f"{len(errors)} unavailable CT chunks; rerun to resume: {errors}"
        )
    path = RAYS / "hashes.json"
    if path.exists() and hashes != json.loads(path.read_text()):
        raise ValueError("profile cache differs from original run")
    write_json(path, dict(sorted(hashes.items())))
    print(len(hashes), "complete site profiles")


if __name__ == "__main__":
    main()
