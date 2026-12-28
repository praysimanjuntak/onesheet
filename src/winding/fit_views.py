"""One place of a PHercParis4 spiral fit, for track_picture.py and side_picture.py: its sheets in a slice, the CT on
one surface, and that surface cut in the slice.

Runs on the CPU in the environment of Villa's spiral-fitting (5a4388f), beside windcon
(github.com/praysimanjuntak/windcon) and its experiment folder. The place is the densest group of held-out human
arcs in the slice; the surface is the winding nearest to the middle of the longest arc there, or with --through the
surface of the fit that passes through it.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

VOLUME = (
    "https://s3.us-east-1.amazonaws.com/vesuvius-challenge-open-data/PHercParis4/volumes/"
    "20260411134726-2.400um-0.2m-78keV-masked.zarr/2"
)
SIZE, LENGTH, TURN = 400, 3000, 2 * np.pi  # voxels, voxels, radians
STEP = 20000
DEPTH = 90  # voxels to each side in the cut along the surface


class Fit:
    def __init__(self, villa, checkpoint, umbilicus):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        sys.path.insert(0, str(villa / "spiral-fitting"))
        import flatten_spiral_checkpoint as flatten
        import torch
        from checkpoint_io import load_checkpoint_cpu
        from sample_spiral import get_theta_and_radii

        saved = load_checkpoint_cpu(str(checkpoint))
        config = flatten._checkpoint_config(saved)
        model = flatten._build_model(saved, config, umbilicus, torch.device("cpu"))
        self.torch, self.polar = torch, get_theta_and_radii
        self.map = model.get_slice_to_spiral_transform()
        self.pitch = model.get_dr_per_winding().detach()
        self.z = int(saved["z_begin"]), int(saved["z_end"])

    def winding(self, zyx):
        """The fit's winding number (whole on its sheets) and angle at scan points."""
        numbers, angles = [], []
        with self.torch.inference_mode():
            for i in range(0, len(zyx), STEP):
                points = self.torch.tensor(zyx[i : i + STEP], dtype=self.torch.float32)
                angle, _, radius = self.polar(self.map(points)[:, 1:], self.pitch)
                numbers.append((radius / self.pitch).numpy())
                angles.append(angle.numpy())
        return np.concatenate(numbers), np.concatenate(angles)

    def surface(self, number, z, angle):
        """Scan points z y x of one winding at the fit's own height and angle."""
        z, angle = np.broadcast_arrays(z, angle)
        radius = (number + angle / TURN) * float(self.pitch)
        flat = np.stack([z, radius * np.sin(angle), radius * np.cos(angle)], -1)
        flat = self.torch.from_numpy(flat.reshape(-1, 3).astype("f4"))
        with self.torch.inference_mode():
            parts = [
                self.map.inv(flat[i : i + STEP]) for i in range(0, len(flat), STEP)
            ]
        return self.torch.cat(parts).numpy().reshape(*z.shape, 3)


def fetch(volume, points):
    """The chunks the points need, many at a time."""
    near = np.floor(points.reshape(-1, 3)).astype(int)
    chunks = np.concatenate([near - 1, near + 2]) // np.array(volume.chunks)
    with ThreadPoolExecutor(48) as pool:
        list(pool.map(volume._fetch, map(tuple, np.unique(chunks, axis=0).tolist())))


def sample(volume, points):
    fetch(volume, points)
    out = np.zeros(points.shape[:2], "f4")
    for i in range(0, len(points), 128):
        for j in range(0, points.shape[1], 128):
            tile = points[i : i + 128, j : j + 128]
            flat = tile.reshape(-1, 3)
            low, high = (
                np.floor(flat.min(0)).astype(int) - 1,
                np.floor(flat.max(0)).astype(int) + 3,
            )
            block = volume.read(
                tuple((int(a), int(b)) for a, b in zip(low, high, strict=True))
            )
            out[i : i + 128, j : j + 128] = ndimage.map_coordinates(
                block, (flat - low).T, order=1, mode="nearest", output=np.float32
            ).reshape(tile.shape[:2])
    return out


def densest(points):
    """Corner of the square holding the most points, centred on what it holds."""
    x = np.arange(points[:, 0].min() - SIZE, points[:, 0].max(), 20)
    y = np.arange(points[:, 1].min() - SIZE, points[:, 1].max(), 20)
    corners = np.stack(np.meshgrid(x, y), -1).reshape(-1, 2)
    held = np.array(
        [((points >= c) & (points < c + SIZE)).all(1).sum() for c in corners]
    )
    corner = corners[held == held.max()].mean(0)
    inside = points[((points >= corner) & (points < corner + SIZE)).all(1)]
    return (inside.mean(0) - SIZE / 2).astype(int)


def main(windcon, villa, root, run, z, out, through=False, length=LENGTH):
    sys.path.insert(0, str(windcon / "src"))
    from windcon.zarr_io import ZarrArray

    fit = Fit(
        villa,
        root / "runs" / run / "checkpoint_fitted.ckpt",
        root / "data/PHercParis4/umbilicus.json",
    )
    held = json.loads((root / "pcls/heldout_same.json").read_text())["collections"]
    arcs = {
        c["name"]: np.array([p["p"] for p in c["points"].values()])
        for c in held.values()
    }
    arcs = {k: a for k, a in arcs.items() if round(a[0, 2]) == z}
    data = {}
    for name, xyz in arcs.items():
        number, angle = fit.winding(xyz[:, [2, 1, 0]])
        # Across angle zero the same sheet goes on under the next number.
        number = number + np.r_[0, np.cumsum(np.round(np.diff(angle) / TURN))]
        data["off_" + name], data["arc_" + name] = number - np.median(number), xyz

    volume = ZarrArray(VOLUME)
    x0, y0 = densest(np.concatenate([a[:, :2] for a in arcs.values()]))
    y, x = np.mgrid[y0 : y0 + SIZE : 0.5, x0 : x0 + SIZE : 0.5]
    number, _ = fit.winding(np.stack([np.full(x.size, z), y.ravel(), x.ravel()], 1))
    data[f"q_{z}"] = number.reshape(x.shape).astype("f4")
    data[f"box_{z}"] = np.array([x0, x0 + SIZE, y0, y0 + SIZE])
    data[f"ct_{z}"] = volume.read(((z, z + 1), (y0, y0 + SIZE), (x0, x0 + SIZE)))[0]

    corner = np.array([x0, y0])
    here = [
        a
        for a in arcs.values()
        if ((a[:, :2] >= corner) & (a[:, :2] < corner + SIZE)).all(1).mean() > 0.5
    ]
    longest = max(here, key=len)
    number, angle = fit.winding(longest[len(longest) // 2][None, [2, 1, 0]])
    number = float(number[0]) if through else round(number[0])
    data["part"] = np.array(number % 1)
    fine = angle[0] + np.linspace(-np.pi, np.pi, 4097)
    line = fit.surface(number, np.float64(z), fine[None])[0]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    half = int(min(length / 2, along[2048], along[-1] - along[2048]))  # one turn at most
    angle = np.interp(np.arange(-half, half), along - along[2048], fine)
    rows = np.arange(fit.z[0] + 50, fit.z[1] - 50, dtype="f8")
    points = np.concatenate(
        [
            fit.surface(number, rows[i : i + 64, None], angle[None])
            for i in range(0, len(rows), 64)
        ]
    )
    normal = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1), 1e-9)[..., None]
    layers = [sample(volume, points + k * normal) for k in (-1, 0, 1)]
    data[f"surface_{z}"] = np.mean(layers, 0).astype("f4")

    # The same surface cut in the slice: along it to the right, across it up and down.
    row = int(np.abs(np.median(points[..., 0], 1) - z).argmin())
    across = ndimage.gaussian_filter1d(normal[row], 25, axis=0) * [0, 1, 1]
    across /= np.maximum(np.linalg.norm(across, axis=1), 1e-9)[:, None]
    steps = np.arange(-DEPTH, DEPTH + 0.5, 0.5)[:, None, None]
    data[f"cut_{z}"] = sample(volume, points[row] + steps * across)
    data[f"row_{z}"], data[f"line_{z}"] = np.array(row), points[row].astype("f4")
    np.savez_compressed(out, **data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("windcon", type=Path)
    cli.add_argument("villa", type=Path)
    cli.add_argument("root", type=Path, help="holds runs, data and pcls")
    cli.add_argument("run")
    cli.add_argument("z", type=int)
    cli.add_argument("out", type=Path)
    cli.add_argument("--through", action="store_true", help="pass through the marked points")
    cli.add_argument("--length", type=int, default=LENGTH, help="voxels along the surface")
    main(**vars(cli.parse_args()))
