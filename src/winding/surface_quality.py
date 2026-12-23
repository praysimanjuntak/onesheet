"""How much of a fit's surface lies on papyrus, and how rough it is. No labels, CPU only.

On papyrus: the CT at a surface vertex (level 3, 19.2 microns) is above Otsu's threshold between air and papyrus,
taken inside the scroll on every 50th slice. Rough: RMS distance of a vertex, along the normal, from the surface
smoothed over about 40 voxels. Both weigh by area, over every winding inside the slice range. Runs beside windcon
(github.com/praysimanjuntak/windcon), whose chunk cache it uses. `meshes` are folders of w<NNN> tifxyz windings.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage

VOLUME = (
    "https://s3.us-east-1.amazonaws.com/vesuvius-challenge-open-data/PHercParis4/volumes/"
    "20260411134726-2.400um-0.2m-78keV-masked.zarr/3"
)
SMOOTH = 40  # voxels of 9.6 microns


def otsu(values):
    share = np.bincount(values, minlength=256) / len(values)
    below, mean = np.cumsum(share), np.cumsum(share * np.arange(256))
    between = (mean[-1] * below - mean) ** 2 / np.maximum(below * (1 - below), 1e-12)
    return float(np.argmax(between[:-1])) + 0.5


def winding(folder, z0, z1, block, first, threshold):
    """Area seen, area on papyrus, area judged for roughness, and its summed squared distance."""
    grid = [tifffile.imread(folder / f"{c}.tif") for c in "zyx"]
    grid = np.stack(grid, -1).astype("f8")
    ok = (grid >= 0).all(-1) & (grid[..., 0] >= z0) & (grid[..., 0] < z1)
    if ok.sum() < 200:
        return None
    across, down = np.gradient(np.where(ok[..., None], grid, np.nan), axis=(1, 0))
    normal = np.cross(across, down)
    area = np.linalg.norm(normal, axis=-1)
    normal /= np.maximum(area, 1e-9)[..., None]
    size = round(SMOOTH / float(np.nanmedian(np.linalg.norm(across, axis=-1)))) | 1
    size = max(3, size)
    good = ok & np.isfinite(area)
    weight = ndimage.uniform_filter(good.astype("f8"), size)
    smooth = [
        ndimage.uniform_filter(np.where(good, grid[..., k], 0.0), size)
        for k in range(3)
    ]
    smooth = np.stack(smooth, -1) / np.maximum(weight, 1e-9)[..., None]
    whole = good & (weight > 0.999)
    rough = ((grid - smooth) * np.nan_to_num(normal)).sum(-1)[whole]
    at = grid[good] / 2 - (first, 0, 0)
    ct = ndimage.map_coordinates(
        block, at.T, order=1, output=np.float32, mode="nearest"
    )
    part, inside = area[good], ct > 0  # the masked scan is zero outside the scroll
    return (
        float(part[inside].sum()),
        float(part[inside & (ct > threshold)].sum()),
        float(area[whole].sum()),
        float((area[whole] * rough**2).sum()),
    )


def main(windcon, z0, z1, meshes, out):
    sys.path.insert(0, str(windcon / "src"))
    from windcon.zarr_io import ZarrArray

    volume, first = ZarrArray(VOLUME), z0 // 2
    block = volume.read(((first, z1 // 2 + 2), *((0, n) for n in volume.shape[1:])))
    scroll = block[::25][block[::25] > 0]
    threshold = otsu(scroll)
    result = {
        "threshold": threshold,
        "papyrus_share_of_volume": float((scroll > threshold).mean()),
        "fits": {},
    }
    for folder in meshes:
        rows = (
            winding(d, z0, z1, block, first, threshold)
            for d in sorted(folder.glob("w[0-9][0-9][0-9]"))
        )
        seen, on, judged, square = np.sum([r for r in rows if r], axis=0)
        result["fits"][str(folder)] = {
            "on_papyrus": on / seen,
            "roughness_voxels": float(np.sqrt(square / judged)),
            "area_cm2": seen * 9.6e-4**2,
        }
        print(folder, result["fits"][str(folder)], flush=True)
    out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("windcon", type=Path)
    cli.add_argument("z", type=int, nargs=2)
    cli.add_argument("out", type=Path)
    cli.add_argument("meshes", type=Path, nargs="+")
    a = cli.parse_args()
    main(a.windcon, *a.z, a.meshes, a.out)
