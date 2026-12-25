"""How often do two points of a grown patch lie on different sheets, by PHerc0332's published FR20 fits?"""

import sys
from pathlib import Path

import numpy as np
import torch
from sample_spiral import get_theta_and_radii

from fast_spiral import fast_transform
from fit_judge import judge
from spiral_slice import public_fit


class Published:
    def __init__(self, seed, z0, z1):
        model, _ = public_fit("fr20", seed)
        self.map, self.z = fast_transform(model), (z0, z1)
        self.pitch = model.get_dr_per_winding().detach()

    def winding(self, zyx):
        """The fit's winding number (whole on its sheets) and angle at scan points."""
        numbers, angles = [], []
        with torch.inference_mode():
            for part in torch.from_numpy(np.ascontiguousarray(zyx, "f4")).split(4096):
                angle, _, radius = get_theta_and_radii(
                    self.map(part)[:, 1:], self.pitch
                )
                numbers.append((radius / self.pitch).numpy())
                angles.append(angle.numpy())
        return np.concatenate(numbers), np.concatenate(angles)


def interval(rows, column):
    weight, wrong = (np.array([r[k] for r in rows]) for k in (1, column))
    pick = np.random.default_rng(2212).integers(len(rows), size=(4000, len(rows)))
    draws = (weight * wrong)[pick].sum(1) / weight[pick].sum(1)
    return [
        float(np.average(wrong, weights=weight)),
        *np.percentile(draws, [2.5, 97.5]).tolist(),
    ]


def main(z0, z1, *folders):
    for seed in (1, 2):
        fit = Published(seed, int(z0), int(z1))
        for folder in map(Path, folders):
            rows = judge(fit, folder, np.random.default_rng(2212))
            for column, measure in ((2, "rounded"), (3, "apart")):
                share, low, high = interval(rows, column)
                print(
                    f"  seed {seed} {folder} {measure}: {share:.1%} ({low:.1%} to {high:.1%})",
                    flush=True,
                )


if __name__ == "__main__":
    main(*sys.argv[1:])
