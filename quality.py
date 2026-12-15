"""Check if a material/air transition survives neighboring CT slices.

This secondary quality flag does not change the prespecified model experiment.
"""

import csv
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from audit import OUT, panel
from pairs import profile
from sources import ROOT, TRAIN, chunk


def confidence(ct, a, b):
    """Count parallel rays consistent with two visible faces, not ink identity."""
    d = b - a
    gap = np.linalg.norm(d, axis=1)
    normal = d / gap[:, None]
    u = np.cross(normal, np.eye(3, dtype="f4")[np.argmin(abs(normal), axis=1)])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(normal, u)
    # Profiles extend two voxels beyond the proposed surface on each end.
    # One air gap and one material band, with continuity along sheet tangents.
    votes = np.zeros(len(d), "u1")
    for tangent in [0, 3 * u, -3 * u, 3 * v, -3 * v, 5 * u, -5 * u, 5 * v, -5 * v]:
        y = profile(ct, a - 2 * normal + tangent, d + 4 * normal, np.linspace(0, 1, 37))
        y = gaussian_filter1d(y, 1.5, axis=1)
        first = y[:, 6:16].max(1)
        air = y[:, 17:32].min(1)
        second = y[:, 32:].max(1)
        high = y > ((air + first) * 0.5)[:, None]
        drops = (high[:, 4:31] & ~high[:, 5:32]).sum(1)
        votes += (
            (first >= 92)
            & (second >= 85)
            & (air <= 72)
            & (first - air >= 48)
            & (second - air >= 35)
            & (drops == 1)
        )
    return votes, (votes >= 7) & (gap <= 16)


def main():
    sites = json.loads((ROOT / "points/sites.json").read_text())
    with (OUT / "review.csv").open() as f:
        seen = {r["site"] for r in csv.DictReader(f)}
    rng = np.random.default_rng(982)
    candidates = {o: {True: [], False: []} for o in TRAIN}
    records = []
    for r in sites:
        key = r["site"]
        if not sum(r["classes"]):
            continue
        with np.load(ROOT / "points" / (key + ".npz")) as data:
            ij = data["pairs"]
            a, b = data["xyz"][ij].transpose(1, 0, 2)
            discordant = data["y"][ij].sum(1) == 1
        votes, keep = confidence(chunk(r["scroll"], r["index"]), a, b)
        for j in range(len(ij)):
            records.append(
                (key, j, *ij[j], int(votes[j]), int(keep[j]), int(discordant[j]))
            )
        if key not in seen:
            for good in (True, False):
                sel = np.flatnonzero(keep == good)
                if len(sel):
                    j = int(rng.choice(sel))
                    candidates[r["scroll"]][good].append((r, j, a[j], b[j], int(good)))
    with (OUT / "confidence.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["site", "pair_index", "a_id", "b_id", "votes", "stable", "discordant"]
        )
        writer.writerows(records)
    print(
        "total, stable, stable discordant:",
        len(records),
        sum(r[5] for r in records),
        sum(r[5] * r[6] for r in records),
    )
    # Draw matched numbers per object, at most one pair per site per stratum.
    # Keep the strata key out of the image and the blinded visual readout.
    chosen = []
    for obj in TRAIN:
        groups = candidates[obj]
        count = min(18, len(groups[True]), len(groups[False]))
        print(
            obj,
            "sites available stable/other",
            len(groups[True]),
            len(groups[False]),
            "sampled per class",
            count,
        )
        for group in groups.values():
            rng.shuffle(group)
            chosen.extend(group[:count])
    rng.shuffle(chosen)
    table = []
    for start in range(0, len(chosen), 30):
        page = Image.new("RGB", (5 * 196, 6 * 132), "#16191b")
        pen = ImageDraw.Draw(page)
        for pos, (r, j, a, b, good) in enumerate(chosen[start : start + 30]):
            num = pos + start + 1
            col, line = pos % 5 * 196, pos // 5 * 132
            ct = chunk(r["scroll"], r["index"])
            page.paste(panel(ct, a, b), (col, line))
            pen.text((col + 3, line + 114), f"{num:03d}", fill="white")
            table.append([num, r["site"], j, good])
        page.save(OUT / f"blind{start // 30}.png")
    with (OUT / "blind.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "site", "pair_index", "stable"])
        writer.writerows(table)


if __name__ == "__main__":
    main()
