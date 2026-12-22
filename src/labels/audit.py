"""Native cross-sections and spot checks against the team's actual CT renders."""

import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from pairs import samples
from sources import ROOT, S3, TRAIN, catalog, chunk, fetch

OUT = ROOT / "review"


def panel(ct, a, b):
    # Reslice in a plane containing both 3D anchors. The center of each green
    # bracket marks one point. No intensities or ink scores are drawn in.
    delta = b - a
    length = np.linalg.norm(delta)
    direction = delta / length
    tangent = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    tangent /= np.linalg.norm(tangent)
    v, u = np.mgrid[-14:14:0.5, -24:24:0.5]
    xyz = (a + b) / 2 + u[..., None] * direction + v[..., None] * tangent
    values = map_coordinates(
        ct, xyz[..., ::-1].transpose(2, 0, 1), order=1, output="f4"
    )
    im = (
        Image.fromarray(np.clip((values - 30) * 1.75, 0, 255).astype("u1"))
        .resize((192, 112))
        .convert("RGB")
    )
    draw = ImageDraw.Draw(im)
    for x in (96 - 2 * length, 96 + 2 * length):
        for sign in (-1, 1):
            draw.line(
                (x, 56 + sign * 5, x, 56 + sign * 15), fill=(21, 255, 185), width=2
            )
    return im


def controls(block, rng):
    # Sample non-matched and duplicate correspondences for comparison.
    patches = list(samples(block))
    for k in rng.permutation(len(patches)):
        i, _, p, _, _, _ = patches[k]
        if not len(p):
            continue
        for j, _, q, _, _, _ in patches:
            if i == j or not len(q):
                continue
            dist, near = cKDTree(q).query(p)
            choices = np.flatnonzero((dist > 1) & (dist < 5))
            if len(choices):
                r = rng.choice(choices)
                return p[r], q[near[r]]
    return None


def render_sites(sites):
    rng = np.random.default_rng(7541)
    record = []
    for obj in TRAIN:
        rows = [r for r in sites if r["scroll"] == obj and r["classes"][1]]
        rng.shuffle(rows)
        chosen = []
        for row in rows:
            with np.load(ROOT / "points" / (row["site"] + ".npz")) as f:
                pairs, y = f["pairs"], f["y"]
                idx = np.flatnonzero(y[pairs].sum(1) == 1)
                rng.shuffle(idx)
                chosen.append((row, idx))
        cases = [
            (r, int(idx[k])) for k in range(25) for r, idx in chosen if k < len(idx)
        ][:25]
        negative = []
        for r in rows:
            pair = controls(r, rng)
            if pair is not None:
                negative.append((r, pair))
                if len(negative) == 5:
                    break
        page = Image.new("RGB", (5 * 196, 6 * 132), "#16191b")
        draw = ImageDraw.Draw(page)
        for pos, (r, which) in enumerate(cases + negative):
            ct = chunk(obj, r["index"])
            if pos < len(cases):
                with np.load(ROOT / "points" / (r["site"] + ".npz")) as f:
                    a, b = f["xyz"][f["pairs"][which]]
            else:
                a, b = which
                which = -1
            col, line = pos % 5 * 196, pos // 5 * 132
            page.paste(panel(ct, a, b), (col, line))
            label = f"{obj} {pos + 1:02}  {np.linalg.norm(a - b):.1f} vx"
            if which == -1:
                label += "   duplicate candidate"
            draw.text((col + 2, line + 113), label, fill="white")
            record.append([obj, pos + 1, r["site"], which, *a, *b])
        page.save(OUT / (obj + ".png"))
    with (OUT / "review.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["scroll", "id", "site", "pair_index", "ax", "ay", "az", "bx", "by", "bz"]
        )
        writer.writerows(record)


def check_render(job):
    r, sid, meta = job
    ct = chunk(r["scroll"], r["index"])
    i = r["segments"].index(sid)
    with np.load(ROOT / "points" / (r["site"] + ".npz")) as f:
        which = f["segment"] == i
        rc, points = f["rc"][which], f["source"][which]
    # The sample lattice sits halfway between output pixels. Average the four
    # adjacent surface-volume pixels and the two central layers at even depth.
    yx = rc.astype(int)
    key, _ = Counter(map(tuple, yx // 128)).most_common(1)[0]
    off = yx - np.array(key) * 128
    inside = ((off >= 0) & (off < 127)).all(1)
    depth = int(meta["canvas_zyx"].split("x")[0])
    suffix = f"/0/0/{key[0]}/{key[1]}"
    url = S3 + meta["surface_volume_s3"] + suffix
    dest = OUT / "render" / (sid + suffix.replace("/", "_"))
    volume = np.memmap(fetch(url, dest), "u1", "r", shape=(depth, 128, 128))
    mid = volume[(depth - 1) // 2 : depth // 2 + 1].mean(0)
    ref = map_coordinates(mid, (off[inside] + 0.5).T, order=1)
    scores = []
    for dx in [0, 7]:
        pred = map_coordinates(ct, points[inside, ::-1].T + dx, order=1, output="f4")
        scores.append(float(np.corrcoef(pred, ref)[0, 1]))
    return {
        "site": r["site"],
        "segment": sid,
        "url": url,
        "n": int(inside.sum()),
        "corr": scores[0],
        "shift_xyz7": scores[1],
    }


def main():
    sites = json.loads((ROOT / "points/sites.json").read_text())
    OUT.mkdir(exist_ok=True)
    render_sites(sites)
    rows = catalog()
    jobs = []
    for obj in TRAIN:
        unseen = set()
        for b in sorted(
            (r for r in sites if r["scroll"] == obj and r["split"] == "train"),
            key=lambda r: -r["classes"][1],
        ):
            with np.load(ROOT / "points" / (b["site"] + ".npz")) as f:
                ids = np.bincount(f["segment"])
            for i in np.argsort(-ids):
                sid = b["segments"][i]
                if ids[i] >= 800 and sid not in unseen and len(unseen) < 4:
                    jobs.append((b, sid, rows[sid]))
                    unseen.add(sid)
            if len(unseen) == 4:
                break
    with ThreadPoolExecutor(4) as pool:
        checked = list(pool.map(check_render, jobs))
    (OUT / "render_check.json").write_text(json.dumps(checked, indent=2) + "\n")
    for row in checked:
        print(
            row["site"],
            row["segment"],
            row["n"],
            round(row["corr"], 3),
            round(row["shift_xyz7"], 3),
        )


if __name__ == "__main__":
    main()
