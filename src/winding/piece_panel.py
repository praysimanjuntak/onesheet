"""Mark measured endpoints on matched CT sections, including misses and over-cuts."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from bridge import HOME, PLAN
from cuts import read_scores
from field_panels import DARK, GREEN, LIGHT, MUTED
from piece_data import MANIFEST, SCORES
from piece_external import geometry
from piece_review import CASES, ORDINARY
from pieces import endpoints, quad_mask, select
from sources import S3, digest, session
from split_mesh import LABELS

OUT = Path("results")
SIDE = 320
PITCH = 20
COLORS = ["#8dd9d0", "#d6a3ff", "#ffc35b", "#8dbbff", "#ff9f92"]


def samples(points, scan=None):
    """Stream only blocks intersecting the surface or the corresponding XY plane.

    `scan` is the folder and shape of another public level-2 volume in the same layout.
    """
    folder, shape = scan or (json.loads(PLAN.read_text())["ct"], (18946, 8174, 8174))
    vox = np.rint(points[:, ::-1]).astype(int)
    if not np.all((vox >= 0) & (vox < shape)):
        raise ValueError("outside scan")
    url = S3 + folder
    blocks, keys = np.unique(vox // 128, axis=0, return_inverse=True)
    out = np.empty(len(points), "u1")

    def read(i):
        key = "/".join(map(str, blocks[i]))
        response = session().get(url + key, timeout=(10, 60))
        sel = keys == i
        if response.status_code == 404:  # Masked volumes leave out empty blocks.
            out[sel] = 0
            return
        response.raise_for_status()
        vol = np.frombuffer(response.content, "u1").reshape(128, 128, 128)
        out[sel] = vol[tuple((vox[sel] % 128).T)]

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(read, range(len(blocks))))
    return out


def crossing(xyz, labels, z):
    """XY line segments of the four-corner-valid mesh on exactly one axial slice."""
    keep = quad_mask(labels)
    upper = xyz[:, :, 2] >= z
    close = keep & ~(quad_mask(upper) | quad_mask(~upper))
    i, j = np.nonzero(close)
    a = xyz[i, j]
    b = xyz[i + 1, j]
    c = xyz[i, j + 1]
    d = xyz[i + 1, j + 1]
    for tri in (np.stack((a, b, c), 1), np.stack((b, d, c), 1)):
        nxt = np.roll(tri, -1, axis=1)
        idx, e = np.nonzero((tri[:, :, 2] >= z) != (nxt[:, :, 2] >= z))
        start, end = tri[idx, e], nxt[idx, e]
        t = (z - start[:, 2]) / (end[:, 2] - start[:, 2])
        xy = start[:, :2] + (end[:, :2] - start[:, :2]) * t[:, None]
        yield xy.reshape(-1, 2, 2), labels[i[idx[::2]], j[idx[::2]]]


def section_axes(xyz, a, b):
    """Use the exact A-to-B chord and the local material-facing cross section."""
    points = xyz.reshape(-1, 3)
    chord = points[b] - points[a]
    horizontal = chord / np.linalg.norm(chord)
    across = []
    for index in (a, b):
        r, c = divmod(index, xyz.shape[1])
        for sign in (-1, 1):
            i, j = (r + sign, c) if b - a == 8 else (r, c + sign)
            if (
                0 <= i < xyz.shape[0]
                and 0 <= j < xyz.shape[1]
                and np.isfinite(xyz[i, j]).all()
            ):
                across.append(sign * (xyz[i, j] - points[index]))
    if not across:
        raise ValueError("no transverse tangent at either endpoint")
    normal = np.cross(horizontal, np.mean(across, axis=0))
    if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-6:
        raise ValueError("degenerate transverse tangent")
    vertical = normal / np.linalg.norm(normal)
    return np.stack([horizontal, vertical, np.cross(horizontal, vertical)])


def markers(image, xy):
    draw = ImageDraw.Draw(image)
    for tag, (x, y) in zip(("A", "B"), xy, strict=True):
        draw.circle((x, y), 10, outline=DARK, width=5)
        draw.circle((x, y), 9, outline="white", width=2)
        draw.text(
            (x, y - 24),
            tag,
            anchor="mm",
            font_size=18,
            fill="white",
            stroke_width=3,
            stroke_fill=DARK,
        )


def render(xyz, base, cut, labels, case, oblique):
    a, b = case["a"], case["b"]
    i, j = divmod((a + b) // 2, xyz.shape[1])
    pair = xyz.reshape(-1, 3)[[a, b]]
    axes = section_axes(xyz, a, b) if oblique else np.eye(3)
    centre = pair.mean(0) if oblique else np.rint(xyz[i, j])
    frame = xyz - centre
    if oblique:
        frame = frame @ axes.T
    local = frame.reshape(-1, 3)[[a, b]]
    r, c = np.mgrid[:SIDE, :SIDE]
    u, v = i + (r - SIDE // 2) / PITCH, j + (c - SIDE // 2) / PITCH
    uv = np.stack((u, v))
    surface = np.stack(
        [
            map_coordinates(axis, uv, order=1, cval=np.nan)
            for axis in np.moveaxis(xyz, 2, 0)
        ],
        axis=2,
    )
    valid = np.isfinite(surface).all(2)
    plane = (
        centre
        + (c - SIDE // 2)[..., None] * axes[0]
        + (r - SIDE // 2)[..., None] * axes[1]
    )
    suffix = "-ab" if oblique else ""
    path = HOME / "sections" / f"{case['source']}-{a}{suffix}.npz"
    path.parent.mkdir(exist_ok=True)
    points = np.vstack((surface[valid], plane.reshape(-1, 3)))
    pin = hashlib.sha256(points).hexdigest()
    if path.exists():
        with np.load(path) as cached:
            if cached["pin"] != pin:
                raise ValueError("incompatible sample")
            values = cached["values"]
    else:
        values = samples(points)
        np.savez(path, pin=pin, values=values)
    intensity = np.zeros((SIDE, SIDE), "u1")
    intensity[valid] = values[: valid.sum()]
    gray = values[valid.sum() :].reshape(SIDE, SIDE)

    def photo(a):
        return Image.fromarray(
            np.clip((a.astype(float) - 35) * 2.1, 0, 255).astype("u1")
        ).convert("RGB")

    original = photo(gray)
    img = photo(intensity)
    # The section location on the UV map is not generally a straight line.
    m = np.asarray(img).copy()
    m[valid & (np.abs((surface - centre) @ axes[2]) <= 1.2)] = [252, 190, 101]
    images = [Image.fromarray(m), original]
    for lab in (base, cut, labels):
        canvas = original.resize((SIDE * 3, SIDE * 3))
        draw = ImageDraw.Draw(canvas)
        left, right = lab.ravel()[[a, b]]
        for segs, ids in crossing(frame, lab, 0):
            for line, identity in zip(segs, ids):
                p = ((line + SIDE // 2 + 0.5) * 3).ravel().tolist()
                color = (
                    0
                    if identity == left
                    else 1
                    if identity == right
                    else 2 + int(identity) % 3
                )
                draw.line(p, fill=COLORS[color], width=6)
        images.append(canvas.resize((SIDE, SIDE), Image.Resampling.LANCZOS))
    rows, cols = np.unravel_index([a, b], xyz.shape[:2])
    markers(images[0], np.column_stack((cols - j, rows - i)) * PITCH + SIDE // 2)
    for image in images[1:]:
        markers(image, local[:, :2] + SIDE // 2)
    return images, {
        "xyz": centre.tolist(),
        "axes": axes.tolist(),
        "endpoints_xyz": pair.tolist(),
        "depth_from_plane": local[:, 2].tolist(),
        "direct_ids": cut.ravel()[[a, b]].tolist(),
        "piece_ids": labels.ravel()[[a, b]].tolist(),
        "row": i,
        "column": j,
        "values_sha256": hashlib.sha256(values).hexdigest(),
    }


def panel(source, filename, *, oblique):
    meta = json.loads(MANIFEST.read_text())["patches"]
    cases = json.loads(source.read_text())
    page = Image.new("RGB", (1720, 1516), DARK)
    draw = ImageDraw.Draw(page)

    def label(x, y, text, size, color=LIGHT):
        draw.text((x, y), text, font_size=size, fill=color)

    label(
        30,
        21,
        "OneSheet    /    Ordinary traces: sections through both endpoints"
        if oblique
        else "OneSheet    /    Does the crop stay on one winding?",
        39,
    )
    label(
        31,
        81,
        "PHercParis4     /     A and B lie in the same oblique plane. Amber marks the section on the surface."
        if oblique
        else "PHercParis4     /     A and B are projected onto the same XY slice. Signed depth offsets are in voxels. Amber marks the section.",
        24,
        MUTED,
    )
    for j, title in enumerate(
        [
            "Surface CT",
            "AB · CT only" if oblique else "XY · CT only",
            "AB · Input trace" if oblique else "XY · Input trace",
            "AB · Direct 12" if oblique else "XY · Direct 12",
            "AB · OneSheet" if oblique else "XY · OneSheet",
        ]
    ):
        label(30 + 336 * j, 136, title, 24, GREEN if j == 4 else LIGHT)
    rows = []
    with np.load(SCORES) as scores, np.load(LABELS) as masks:
        for k, (case, title) in enumerate(
            zip(
                cases,
                [
                    "Conflict split · both sides kept",
                    "Miss · conflicting endpoints still joined",
                    "Over-cut · supported endpoints separated",
                ],
                strict=True,
            )
        ):
            name = case["source"]
            _, grid, base = next(geometry([name], meta))
            valid, maps = read_scores(scores, name)
            cut = select(base & valid, endpoints(maps), 12, 12)
            images, coords = render(grid, base, cut, masks[name], case, oblique)
            rows.append(dict(case, **coords))
            top = 185 + 404 * k
            for j, img in enumerate(images):
                page.paste(img, (30 + 336 * j, top))
            label(31, top + 331, title, 25, GREEN if not k else "#ffad82")
            depth = coords["depth_from_plane"]
            where = (
                f"R{coords['row']} C{coords['column']}"
                if oblique
                else f"z {int(coords['xyz'][2])},  A {depth[0]:+.1f}   B {depth[1]:+.1f}"
            )
            label(600, top + 332, f"{name}    /    {where}", 20, MUTED)
            label(
                31,
                top + 365,
                f"Direct IDs {coords['direct_ids']}    /    OneSheet IDs {coords['piece_ids']}    /    Eligible intervals in group: {case['eligible_in_group']:,}",
                18,
                MUTED,
            )
    label(
        31,
        1398,
        "ID 0 means removed. Equal positive IDs stay connected, even if a gap is visible. Mint = A's piece, violet = B's when different. Width: 3.07 mm.",
        22,
    )
    label(
        31,
        1436,
        "One seeded example per outcome, not a frequency sample. The result refers to the marked 8-step interval before screening, not the whole frame.",
        21,
        MUTED,
    )
    label(
        31,
        1473,
        "Vesuvius Challenge · EduceLab-Scrolls · 20260411134726, level 2, 9.6 microns. Native CT, no ink model. A marked circle indicates a location, not a new label.",
        18,
        MUTED,
    )
    page.save(OUT / f"{filename}.png")
    (OUT / f"{filename}.json").write_text(
        json.dumps({"case_list_sha256": digest(source), "sections": rows}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    panel(CASES, "pieces-ct", oblique=False)
    panel(ORDINARY, "pieces-ordinary", oblique=True)
