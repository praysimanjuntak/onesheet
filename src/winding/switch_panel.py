"""CT sections through jumps we found, missed and marked by mistake.

The examples are drawn with SwitchBench's own seed from its 162 added meshes, so nobody picked them.
"""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from bridge import HOME
from field_panels import DARK, GREEN, LIGHT, MUTED
from piece_panel import samples
from slip import facing, kept_steps
from slip_field import lasagna
from slip_panel import BAD
from slip_score import load

OUT = Path("results")
SEED = 20260925
WIDE, HIGH = 300, 120
AROUND = 6
BEFORE, AFTER = "#8dd9d0", "#ffc35b"
KINDS = {
    "abrupt found": ("Abrupt jump, found", GREEN),
    "gradual found": ("Gradual jump, found", GREEN),
    "missed": ("Jump missed", BAD),
    "false alarm": ("Counted as a false alarm", BAD),
}


def draw_cases(bench, markers, strata):
    """Three random cases of each kind as (patch, axis, before, after, marker)."""
    from tools.switchbench_kit.scoring import CONFIRMED, cap_selection, near

    counted = cap_selection(bench, 3, SEED)
    added = {
        e["patch"]
        for t in ("events", "negatives")
        for e in bench.raw[t]
        if e["subset"] == "new" and e["status"] == "confirmed"
    }
    found = {k: [] for k in KINDS}
    for name in sorted(added):
        xyz = np.array(markers[name]).reshape(-1, 3)
        points = bench.geometry[name]
        events = bench.events[name]
        for e in events:
            if e.status != CONFIRMED or e.index not in counted:
                continue
            raw = bench.raw["events"][e.index]
            hit = xyz[near(e.points, xyz, bench.mm)] if len(xyz) else xyz
            # Two of the 156 counted switches carry no abrupt or gradual label.
            kind = strata.get(name + "|" + ",".join(map(str, raw["xyz"])))
            if len(hit) and not kind:
                continue
            goal = hit[0] if len(hit) else np.array(raw["xyz"])
            step = min(
                raw["transitions"],
                key=lambda m: np.linalg.norm(
                    (points[tuple(m["rc_a"])] + points[tuple(m["rc_b"])]) / 2 - goal
                ),
            )
            found[f"{kind} found" if len(hit) else "missed"].append(
                (name, step["axis"], step["rc_a"], step["rc_b"], hit[:1].tolist())
            )
        close = [e.points for e in events]
        for run in bench.negatives[name]:
            if run.status != CONFIRMED or not len(xyz):
                continue
            wrong = near(run.verts, xyz, bench.mm)
            if close:
                wrong &= ~near(np.concatenate(close), xyz, bench.mm)
            found["false alarm"] += [
                (name, None, None, None, [p.tolist()]) for p in xyz[wrong]
            ]
    rng = np.random.default_rng(SEED)
    # A marker near two clean runs is two false alarms in the score but one place.
    return {k: [v[i] for i in rng.permutation(len(v))[:3]] for k, v in found.items()}, {
        k: len({str(c) for c in v}) for k, v in found.items()
    }


def locate(points, maps, marker):
    """The marked edge as an axis and its two vertices."""
    best = None
    for axis, score in enumerate(maps):
        i, j = np.indices(score.shape)
        middle = (points[i, j] + points[i + axis, j + 1 - axis]) / 2
        gap = np.linalg.norm(middle - marker, axis=2)
        gap[~np.isfinite(gap)] = np.inf
        r, c = np.unravel_index(gap.argmin(), gap.shape)
        if best is None or gap[r, c] < best[0]:
            best = gap[r, c], ("row", "col")[axis], (r, c), (r + axis, c + 1 - axis)
    return best[1:]


def section(points, axis, before, after, marker, scan=None):
    """A straight CT cut along the mesh across the jump, and the mesh line on it."""
    k = 1 if axis == "row" else 0
    line = np.take(points, before[1 - k], axis=1 - k)
    a, b = sorted((before[k], after[k]))
    lo, hi = max(a - AROUND, 0), min(b + AROUND + 1, len(line))
    path, index = line[lo:hi], np.arange(lo, hi)
    keep = np.isfinite(path).all(1)
    path, index = path[keep], index[keep]
    along = path[-1] - path[0]
    along /= np.linalg.norm(along)
    up = np.take(facing(points), before[1 - k], axis=1 - k)[lo:hi]
    up = np.nanmean(up / np.linalg.norm(up, axis=1, keepdims=True), axis=0)
    up -= up @ along * along
    up /= np.linalg.norm(up)
    centre = (line[a] + line[b]) / 2
    w, u = np.mgrid[:HIGH, :WIDE]
    plane = centre + (u - WIDE / 2)[..., None] * along + (HIGH / 2 - w)[..., None] * up
    picture = samples(plane.reshape(-1, 3), scan).reshape(HIGH, WIDE)

    def project(p):
        d = np.atleast_2d(p) - centre
        return np.column_stack((WIDE / 2 + d @ along, HIGH / 2 - d @ up))

    return picture, project(path), index, (a, b), project(marker) if marker else None


def panel(cut, kind, scale):
    picture, line, index, (a, b), ring = cut
    low, high = np.percentile(picture[picture > 0], [1, 99.5])
    grey = np.clip((picture.astype(float) - low) / (high - low), 0, 1) * 255
    image = Image.fromarray(grey.astype("u1")).resize(
        (round(WIDE * scale), round(HIGH * scale)), Image.Resampling.BICUBIC
    ).convert("RGB")  # fmt: skip
    pen = ImageDraw.Draw(image)
    line = line * scale
    real = kind != "false alarm"
    for (p, i), (q, j) in zip(zip(line, index), zip(line[1:], index[1:])):
        jump = real and i >= a and j <= b
        color = "white" if jump else BEFORE if j <= a or not real else AFTER
        pen.line([*p, *q], fill=color, width=3)
    for p, i in zip(line, index):
        color = BEFORE if i <= a or not real else AFTER
        pen.circle(tuple(p), 4, fill=color, outline=DARK)
    if ring is not None:
        pen.circle(tuple(ring[0] * scale), 17, outline=GREEN if real else BAD, width=4)
    return image


def main():
    bench, _, _ = load()
    markers = json.loads((HOME / "switch/trust-strict.json").read_text())
    strata = json.loads(
        (
            HOME / "switch/results/switchbench_natural_v1_leaderboard/strata_sf.json"
        ).read_text()
    )
    cases, total = draw_cases(bench, markers, strata)
    names = {c[0] for v in cases.values() for c in v}
    # All meshes, because the fields are cached for the whole set.
    maps = {
        name: kept_steps(points, normals, density)
        for name, points, normals, density in lasagna(bench.geometry)
        if name in names
    }
    cuts = {}
    for kind, drawn in cases.items():
        for name, axis, before, after, marker in drawn:
            points = bench.geometry[name]
            if axis is None:
                axis, before, after = locate(points, maps[name], np.array(marker[0]))
            print(kind, name, axis, before, after, flush=True)
            cuts.setdefault(kind, []).append(
                section(points, axis, before, after, marker)
            )
    note = "9.6 micron CT cut straight across the jump. Blue: mesh before. Orange: mesh after. Ring: our marker."
    for file, columns, rows, scale in (
        ("switches", 2, 1, 2),
        ("switches-all", 3, 3, 1.35),
    ):
        w, h = round(WIDE * scale), round(HIGH * scale)
        grid = len(KINDS) // 2 if columns == 2 else len(KINDS)
        image = Image.new("RGB", (30 + columns * (w + 20), 84 + grid * (h + 50)), DARK)
        pen = ImageDraw.Draw(image)
        pen.text((24, 16), note, fill=LIGHT, font_size=21)
        pen.text((24, 46), "PHercParis4, drawn at random with SwitchBench's own seed. Answer key: Colin Mark Robinson. CT: Vesuvius Challenge.", fill=MUTED, font_size=17)  # fmt: skip
        for i, (kind, (label, color)) in enumerate(KINDS.items()):
            for j, cut in enumerate(cuts[kind][:rows]):
                column, row = (i % 2, i // 2) if columns == 2 else (j, i)
                x, y = 24 + column * (w + 20), 84 + row * (h + 50)
                if j == 0:
                    pen.text(
                        (x, y),
                        f"{label} ({total[kind]} like this)",
                        fill=color,
                        font_size=20,
                    )
                image.paste(panel(cut, kind, scale), (x, y + 30))
        image.save(OUT / f"{file}.jpg", quality=90, optimize=True)


if __name__ == "__main__":
    main()
