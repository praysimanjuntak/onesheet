"""Package a stand-alone gallery. Selection never sees model scores."""

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter

from duet import HOME, PACK, SCROLLS, TEST, endpoints
from duet_ct import crop
from duet_score import columns
from pack import write_json

MODELS = ("reader", "argus", "stos", "lift9")
KINDS = ("One inked", "Both inked", "Both blank")


def image_uri(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(
        "ascii"
    )


def patch(view, r, c, mode):
    radius = 144
    region = view[max(0, r - radius) : r + radius, max(0, c - radius) : c + radius]
    if mode == "ref":
        colors = np.array([[23, 44, 56], [12, 15, 18], [239, 235, 217]], "u1")
        image = Image.fromarray(colors[region])
    else:
        image = Image.fromarray(
            np.rint(region.astype("f4") * (255 / 65535)).astype("u1")
        ).convert("RGB")
    frame = Image.new("RGB", (2 * radius, 2 * radius), "#172c38")
    frame.paste(image, (max(0, radius - c), max(0, radius - r)))
    draw = ImageDraw.Draw(frame)
    for t in (radius - 23, radius + 10):
        draw.line((t, radius, t + 13, radius), fill="#fa8042", width=3)
        draw.line((radius, t, radius, t + 13), fill="#fa8042", width=3)
    return frame


def examples(obj, table, info):
    segments = columns(table, "segment")
    uv = np.stack([columns(table, k) for k in ("row", "col")], 2)
    y = columns(table, "ink")
    density = np.zeros(y.shape, "f4")
    views = {}
    for sid in np.unique(segments):
        pos = segments == sid
        labels = np.load(TEST / f"{sid}-labels.npy", mmap_mode="r")
        views[sid] = [labels] + [
            np.load(f / f"{sid}-base.npy", mmap_mode="r")
            for f in (HOME / "maps", HOME / "argus/maps")
        ]
        rc = tuple((uv[pos] - info[sid]["origin"]).T)
        np.testing.assert_array_equal(labels[rc], y[pos] + 1)
        density[pos] = uniform_filter(
            (labels == 2).astype("f4"), size=288, mode="constant"
        )[rc]
    xyz = endpoints(table)
    votes = table["gap_votes"].to_numpy()
    with np.load(PACK / f"{obj}-scores.npz") as f:
        predictions = {k: f[k] for k in MODELS}
    rows = []
    midpoint = xyz.mean(1)
    available = np.ones(len(table), bool)
    for group, kind in zip((1, 2, 0), KINDS, strict=True):
        for grade in (True, False):
            pool = np.flatnonzero((y.sum(1) == group) & ((votes >= 4) == grade))
            if not len(pool):
                continue
            # Prefer separate physical neighborhoods, without looking at predictions.
            if available[pool].any():
                pool = pool[available[pool]]
            i = pool[density[pool].min(1).argmax()]
            available &= np.linalg.norm(midpoint - midpoint[i], axis=1) >= 288
            pair = {
                "scroll": obj,
                "id": int(i),
                "kind": kind,
                "votes": int(votes[i]),
                "gap": float(table["distance"][int(i)].as_py()),
                "ink": y[i].tolist(),
                "uv": uv[i].tolist(),
                "sid": segments[i].tolist(),
                "zyx": xyz[i, :, ::-1].round(2).tolist(),
                "p": {k: a[i].tolist() for k, a in predictions.items()},
            }
            section = crop(obj, xyz[i])
            panels = []
            for side, sid in enumerate(segments[i]):
                r, c = uv[i, side] - info[sid]["origin"]
                panels.append(
                    [
                        patch(a, r, c, k)
                        for k, a in zip(
                            ("ref", "reader", "argus"), views[sid], strict=True
                        )
                    ]
                )
            rows.append((pair, section, panels))
    return rows


def plate(rows):
    page = Image.new("RGB", (1232, 924), "#10191e")
    pen = ImageDraw.Draw(page)

    def text(x, y, txt, size=17, color="#f1ecdf"):
        pen.text((x, y), txt, fill=color, font_size=size)

    text(24, 14, "OneSheet  /  Duet", 32)
    text(
        325,
        24,
        "PHerc1447     -     Two labeled surfaces at each location     -     8.64 um CT",
        19,
        "#8dd9d0",
    )
    text(
        24,
        63,
        "Crosshairs mark scored pixels. Navy = unlabeled. Bright = ink or high model score. Yellow guides mark candidate CT faces.",
        17,
    )
    for j, label in enumerate(
        (
            "Reference A",
            "Reference B",
            "Reader V3  /  A",
            "Reader V3  /  B",
            "Argus V3  /  A",
            "Argus V3  /  B",
        )
    ):
        text(240 + 164 * j, 109, label, 17, "#8dd9d0")
    for row, kind in enumerate(KINDS):
        pair, ct, panels = next(
            r
            for r in rows
            if r[0]["scroll"] == "1447" and r[0]["kind"] == kind and r[0]["votes"] >= 4
        )
        y = 142 + 243 * row
        text(24, y, pair["kind"], 24)
        text(
            24, y + 37, f"Pair #{pair['id']}   /   {pair['gap']:.1f} vx", 17, "#8dd9d0"
        )
        page.paste(ct, (24, y + 68))
        for j in range(6):
            k = j % 2
            x = 240 + 164 * j
            page.paste(panels[k][j // 2].resize((158, 158)), (x, y))
            value = (
                ("ink" if pair["ink"][k] else "blank")
                if j < 2
                else f"{pair['p'][MODELS[j // 2 - 1]][k]:.3f}"
            )
            text(x, y + 166, value, 18)
        text(
            24,
            y + 198,
            "    /    ".join(
                f"{s}  row {r}, column {c}"
                for s, (r, c) in zip(pair["sid"], pair["uv"], strict=True)
            ),
            16,
            "#abbec5",
        )
    text(
        24,
        886,
        "Crops selected by local reference ink density, not predictions. Samples may span an intermediate sheet. See the full benchmark for rates.",
        16,
        "#abbec5",
    )
    page.save("results/duet.png")


def main():
    info = json.loads((PACK / "surfaces.json").read_text())
    rows = [
        entry
        for obj in SCROLLS
        for entry in examples(obj, pq.read_table(PACK / f"{obj}.parquet"), info)
    ]
    plate(rows)
    write_json(Path("results/duet-examples.json"), [pair for pair, _, _ in rows])
    gallery = [
        dict(
            pair,
            ct=image_uri(ct),
            panels=[[image_uri(im) for im in side] for side in panels],
        )
        for pair, ct, panels in rows
    ]
    with Path("results/duet.csv").open() as f:
        results = [
            r
            for r in csv.DictReader(f)
            if r["model"] in MODELS and r["stratum"] == "all"
        ]
    source = Path(__file__).with_name("duet.html.in").read_text()
    payload = json.dumps(
        {"examples": gallery, "rows": results}, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    (HOME / "onesheet-duet.html").write_text(source.replace("/*DUET_DATA*/", payload))


if __name__ == "__main__":
    main()
