"""Display five coverage-selected Duet cells, never selected by model performance."""

import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from duet import PACK, SCROLLS
from pack import write_json
from score import OUT
from sources import ROOT

NAVY = (23, 49, 67)
INK = (249, 243, 216)
BLANK = (7, 12, 18)
GAIN = (58, 224, 170)
LOSS = (255, 127, 101)
TEXT = "#edf4f8"
SUB = "#abc1ce"


def selected_cells(table):
    # Native UVs are even by construction. Use the sampled lattice, not interpolation.
    def both(k):
        return np.column_stack(
            [table[f"{side}_{k}"].to_numpy() for side in "ab"]
        ).ravel()

    sid = both("segment")
    uv = np.column_stack((both("row"), both("col")))
    if (uv % 2).any():
        raise ValueError("expected the published two-pixel query grid")
    for name in sorted(set(sid)):
        ids = np.flatnonzero(sid == name)
        cells, index, counts = np.unique(
            uv[ids] // 128, axis=0, return_inverse=True, return_counts=True
        )
        cell = counts.argmax()
        ids = ids[index == cell]
        origin = cells[cell] * 128
        rc = (uv[ids] - origin) // 2
        if len(np.unique(rc, axis=0)) != len(ids):
            raise ValueError("repeated reference pixel")
        yield name, origin, ids, rc


def panel(rc, colors):
    canvas = np.full((64, 64, 3), NAVY, dtype="u1")
    canvas[tuple(rc.T)] = colors
    return Image.fromarray(canvas).resize((192, 192), Image.Resampling.NEAREST)


def main():
    protocol = json.loads(Path(__file__).with_name("matched_protocol.json").read_text())
    with (OUT / "matched-transfer.csv").open() as f:
        cuts = {
            (r["scroll"], r["arm"]): float(r["cut"])
            for r in csv.DictReader(f)
            if r["seed"] == "mean"
            and r["stratum"] == "all"
            and float(r["target"]) == 0.8
        }
    page = Image.new("RGB", (1184, 1290), "#101a24")
    draw = ImageDraw.Draw(page)

    def label(x, y, s, size=17, color=TEXT):
        draw.text((x, y), s, font_size=size, fill=color)

    label(26, 14, "OneSheet    /    Does moving the training label help?", 33)
    label(
        26,
        61,
        "Matched 3D readers, two seeds. Only the training class changes. Same 80% recall target per scroll, all query pairs retained.",
        18,
        SUB,
    )
    for x, title in zip(
        (26, 260, 477, 694, 911),
        (
            "Held-out view",
            "Reference",
            "Original labels",
            "Registered labels",
            "Changed decisions",
        ),
        strict=True,
    ):
        label(x, 108, title, 19)
    records = []
    palette = np.array([BLANK, INK], dtype="u1")
    for obj in SCROLLS:
        table = pq.read_table(PACK / f"{obj}.parquet")
        truth = (
            np.column_stack([table[f"{side}_ink"].to_numpy() for side in "ab"])
            .ravel()
            .astype(bool)
        )
        with np.load(ROOT / f"matched/{obj}-logits.npz") as d:
            predictions = []
            for arm in protocol["arms"]:
                scores = np.mean(
                    [d[f"{arm}-{seed}"].astype("f8") for seed in protocol["seeds"]],
                    axis=0,
                ).ravel()
                predictions.append(scores >= cuts[obj, arm])
        for sid, origin, ids, rc in selected_cells(table):
            y = 144 + len(records) * 213
            a, b = (t[ids] for t in predictions)
            ref = truth[ids]
            gain = (a != ref) & (b == ref)
            loss = (a == ref) & (b != ref)
            label(26, y + 4, "PHerc" + obj, 23)
            label(26, y + 37, str(sid), 17, SUB)
            label(26, y + 66, f"row {origin[0]}, col {origin[1]}", 16, SUB)
            label(26, y + 92, f"{len(ids):,} scored locations", 16, SUB)
            label(26, y + 129, f"{gain.sum():,} errors fixed", 17, GAIN)
            label(26, y + 155, f"{loss.sum():,} new errors", 17, LOSS)
            for x, t in zip((260, 477, 694), (ref, a, b), strict=True):
                page.paste(panel(rc, palette[t.astype("u1")]), (x, y))
            changes = np.full((len(ref), 3), (52, 64, 75), dtype="u1")
            changes[gain], changes[loss] = GAIN, LOSS
            page.paste(panel(rc, changes), (911, y))
            records.append(
                {
                    "scroll": obj,
                    "segment": sid,
                    "origin_rc": origin.tolist(),
                    "points": len(ids),
                    "reference_ink": int(ref.sum()),
                    "fixed": int(gain.sum()),
                    "new_errors": int(loss.sum()),
                }
            )
    if len(records) != 5:
        raise ValueError("expected five Duet views")
    label(
        26,
        1218,
        "Cream = ink    /    black = blank    /    navy = not scored    /    gray = unchanged    /    green = fixed    /    coral = new error",
        18,
    )
    label(
        26,
        1251,
        "Most queried 128 x 128 cell per view. A sampled point every two pixels. These are sparse classifications, not a page reading.",
        17,
        SUB,
    )
    page.save(OUT / "matched-comparison.png")
    write_json(OUT / "matched-cells.json", records)


if __name__ == "__main__":
    main()
