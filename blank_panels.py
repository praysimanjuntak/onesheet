"""Audit the local Argus control against raw Reader at identical per-tile quotas."""

import csv

import numpy as np
from PIL import Image, ImageDraw

from blank_score import inputs
from blank_selection import TILE, keep_blanks
from pack import write_json
from score import OUT

NAVY = (23, 49, 67)
PALETTE = np.array(
    [
        NAVY,
        (7, 12, 18),
        (249, 243, 216),
        (58, 224, 170),
        (255, 127, 101),
        (157, 123, 230),
    ],
    dtype="u1",
)


def compare(reader, argus, ref):
    pool = (ref > 0) & (reader < 32768)
    local = keep_blanks(pool, argus)
    if (local & ~pool).any():
        raise ValueError("selected outside the proposed blanks")
    raw = np.zeros_like(pool)
    most_changes = -1
    fixes = introduced = 0
    for i in range(0, len(ref), TILE):
        for j in range(0, ref.shape[1], TILE):
            sl = np.s_[i : i + TILE, j : j + TILE]
            ids = np.flatnonzero(pool[sl])
            n = len(ids) // 2
            if local[sl].sum() != n:
                raise ValueError("local budget changed")
            if not n:
                continue
            order = np.argsort(reader[sl].flat[ids], kind="stable")
            raw[sl].flat[ids[order[:n]]] = True
            a, b = raw[sl], local[sl]
            ink = ref[sl] == 2
            saved = int((ink & a & ~b).sum())
            added = int((ink & b & ~a).sum())
            fixes += saved
            introduced += added
            if saved + added > most_changes:
                most_changes = saved + added
                best = sl
                example = {
                    "row": i,
                    "col": j,
                    "fixes": saved,
                    "introduced": added,
                }
    record = {
        "selected": int(local.sum()),
        "reader": int((ref[raw] == 2).sum()),
        "argus_local": int((ref[local] == 2).sum()),
        "fixes": fixes,
        "introduced": introduced,
        "example": example,
    }
    status = ref[best].copy()
    ink = status == 2
    status[ink & raw[best]] += 1
    status[ink & local[best]] += 2
    return record, [
        Image.fromarray((a[best] >> 8).astype("u1")) for a in (reader, argus)
    ] + [Image.fromarray(PALETTE[a]) for a in (ref[best], status)]


def main():
    with (OUT / "blank.csv").open() as f:
        rows = {r["sid"]: r for r in csv.DictReader(f) if r["pool"] == "primary"}
    page = Image.new("RGB", (940, 142 + 155 * len(rows)), "#101a24")
    pen = ImageDraw.Draw(page)

    def text(x, y, s, size=16, color="#eaf3f6"):
        pen.text((x, y), s, font_size=size, fill=color)

    text(22, 14, "BlankCheck   /   Where do blank labels cross ink?", 30)
    text(
        22,
        58,
        "Same local quota. One 128 px tile per view, chosen by most changed errors in either direction.",
        17,
    )
    for x, title, color in [
        (22, "Spared by Argus", 3),
        (190, "New false blank", 4),
        (354, "Both wrong", 5),
        (492, "Other ink", 2),
    ]:
        pen.rectangle((x, 89, x + 12, 101), fill=tuple(PALETTE[color]))
        text(x + 20, 87, title, 15)
    columns = (306, 461, 616, 771)
    text(22, 119, "Full view: false blanks", 15)
    for x, name in zip(
        columns, ("Reader V3", "Argus V3", "Reference", "Errors on ink"), strict=True
    ):
        text(x, 119, name, 15)
    details = {}
    for idx, (scroll, sid, paths, _, ref) in enumerate(inputs()):
        reader, argus = (np.load(p, mmap_mode="r") for p in paths)
        item, images = compare(reader, argus, ref)
        row = rows[sid]
        if any(item[k] != int(row[k]) for k in ("selected", "reader", "argus_local")):
            raise ValueError(f"reference replay mismatch: {sid}")
        details[sid] = item
        y = 143 + 155 * idx
        text(22, y + 8, f"PHerc{scroll}", 19)
        text(22, y + 35, sid, 16, "#a9c2d0")
        text(22, y + 69, f"Reader           {item['reader']:,}")
        text(22, y + 95, f"Local Argus    {item['argus_local']:,}")
        for x, im in zip(columns, images, strict=True):
            page.paste(
                im.resize(
                    (im.width * 144 // TILE, im.height * 144 // TILE),
                    Image.Resampling.NEAREST,
                ),
                (x, y),
            )
    if details.keys() != rows.keys():
        raise ValueError("missing example view")
    write_json(OUT / "blank-examples.json", details)
    page.save(OUT / "blank-examples.png")
    print(
        {
            k: sum(r[k] for r in details.values())
            for k in ("selected", "reader", "argus_local", "fixes", "introduced")
        }
    )


if __name__ == "__main__":
    main()
