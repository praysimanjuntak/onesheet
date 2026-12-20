"""One median-conflict chip from each of the six compact strata. No reference data."""

import csv

import numpy as np
from PIL import Image, ImageDraw

from duet_panels import target
from pack import write_json
from rescue_data import PLAN, TRAIN
from score import OUT


def main():
    with (OUT / "rescue-chips.csv").open() as f:
        rows = list(csv.DictReader(f))
    page = Image.new("RGB", (1452, 1424), "#10191e")
    text = ImageDraw.Draw(page)
    text.text(
        (17, 10),
        "OneSheet Rescue  /  Native CT and two finer scans of PHerc0814",
        font_size=27,
        fill="white",
    )
    text.text(
        (17, 49),
        "Target: white ink, black blank, navy unknown. Conflicts: gray 0, gold 1, orange 2, red 3. Median conflict share in each stratum.",
        font_size=17,
        fill="#c3d4dd",
    )
    for i, name in enumerate(
        [
            "CT plane 14",
            "Reader V3",
            "Argus V3",
            "Reader V4",
            "2.399 um",
            "1.129 um L1",
            "Target",
            "Conflicts",
        ]
    ):
        text.text((17 + i * 178, 86), name, font_size=19, fill="#95ded2")
    palette = np.array(
        [[15, 43, 61], [45, 56, 61], [219, 180, 89], [250, 122, 58], [236, 60, 79]],
        "u1",
    )
    meta = []
    for seg in PLAN["segments"]:
        sid = seg[:14]
        cohort = [r for r in rows if r["sid"] == sid and r["sample"] != "extra"]
        with np.load(TRAIN / (sid + ".npz")) as z:
            data = dict(z)
        for group, name in [
            ("disagreement", "high disagreement"),
            ("uniform_rest", "uniform from the remainder"),
        ]:

            def rate(k, cohort=cohort):
                r = cohort[k]
                return int(r["two_or_more"]) / (int(r["ink"]) + int(r["blank"]))

            idx = sorted(
                [k for k, r in enumerate(cohort) if r["sample"] == group], key=rate
            )
            k = idx[len(idx) // 2]
            y, x = data["origin_yx"][k]
            top = 121 + len(meta) * 216
            text.text(
                (17, top),
                f"{sid}    /    {name}    /    row {y}, col {x}    /    {rate(k):.1%} of labels opposed by at least two native readers",
                font_size=16,
                fill="white",
            )
            meta.append(
                {
                    "sid": sid,
                    "index": k,
                    "stratum": group,
                    "row": int(y),
                    "col": int(x),
                    "share": rate(k),
                }
            )
            scores = [
                data["ct"][k, 8],
                *data["scores"][k],
                data["fine"][k],
                data["micro"][k],
            ]
            images = [
                *[Image.fromarray(a) for a in scores],
                target(data["target"][k]),
                Image.fromarray(palette[data["conflicts"][k] + 1]),
            ]
            for j, img in enumerate(images):
                page.paste(
                    img.resize((172, 172), Image.Resampling.NEAREST),
                    (17 + 178 * j, top + 27),
                )
    page.save(OUT / "rescue-examples.png")
    write_json(OUT / "rescue-examples.json", meta)


if __name__ == "__main__":
    main()
