"""Exploratory whole-view recall at a fixed maximum false positive rate."""

import json

import numpy as np

from duet import HOME, ROOT, SCROLLS, TEST
from duet_results import inference_support, plane_smooth
from score import write_csv
from v3_score import metrics


def capped(hist, rate):
    """Take the last attainable threshold not exceeding the blank budget. Never split ties."""
    blank, ink = hist[:, ::-1].cumsum(axis=1)
    index = int(np.searchsorted(blank, rate * blank[-1], side="right")) - 1
    if index < 0:
        return 0.0, 0.0
    return float(blank[index] / blank[-1]), float(ink[index] / ink[-1])


def measure(pred, valid, offsets):
    s = np.rint(pred[valid] * 65535).astype("i4")
    hist = np.bincount(offsets + s, minlength=131072).reshape(2, 65536)
    e2, r2 = capped(hist, 0.02)
    e10, r10 = capped(hist, 0.10)
    return dict(blank2=e2, recall2=r2, blank10=e10, recall10=r10, **metrics(hist))


def main():
    rows = []
    for root in (TEST, ROOT / "consensus/fresh"):
        for c in json.loads((root / "cases.json").read_text()):
            sid, scroll = c["sid"], c["scroll"]
            if scroll == "0343P":
                continue
            ct = np.load(root / f"{sid}.npy", mmap_mode="r")
            support = inference_support(c, ct)
            truth = np.load(root / f"{sid}-labels.npy")
            valid = truth > 0
            if not support[valid].all():
                raise ValueError(sid)
            offsets = (truth[valid].astype("i4") - 1) * 65536

            maps = {}
            for name, folder in (
                ("reader", HOME / "maps"),
                ("argus", HOME / "argus/maps"),
            ):
                image = np.load(folder / f"{sid}-base.npy").astype("f4") / 65535
                maps[name] = image
                if scroll in SCROLLS:
                    maps[name + "-plane"] = plane_smooth(
                        image, support, SCROLLS[scroll]
                    )
            maps["blend"] = (maps["reader"] + maps["argus"]) / 2
            for name, image in maps.items():
                rows.append(
                    dict(
                        scroll=scroll,
                        sid=sid,
                        model=name,
                        **measure(image, valid, offsets),
                    )
                )
            del maps, image
            print(
                sid,
                [
                    (r["model"], round(r["recall2"], 4), round(r["recall10"], 4))
                    for r in rows
                    if r["sid"] == sid
                ],
                flush=True,
            )
    write_csv("duet-fixed.csv", rows)


if __name__ == "__main__":
    main()
