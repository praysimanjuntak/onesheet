"""Is Reader V5 better than the readers before it? The eight OneSheet Bench windows, 21 layers deep.

fetch  the windows from their public sources, checked against the released 17 layers
read   Domenico Russo's code and weights as released (needs torch and his repository)
score  the Bench metrics next to Reader V3, Argus V3 and Rectina M6
"""

import argparse
import csv
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bench import pixels, score, summarize

PLAN = json.loads(Path(__file__).with_name("reader_v5_protocol.json").read_text())
HOME = Path("data/reader_v5")
RESULTS = Path("results")
WAYS = {"forward": False, "reverse": True}
SURE = 0.12  # the author's margin between the two layer orders


def cases():
    return json.loads((RESULTS / "bench-cases.json").read_text())


def window(c, pool):
    """[21, H, W] around the surface in the Bench's depth order."""
    import tifffile
    import zarr
    from PIL import Image

    from fresh import HOME as FRESH
    from fresh import pull306, render846
    from sources import fetch, session
    from v3_data import fill, surface

    (y, x), (h, w) = c["origin"], c["shape"]
    if c["scroll"] == "0841":
        shape = session().get(c["source"] + "/0/.zarray", timeout=30).json()["shape"]
        ct = np.empty((21, h, w), "u1")
        fill(pool, surface(c["source"], shape), ct, y, x, shape[0] // 2 - 10)
        return ct
    if c["scroll"] == "1447":

        def layer(k):
            res = session().get(f"{c['source']}{k:02d}.tif", timeout=(10, 180))
            res.raise_for_status()
            return tifffile.imread(io.BytesIO(res.content))[y : y + h, x : x + w]

        # The Bench reads this scroll's 24 layers from the other side.
        return np.stack(list(pool.map(layer, range(22, 1, -1))))
    base, folder = c["source"], FRESH / c["sid"]
    meta = json.loads(
        fetch(base + "provenance.json", folder / "provenance.json").read_text()
    )
    name = "labels/origin_label.png"
    with Image.open(fetch(base + name, folder / name)) as im:
        raw = np.asarray(im)
    labels = np.where(raw < 2, raw + 1, 0).astype("u1")
    if c["scroll"] == "0846B":
        return render846(base, folder, meta, labels, pool, reach=10)
    pull306(base, folder, labels > 0, pool)
    layers = zarr.open_array(folder / "layers.zarr", mode="r")
    return layers[:, y : y + h, x : x + w]


def sha(array):
    data = io.BytesIO()
    np.save(data, array)
    return hashlib.sha256(data.getbuffer()).hexdigest()


def get(threads):
    (HOME / "ct").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(threads) as pool:
        for c in cases():
            path = HOME / "ct" / (c["sid"] + ".npy")
            if path.exists():
                continue
            ct = window(c, pool)
            same = sha(np.ascontiguousarray(ct[2:19])) == c["ct_sha256"]
            print(c["sid"], ct.shape, "middle 17 as released:", same, flush=True)
            np.save(path, ct)


def read(code, weights, device, batch):
    sys.path.insert(0, str(code / "src"))
    from reader_v5.infer import find_direction, read_slab
    from reader_v5.network import load_reader

    if hashlib.sha256(weights.read_bytes()).hexdigest() != PLAN["reader"]["sha256"]:
        raise ValueError("not the released weights")
    model = load_reader(weights, device)
    order = {}
    for c in cases():
        sid = c["sid"]
        ct = np.load(HOME / "ct" / (sid + ".npy"))
        _, forward, reverse = find_direction(model, ct, device=device)
        order[sid] = {"forward": forward, "reverse": reverse}
        for way, flip in WAYS.items():
            ink, _ = read_slab(model, ct, reverse=flip, batch_size=batch, device=device)
            (HOME / way).mkdir(exist_ok=True)
            np.save(HOME / way / (sid + ".npy"), ink)
        print(sid, order[sid], flush=True)
    (HOME / "order.json").write_text(json.dumps(order, indent=1) + "\n")


def others():
    """Published rows of the readers it is compared with."""
    for name, file in (("Reader V3", "bench-stock"), ("Argus V3", "bench-argus")):
        for r in json.loads((RESULTS / (file + ".json")).read_text())["views"]:
            yield r | {"model": name}
    with (RESULTS / "rectina.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["reader"], r["subset"], r["method"]) == ("m6", "full", "fp32"):
                yield {
                    "sid": r["sid"],
                    "model": "Rectina M6",
                    **{k: float(r[k]) for k in ("ap", "auc", "fpr")},
                }


def main():
    from rectina_counts import counts, curve, transfer

    order = json.loads((HOME / "order.json").read_text())
    rows, chosen, hists = list(others()), {}, {}
    for c in cases():
        sid = c["sid"]
        label = np.load(Path("data/bench/labels") / (sid + ".npy"))
        if sha(label) != c["label_sha256"]:
            raise ValueError("wrong reference: " + sid)
        keep = label != 0
        f, r = order[sid]["forward"], order[sid]["reverse"]
        chosen[sid] = "reverse" if r - f >= SURE else "forward"
        for way in WAYS:
            ink = np.load(HOME / way / (sid + ".npy"))
            result = score(label[keep], pixels(ink, keep))
            rows.append({"sid": sid, "model": "Reader V5 " + way, **result})
            if way == chosen[sid]:
                rows.append({"sid": sid, "model": "Reader V5", **result})
                hists[sid] = counts(label[keep], pixels(ink, keep))
    views = {c["sid"]: c["scroll"] for c in cases()}
    np.savez_compressed(RESULTS / "reader-v5-counts.npz", **hists)
    models = list(dict.fromkeys(r["model"] for r in rows))
    out = {
        "protocol_sha256": hashlib.sha256(
            Path(__file__).with_name("reader_v5_protocol.json").read_bytes()
        ).hexdigest(),
        "layer_order": {s: order[s] | {"used": chosen[s]} for s in order},
        "views": rows,
        **summarize(rows, views, models),
    }
    mine = {k: v["Reader V5"]["fpr"] for k, v in out["per_object"].items()}
    out["better_than"] = {
        m: {
            "scrolls_won": sum(
                mine[k] < v[m]["fpr"] for k, v in out["per_object"].items()
            ),
            "holds": out["equal_object"]["Reader V5"]["fpr"]
            < out["equal_object"][m]["fpr"]
            and sum(mine[k] < v[m]["fpr"] for k, v in out["per_object"].items()) >= 3,
        }
        for m in ("Reader V3", "Argus V3", "Rectina M6")
    }
    curves = {sid: curve(h) for sid, h in hists.items()}
    out["threshold_from_the_other_scrolls"] = [
        {k: v if isinstance(v, str) else float(v) for k, v in r.items()}
        for r in transfer(curves, views, 0.04)
    ]
    (RESULTS / "reader-v5.json").write_text(json.dumps(out, indent=1) + "\n")
    for m, v in out["equal_object"].items():
        each = " ".join(
            f"{k} {100 * s[m]['fpr']:5.2f}" for k, s in out["per_object"].items()
        )
        print(
            f"{m:18s} blank {100 * v['fpr']:5.2f}%  AP {v['ap']:.4f}  AUC {v['auc']:.4f} | {each}"
        )
    print(json.dumps(out["better_than"]))
    for r in out["threshold_from_the_other_scrolls"]:
        print(
            f"4% set on the other scrolls: {r['sid']:24s} blank {100 * r['transfer_fpr']:5.2f}%"
            f"  ink {100 * r['transfer_recall']:5.1f}%"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("fetch", "read", "score"))
    cli.add_argument("--code", type=Path, help="checkout of DomRusso2/reader-v5")
    cli.add_argument("--weights", type=Path, help="reader-v5.pt")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--batch", type=int, default=6)
    cli.add_argument("--threads", type=int, default=12)
    a = cli.parse_args()
    if a.step == "fetch":
        get(a.threads)
    elif a.step == "read":
        read(a.code, a.weights, a.device, a.batch)
    else:
        main()
