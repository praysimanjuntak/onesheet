"""Rank registered pseudo-labels using only their local mask context.

The learner sees five labeled windings of PHerc0139. Test objects, mesh names,
coordinates, CT, and other readers are never features. The output abstains;
it cannot invent a label or change the proposed class.
"""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import tifffile
import zarr
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize
from scipy.special import expit

from blocks import shift
from core_check import count
from core_data import HOME, STEP, interior
from references import SEGMENTS
from score import binary
from sources import S3, SCANS, SRC, digest, fetch

PLAN = json.loads(Path(__file__).with_name("selection_protocol.json").read_text())
OUT = Path("results")
TEST = [
    (
        "0009B",
        "20250919125754-auto_grown_20250919055754487_inp_hr",
        "2.401um-0.35m-77keV-volume-20250820154339",
    ),
    (
        "0814",
        "20260226000000-46527_2um_try2",
        "2.399um-0.22m-78keV-volume-20260309142202",
    ),
    ("0500P2", "20250825181859--1", "2.215um-0.4m-111keV-volume-20250526151718"),
]


def pooled(source, shape):
    # All overlapping floor/ceil area bins, using row strips to bound RAM.
    h, w = shape
    H, W = source.shape
    x = np.arange(w)
    left, right = x * W // w, ((x + 1) * W + w - 1) // w
    result = np.empty(shape, "u1")
    for i in range(0, h, 128):
        y = np.arange(i, min(i + 128, h))
        a, b = y * H // h, ((y + 1) * H + h - 1) // h
        raw = source[a[0] : b[-1]]
        sums = np.empty((len(raw), W + 1), "i4")
        sums[:, 0] = 0
        np.cumsum(raw, axis=1, dtype="i4", out=sums[:, 1:])
        part = sums[:, right] - sums[:, left]
        total = np.empty((len(raw) + 1, w), "i4")
        total[0] = 0
        np.cumsum(part, axis=0, dtype="i4", out=total[1:])
        mass = total[b - a[0]] - total[a - a[0]]
        size = (b - a)[:, None] * (right - left)
        result[y] = np.where(mass >= 128 * size, 2, np.where(mass <= 64 * size, 1, 0))
    dy, dx = np.rint(shift({"native_hw": shape, "fine_hw": source.shape})).astype(int)
    moved = np.zeros_like(result)
    dest = moved[: h - dy, : w - dx]
    np.copyto(dest, result[dy:, dx:], where=result[: h - dy, : w - dx] != 0)
    return moved


def teacher(folder, shape):
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        image = tifffile.imread(
            folder / "teacher.tif", out=Path(tmp) / "map.raw", maxworkers=2
        )
        mask = pooled(image, shape)
        del image
    return mask


def plane_counts(mask):
    h, w = mask.shape
    if h % STEP or w % STEP:
        raise ValueError("native canvas dimensions must be multiples of 4")
    return [plane_counts_for(mask, k) for k in (1, 2)]


def features(counts):
    """Coarse area and density features, sufficient for ranking without CT."""
    for size in PLAN["scales"]:
        neg, pos = (
            uniform_filter(a, size=size, mode="constant", output=np.float32)
            / (STEP * STEP)
            for a in counts
        )
        fraction = pos / (neg + pos + 0.01)
        yield neg
        yield pos
        yield fraction
        yield fraction * (1 - fraction)


def logistic(x, y, prior):
    x = np.asarray(x, "f8")
    y = y.astype("f8")

    def objective(w):
        z = x @ w[1:] + w[0]
        err = expit(z) - y
        loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * prior * (w[1:] @ w[1:])
        return loss, np.r_[err.mean(), x.T @ err / len(y) + prior * w[1:]]

    sol = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-8, "ftol": 1e-11, "maxiter": 350},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


def fit():
    rng = np.random.default_rng(PLAN["seed"])
    samples = []
    for seg in SEGMENTS[:-1]:
        folder = SRC / "references" / seg
        valid = zarr.open_array(folder / "supervision.zarr/0", mode="r")[:] > 0
        truth = zarr.open_array(folder / "inklabels.zarr/0", mode="r")[:] > 0
        mask = teacher(folder, valid.shape)
        ids = np.flatnonzero(valid & (mask > 0))
        chosen = rng.choice(
            ids, size=min(PLAN["sample_per_view"], len(ids)), replace=False
        )
        r, c = np.unravel_index(chosen, mask.shape)
        X = np.stack(
            [a[r // STEP, c // STEP] for a in features(plane_counts(mask))], axis=1
        )
        samples.append((X, mask[r, c], truth[r, c]))
        print("fit", seg, len(X), len(ids), flush=True)
    X, proposal, y = (np.concatenate(t) for t in zip(*samples, strict=True))
    weights = []
    for k in (1, 2):
        keep = proposal == k
        weights.append(logistic(X[keep], y[keep] == (k == 2), PLAN["l2"]).tolist())
    state = {
        "train": list(SEGMENTS[:-1]),
        "n": len(y),
        "scales": PLAN["scales"],
        "weights": weights,
    }
    (OUT / "selector.json").write_text(json.dumps(state, indent=2) + "\n")


def scores(counts, model):
    if model["scales"] != PLAN["scales"]:
        raise ValueError("incompatible context scales")
    w = np.asarray(model["weights"], "f4")
    z = np.broadcast_to(w[:, 0, None, None], (2, *counts[0].shape)).copy()
    for coef, a in zip(w[:, 1:].T, features(counts), strict=True):
        for j in (0, 1):
            z[j] += coef[j] * a
    return np.rint(expit(z) * 65535).astype("u2")


def choose(mask, ranks, budget):
    """Exact per-class quotas. Resolve quantized ties by row and then column."""
    out = np.zeros_like(mask)
    for k, n in enumerate(budget, 1):
        if not n:
            continue
        rank = ranks[k - 1]
        count = plane_counts_for(mask, k)
        hist = np.bincount(rank.ravel(), weights=count.ravel(), minlength=65536).astype(
            "i8"
        )
        above = hist[::-1].cumsum()
        if n > above[-1]:
            raise ValueError("quota exceeds available labels")
        cut = 65535 - int(above.searchsorted(n))
        tied = n - int(hist[cut + 1 :].sum())
        for off in range(0, len(mask), 512):
            dest = out[off : off + 512]
            v = np.repeat(
                np.repeat(rank[off // STEP : (off + len(dest)) // STEP], STEP, axis=0),
                STEP,
                axis=1,
            )
            eligible = mask[off : off + 512] == k
            dest[eligible & (v > cut)] = k
            if tied:
                use = np.flatnonzero(eligible & (v == cut))[:tied]
                dest.flat[use] = k
                tied -= len(use)
    return out


def plane_counts_for(mask, k):
    h, w = mask.shape
    return (mask.reshape(h // STEP, STEP, w // STEP, STEP) == k).sum((1, 3), dtype="u1")


def official(obj, seg, scan):
    base = S3 + f"PHerc{obj}/segments/{seg}/"
    vol = SCANS[obj]
    sv = vol[15:].replace("8.640um", "8.64um") + "-volume-" + vol[:14] + ".zarr"
    folder = HOME / seg
    file = fetch(base + "surface-volumes/" + sv + "/0/.zarray", folder / "native.json")
    shape = tuple(json.loads(file.read_text())["shape"][1:])
    fine = scan.split("-")[0] + "-volume-" + scan[-14:]
    url = (
        base
        + "ink-detection/"
        + f"PHerc{obj}-{seg[:14]}-{scan}-20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif"
    )
    path = fetch(url, folder / "teacher.tif")
    labels = base + f"ink-labels/{fine}/20260918/"

    def read(k):
        prefix = k + ".zarr/0/"
        for suffix in ("zarr.json", "c/0/0"):
            fetch(labels + prefix + suffix, folder / prefix / suffix)
        a = zarr.open_array(folder / prefix, mode="r")
        ids = [
            np.clip(np.rint((np.arange(n) + 10.5) * f / n - 10.5), 0, f - 1).astype(int)
            for f, n in zip(a.shape, shape, strict=True)
        ]
        return a.oindex[tuple(ids)] > 0

    valid = read("supervision") & read("validation")
    truth = read("inklabels") & valid
    return (
        teacher(folder, shape),
        valid,
        truth,
        {
            "url": url,
            "source_sha256": digest(path),
            "reference": labels,
            "native_shape": shape,
        },
    )


def quota(a):
    return [int(k) for k in np.bincount(a.ravel(), minlength=3)[1:]]


def evaluate(model):
    results = []
    page = Image.new("RGB", (1296, 3 * 352 + 46), "#101417")
    pen = ImageDraw.Draw(page)
    pen.text(
        (12, 10),
        "Reference                    Registered                     Interior                     Ranked      |  Navy = ignored; orange = extra; blue = missed",
        font_size=17,
        fill="white",
    )
    for row, (obj, seg, scan) in enumerate(TEST):
        mask, valid, y, source = official(obj, seg, scan)
        record = {
            "object": obj,
            "segment": seg,
            **source,
            "reference_n": int(valid.sum()),
            "reference_ink": int(y.sum()),
        }
        results.append(record)
        if not valid.any():
            print(obj, "no evaluation support")
            continue
        # All features and the erosion are computed before restricting coverage
        # to the anonymous evaluation support. No ground truth in selection.
        ranks = scores(plane_counts(mask), model)
        center = interior(mask)
        center[~valid] = 0
        mask[~valid] = 0
        budget = quota(center)
        selected = choose(mask, ranks, budget)
        if quota(selected) != budget or ((selected > 0) & (selected != mask)).any():
            raise ValueError("label budget or polarity changed")
        for key, m in [("full", mask), ("inside", center), ("ranked", selected)]:
            record[key] = count(y, valid, m)
        f = record["full"]
        record["expected_random_errors"] = budget[0] * f["fn"] / (
            f["tn"] + f["fn"]
        ) + budget[1] * f["fp"] / (f["tp"] + f["fp"])
        r, c = np.nonzero(mask)
        score = ranks[mask[r, c].astype(int) - 1, r // STEP, c // STEP].astype("i4")
        record["error_detection"] = binary(y[r, c] != (mask[r, c] == 2), -score)
        print(
            obj,
            "quota",
            budget,
            "errors",
            [
                (k, record[k]["fp"] + record[k]["fn"], record[k]["ink_precision"])
                for k in ("full", "inside", "ranked")
            ],
            flush=True,
        )
        locations, counts = np.unique(np.argwhere(y) // 640, axis=0, return_counts=True)
        top, left = np.minimum(
            locations[counts.argmax()] * 640, np.array(y.shape) - 640
        )
        record["crop_rc"] = [int(top), int(left)]
        sl = np.s_[top : top + 640, left : left + 640]
        pen.text(
            (6, 41 + row * 352),
            "PHerc" + obj + "     " + seg[:14],
            font_size=16,
            fill="white",
        )
        palette = np.array(
            [[16, 43, 62], [0, 0, 0], [235, 235, 235], [255, 136, 59], [64, 173, 255]],
            "u1",
        )
        for j, target in enumerate(
            [valid[sl].astype("u1") + y[sl], mask[sl], center[sl], selected[sl]]
        ):
            v = np.where(
                target == 0,
                0,
                np.where((target == 2) == y[sl], target, np.where(target == 2, 3, 4)),
            )
            page.paste(
                Image.fromarray(palette[v]).resize((318, 318)),
                (3 + 324 * j, 65 + 352 * row),
            )
    (OUT / "selection.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    page.save(OUT / "selection.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["fit", "test"])
    args = cli.parse_args()
    HOME.mkdir(exist_ok=True, parents=True)
    if args.mode == "fit":
        fit()
    else:
        evaluate(json.loads((OUT / "selector.json").read_text()))
