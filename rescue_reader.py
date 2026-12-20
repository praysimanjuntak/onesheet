"""Learn ink scores from two frozen native maps. No teacher or annotation at inference."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import expit

from pack import write_json
from rescue_data import PLAN, PROTOCOL, TRAIN, fine_labels
from rescue_targets import ARMS, TARGETS
from score import OUT
from selector import logistic
from sources import digest

MODEL = OUT / "rescue-model.json"


def features(reader, argus):
    """Scores in [0,1]. Zero denotes missing inference and is excluded from context."""
    valid = (reader > 0) & (argus > 0)
    p, q = reader * valid, argus * valid
    yield p
    yield q
    yield p * q
    yield np.abs(p - q)
    for size in PLAN["windows"]:
        weight = uniform_filter(valid, size, mode="constant", output=np.float32)
        weight[weight <= 0] = 1
        means = []
        for a in (p, q):
            avg = uniform_filter(a, size, mode="constant") / weight
            means.append(avg)
            yield avg
            var = uniform_filter(a * a, size, mode="constant") / weight - avg * avg
            yield np.sqrt(np.maximum(var, 0))
        yield means[0] * means[1]


def train_set():
    with np.load(TARGETS / "alignment.npz") as data:
        groups, offsets = data["group"], data["offsets"]
        rc = [data[a + "_yx"] for a in ARMS]
    n = int(offsets[-1])
    y = np.zeros(n, "u1")
    permutation = np.empty(n, "i4")
    rng = np.random.default_rng(PLAN["seed"])
    source = json.loads((OUT / "rescue-manifest.json").read_text())
    if list(source["segments"]) != [s[:14] for s in PLAN["segments"]] or source[
        "protocol_sha256"
    ] != digest(PROTOCOL):
        raise ValueError("unexpected training segments or protocol")
    j = 0
    width = 4 + len(PLAN["windows"]) * 5
    x = np.empty((len(ARMS), n, width), "f4")
    for sid, meta in source["segments"].items():
        path = TRAIN / f"{sid}.npz"
        if digest(path) != meta["chips_sha256"]:
            raise ValueError("altered training input")
        with np.load(path) as f:
            maps, target, fine = f["scores"], f["target"], f["fine"]
        for k, scores in enumerate(maps):
            if groups[j : j + 2].tolist() != [f"{sid}:{k}:no_ink", f"{sid}:{k}:ink"]:
                raise ValueError("unpaired training sample")
            start, mid, end = offsets[j : j + 3]
            q = slice(start, end)
            y[mid:end] = 1
            permutation[q] = rng.permutation(y[q])
            pos = [tuple(r[q].T) for r in rc]
            for a, ij in enumerate(pos):
                if a == 0:
                    label = fine_labels(fine[k][ij])
                else:
                    label = target[k][ij]
                np.testing.assert_array_equal(label, y[q] + 1)
            for col, values in enumerate(features(*(scores[:2].astype("f4") / 255))):
                for a, ij in enumerate(pos):
                    x[a, q, col] = values[ij]
            j += 2
    if j != len(groups):
        raise ValueError("unused groups")
    return x, y, permutation


def fit():
    x, y, shuffled = train_set()
    # Same features, ridge and class budgets. Only label selection changes.
    models = {
        a: logistic(m, y, PLAN["ridge"]).tolist() for a, m in zip(ARMS, x, strict=True)
    }
    models["shuffled"] = logistic(x[1], shuffled, PLAN["ridge"]).tolist()
    state = {
        "protocol_sha256": digest(PROTOCOL),
        "alignment_sha256": digest(TARGETS / "alignment.npz"),
        "per_arm": len(y),
        "ink": int(y.sum()),
        "weights": models,
    }
    write_json(MODEL, state)
    print("per arm", len(y), int(y.sum()), "ink; trained", *models)


def load_weights():
    state = json.loads(MODEL.read_text())
    if digest(PROTOCOL) != state["protocol_sha256"]:
        raise ValueError("wrong protocol for trained head")
    return state["weights"]


def predict(reader, argus, models):
    """Process strips with a full context halo. Return uint16 maps, zero for no coverage."""
    if (
        reader.shape != argus.shape
        or reader.ndim != 2
        or any(a.dtype not in (np.uint8, np.uint16) for a in (reader, argus))
    ):
        raise ValueError("expected co-registered 2D uint8 or uint16 maps")
    w = np.array(list(models.values()), "f4")
    if (
        w.shape != (len(models), 5 + 5 * len(PLAN["windows"]))
        or not np.isfinite(w).all()
    ):
        raise ValueError("invalid model")
    out = np.zeros((len(w), *reader.shape), "u2")
    halo = max(PLAN["windows"]) // 2
    for start in range(0, len(reader), 192):
        stop = min(start + 192, len(reader))
        top = max(0, start - halo)
        sl = slice(top, stop + halo)
        inner = slice(start - top, stop - top)
        p, q = (m[sl].astype("f4") / np.iinfo(m.dtype).max for m in (reader, argus))
        supported = (p[inner] > 0) & (q[inner] > 0)
        if not supported.any():
            continue
        z = np.broadcast_to(w[:, 0, None, None], (len(w), *supported.shape)).copy()
        for v, coef in zip(features(p, q), w[:, 1:].T, strict=True):
            for dest, weight in zip(z, coef, strict=True):
                dest += weight * v[inner]
        np.copyto(
            out[:, start:stop],
            np.clip(np.rint(expit(z) * 65535), 1, 65535),
            casting="unsafe",
            where=supported,
        )
    return dict(zip(models, out, strict=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    commands.add_parser("fit")
    infer = commands.add_parser("predict")
    for key in ("reader", "argus", "output"):
        infer.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.mode == "fit":
        fit()
    else:
        maps = [np.load(path, mmap_mode="r") for path in (args.reader, args.argus)]
        result = predict(*maps, {"consensus": load_weights()["consensus"]})
        with args.output.open("xb") as f:
            np.save(f, result["consensus"])
