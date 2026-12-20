"""Score a folder of native ink score maps, one <sid>.npy or grayscale PNG per view."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("data/bench")


def metrics(hist):
    """Last axes: negative/positive, increasing score. Ties are indivisible."""
    n, p = hist[..., 0, ::-1], hist[..., 1, ::-1]
    tp, fp = p.cumsum(-1), n.cumsum(-1)
    total_p, total_n = tp[..., -1], fp[..., -1]
    if np.any(total_p == 0) or np.any(total_n == 0):
        raise ValueError("need both classes")
    split = (tp >= 0.8 * total_p[..., None]).argmax(-1)[..., None]
    fpr = np.take_along_axis(fp, split, axis=-1)[..., 0] / total_n
    return {
        "ap": (p * tp / np.maximum(1, tp + fp)).sum(-1) / total_p,
        "auc": 1 - ((fp - 0.5 * n) * p).sum(-1) / (total_p * total_n),
        "fpr": fpr,
    }


def summarize(rows, views, models):
    seen = {(r["sid"], r["model"]) for r in rows}
    if len(seen) != len(rows) or seen != {(sid, m) for sid in views for m in models}:
        raise ValueError("incomplete or repeated view")
    measures = {}
    for obj in dict.fromkeys(views.values()):
        per = {}
        for model in models:
            group = [r for r in rows if views[r["sid"]] == obj and r["model"] == model]
            per[model] = {
                k: float(np.mean([r[k] for r in group])) for k in ("ap", "auc", "fpr")
            }
        measures[obj] = per
    overall = {
        m: {
            k: float(np.mean([v[m][k] for v in measures.values()]))
            for k in ("ap", "auc", "fpr")
        }
        for m in models
    }
    return {"per_object": measures, "equal_object": overall}


def score(truth, scores):
    """Scores are in row-major order on the nonzero reference mask, no abstention."""
    if scores.dtype != np.uint16 or scores.shape != truth.shape or truth.ndim != 1:
        raise ValueError("expected a uint16 score for each labeled point")
    joint = (truth.astype("i4") - 1) * 65536 + scores
    hist = np.bincount(joint, minlength=131072).reshape(2, 65536)
    return {k: float(v) for k, v in metrics(hist).items()}


def pixels(image, keep):
    if image.shape != keep.shape:
        raise ValueError(
            f"expected a single native map {keep.shape}, got {image.shape}"
        )
    if image.dtype == np.uint16:
        return image[keep]
    if image.dtype == np.uint8:
        return image[keep].astype("u2") * 257
    if image.dtype.kind == "f" and image.min() >= 0 and image.max() <= 1:
        return np.rint(image[keep].astype("f8") * 65535).astype("u2")
    raise ValueError("expected uint8, uint16, or finite probabilities in [0,1]")


def prediction(folder, sid):
    files = [
        folder / (sid + ext)
        for ext in (".npy", ".png")
        if (folder / (sid + ext)).is_file()
    ]
    if len(files) != 1:
        raise ValueError(f"{folder}: expected exactly one {sid}.npy or {sid}.png")
    path = files[0]
    if path.suffix == ".npy":
        return np.load(path, mmap_mode="r", allow_pickle=False)
    from PIL import Image

    with Image.open(path) as im:
        if im.mode not in ("L", "I;16"):
            raise ValueError(
                f"{path}: expected a grayscale PNG, not color or palette indices"
            )
        return np.asarray(im)


def evaluate(folder):
    cases = json.loads((ROOT / "cases.json").read_text())
    rows = []
    for c in cases:
        sid = c["sid"]
        path = ROOT / "labels" / (sid + ".npy")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != c["label_sha256"]:
                raise ValueError("wrong reference grid: " + sid)
        label = np.load(path, mmap_mode="r", allow_pickle=False)
        keep = label != 0
        scores = pixels(prediction(folder, sid), keep)
        rows.append(
            {
                "sid": sid,
                "scroll": c["scroll"],
                "model": folder.name,
                "support": len(scores),
                **score(label[keep], scores),
            }
        )
    views = {c["sid"]: c["scroll"] for c in cases}
    return {"views": rows, **summarize(rows, views, [folder.name])}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(evaluate(cli.parse_args().folder), indent=2, allow_nan=False))
