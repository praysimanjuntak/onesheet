"""Use every supervised pixel, but aggregate at scroll level, not by pixel count."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from v3_data import HOME, PLAN, P

OUT = Path("results")
ARMS = PLAN["arms"]
KEYS = ["base"] + [f"{a}-{s}" for a in ARMS for s in PLAN["seeds"]]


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


def compare(labels, scores, origin):
    # Exact point scores at all 65536 released levels. Spatial CIs use a common
    # 11-bit histogram, to avoid resampling millions of correlated pixels.
    y, x = np.nonzero(labels)
    truth = labels[y, x].astype(np.int64) - 1
    pos = (y + origin[0]) // P * ((labels.shape[1] + origin[1]) // P + 1) + (
        x + origin[1]
    ) // P
    blocks, idx = np.unique(pos, return_inverse=True)
    q = 2048
    block_hist = []
    exact = []
    for score in scores:
        t = score[y, x]
        joint = truth * 65536 + t
        hist = np.bincount(joint, minlength=131072).reshape(2, 65536)
        exact.append({k: float(v) for k, v in metrics(hist).items()})
        hist = np.bincount(idx * (2 * q) + (joint >> 5), minlength=len(blocks) * 2 * q)
        block_hist.append(hist.reshape(len(blocks), 2, q))
    h = np.stack(block_hist, axis=1)
    rng = np.random.default_rng(912)
    draws = []
    # Paired within each window. Do not combine windows into a spurious CI
    # across the overlapping PHerc0841 surfaces.
    for _ in range(25):
        w = rng.multinomial(len(h), np.full(len(h), 1 / len(h)), size=40)
        weighted = (w.astype("f8") @ h.reshape(len(h), -1)).reshape(
            len(w), len(scores), 2, q
        )
        good = (weighted[:, 0].sum(-1) > 0).all(1)
        draws.append(metrics(weighted[good])["ap"])
    ap = np.concatenate(draws)
    groups = ap[:, 1:].reshape(len(ap), len(ARMS), -1).mean(2)
    result = {"blocks": len(blocks), "draws": len(ap)}
    for key, delta in [
        ("vs_base", groups[:, 1] - ap[:, 0]),
        ("vs_original", groups[:, 1] - groups[:, 0]),
    ]:
        result[key] = np.quantile(delta, [0.025, 0.975]).tolist()
    return exact, result


def edges(labels):
    """Return flattened (ink, no-ink) endpoints straddling a traced boundary.

    Eight consecutive supervised pixels of each class along one axis. No
    gaps, wrap-around or mask edges; diagonal boundaries can vote twice.
    """
    pairs = []
    for axis in (0, 1):
        a = labels if axis == 1 else labels.T
        left, right = a[:, :-1], a[:, 1:]
        y, x = np.nonzero((left != right) & (left > 0) & (right > 0))
        ok = (x >= 7) & (x + 8 < a.shape[1])
        y, x = y[ok], x[ok]
        l, r = a[y, x], a[y, x + 1]
        ok = np.ones(len(y), bool)
        for i in range(1, 8):
            ok &= (a[y, x - i] == l) & (a[y, x + 1 + i] == r)
        y, x = y[ok], x[ok]
        inside = np.where(l[ok] == 2, x - 7, x + 8)
        outside = np.where(l[ok] == 2, x + 8, x - 7)
        if axis == 1:
            pairs.append((y * labels.shape[1] + inside, y * labels.shape[1] + outside))
        else:
            pairs.append((inside * labels.shape[1] + y, outside * labels.shape[1] + y))
    return np.concatenate(pairs, axis=1)


def aggregate(rows):
    out = {}
    for model in ["base", *ARMS]:
        for obj in ("0841", "1447", "0343P"):
            group = [
                r
                for r in rows
                if r["scroll"] == obj and r["model"].split("-")[0] == model
            ]
            values = out.setdefault(model, {}).setdefault(obj, {})
            for key in ("ap", "auc", "fpr", "edge"):
                measured = [r[key] for r in group if r[key] is not None]
                values[key] = float(np.mean(measured)) if measured else None
        out[model]["unseen"] = {
            k: 0.5 * (out[model]["0841"][k] + out[model]["1447"][k])
            for k in ("ap", "auc", "fpr", "edge")
        }
    return out


def draw(c, labels, maps, prior):
    # Identical pre-selected 384x640 window. One scale from unmodified V3,
    # not independently stretched per reader or chosen after seeing a gain.
    y, x = np.subtract(prior["origin"], c["origin"])
    h, w = 384, 640
    roi = np.s_[y : y + h, x : x + w]
    ref = labels[roi]
    if ref.shape != (h, w):
        raise ValueError("strip not covered")
    canvas = Image.new("RGB", (2 * w + 12, 2 * h + 72), "#101417")
    pen = ImageDraw.Draw(canvas)
    truth = np.array([[16, 43, 62], [0, 0, 0], [255, 255, 255]], dtype="u1")[ref]
    # Individual first-seed reads (not ensembles).
    choices = [0, 1, 1 + len(PLAN["seeds"])]
    low, high = np.percentile(maps[0][roi][ref > 0], [50, 99.5])
    images = [Image.fromarray(truth)]
    for idx in choices:
        gray = np.clip((maps[idx][roi] - low) * (255 / (high - low)), 0, 255).astype(
            "u1"
        )
        images.append(Image.fromarray(gray))
    titles = [
        "Reference (blue = ignored)",
        "Reader V3",
        "V3 + original",
        "V3 + corrected",
    ]
    for i, (title, im) in enumerate(zip(titles, images, strict=True)):
        left = i % 2 * (w + 12)
        top = i // 2 * (h + 36)
        pen.text(
            (left + 6, top + 8),
            f"PHerc{c['scroll']} / {c['sid']}    {title}",
            font_size=16,
            fill="white",
        )
        canvas.paste(im, (left, top + 32))
    canvas.save(OUT / f"v3-{c['sid']}.png")


def main():
    data = HOME / "test"
    old = {c["segment"]: c for c in json.loads((OUT / "controls.json").read_text())}
    rows = []
    intervals = {}
    for c in json.loads((data / "cases.json").read_text()):
        sid = c["sid"]
        labels = np.load(data / f"{sid}-labels.npy")
        if (
            np.count_nonzero(labels) != c["n"]
            or np.count_nonzero(labels == 2) != c["ink"]
        ):
            raise ValueError(sid)
        maps = [
            np.load(HOME / "maps" / f"{sid}-{key}.npy", mmap_mode="r") for key in KEYS
        ]
        if any(m.shape != labels.shape or m.dtype != np.uint16 for m in maps):
            raise ValueError(f"bad predictions {sid}")
        exact, intervals[sid] = compare(labels, maps, c["origin"])
        inside, outside = edges(labels)
        for key, m, pred in zip(KEYS, exact, maps, strict=True):
            fg, bg = pred.ravel()[inside], pred.ravel()[outside]
            # Some references leave an ignored band around every stroke.
            edge = (
                float((fg > bg).mean() + 0.5 * (fg == bg).mean()) if len(fg) else None
            )
            rows.append(
                dict(
                    scroll=c["scroll"],
                    sid=sid,
                    model=key,
                    n=c["n"],
                    ink=c["ink"],
                    **m,
                    edges=len(fg),
                    edge=edge,
                )
            )
        draw(c, labels, maps, old[c["segment"]])
        print(sid, [round(m["ap"], 5) for m in exact], flush=True)
    with (OUT / "v3.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = aggregate(rows)
    print(json.dumps(summary, indent=2))
    (OUT / "v3.json").write_text(
        json.dumps(
            {"metrics": summary, "ap_intervals": intervals}, indent=2, allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
