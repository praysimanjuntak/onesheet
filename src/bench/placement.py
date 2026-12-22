"""Measure a fixed image-axis displacement without treating an ink reference as geometry."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift
from scipy.signal import correlate

from bench import ROOT, score, summarize
from bench_precision import verify
from field import RESULTS, cases, reference
from field_score import save
from rectina import HOME, _lite, checkpoint
from rectina_counts import BUDGETS, counts, curve, cutoff
from robust_mad import robust_u8
from sources import digest, fetch

SIZE = 384
PROTOCOL = Path(__file__).with_name("placement_protocol.json")


def _sums(a, size):
    ii = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]


def displacement(a, b):
    """Where b lies relative to a, positive down/right; no circular correlation."""
    if a.shape != b.shape or a.shape != (SIZE, SIZE):
        raise ValueError("expected two 384px maps")
    a, b = (v.astype("f8") for v in (a, b))
    template = (a - gaussian_filter(a, 24))[48:-48, 48:-48]
    template -= template.mean()
    field = (b - gaussian_filter(b, 24))[24:-24, 24:-24]
    size = len(template)
    var = _sums(field**2, size) - _sums(field, size) ** 2 / template.size
    den = np.sqrt((template**2).sum() * np.maximum(var, 0))
    if not np.isfinite(den).all() or not den.all():
        raise ValueError("cannot locate a flat or nonfinite patch")
    surface = correlate(field, template, mode="valid", method="fft") / den
    y, x = np.unravel_index(surface.argmax(), surface.shape)
    peak = surface[y, x]

    def refine(line, i):
        if i == 0 or i == len(line) - 1:
            return float(i - 24)
        left, mid, right = line[i - 1 : i + 2]
        curve = left - 2 * mid + right
        return i - 24 + (0.5 * (left - right) / curve if curve else 0.0)

    return np.array([refine(surface[:, x], y), refine(surface[y], x)]), float(peak)


def rotation(upright, back):
    """back is the second output already turned back to the original orientation."""
    delta, peak = displacement(back, upright)
    return delta / 2, peak


def samples(tiles, mini):
    y, x = mini
    pool = [
        i
        for i, (r, c) in enumerate(tiles)
        if r + SIZE <= y or c + SIZE <= x or r >= y + 256 or c >= x + 256
    ]
    return {
        pool[i]
        for i in np.rint(np.linspace(0, len(pool) - 1, min(8, len(pool)))).astype(int)
    }


def infer(name, threads, *, single_view=None):
    import torch

    from field_infer import ORIGINAL, export_reference

    if name == "reader_v3":
        info = ORIGINAL["checkpoints"][name]
        path = fetch(info["url"], HOME / "reader_v3.pth", info["sha256"])
    else:
        path = checkpoint(name)
    torch.set_num_threads(threads)
    meta = {"protocol_sha256": digest(PROTOCOL), "tiles": {}, "views": []}
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        run = export_reference(
            _lite("model").Local3DStem2DUNet(), path, (), tmp, SIZE, threads, meta
        )
    print(name, "verified FP32", meta["probe_rmse"], flush=True)
    h = np.hanning(SIZE).astype("f4")
    win = np.maximum(np.outer(h, h) / h.max() ** 2, 0.001)
    histograms = {}
    for c, mini in cases():
        sid = c["sid"]
        if single_view and sid != single_view:
            continue
        source = ROOT / "ct" / f"{sid}.npy"
        verify(source, c["ct_sha256"])
        ct = np.load(source, mmap_mode="r")
        label = reference(c)
        keep = label != 0
        total = np.zeros_like(label, dtype="f4")
        norm = np.zeros_like(total)
        selected = set() if single_view else samples(c["tiles"], mini)
        for i, (y, x) in enumerate(c["tiles"]):
            r = np.s_[y : y + SIZE, x : x + SIZE]
            image = robust_u8(ct[:, r[0], r[1]])[None, None]
            logits = run(image)
            if not np.isfinite(logits).all():
                raise ValueError(f"invalid prediction on {sid}")
            total[r] += win / (1 + np.exp(-np.clip(logits, -40, 40)))
            norm[r] += win
            if i in selected:
                back = run(image[..., ::-1, ::-1])[::-1, ::-1]
                dest = HOME / f"{name}-{sid}-{i}.npy"
                np.save(dest, np.stack((logits, back)))
                meta["tiles"][dest.name] = digest(dest)
        if not (norm[keep] > 0).all():
            raise ValueError(f"uncovered reference on {sid}")
        values = np.rint(total[keep] / norm[keep] * 65535).astype("u2")
        truth = label[keep]
        if single_view:
            return truth, values
        histograms[sid] = counts(truth, values)
        row = dict(model=name, sid=sid, scroll=c["scroll"], **score(truth, values))
        meta["views"].append(row)
        print(name, sid, len(c["tiles"]), len(selected), "rotation pairs", flush=True)
    if single_view:
        raise ValueError(f"unknown paired view: {single_view}")
    np.savez_compressed(RESULTS / f"placement-{name}.npz", **histograms)
    (RESULTS / f"placement-{name}.json").write_text(json.dumps(meta, indent=2) + "\n")


def extra_calls(truth, scores, target):
    calls = {}
    for name, values in scores.items():
        blank, _ = curve(counts(truth, values))
        calls[name] = values >= 65536 - cutoff(blank, target)
    extra = calls["m6"] & ~calls["m4"] & ~calls["reader_v3"]
    out = {}
    for name, mask in {**calls, "m6_only": extra}.items():
        ink = int(np.sum(truth[mask] == 2))
        out[name] = {"ink": ink, "non_ink": int(mask.sum()) - ink}
    return out


def overlap(threads):
    """Secondary z11 diagnostic: what M6 adds to two readers, not a tuned ensemble."""
    sid = "z11_hand_strokes_v1"
    scores, stats = {}, {}
    for name in ("m4", "reader_v3", "m6"):
        truth, values = infer(name, threads, single_view=sid)
        stats[name] = score(truth, values)
        if name != "m4":
            full = json.loads((RESULTS / f"placement-{name}.json").read_text())
            expected = next(r for r in full["views"] if r["sid"] == sid)
            if any(expected[k] != v for k, v in stats[name].items()):
                raise ValueError(f"inconsistent repeated {name} pass")
        scores[name] = values
    result = {
        "sid": sid,
        "matched_384": stats,
        "calls": {str(t): extra_calls(truth, scores, t) for t in BUDGETS},
    }
    (RESULTS / "placement-overlap.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def probe(a, b):
    own, _ = displacement(a, a)
    if np.max(abs(own)) > 0.01:
        raise ValueError("self-registration failed")
    d, corr = rotation(a, b)
    errors = []
    for amount in (-7, 7):
        u = shift(a, amount, order=0, mode="nearest")
        v = shift(b, -amount, order=0, mode="nearest")
        planted, _ = rotation(u, v)
        errors.extend(planted - d - amount)
    return [*d, corr, *errors]


def replay():
    names = ("reader_v3", "m6")
    keys = (
        "dy",
        "dx",
        "peak",
        "minus_y_error",
        "minus_x_error",
        "plus_y_error",
        "plus_x_error",
    )
    views, rows, per_view = {}, [], {}
    meta = {n: json.loads((RESULTS / f"placement-{n}.json").read_text()) for n in names}
    for m in meta.values():
        verify(PROTOCOL, m["protocol_sha256"])
    for c, mini in cases():
        sid = c["sid"]
        views[sid] = c["scroll"]
        sample = []
        for i in sorted(samples(c["tiles"], mini)):
            vectors, maps = [], []
            for name in names:
                path = HOME / f"{name}-{sid}-{i}.npy"
                verify(path, meta[name]["tiles"][path.name])
                a, b = np.load(path)
                vectors.extend(probe(a, b))
                maps.append(a)
            d, corr = displacement(maps[1], maps[0])
            measures = dict(
                zip([f"{n}_{k}" for n in names for k in keys], vectors, strict=True),
                v3_minus_m6_y=d[0],
                v3_minus_m6_x=d[1],
                direct_peak=corr,
            )
            y, x = c["tiles"][i]
            rows.append(dict(sid=sid, scroll=views[sid], row=y, col=x, **measures))
            sample.append(measures)
        if sample:
            per_view[sid] = {
                k: float(np.median([q[k] for q in sample])) for k in sample[0]
            }
    per_scroll = {}
    for scroll in sorted(set(views.values())):
        subset = [r for sid, r in per_view.items() if views[sid] == scroll]
        if not subset:
            raise ValueError("missing scroll for rotation control")
        per_scroll[scroll] = {
            k: float(np.mean([r[k] for r in subset])) for k in subset[0]
        }
    avg = {k: float(np.mean([r[k] for r in per_scroll.values()])) for k in measures}
    result = {
        "tiles": len(rows),
        "rotation_by_view": per_view,
        "rotation_by_scroll": per_scroll,
        "rotation_equal_scroll": avg,
        "controls_pass": all(
            abs(x) <= 1 for k, x in avg.items() if k.endswith("_error")
        ),
        "accuracy": summarize(
            [r for m in meta.values() for r in m["views"]], views, names
        ),
    }
    save("placement", rows, result)
    print(avg, result["controls_pass"], result["accuracy"]["equal_object"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=["reader_v3", "m6", "replay", "overlap"])
    cli.add_argument("--threads", type=int, default=3)
    args = cli.parse_args()
    if args.model == "replay":
        replay()
    elif args.model == "overlap":
        overlap(args.threads)
    else:
        infer(args.model, args.threads)
