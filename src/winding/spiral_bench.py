"""CPU replay of the public PHerc0332 slice-line measure. No fitting, resampling or tuning."""

import csv
import hashlib
import json
import platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sample_spiral import get_theta

from fast_spiral import fast_transform
from sources import digest, fetch, session
from spiral_slice import END, HOME, MODELS, PLAN, SOURCE, START, grid, public_fit

RESULTS = Path("results")


def _line(seq):
    url = SOURCE["root"] + SOURCE["lines"].format(seq=seq)
    with session().get(url, timeout=(10, 60)) as r:
        r.raise_for_status()
        sha = hashlib.sha256(r.content).hexdigest()
        rows = r.json()["line_points"][::8]
    points = np.array(
        [p["position"] if isinstance(p, dict) else p for p in rows], dtype="f8"
    )
    return sha, np.ascontiguousarray(points[:, ::-1] / 4, dtype="f4")


def lines():
    first, last = SOURCE["seq_range"]
    with ThreadPoolExecutor(3) as pool:
        hashes, parts = zip(*pool.map(_line, range(first, last + 1)))
    if (
        hashlib.sha256("".join(hashes).encode()).hexdigest()
        != SOURCE["line_sha256_chain"]
    ):
        raise ValueError("unexpected line collection")
    points = np.concatenate(parts)
    if (
        len(parts) != 51
        or len(points) != 152139
        or not ((points[:, 0] >= START + 2) & (points[:, 0] < END - 2)).all()
    ):
        raise ValueError("different scoring population")
    return torch.from_numpy(points), np.cumsum(list(map(len, parts)))[:-1]


def winding(sp, pitch, breaks):
    theta, yx = get_theta(sp[:, 1:])
    radius = torch.linalg.norm(yx, dim=-1).numpy()
    angle = np.concatenate([np.unwrap(t) for t in np.split(theta.numpy(), breaks)])
    return (radius - angle / (2 * np.pi) * pitch) / pitch


def score(turns, breaks):
    if not np.isfinite(turns).all():
        raise ValueError("nonfinite winding")
    rows = []
    for seq, w in enumerate(np.split(turns, breaks), SOURCE["seq_range"][0]):
        delta = abs(w - np.median(w))
        ok = delta <= 3
        jumps = (abs(np.diff(w)) > 0.5) & ok[1:] & ok[:-1]
        rows.append(
            {
                "seq": f"{seq:06d}",
                "points": len(w),
                "scored": int(ok.sum()),
                "n025": int((delta < 0.25).sum()),
                "n05": int((delta < 0.5).sum()),
                "jumps": int(jumps.sum()),
            }
        )
    total = {
        k: sum(row[k] for row in rows)
        for k in ("points", "scored", "n025", "n05", "jumps")
    }
    total["off_model"] = total["points"] - total["scored"]
    for key in ("025", "05"):
        total["f" + key] = total["n" + key] / total["scored"]
        total["f" + key + "_cens"] = total["n" + key] / total["points"]
    return total, rows


def paired_time(stock, native, points):
    implementations = {"stock": stock, "native": native}
    times = {k: [] for k in implementations}
    for func in implementations.values():
        func(points)
    for rep in range(5):
        for k in reversed(implementations) if rep % 2 else implementations:
            start = perf_counter()
            implementations[k](points)
            times[k].append(round((perf_counter() - start) * 1000, 4))
    baseline, measured = (float(np.median(v)) for v in times.values())
    return {
        "medians_ms": [baseline, measured],
        "runs_ms": times,
        "speedup": baseline / measured,
    }


def displacement(a, b):
    d = torch.linalg.norm(a - b, dim=-1).numpy()
    if not np.isfinite(d).all():
        raise ValueError("nonfinite displacement")
    return {"n": len(d), "p99": float(np.quantile(d, 0.99)), "maximum": float(d.max())}


def jumps(w, breaks):
    result = []
    for part in np.split(w, breaks):
        ok = abs(part - np.median(part)) <= 3
        result.append((abs(np.diff(part)) > 0.5) & ok[:-1] & ok[1:])
    return np.concatenate(result)


def evaluate(name, seed, points, breaks):
    label = f"{name}-s{seed}"
    info = MODELS[name]
    url = f"{SOURCE['root']}{name}/results/s{seed}/scores_trim.json"
    ref = json.loads(
        fetch(url, HOME / (label + ".json"), info["score"][seed - 1]).read_text()
    )["slice"]["windows"]["all"]
    model, sent = public_fit(name, seed)
    pitch = model.get_dr_per_winding().item()
    stock, native = model.get_slice_to_spiral_transform(), fast_transform(model)
    positions = grid(pitch, 50, 2890, 16)[:, :192].reshape(-1, 3)
    item = {
        "pitch": pitch,
        "range_bytes": sent,
        "checkpoint_bytes": info["bytes"],
        "published": {
            k: ref[k]
            for k in ("f025", "f05", "scored", "points", "off_model", "jumps_per_1k")
        },
    }
    item["forward"] = paired_time(stock, native, points[:3072])
    item["inverse"] = paired_time(stock.inv, native.inv, positions)
    item["inverse"].update(displacement(stock.inv(positions), native.inv(positions)))
    predictions = [
        torch.cat([fn(x) for x in points.split(4096)]) for fn in (stock, native)
    ]
    item["forward"].update(displacement(*predictions))
    w, v = [winding(p, pitch, breaks) for p in predictions]
    item["jump_changes"] = int(np.count_nonzero(jumps(w, breaks) != jumps(v, breaks)))
    print(
        label,
        "speed",
        *(round(item[d]["speedup"], 2) for d in ["forward", "inverse"]),
        flush=True,
    )
    return item, w, v


def check_reference(measured, published):
    """Both kernels can agree in the wrong physical frame."""
    if (
        measured["points"] != published["points"]
        or abs(measured["scored"] - published["scored"]) > 4
        or any(abs(measured[k] - published[k]) > 0.0002 for k in ("f025", "f05"))
    ):
        raise ValueError("stock slice-line replay disagrees with published scores")


def decide(fits, scores):
    checks = {}
    for d in ["forward", "inverse"]:
        checks[d + "_median_speedup"] = float(
            np.median([f[d]["speedup"] for f in fits.values()])
        )
    checks["passes"] = bool(
        min(checks.values()) >= 2
        and all(
            f[d]["p99"] <= 0.02
            and f[d]["maximum"] <= 0.25
            and abs(scores[key]["f025"] - scores[key + "-native"]["f025"]) <= 0.0002
            for key, f in fits.items()
            for d in ("forward", "inverse")
        )
    )
    checks["blend_passes"] = all(
        scores[f"main+fr20-s{s}"][m] >= scores[f"fr20-s{s}"][m] + 0.01
        and scores[f"main+fr20-s{s}"][m] > scores["fr20-seeds"][m]
        for s in (1, 2)
        for m in ("f025", "f025_cens")
    )
    return checks


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    points, breaks = lines()
    scores, fits, stock = {}, {}, {}
    table = []

    def record(label, w):
        scores[label], rows = score(w, breaks)
        table.extend({"method": label, **r} for r in rows)

    for seed in (1, 2):
        for name in MODELS:
            key = f"{name}-s{seed}"
            fits[key], w, native = evaluate(name, seed, points, breaks)
            stock[key] = w
            record(key, w)
            check_reference(scores[key], fits[key]["published"])
            record(key + "-native", native)
            print(
                key,
                "stock / native f025",
                scores[key]["f025"],
                scores[key + "-native"]["f025"],
                flush=True,
            )
        for name in ("main", "wc21"):
            record(
                f"{name}+fr20-s{seed}",
                0.5 * (stock[f"{name}-s{seed}"] + stock[f"fr20-s{seed}"]),
            )
    for name in MODELS:
        record(name + "-seeds", 0.5 * (stock[name + "-s1"] + stock[name + "-s2"]))
    report = {
        "protocol_sha256": digest(PLAN),
        "torch": torch.__version__,
        "host": platform.platform(),
        "threads": torch.get_num_threads(),
        "fits": fits,
        "scores": scores,
        "decision": decide(fits, scores),
    }
    # Keep derived point scores locally for follow-up comparisons, never the source lines.
    np.savez(HOME / "spiral-turns.npz", breaks=breaks, **stock)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "spiral.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (RESULTS / "spiral-lines.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(report["decision"])


if __name__ == "__main__":
    main()
