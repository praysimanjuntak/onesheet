"""One arm against another over several fit windows, with 95% intervals from drawing whole human annotations again.

Seeds are averaged first, then arcs, fibres and winding annotations within a window, then the windows.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_scores import SOURCE, lines


def shares(folder, arm):
    """Per kind of annotation: points that pass, averaged over the arm's seeds, and all points."""
    runs = [
        lines(p)
        for p in sorted(folder.glob(f"{arm}_s[0-9]"))
        if (p / "eval_pcls/satisfied_fitted.json").exists()
    ]
    if not runs:
        return None
    return {
        kind: {
            key: (np.mean([r[kind][key][0] for r in runs]), total)
            for key, (_, total) in runs[0][kind].items()
            if total
        }
        for kind in SOURCE
    } | {"seeds": len(runs)}


def compare(windows, a, b, draws=10_000):
    rng, result, pooled = np.random.default_rng(0), {}, []
    for name, folder in windows.items():
        x, y = shares(folder, a), shares(folder, b)
        if not (x and y):
            continue
        row, drawn = {"seeds": [x["seeds"], y["seeds"]]}, []
        for kind in SOURCE:
            gain = np.array([x[kind][k][0] - y[kind][k][0] for k in x[kind]])
            mine = np.array([x[kind][k][0] for k in x[kind]])
            total = np.array([t for _, t in x[kind].values()])
            pick = rng.integers(len(total), size=(draws, len(total)))
            drawn.append(gain[pick].sum(1) / total[pick].sum(1))
            row[kind] = {
                "score": float(mine.sum() / total.sum()),
                "gain": float(gain.sum() / total.sum()),
                "interval": np.percentile(drawn[-1], (2.5, 97.5)).tolist(),
            }
        row["mean"] = {
            "score": float(np.mean([row[k]["score"] for k in SOURCE])),
            "gain": float(np.mean([row[k]["gain"] for k in SOURCE])),
            "interval": np.percentile(np.mean(drawn, 0), (2.5, 97.5)).tolist(),
        }
        pooled.append(np.mean(drawn, 0))
        result[name] = row
    if pooled:
        result["all windows"] = {
            "gain": float(np.mean([r["mean"]["gain"] for r in result.values()])),
            "interval": np.percentile(np.mean(pooled, 0), (2.5, 97.5)).tolist(),
        }
    return result


def main(windows, pairs, out):
    folders = dict(w.split("=", 1) for w in windows)
    result = {}
    for pair in pairs:
        a, b = pair.split(":")
        done = compare({k: Path(v) for k, v in folders.items()}, a, b)
        result[pair] = done
        for name, row in done.items():
            m = row.get("mean", row)
            low, high = m["interval"]
            score = f"{100 * m['score']:5.1f}" if "score" in m else "     "
            print(
                f"{pair:32s} {name:14s} {score} {100 * m['gain']:+5.1f} ({100 * low:+.1f} to {100 * high:+.1f})",
                *(
                    f"{k.removeprefix('human ')} {100 * row[k]['gain']:+.1f}"
                    for k in SOURCE
                    if k in row
                ),
                row.get("seeds", ""),
            )
    if out:
        out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "pairs",
        nargs="+",
        help="arm:arm, like sparse_Glarge:sparse_V; first minus second",
    )
    cli.add_argument(
        "--windows",
        nargs="+",
        required=True,
        help="name=folder of runs, like z9900=runs z13400=runs2",
    )
    cli.add_argument("--out", type=Path)
    main(**vars(cli.parse_args()))
