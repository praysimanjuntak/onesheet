"""Scores of the fitted surfaces themselves: Johannes Pfeffer's spiralfiteval, papyrus share and roughness.

`scores` holds <window>-<fit>_s<seed>.json from `spiralfiteval score` and quality-<window>.json from surface_quality.py.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = {
    "checked, no tracks": "sparse_V",
    "checked patches, linked": "sparse_VL",
    "checked": "sparse_TV",
    "checked, tracks kept": "sparse_TVK",
    "tracks kept, a tenth of the weight": "sparse_TVKl",
    "tracks kept, then dropped": "sparse_TVKp",
    "tracks at the end": "sparse_VTp",
    "checked and cut traces": "sparse_VPclean",
    "checked and raw traces": "sparse_VPraw",
    "grown patches": "sparse_Glarge",
    "grown patches and healthy traces": "sparse_GH",
    "grown patches, checked and linked": "sparse_GL",
    "grown patches and healthy traces, linked": "sparse_GHL",
    "tracks only": "sparse_T",
    "nothing added": "sparse_A",
    "light tracks at the end": "sparse_VTlp",
    "no tracks, same extra steps": "sparse_Vp",
}
WINDOWS = {"w1": "z 9900-10900", "w2": "z 13400-14400", "w3": "z 8000-9000"}


def one(path, quality):
    d = json.loads(path.read_text())
    d = d[0] if isinstance(d, list) else d
    return {
        "slips per wrap": d["H1"]["slips_per_wrap"],
        "slips per wrap, 95% interval": d["H1"]["slips_ci95"],
        "human pairs a wrap apart": d["H1"]["adjacent_tests"],
        "every human pair exact": d["H1"]["exact"],
        "windings per human wrap": d["windings_per_wrap"]["ratio"],
        "sheet switches per 1,000 voxels of fibre": d["H2"]["per_1000_vox"],
        "two windings on one sheet": d["H5"]["duplicate"],
        "voxels between windings, median": d["H5"]["median"],
        **quality,
    }


def main(folder):
    out = {}
    for w, window in WINDOWS.items():
        # surface_quality.py needs the CT, so its scores can come later.
        file = folder / f"quality-{w}.json"
        whole = json.loads(file.read_text()) if file.exists() else {"fits": {}}
        quality = {
            Path(k).parts[-4]: {
                "on papyrus": v["on_papyrus"],
                "roughness, voxels": v["roughness_voxels"],
            }
            for k, v in whole["fits"].items()
        }
        fits = {}
        for arm, name in ARMS.items():
            each = {
                int(p.stem[-1]): one(p, quality.get(p.stem[3:], {}))
                for p in sorted(folder.glob(f"{w}-{name}_s[0-9].json"))
            }
            if each:
                mean = {
                    k: float(np.mean([v[k] for v in each.values() if k in v]))
                    for k in max(each.values(), key=len)
                    if "interval" not in k
                }
                fits[arm] = {"mean": mean, "each": each}
        if not fits:
            continue
        out[window] = {
            "papyrus share of the scroll, by chance": whole.get(
                "papyrus_share_of_volume"
            ),
            "fits": fits,
        }
        print("==", window)
        for k in next(iter(fits.values()))["mean"]:
            row = (f"{a} {v['mean'][k]:.4g}" for a, v in fits.items() if k in v["mean"])
            print(f"{k:42s}", " | ".join(row))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scores", type=Path)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    result = main(a.scores)
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n")
