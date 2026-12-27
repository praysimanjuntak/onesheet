"""Do cut patches help a spiral fit? Score finished fits on human annotations none of them saw.

`runs` holds one folder per fit, <arm>_s<seed>, scored by windcon's run_queue.sh with Villa's own test:
a point passes within 0.45 winding of its collection's winding and 6 voxels of that winding's surface.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from sources import digest

PLAN = Path(__file__).with_name("fit_protocol.json")
FAMILIES = {
    "default": {
        "none": "sparse_A",
        "raw": "sparse_Praw",
        "tiles": "sparse_Ptiles",
        "clean": "sparse_Pclean",
    },
    "tracks": {"none": "sparse_T", "raw": "sparse_TPraw", "clean": "sparse_TPclean"},
    "tracks kept": {
        "none": "sparse_T",
        "raw": "sparse_TKraw",
        "clean": "sparse_TKclean",
    },
    "checked patches": {
        "checked, no tracks": "sparse_V",
        "checked": "sparse_TV",
        "checked, tracks kept": "sparse_TVK",
        "tracks kept, a tenth of the weight": "sparse_TVKl",
        "tracks kept, then dropped": "sparse_TVKp",
        "tracks at the end": "sparse_VTp",
        "checked and cut traces": "sparse_VPclean",
        "checked and raw traces": "sparse_VPraw",
        "light tracks at the end": "sparse_VTlp",
        "no tracks, same extra steps": "sparse_Vp",
    },
    "no human work": {
        "nothing added": "sparse_A",
        "unchecked traces": "sparse_Praw",
        "the same, cut": "sparse_Pclean",
        "grown patches of every size": "sparse_G",
        "grown patches": "sparse_Glarge",
        "grown patches and healthy traces": "sparse_GH",
        "grown patches, checked and linked": "sparse_GL",
        "grown patches and healthy traces, linked": "sparse_GHL",
        "everything on top of people's patches": "sparse_VGH",
        "people's patches, to compare": "sparse_V",
        "people's patches, linked": "sparse_VL",
    },
    "everything": {
        "everything, no tracks": "full_A",
        "everything, tracks kept": "full_ATK",
    },
}
SOURCE = {
    "human arcs": "/same_windings.json",
    "human fibres": "/fibers/",
    "human winding annotations": "/relative_windings.json",
}
MAIN = (
    "human arcs",
    "human fibres",
    "human winding annotations",
    "other human patches",
)
# Label, arm, the arm it is measured against.
COMPARE = (
    ("graph_patches_worth_adding", "grown patches of every size", "nothing added"),
    (
        "graph_patches_against_unchecked_traces",
        "grown patches of every size",
        "unchecked traces",
    ),
    ("large_graph_patches_worth_adding", "grown patches", "nothing added"),
    ("large_against_unchecked_traces", "grown patches", "unchecked traces"),
    ("large_against_people", "grown patches", "people's patches, to compare"),
    (
        "all_automatic_against_people",
        "grown patches and healthy traces",
        "people's patches, to compare",
    ),
    ("linking_helps", "grown patches, checked and linked", "grown patches"),
    (
        "linked_against_people",
        "grown patches, checked and linked",
        "people's patches, to compare",
    ),
    (
        "linking_helps_the_mix",
        "grown patches and healthy traces, linked",
        "grown patches and healthy traces",
    ),
    (
        "linked_mix_against_people",
        "grown patches and healthy traces, linked",
        "people's patches, to compare",
    ),
    (
        "everything_on_top",
        "everything on top of people's patches",
        "people's patches, to compare",
    ),
    (
        "linking_helps_people",
        "people's patches, linked",
        "people's patches, to compare",
    ),
    (
        "linked_people_against_linked",
        "people's patches, linked",
        "grown patches, checked and linked",
    ),
    ("clean_beats_raw", "clean", "raw"),
    ("worth_adding", "clean", "none"),
    ("raw_against_none", "raw", "none"),
    ("clean_against_tiles", "clean", "tiles"),
    ("keeping_tracks", "checked, tracks kept", "checked"),
    ("tracks_useful", "checked, tracks kept", "checked, no tracks"),
    ("tracks_useful_at_16_voxels", "checked", "checked, no tracks"),
    ("tracks_useful", "everything, tracks kept", "everything, no tracks"),
    ("light_tracks_useful", "tracks kept, a tenth of the weight", "checked, no tracks"),
    ("late_tracks_useful", "tracks at the end", "no tracks, same extra steps"),
    (
        "late_light_tracks_useful",
        "light tracks at the end",
        "no tracks, same extra steps",
    ),
    ("cut_traces_on_top", "checked and cut traces", "checked, no tracks"),
    ("raw_traces_on_top", "checked and raw traces", "checked, no tracks"),
    ("cut_against_raw_on_top", "checked and cut traces", "checked and raw traces"),
    (
        "finish_without_tracks",
        "tracks kept, then dropped",
        "no tracks, same extra steps",
    ),
)
# What a family gets as input cannot score it.
HELD_OUT = {
    "checked patches": MAIN[:3],
    "no human work": MAIN[:3],
    "everything": MAIN[:2],
}


def share(rows, good, total):
    return sum(r[good] for r in rows) / sum(r[total] for r in rows)


def lines(run):
    """The human annotations by kind, each with its points that pass and all its points."""
    rows = json.loads((run / "eval_pcls/satisfied_fitted.json").read_text())["pcls"]
    return {
        kind: {
            (str(r["source_file"]).split("datasets/eval/")[-1], r["id"], r["name"]): (
                r["satisfied_points"],
                r["total_points"],
            )
            for r in rows
            if part in str(r["source_file"])
        }
        for kind, part in SOURCE.items()
    }


def interval(a, b, draws=10_000):
    """Gains by kind of annotation, with 95% intervals from drawing whole annotations again."""
    rng, out, means = np.random.default_rng(0), {}, []
    for kind in SOURCE:
        runs = [(a[s][kind], b[s][kind]) for s in sorted(set(a) & set(b))]
        keys = [k for k, (_, total) in runs[0][0].items() if total]
        gain = np.array([[x[k][0] - y[k][0] for x, y in runs] for k in keys]).mean(1)
        total = np.array([runs[0][0][k][1] for k in keys])
        pick = rng.integers(len(keys), size=(draws, len(keys)))
        drawn = gain[pick].sum(1) / total[pick].sum(1)
        means.append(drawn)
        out[kind] = {
            "gain": float(gain.sum() / total.sum()),
            "interval": np.percentile(drawn, (2.5, 97.5)).tolist(),
            "better": int((gain > 0).sum()),
            "worse": int((gain < 0).sum()),
        }
    return out | {
        "mean": {
            "gain": float(np.mean([v["gain"] for v in out.values()])),
            "interval": np.percentile(np.mean(means, 0), (2.5, 97.5)).tolist(),
        }
    }


def scores(run, held_out=MAIN):
    """Every score of the protocol, and the mean of those the fit never saw."""
    out = {
        kind: sum(good for good, _ in rows.values())
        / sum(total for _, total in rows.values())
        for kind, rows in lines(run).items()
    }
    file = run / "eval_patches/satisfied_fitted.json"
    patches = json.loads(file.read_text())["patches"] if file.exists() else []
    kinds = {
        "other human patches": [],
        "human patches cut from auto-grown ones": [],
        "band-seed patches": [],
    }
    for r in patches:
        if r["id"].startswith("band-seed"):
            kinds["band-seed patches"].append(r)
        elif r["id"].startswith("auto_grown"):
            kinds["human patches cut from auto-grown ones"].append(r)
        elif not r["id"].startswith("0000_"):
            kinds["other human patches"].append(r)
    out |= {k: share(v, "satisfied_area", "total_area") for k, v in kinds.items() if v}
    out["main"] = float(np.mean([out[k] for k in held_out]))
    own = json.loads((run / "satisfaction_metrics_fitted.json").read_text())
    out["its own patches"] = own.get("satisfied_area_fraction") or None
    return out


def beats(a, b):
    """The protocol's rule: ahead in every shared seed, by more than seeds of one arm differ."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    gain = {s: a[s]["main"] - b[s]["main"] for s in seeds}
    spread = max(float(np.ptp([v["main"] for v in x.values()])) for x in (a, b))
    mean = float(np.mean(list(gain.values())))
    return {
        "gain_by_seed": gain,
        "mean_gain": mean,
        "largest_spread_between_seeds": spread,
        "holds": bool(min(gain.values()) > 0 and mean > spread),
    }


def main(runs):
    result = {"protocol_sha256": digest(PLAN), "families": {}}
    for family, arms in FAMILIES.items():
        found = {
            arm: {
                int(p.name.rsplit("_s", 1)[1]): scores(p, HELD_OUT.get(family, MAIN))
                for p in sorted(runs.glob(f"{name}_s[0-9]"))
                if all(
                    (p / f"eval_{k}/satisfied_fitted.json").exists()
                    for k in ("pcls", "patches")[: 1 if family == "everything" else 2]
                )
            }
            for arm, name in arms.items()
        }
        found = {k: v for k, v in found.items() if v}
        marks = {
            k: {s: lines(runs / f"{arms[k]}_s{s}") for s in v} for k, v in found.items()
        }
        if not found:
            continue
        mean = {
            arm: {
                k: float(np.mean([v[k] for v in by.values()]))
                for k in next(iter(by.values()))
                if all(v[k] is not None for v in by.values())
            }
            for arm, by in found.items()
        }
        row = {
            "seeds": {k: sorted(v) for k, v in found.items()},
            "mean": mean,
            "each": found,
        }
        for label, a, b in COMPARE:
            if a in found and b in found:
                row[label] = beats(found[a], found[b]) | {
                    "by_annotation": interval(marks[a], marks[b])
                }
        result["families"][family] = row
        print("==", family)
        for k in (
            *MAIN,
            "main",
            *(k for k in next(iter(mean.values())) if k not in (*MAIN, "main")),
        ):
            print(
                f"{k:42s}",
                *(
                    f"{arm} {100 * m[k]:5.1f}" if k in m else f"{arm}   -  "
                    for arm, m in mean.items()
                ),
            )
        for label, a, b in COMPARE:
            if a in found and b in found:
                print(label, json.dumps(row[label]))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("--out", type=Path, help="write the full result here")
    a = cli.parse_args()
    done = main(a.runs)
    if a.out:
        a.out.write_text(json.dumps(done, indent=1) + "\n")
