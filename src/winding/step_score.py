"""Compare density-weighted jumps that stay with the released detector at equal false alarms."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from bridge import HOME
from slip import kept_steps, ranked
from slip_field import decode, density
from slip_followup import group
from slip_score import load
from sources import digest

PROTOCOL = Path(__file__).with_name("step_protocol.json")
RATES = (0.2, 0.3, 0.4, 0.6, 0.8)
SHIFTS = 16
FLOOR = 4


def grids(bench, raw):
    """Points, normals and sheet density of each mesh."""
    sheets, start = density(bench.geometry), 0
    for name, points in bench.geometry.items():
        mask = np.isfinite(points).all(2)
        stop = start + np.count_nonzero(mask)
        normals = np.full(points.shape, np.nan, "f4")
        normals[mask] = decode(raw[start:stop])
        rho = np.full(mask.shape, np.nan, "f4")
        rho[mask] = sheets[start:stop]
        yield name, points, normals, rho
        start = stop


def reweighted(points, normals, rho, values):
    """Our edge maps with the known densities replaced."""
    rho = rho.copy()
    rho[np.isfinite(rho)] = values
    return kept_steps(points, normals, rho)


def detectors(bench, raw, released, patches):
    """Edge maps per detector and mesh: ours, the released one, and explanatory controls."""
    out = {"released": {k: released[k] for k in patches}}
    rng = np.random.default_rng(20260925)
    for name, points, normals, rho in grids(bench, raw):
        shifts = rng.random(SHIFTS)
        if name not in patches:
            continue
        known = rho[np.isfinite(rho)]
        ours = kept_steps(points, normals, rho)
        plain = reweighted(points, normals, rho, 1 / 13)
        middle = np.median(known) if len(known) else 0
        arms = {
            "kept": ours,
            "no density": plain,
            "one density per mesh": reweighted(points, normals, rho, middle),
            "density alone": tuple(
                10 * np.divide(a, b, out=np.zeros_like(a), where=b > 0)
                for a, b in zip(ours, plain)
            ),
        }
        for i, shift in enumerate(shifts):
            arms[f"moved density {i}"] = reweighted(
                points, normals, rho, np.roll(known, int(shift * len(known)))
            )
        for arm, maps in arms.items():
            out.setdefault(arm, {})[name] = maps
    return out


class Trace:
    """Scores of counted events, false alarms and all markers, so any cutoff is a lookup."""

    def __init__(self, bench, maps, patches, counted):
        from tools.switchbench_kit.scoring import CONFIRMED, near

        radius = bench.mm
        rows = {"hit": [], "false": [], "all": []}
        for k, name in enumerate(patches):
            xyz, score = ranked(bench.geometry[name], maps[name], FLOOR)
            events = bench.events[name]
            for e in events:
                if e.status == CONFIRMED and e.index in counted:
                    close = score[near(e.points, xyz, radius)] if len(xyz) else score
                    rows["hit"].append((close.max() if len(close) else -np.inf, k))
            if not len(xyz):
                continue
            rows["all"] += [(s, k) for s in score]
            runs = np.zeros(len(xyz), int)
            for run in bench.negatives[name]:
                if run.status == CONFIRMED:
                    runs += near(run.verts, xyz, radius)
            if events:
                runs[near(np.concatenate([e.points for e in events]), xyz, radius)] = 0
            rows["false"] += [(s, k) for s, n in zip(score, runs) for _ in range(n)]
        for key, pairs in rows.items():
            pairs = np.array(sorted(pairs, reverse=True), float).reshape(-1, 2)
            setattr(self, key, (pairs[:, 0], pairs[:, 1].astype(int)))

    def cutoff(self, kind, budget, weight):
        """Loosest score with at most `budget` markers of this kind strictly above it."""
        score, patch = getattr(self, kind)
        past = np.searchsorted(weight[patch].cumsum(), budget, side="right")
        return score[past] if past < len(score) else -np.inf

    def count(self, kind, cutoff, weight):
        score, patch = getattr(self, kind)
        return weight[patch][score > cutoff].sum()


def mean_recall(trace, weight, mm):
    """Mean recall over a range of false-alarm rates, cutoffs chosen on these patches."""
    events = weight[trace.hit[1]].sum()
    clean = (weight * mm).sum()
    hits = [
        trace.count("hit", trace.cutoff("false", int(r * clean / 100), weight), weight)
        for r in RATES
    ]
    return np.mean(hits) / events


def compare(traces, mm):
    """Mean recall per arm and our paired gain, redrawing patches and cutoffs together."""
    moved = [k for k in traces if k.startswith("moved density")]
    arms = [k for k in traces if k not in moved] + ["moved density"]

    def row(weight):
        value = {k: mean_recall(t, weight, mm) for k, t in traces.items()}
        value["moved density"] = np.mean([value[k] for k in moved])
        return np.array([value[k] for k in arms])

    rng = np.random.default_rng(20260925)
    n = len(mm)
    draws = np.array(
        [row(np.bincount(rng.integers(n, size=n), minlength=n)) for _ in range(10000)]
    )
    point, ours = row(np.ones(n, int)), arms.index("kept")
    return {
        arm: {
            "mean_recall": round(float(point[i]), 4),
            "gain_of_kept_and_patch_interval": [
                round(float(v), 4)
                for v in (
                    point[ours] - point[i],
                    *np.percentile(draws[:, ours] - draws[:, i], [2.5, 97.5]),
                )
            ],
        }
        for i, arm in enumerate(arms)
    }


def switches_at_equal_markers(traces, n):
    """Counted hits when both raise as many markers in total, judged or not."""
    one = np.ones(n, int)
    out = {}
    for cutoff in (19, 17.4, 16):
        budget = traces["released"].count("all", np.nextafter(cutoff, 0), one)
        out[str(cutoff)] = {
            "markers": int(budget),
            **{
                k: int(
                    traces[k].count("hit", traces[k].cutoff("all", budget, one), one)
                )
                for k in ("released", "kept")
            },
        }
    return out


def tight_runs(bench, raw, maps, patches, cutoffs):
    """Clean-run false alarms per 100 mm by sheet spacing; under 12 voxels is tight."""
    from tools.switchbench_kit.scoring import near

    spacing = {}
    for name, points, _, rho in grids(bench, raw):
        known = np.isfinite(rho)
        if name in patches and known.any():
            spacing[name] = cKDTree(points[known]), 1 / rho[known]
    out = {}
    for arm, cutoff in cutoffs.items():
        bins = {"under 12": [0, 0.0], "12 to 15": [0, 0.0], "15 and over": [0, 0.0]}
        markers = {
            k: ranked(bench.geometry[k], maps[arm][k], cutoff)[0] for k in patches
        }
        for run in bench.confirmed_negatives():
            if run.patch not in spacing:
                continue
            tree, gap = spacing[run.patch]
            width = np.median(gap[tree.query(run.verts)[1]])
            row = bins[list(bins)[int(width >= 12) + int(width >= 15)]]
            row[1] += run.length_mm
            xyz, events = markers[run.patch], bench.events[run.patch]
            if len(xyz):
                bad = near(run.verts, xyz, bench.mm)
                if events:
                    bad &= ~near(
                        np.concatenate([e.points for e in events]), xyz, bench.mm
                    )
                row[0] += int(bad.sum())
        out[arm] = {
            k: {
                "false_alarms": n,
                "mm": round(mm, 1),
                "per_100mm": round(100 * n / mm, 3),
            }
            for k, (n, mm) in bins.items()
        }
    return out


def official(bench, maps, cutoff, patches, strata, base=None):
    """Unmodified SwitchBench score of one cutoff, plus where uncounted markers land."""
    from tools.switchbench_kit.alarms import from_xyz
    from tools.switchbench_kit.scoring import CONFIRMED, near, score

    markers = {
        k: ranked(bench.geometry[k], maps[k], cutoff)[0].tolist()
        if k in patches
        else []
        for k in bench.patches
    }
    report = score(bench, from_xyz(bench, markers, "OneSheet kept step"))
    rejected = 0
    for name in patches:
        xyz = np.array(markers[name]).reshape(-1, 3)
        kinds = {True: [], False: []}
        for e in bench.events[name]:
            kinds[e.status == CONFIRMED].append(e.points)
        if len(xyz) and kinds[False]:
            close = near(np.concatenate(kinds[False]), xyz, bench.mm)
            if kinds[True]:
                close &= ~near(np.concatenate(kinds[True]), xyz, bench.mm)
            rejected += int(close.sum())
    row = group(report, set(patches), base, strata)
    row["markers_only_near_rejected_candidates"] = rejected
    return row, {r["patch"]: r for r in report["patches"]}, markers


def main(subset):
    from tools.switchbench_kit.scoring import CONFIRMED, cap_selection

    plan = json.loads(PROTOCOL.read_text())
    bench, raw, released = load()
    root = HOME / "switch"
    strata = json.loads(
        (root / "results/switchbench_natural_v1_leaderboard/strata_sf.json").read_text()
    )
    patches = sorted(
        {
            e["patch"]
            for t in ("events", "negatives")
            for e in bench.raw[t]
            if e["subset"] == subset and e["status"] == "confirmed"
        }
    )
    maps = detectors(bench, raw, released, set(patches))
    counted = cap_selection(bench, 3, 20260925)
    traces = {k: Trace(bench, v, patches, counted) for k, v in maps.items()}
    mm = np.array(
        [
            sum(r.length_mm for r in bench.negatives[p] if r.status == CONFIRMED)
            for p in patches
        ]
    )
    one = np.ones(len(patches), int)
    result = {
        "protocol_sha256": digest(PROTOCOL),
        "subset": subset,
        "patches": len(patches),
        "curve": compare(traces, mm),
        "equal_total_markers": switches_at_equal_markers(traces, len(patches)),
    }
    largest = max(
        patches, key=lambda p: sum(e.status == CONFIRMED for e in bench.events[p])
    )
    rest = np.array([p != largest for p in patches]).astype(int)
    result["without_largest_patch"] = {
        "patch": largest,
        **{
            k: round(float(mean_recall(traces[k], rest, mm)), 4)
            for k in ("released", "kept")
        },
    }
    for name, cutoff in plan.get("cutoffs", {}).items():
        count = traces["kept"].count("false", cutoff, one)
        step = 80
        while traces["released"].count("false", step / 10, one) > count:
            step += 1
        control, rows, _ = official(bench, maps["released"], step / 10, patches, strata)
        ours, _, markers = official(bench, maps["kept"], cutoff, patches, strata, rows)
        if ours["false_alarms"] != count:
            raise ValueError("lookup and official false alarms differ")
        result[name] = {
            "cutoff": cutoff,
            "kept": ours,
            "released_loosened_to": step / 10,
            "released_loosened": control,
            "clean_runs_by_spacing": tight_runs(
                bench,
                raw,
                maps,
                patches,
                {"kept": cutoff, "released": step / 10},
            ),
        }
        (root / f"step-{subset}-{name}.json").write_text(json.dumps(markers) + "\n")
    result["released_as_published"] = official(
        bench, maps["released"], 19, patches, strata
    )[0]
    print(json.dumps(result, indent=1))
    if subset == "new":
        Path("results/step.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    return result


if __name__ == "__main__":
    main(sys.argv[1])
