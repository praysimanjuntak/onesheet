"""After scoring, identify conflicting pieces for review, and select examples by fixed rules."""

import json
from pathlib import Path

import numpy as np

from cuts import HOME, PATCHES, read_scores
from piece_data import MANIFEST, SCORES, other_sources
from piece_external import charts, external_names, geometry
from piece_inputs import PAIRS
from piece_turns import PLAN, angles, offsets
from piece_witness import Band, witness
from pieces import endpoints, quad_mask, select
from sources import fetch
from split_mesh import LABELS

FLAGS = HOME / "piece-review.json"
CASES = HOME / "piece-cases.json"
ORDINARY = HOME / "ordinary-cases.json"


def joined(ids, a, b):
    return (ids[a] > 0) & (ids[a] == ids[b])


def development_flags(masks, meta):
    """Exclude pieces joining any confirmed transition, including uncapped events."""
    events = json.loads(
        (PATCHES.parent / "results/switchbench_natural_v1_events.json").read_text()
    )["events"]
    flags = {}
    for name, info in meta.items():
        if info["cohort"] != "switch":
            continue
        labels = masks[name]
        state = ["development"] * info["pieces"]
        for event in events:
            if event["patch"] != name or event["status"] != "confirmed":
                continue
            for t in event["transitions"]:
                a, b = map(np.asarray, sorted((t["rc_a"], t["rc_b"])))
                step = np.sign(b - a)
                for length in (0, 4):
                    i, j = a - length * step, b + length * step
                    if (i < 0).any() or (j >= labels.shape).any():
                        continue
                    k = labels[tuple(i)]
                    if k and k == labels[tuple(j)]:
                        state[k - 1] = "conflict"
        flags[name] = state
    return flags


def draw_cases(pools):
    rng = np.random.default_rng(2212)
    cases = []
    for pool in pools:
        key = str(rng.choice(sorted(pool)))
        a, b = pool[key][rng.integers(len(pool[key]))]
        cases.append(
            {
                "source": key,
                "a": a,
                "b": b,
                "sources_in_group": len(pool),
                "eligible_in_source": len(pool[key]),
                "eligible_in_group": sum(map(len, pool.values())),
            }
        )
    return cases


def main():
    cfg = json.loads(PLAN.read_text())
    pts = json.loads(
        fetch(cfg["axis"], HOME / "axis-paris.json", cfg["axis_sha256"]).read_text()
    )["control_points"]
    axis = np.array(sorted([[p[k] for k in "xyz"] for p in pts], key=lambda p: p[2]))
    refs = []
    for grid in charts():
        _, ref = angles(grid, quad_mask((grid > 0).all(2)), axis)
        refs.append((Band(grid), ref))
    meta = json.loads(MANIFEST.read_text())["patches"]
    flags = {}
    pools = [{} for _ in range(3)]
    ordinary = [{} for _ in range(3)]
    ray = []
    rng = np.random.default_rng(2212)
    counts = {"conflict": 0, "supported": 0, "unresolved": 0}
    surfaces = 0
    with np.load(LABELS) as masks, np.load(SCORES) as scores:
        for name, xyz, base in geometry(external_names(other_sources()), meta):
            raw = quad_mask(base)
            labels = masks[name]
            ids = labels.ravel()
            valid, maps = read_scores(scores, name)
            direct = select(base & valid, endpoints(maps), 12, 12).ravel()
            observed = np.zeros(int(labels.max()) + 1, int)
            mixed = np.zeros_like(observed, bool)
            cells = np.where(quad_mask(labels), labels[:-1, :-1], 0)[raw]
            centres, lift = angles(xyz, raw, axis)
            for band, ref in refs:
                a, b, bad = witness(band, xyz, base)
                ours, cut = joined(ids, a, b), joined(direct, a, b)
                mixed[ids[a[bad & ours]]] = True
                for status in (False, True):
                    ix = np.flatnonzero(bad == status)
                    if not len(ix):
                        continue
                    ix = rng.choice(ix, size=min(32, len(ix)), replace=False)
                    steps = a[ix, None] + np.arange(9) * ((b[ix] - a[ix]) // 8)[:, None]
                    ray.append((xyz.reshape(-1, 3)[steps], bad[ix], ours[ix], cut[ix]))
                mid = (a + b) // 2
                r, c = np.divmod(mid, xyz.shape[1])
                z = xyz[:, :, 2].ravel()
                eligible = (
                    (abs(z[a] - z[b]) <= 16)
                    & (r >= 6)
                    & (r + 6 < xyz.shape[0])
                    & (c >= 6)
                    & (c + 6 < xyz.shape[1])
                )
                apart = (ids[a] > 0) & (ids[b] > 0) & ~ours
                for pool, extra, kind in zip(
                    pools,
                    ordinary,
                    (bad & apart & cut, bad & ours, ~bad & apart),
                    strict=True,
                ):
                    if meta[name]["cohort"] != "legacy" and kind.any():
                        extra.setdefault(name, []).extend(
                            np.column_stack((a[kind], b[kind])).tolist()
                        )
                    take = eligible & kind
                    if take.any():
                        pool.setdefault(name, []).extend(
                            np.column_stack((a[take], b[take])).tolist()
                        )
                if lift is None:
                    continue
                ix, turns = offsets(band, ref, centres, lift[raw])
                which = cells[ix]
                low = np.full(len(observed), np.inf)
                high = -low
                np.minimum.at(low, which, turns)
                np.maximum.at(high, which, turns)
                mixed |= low < high
                np.maximum(
                    observed, np.bincount(which, minlength=len(observed)), out=observed
                )
            state = np.where(
                mixed[1:],
                "conflict",
                np.where(observed[1:] >= 100, "supported", "unresolved"),
            )
            flags[name] = state.tolist()
            for tag in counts:
                counts[tag] += int((state == tag).sum())
            surfaces += int("supported" in state)
    np.savez(
        PAIRS,
        **{
            k: np.concatenate(v)
            for k, v in zip(("xyz", "bad", "ours", "cut"), zip(*ray), strict=True)
        },
    )
    cases = draw_cases(pools)
    ORDINARY.write_text(json.dumps(draw_cases(ordinary), indent=2) + "\n")
    with np.load(LABELS) as masks:
        dev = development_flags(masks, meta)
    flags.update(dev)
    FLAGS.write_text(json.dumps(flags, separators=(",", ":")) + "\n")
    conflicts = sum(v.count("conflict") for v in dev.values())
    CASES.write_text(json.dumps(cases, indent=2) + "\n")
    print("Review", counts, surfaces, "sources")
    print(cases)
    Path("results/pieces-review.json").write_text(
        json.dumps(
            {
                "classification": counts,
                "sources_with_support": surfaces,
                "dev_conflicts": conflicts,
                "cases": cases,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
