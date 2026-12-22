"""Compare whole-patch constraints to reviewed charts, accounting for spiral turns."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from cuts import HOME, read_scores
from piece_data import MANIFEST, SCORES, other_sources
from piece_external import AREA, charts, external_names, geometry
from piece_score import combine
from piece_witness import Band
from pieces import EIGHT, endpoints, quad_mask, select, tiled
from sources import digest, fetch
from split_mesh import LABELS

PLAN = Path(__file__).with_name("turns_protocol.json")


def unwrap(phase, mask):
    """Lift one connected quad grid. Contract each continuous half-turn to one graph node."""
    half = phase >= 0.5
    a, n = ndi.label(mask & half, structure=EIGHT)
    b, m = ndi.label(mask & ~half, structure=EIGHT)
    nodes = np.where(b, b + n, a)
    graph = [set() for _ in range(n + m + 1)]
    for dr, dc in ((0, 1), (1, -1), (1, 0), (1, 1)):
        head = np.s_[: mask.shape[0] - dr, max(0, -dc) : mask.shape[1] - max(0, dc)]
        tail = np.s_[dr:, max(0, dc) : mask.shape[1] - max(0, -dc)]
        connected = mask[head] & mask[tail]
        delta = phase[head] - phase[tail]
        shift = np.rint(delta)
        if np.any(connected & (np.abs(delta - shift) >= 0.25)):
            return None
        cross = connected & (nodes[head] != nodes[tail])
        links = np.column_stack(
            (nodes[head][cross], nodes[tail][cross], shift[cross].astype(np.int32))
        )
        for i, j, step in np.unique(links, axis=0):
            graph[i].add((j, step))
            graph[j].add((i, -step))
    offset = np.full(n + m + 1, np.nan)
    offset[1] = 0
    stack = [1]
    while stack:
        u = stack.pop()
        for v, step in graph[u]:
            expected = offset[u] + step
            if np.isnan(offset[v]):
                offset[v] = expected
                stack.append(v)
            elif offset[v] != expected:
                return None
    if not np.isfinite(offset[1:]).all():
        return None
    return phase + offset[nodes]


def angles(xyz, ok, axis):
    i, j = np.nonzero(ok)
    centres = (xyz[i, j] + xyz[i + 1, j] + xyz[i, j + 1] + xyz[i + 1, j + 1]) * 0.25
    x, y, z = centres.T
    dx = x - np.interp(z, axis[:, 2], axis[:, 0])
    dy = y - np.interp(z, axis[:, 2], axis[:, 1])
    phase = np.zeros(ok.shape)
    phase[i, j] = (np.arctan2(dy, dx) / (2 * np.pi)) % 1
    lift = unwrap(phase, ok)
    if lift is not None:
        rotated = unwrap((phase + 0.25) % 1, ok)
        if rotated is None or np.ptp((rotated - lift)[ok]) > 1e-6:
            raise ValueError("azimuth lift depends on branch convention")
    return centres, lift


def offsets(band, ref, points, lift):
    uv = band.project(points)
    pos = np.flatnonzero(np.isfinite(uv).all(1))
    i, j = np.minimum(uv[pos].astype(int), np.array(ref.shape) - 1).T
    d = ref[i, j] - lift[pos]
    accepted = np.abs(d - np.rint(d)) <= 0.1
    return pos[accepted], np.rint(d[accepted]).astype(np.int32)


def pair_mass(piece, turns):
    """With-replacement pair mass weighted by n, computed from equivalence classes."""
    n = len(turns)
    types, ids = np.unique(turns, return_inverse=True)
    kept = piece > 0
    both = int(kept.sum()) ** 2
    same_kept = int(np.square(np.bincount(ids[kept])).sum())
    pairs = piece[kept].astype(np.int64) * len(types) + ids[kept]
    key, count = np.unique(pairs, return_counts=True)
    per_piece = np.bincount(piece[kept])
    largest = np.zeros(len(per_piece), np.int64)
    np.maximum.at(largest, key // len(types), count)
    same = int(count @ count)
    return {
        "observations": n,
        "retained": int(kept.sum()),
        "minority": int(kept.sum() - largest.sum()),
        "same_joined": same / n,
        "bad_joined": int(per_piece @ per_piece - same) / n,
        "bad_both_kept": (both - same_kept) / n,
    }


def summarize(rows):
    methods = {key: combine([r[key] for r in rows]) for key in rows[0]}
    same, bad = methods["raw"]["same_joined"], methods["raw"]["bad_joined"]
    for data in methods.values():
        data["same_kept_fraction"] = data["same_joined"] / same
        if bad:
            data["bad_still_joined_fraction"] = data["bad_joined"] / bad
            data["bad_separated_fraction"] = (
                data["bad_both_kept"] - data["bad_joined"]
            ) / bad
        for k, v in data.items():
            if isinstance(v, float):
                data[k] = round(v, 6)
    return methods


def main():
    protocol = json.loads(PLAN.read_text())
    info = json.loads(MANIFEST.read_text())
    area = json.loads(AREA.read_text())
    if (
        digest(MANIFEST) != area["manifest_sha256"]
        or digest(LABELS) != info["sha256"]
        or digest(SCORES) != info["external_scores_sha256"]
    ):
        raise ValueError("geometry, proposals or frozen area control changed")
    pts = json.loads(
        fetch(
            protocol["axis"], HOME / "axis-paris.json", protocol["axis_sha256"]
        ).read_text()
    )["control_points"]
    axis = np.array(sorted([[p[k] for k in "xyz"] for p in pts], key=lambda p: p[2]))
    refs = []
    for grid in charts():
        _, ref = angles(grid, quad_mask((grid > 0).all(2)), axis)
        if ref is None:
            raise ValueError("reference chart has inconsistent winding")
        refs.append((Band(grid), ref))
    groups = other_sources()
    records = {}
    excluded = []
    with np.load(SCORES) as source, np.load(LABELS) as packs:
        for name, xyz, base in geometry(external_names(groups), info["patches"]):
            quads = quad_mask(base)
            if not quads.any():
                continue
            points, phi = angles(xyz, quads, axis)
            if phi is None:
                excluded.append(name)
                continue
            lifted = phi[quads]
            matches = [offsets(b, u, points, lifted) for b, u in refs]
            matches = [(pos, ids) for pos, ids in matches if len(pos)]
            if not matches:
                continue
            valid, maps = read_scores(source, name)
            v = endpoints(maps)
            masks = {"raw": base, "restore": packs[name], "tiles32": tiled(base)}
            for t in sorted({12, 19, area["matched"]}):
                masks[f"direct{t}"] = select(base & valid, v, t, t)
            item = {}
            for method, labels in masks.items():
                ids = np.where(quad_mask(labels), labels[:-1, :-1], 0)[quads].astype(
                    np.int32
                )
                item[method] = combine([pair_mass(ids[p], k) for p, k in matches])
            records[name] = item
    doc = {
        "protocol_sha256": digest(PLAN),
        "area_sha256": digest(AREA),
        "matched": area["matched"],
        "excluded_lift": excluded,
    }
    for label, names in {
        "external": list(records),
        **groups,
        "no_legacy": groups["overlap"] + groups["random"],
    }.items():
        hit = [n for n in names if n in records]
        lineages = {
            n.split("_region_")[0] for n in hit if records[n]["raw"]["bad_joined"] > 0
        }
        summary = {
            "with_support": len(hit),
            "with_conflict_lineages": len(lineages),
            "methods": summarize([records[n] for n in hit]) if hit else {},
        }
        doc[label] = summary
        print(label, len(hit), len(lineages), summary["methods"].get("restore"))
    Path("results/pieces-turns.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n"
    )
    (HOME / "turn-trials.json").write_text(json.dumps(records) + "\n")


if __name__ == "__main__":
    main()
