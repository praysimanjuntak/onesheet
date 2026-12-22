"""Score both members of each Duet pair at one scroll-wide operating point."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from duet import PACK, SCROLLS, endpoints
from score import binary


def columns(table, key):
    return np.column_stack([table[s + "_" + key].to_numpy() for s in "ab"])


def sample_volume(table, volume, origin):
    """Index a ZYX prediction in native voxels; gather each touched chunk once."""
    if len(volume.shape) != 3:
        raise ValueError(
            "expected a 3D ZYX array, not a multiscale group or channel stack"
        )
    pts = np.rint(endpoints(table).reshape(-1, 3)[:, ::-1]).astype(int) - origin
    if (pts < 0).any() or (pts >= volume.shape).any():
        raise ValueError("prediction does not cover all pair endpoints at this origin")
    if not hasattr(volume, "chunks"):
        return volume[tuple(pts.T)].reshape(-1, 2)
    keys, inverse, counts = np.unique(
        pts // volume.chunks, axis=0, return_inverse=True, return_counts=True
    )
    scores = np.empty(len(pts), volume.dtype)
    for key, ids in zip(
        keys, np.split(np.argsort(inverse), counts.cumsum()[:-1]), strict=True
    ):
        block = volume.blocks[tuple(key)]
        scores[ids] = block[tuple((pts[ids] % volume.chunks).T)]
    return scores.reshape(-1, 2)


def threshold(ink, scores, recall, usable):
    pos = scores[ink & usable]
    k = len(pos) - int(np.ceil(recall * ink.sum()))
    if k < 0:
        return None
    return float(np.partition(pos, k)[k])


def ratio(num, den):
    return float(num / den) if den else None


def metrics(ink, narrow, scores, usable, cut):
    n = ink.sum(1)
    mixed, both, blank = n == 1, n == 2, n == 0
    paired = usable.all(1)
    fields = {
        "pairs": len(n),
        "mixed": int(mixed.sum()),
        "both": int(both.sum()),
        "blank": int(blank.sum()),
        "positives": int(ink.sum()),
        "narrow": int(narrow.sum()),
        "coverage": ratio(usable.sum(), usable.size),
        "ink_coverage": ratio((usable & ink).sum(), ink.sum()),
        "blank_coverage": ratio((usable & ~ink).sum(), (~ink).sum()),
    }
    # A rejected blank is not a true negative. Charge missing classifications as
    # errors, not as low scores; mixed-pair ordering is only defined on full pairs.
    use = mixed & paired
    group, labels = scores[use], ink[use]
    pos, neg = group[labels], group[~labels]
    fields.update(
        order=ratio((pos > neg).sum() + (pos == neg).sum() / 2, len(pos)),
        ap=binary(ink.ravel(), scores.ravel())["ap"]
        if usable.all() and ink.any() and not ink.all()
        else None,
    )
    if cut is None:
        return dict(
            fields,
            achieved=None,
            neighbor_error=None,
            both_recovered=None,
            blank_pair_error=None,
            narrow_recall=None,
        )
    marked = usable & (scores >= cut)
    missed_blank = (~ink) & (marked | ~usable)
    return dict(
        fields,
        achieved=ratio((ink & marked).sum(), ink.sum()),
        neighbor_error=ratio(missed_blank[mixed].sum(), mixed.sum()),
        both_recovered=ratio(marked[both].all(1).sum(), both.sum()),
        blank_pair_error=ratio(missed_blank[blank].any(1).sum(), blank.sum()),
        narrow_recall=ratio((marked & narrow).sum(), narrow.sum()),
    )


def strata(table):
    single = table["gap_votes"].to_numpy() >= 4
    d = table["distance"].to_numpy()
    return {
        "all": slice(None),
        "one_gap": single,
        "uncertain": ~single,
        "12-24": d < 24,
        "24-40": (d >= 24) & (d < 40),
        "40-56": d >= 40,
    }


def evaluate(table, scores, usable=None):
    y = columns(table, "ink").astype(bool)
    thin = columns(table, "narrow").astype(bool)
    if (
        scores.shape != y.shape
        or scores.dtype.kind not in "uif"
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "supply finite numeric scores shaped (number of pairs, 2), columns A then B"
        )
    if usable is None:
        usable = np.ones_like(y)
    if not y.any() or not (~y).any():
        raise ValueError("both ink classes required")
    groups = strata(table)
    rows = []
    for recall in (0.7, 0.8):
        cut = threshold(y, scores, recall, usable)
        for name, mask in groups.items():
            rows.append(
                dict(
                    target=recall,
                    cut=cut,
                    stratum=name,
                    **metrics(y[mask], thin[mask], scores[mask], usable[mask], cut),
                )
            )
    return rows


def bootstrap(table, scores, seed):
    """Refit the 80% recall threshold for each resampled collection of intact blocks.

    For each endpoint event, count successes by block at each observed threshold.
    A both-ink pair succeeds iff its minimum score clears the cutoff. Exact ties.
    """
    y = columns(table, "ink").astype(bool)
    thin = columns(table, "narrow").astype(bool)
    block = table["block"].to_numpy()
    groups = int(block.max()) + 1
    weights = np.random.default_rng(seed).multinomial(
        groups, np.full(groups, 1 / groups), size=1000
    )
    parts = {
        "neighbor_error": (scores[(y.sum(1) == 1)[:, None] & ~y], block[y.sum(1) == 1]),
        "both_recovered": (scores[y.all(1)].min(1), block[y.all(1)]),
        "narrow_recall": (scores[thin], np.repeat(block, thin.sum(1))),
    }
    # One sort per endpoint; binary search each replicate's weighted quantile.
    positives = scores[y]
    positive_blocks = np.repeat(block, y.sum(1))
    by_block = [np.sort(positives[positive_blocks == b]) for b in range(groups)]
    totals = weights @ np.bincount(positive_blocks, minlength=groups)
    grid = np.unique(positives)
    lo = np.zeros(len(weights), int)
    hi = np.full(len(weights), len(grid), int)
    while (lo + 1 < hi).any():
        mid = (lo + hi) // 2
        below = sum(
            w * np.searchsorted(s, grid[mid])
            for w, s in zip(weights.T, by_block, strict=True)
        )
        move = totals - below >= 0.8 * totals
        lo[move] = mid[move]
        hi[~move] = mid[~move]
    cuts = grid[lo]
    result = {}
    for name, (values, ids) in parts.items():
        den = weights @ np.bincount(ids, minlength=groups)
        below = sum(
            w * np.searchsorted(np.sort(values[ids == b]), cuts)
            for b, w in enumerate(weights.T)
        )
        result[name] = np.divide(
            den - below,
            den,
            out=np.full(len(den), np.nan),
            where=(den > 0) & (totals > 0),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scroll", choices=SCROLLS)
    parser.add_argument("--pack", type=Path, default=PACK)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--baseline", help="e.g. reader, argus, stos, lift9, soft-42, reader-plane"
    )
    inputs.add_argument(
        "--scores", type=Path, help="N x 2 .npy file, native Parquet row order"
    )
    inputs.add_argument(
        "--volume", type=Path, help="level-zero ZYX .npy or Zarr array (not group)"
    )
    parser.add_argument(
        "--origin", type=int, nargs=3, default=(0, 0, 0), metavar=("Z", "Y", "X")
    )
    fit = parser.parse_args()
    table = pq.read_table(fit.pack / f"{fit.scroll}.parquet")
    usable = None
    if fit.baseline:
        with np.load(fit.pack / f"{fit.scroll}-scores.npz") as data:
            name = fit.baseline
            if name in ("reader-reject", "argus-reject"):
                name = name.removesuffix("-reject")
                usable = ~data["competing"]
            if name == "competing" or name not in data:
                parser.error("unknown baseline; see README for available methods")
            scores = data[name]
    elif fit.scores:
        scores = np.load(fit.scores, allow_pickle=False)
    else:
        if fit.volume.suffix == ".npy":
            volume = np.load(fit.volume, mmap_mode="r")
        else:
            import zarr

            volume = zarr.open_array(fit.volume, mode="r")
        scores = sample_volume(table, volume, fit.origin)
    print(json.dumps(evaluate(table, scores, usable), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
