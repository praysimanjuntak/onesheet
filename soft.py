"""A confidence ladder for registered labels; weight is training mass, not a probability."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import minimum_filter

from controls import CASES
from core_check import masks
from core_data import BASE, PACK, STEP, read_png
from core_export import filter_groups
from duet import HOME, narrow
from duet_panels import label_panel, training_sheet
from pack import PACK as ORIGINAL
from pack import write_json
from references import SEGMENTS
from score import write_csv
from selector import TEST, official
from sources import ROOT, digest

SOFT = HOME / "soft"


def quarters(labels, flags=None):
    """Support radii 0/2/4/8; missing evidence never contributes a vote."""
    weights = (labels > 0).astype("u1")
    for start in range(0, len(labels), 512):
        lo, hi = max(0, start - 8), start + 520
        window = labels[lo:hi]
        target = weights[start : start + 512]
        inner = slice(start - lo, start - lo + len(target))
        for k in (1, 2):
            region = window == k
            for r in (2, 4, 8):
                target += minimum_filter(region, 2 * r + 1, mode="constant")[inner]
        if flags is not None:
            cells = flags[start // STEP : (start + len(target)) // STEP]
            view = target.reshape(len(cells), STEP, cells.shape[1], STEP)
            np.minimum(view, 1, out=view, where=cells[:, None, :, None] >= 2)
    return weights


def sparse_index():
    groups = defaultdict(list)
    for r in json.loads((ORIGINAL / "provenance.json").read_text())["sites"]:
        if r["split"] != "train":
            continue
        with np.load(ORIGINAL / "train/samples" / f"{r['site']}.npz") as f:
            seg, truth, rc = f["segment"], f["y"], np.floor(f["rc"] + 0.5).astype(int)
            xyz = f["xyz"][:, ::-1] + np.asarray(r["index"], "f4") * 128
        for i, sid in enumerate(r["segments"]):
            ids = np.flatnonzero(seg == i)
            if len(ids):
                groups[sid].append((r["site"], ids, truth[ids], rc[ids], xyz[ids]))
    return groups


def uniform_control(q, selected, rng):
    """Uniform draw from the same supported labels in one site/segment/class."""
    keep = np.zeros(len(q), bool)
    keep[rng.choice(np.flatnonzero(q), size=int(selected.sum()), replace=False)] = True
    return keep


def nine_b(samples, control, manifest):
    folder = HOME / "9b"
    folder.mkdir(exist_ok=True)
    raw = pq.read_table(
        ORIGINAL / "train/stos.parquet", filters=[("scroll", "=", "PHerc0009B")]
    )
    record = next(r for r in manifest if r["name"] == "PHerc0009B")
    for name, mask in (("soft", samples), ("uniform", control)):
        table = filter_groups(raw, mask)
        pq.write_table(table, folder / f"{name}.parquet", compression="zstd")
        write_json(folder / f"{name}.json", [{**record, "labels": f"{name}.parquet"}])
    rows = []
    for key in raw["scribble_id"].to_pylist():
        chosen = samples[key]
        if control[key].sum() != chosen.sum():
            raise ValueError(f"unmatched class count in {key}")
        rows.append(
            {
                "group": key,
                "source": len(chosen),
                "per_arm": int(chosen.sum()),
                "shared": int((chosen & control[key]).sum()),
            }
        )
    with (folder / "groups.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export():
    SOFT.mkdir(exist_ok=True, parents=True)
    tiles = json.loads((ROOT / "v3/train/tiles.json").read_text())
    crops = np.zeros((len(tiles), 384, 384), "u1")
    rows = []
    with (BASE / "canvases.csv").open() as stream:
        index = list(csv.DictReader(stream))
    with (PACK / "core.csv").open() as stream:
        core = {r["sid"]: r for r in csv.DictReader(stream)}
    groups = sparse_index()
    points = []
    sample, control = {}, {}
    rng = np.random.default_rng(4161226)
    comparator = np.random.default_rng(4161227)
    for row in index:
        sid = row["sid"]
        path, flags = BASE / f"{sid}.png", PACK / f"{sid}-views.png"
        if digest(path) != row["sha256"] or digest(flags) != core[sid]["views_sha256"]:
            raise ValueError(sid)
        labels = read_png(path)
        weights = quarters(labels, read_png(flags))
        hist = np.bincount(weights.ravel(), minlength=5)
        if hist[4] != int(core[sid]["core"]) or hist[1:].sum() != int(
            core[sid]["input"]
        ):
            raise ValueError(f"Core/Native support changed: {sid}")
        dest = SOFT / path.name
        Image.fromarray(weights).save(dest, compress_level=2)
        rows.append(
            dict(
                scroll=row["scroll"],
                sid=sid,
                label_sha256=row["sha256"],
                weight_sha256=digest(dest),
                **{f"q{n}": int(hist[n]) for n in range(1, 5)},
            )
        )
        for i, tile in enumerate(tiles):
            if tile["sid"] == sid:
                y, x = tile["y"], tile["x"]
                crops[i] = weights[y : y + 384, x : x + 384]
                if np.count_nonzero(crops[i]) != tile["n"]:
                    raise ValueError(tile)
        for site, ids, y, rc, zyx in groups.pop(sid, []):
            uv = tuple(rc.T)
            q = np.where(labels[uv] == y + 1, weights[uv], 0).astype("u1")
            # A fixed draw makes this usable by the unmodified STOS loader.
            # It approximates confidence sampling, not per-voxel loss weighting.
            chosen = rng.integers(4, size=len(q), dtype="u1") < q
            for k, label in enumerate(("no_ink", "ink")):
                if (y == k).any():
                    key = f"{site}:{sid}:{label}"
                    sample[key] = chosen[y == k]
                    if row["scroll"] == "PHerc0009B":
                        control[key] = uniform_control(
                            q[y == k], sample[key], comparator
                        )
            points.append(
                pa.table(
                    {
                        "site": [site] * len(ids),
                        "segment": [sid] * len(ids),
                        "point_id": ids.astype("i4"),
                        "ink": y,
                        "quarters": q,
                        "sampled": chosen,
                        "z": zyx[:, 0],
                        "y": zyx[:, 1],
                        "x": zyx[:, 2],
                    }
                )
            )
        print(sid, hist[1:], flush=True)
        del weights, labels
    if groups or not crops.any((1, 2)).all():
        raise ValueError("missing training segment")
    table = pa.concat_tables(points)
    pq.write_table(table, SOFT / "points.parquet", compression="zstd")
    groups = filter_groups(pq.read_table(ORIGINAL / "train/stos.parquet"), sample)
    pq.write_table(groups, SOFT / "stos.parquet", compression="zstd")
    manifest = json.loads((ORIGINAL / "train.json").read_text())
    for row in manifest:
        row["labels"] = "stos.parquet"
    write_json(SOFT / "train.json", manifest)
    nine_b(sample, control, manifest)
    counts = defaultdict(int)
    for name, arr in zip(
        groups["scroll"].to_pylist(), groups["points_zyx"], strict=True
    ):
        counts[name] += len(arr.values)
    np.savez_compressed(SOFT / "tiles.npz", quarters=crops)
    with (SOFT / "weights.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    stats = {
        "canvases": len(rows),
        "sampled_stos": dict(counts),
        "pixels_q1_to_q4": [sum(row[f"q{i}"] for row in rows) for i in range(1, 5)],
        "crops_q0_to_q4": np.bincount(crops.ravel(), minlength=5).tolist(),
        "anchors_q0_to_q4": np.bincount(
            table["quarters"].to_numpy(), minlength=5
        ).tolist(),
    }
    write_json(Path("results/soft.json"), stats)
    print(stats)


def comparison(truth, valid, proposed, q):
    q = q[valid]
    y = truth[valid]
    thin = narrow(np.where(valid, truth.astype("u1") + 1, 0))[valid]
    a = proposed[valid]
    results = []
    for mode, w in (("native", q > 0), ("core", q == 4), ("soft", q / 4)):
        ink, blank = a == 2, a == 1
        tp = float(w[ink & y].sum())
        fp = float(w[ink & ~y].sum())
        fn = float(w[blank & y].sum())
        random = sum(
            float(w[mask].sum()) * (y[mask] != k).mean()
            for k, mask in enumerate([blank, ink])
        )
        results.append(
            {
                "mode": mode,
                "mass": float(w.sum()),
                "ink_mass": tp + fp,
                "errors": fp + fn,
                "random_errors": float(random),
                "correct_ink": tp,
                "reference_ink": int(y.sum()),
                "narrow_mass": float(w[ink & thin].sum()),
                "narrow_reference": int(thin.sum()),
            }
        )
    return results


def references():
    rows, panels = [], []

    def record(obj, seg, truth, valid, proposed, sha):
        q = quarters(proposed)
        panels.append(label_panel(f"PHerc{obj}  /  {seg}", truth, valid, proposed, q))
        rows.extend(
            dict(segment=seg, sha256=sha, **r)
            for r in comparison(truth, valid, proposed, q)
        )
        print(seg, rows[-1], flush=True)

    for seg in (*SEGMENTS, *CASES["0841"]):
        obj = (
            "0841"
            if seg in CASES["0841"]
            else ("0343P" if seg.endswith("tifxyz") else "0139")
        )
        truth, valid, _, proposed, _, sha = masks(seg)
        record(obj, seg, truth, valid, proposed, sha)
        del truth, valid, proposed
    for obj, seg, scan in TEST:
        proposed, valid, truth, meta = official(obj, seg, scan)
        record(obj, seg, truth, valid, proposed, meta["source_sha256"])
        del truth, valid, proposed
    write_csv("soft-references.csv", rows)
    training_sheet(panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("export", "references"))
    (export if parser.parse_args().action == "export" else references)()
