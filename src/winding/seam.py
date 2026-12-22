"""Same-sheet geometry of the two public PHerc0846B 3D label sets and z11's seam.

Labels never enter accept(); they are tallied only after every geometric outcome.
"""

import csv
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from fresh import picture_uv, sample_mesh
from sources import digest, fetch, mesh

PROTOCOL = Path(__file__).with_name("seam_protocol.json")
PLAN = json.loads(PROTOCOL.read_text())
ACCEPT, SURFACE, SEAM = PLAN["accept"], PLAN["surface"], PLAN["seam"]
RESULTS = Path("results")
OUTCOMES = ("abstained", "failed", "accepted")
FIELDS = (
    "stratum", "seam_cells", "z11_z", "z11_y", "z11_x", "wsm_z", "wsm_y", "wsm_x",
    "z11_picture_y", "z11_picture_x", "wsm_picture_y", "wsm_picture_x", "shift_vox",
    "offset_z11_normal_vox", "offset_wsm_normal_vox", "abs_cos", "mutual", "accepted",
)


def dot(a, b):
    return np.abs(np.einsum("...i,...i", a, b))


def terms(delta_zyx, na, nb):
    """|delta|, |delta . na|, |delta . nb| and |na . nb| on unit normals; NaN if null."""
    delta, na, nb = (np.asarray(v, "f8") for v in (delta_zyx, na, nb))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        ua, ub = (n / np.linalg.norm(n, axis=-1, keepdims=True) for n in (na, nb))
        return np.linalg.norm(delta, axis=-1), dot(delta, ua), dot(delta, ub), dot(ua, ub)


def accept(delta_zyx, na, nb, mutual):
    """Conservative same-sheet test of finite mutual pairs from geometry alone."""
    shift, oa, ob, cos = terms(delta_zyx, na, nb)
    off = ACCEPT["max_normal_offset_vox"]
    # Any NaN (null normal, non-finite input) fails every comparison below.
    return (
        np.asarray(mutual, bool)
        & (shift <= ACCEPT["max_shift_vox"])
        & (oa <= off)
        & (ob <= off)
        & (cos >= ACCEPT["min_abs_cos"])
    )


def quantiles(a, ps=(0, 0.001, 0.01, 0.05, 0.25, 0.5)):
    return {f"{p:g}": round(float(v), 5) for p, v in zip(ps, np.quantile(a, ps))}


def median(a):
    a = a[np.isfinite(a)]
    return round(float(np.median(a)), 3) if len(a) else None


def bins(s):
    a = np.abs(s[np.isfinite(s)])
    edges = SURFACE["offset_bins_vox"]
    counts = np.bincount(np.searchsorted(edges, a), minlength=len(edges) + 1)
    names = [f"{lo:g}-{hi:g}" for lo, hi in zip([0, *edges], [*edges, SURFACE["radius_vox"]])]
    return dict(zip(names, counts.tolist())) | {"none": int(len(s) - len(a))}


def load(name):
    """Pinned points, mesh and provenance of one source; fetched only if absent."""
    src = PLAN["sources"][name]
    home = Path(src["cache"])
    base = PLAN["hf"] + PLAN["revision"] + "/" + src["path"]
    for path, sha in src["files"].items():
        fetch(base + path, home / path.removeprefix("labels_3d/").replace(".tifxyz", ""), sha)
    meta = json.loads((home / "provenance.json").read_text())
    if meta["surface"]["mesh_x_tif_sha256"] != src["files"]["surface.tifxyz/x.tif"]:
        raise ValueError(f"{name} provenance names another mesh")
    with np.load(home / "points.npz") as data:
        pts = {k: data[k] for k in ("zyx", "normal_zyx", "label", "picture_yx")}
    return meta, mesh(home / "surface"), pts


def check(name, meta, grid, pts):
    """Re-derive every supplied point on its own mesh; return its mesh cell."""
    y, x = pts["picture_yx"].T
    # z11: rows reversed and cropped (fresh.py); WSM: "mesh_row = y / 5.0 ; mesh_col = x / 5.0".
    uv = picture_uv(y, x, meta) if name == "z11" else np.column_stack((y, x)) / 5.0
    allowed = [0, 1] if name == "z11" else [1]
    if len(y) != meta["labels_3d"]["n_points"] or not np.isin(pts["label"], allowed).all():
        raise ValueError(f"{name} points disagree with provenance")
    if np.abs(np.linalg.norm(pts["normal_zyx"], axis=1) - 1).max() > 1e-3:
        raise ValueError(f"{name} normals are not unit")
    err, cos, missing = 0.0, [], 0
    for k in range(0, len(y), 500_000):
        sl = slice(k, k + 500_000)
        ok, pos, n = sample_mesh(grid, uv[sl])
        missing += int(np.count_nonzero(~ok))
        err = max(err, float(np.linalg.norm(pos[:, ::-1] - pts["zyx"][sl][ok], axis=1).max()))
        cos.append(np.einsum("ij,ij->i", n[:, ::-1], pts["normal_zyx"][sl][ok]))
    if err > 1e-3:
        raise ValueError(f"{name} points leave their mesh by {err} voxels")
    cos = np.concatenate(cos)
    report = {
        "points": len(y),
        "ink": int(np.count_nonzero(pts["label"] == 1)),
        "without_complete_cell": missing,
        "max_position_error_vox": round(err, 6),
        "normal_abs_cos_to_mesh": quantiles(np.abs(cos)),
        "normal_along_mesh_share": round(float(np.mean(cos > 0)), 5),
    }
    return np.floor(uv).astype(np.int32), report


def cells(grid):
    """Complete-cell centres and analytic unit normals (zyx) with cell row/col."""
    r, c = np.mgrid[: len(grid) - 1, : grid.shape[1] - 1].reshape(2, -1)
    ok, pos, n = sample_mesh(grid, np.column_stack((r, c)) + 0.5)
    return r[ok], c[ok], pos[:, ::-1].astype("f8"), n[:, ::-1].astype("f8")


def surface(p, n, tree, centres, normals):
    """Signed offset to the other mesh along its normal, same-sheet flag, foot."""
    s, same, j = np.full(len(p), np.nan), np.zeros(len(p), bool), np.empty(len(p), np.intp)
    for k in range(0, len(p), 1 << 19):  # bounds the temporaries to ~120 MB
        sl = slice(k, k + (1 << 19))
        d, j[sl] = tree.query(p[sl], distance_upper_bound=SURFACE["radius_vox"])
        hit = k + np.flatnonzero(np.isfinite(d))
        q = normals[j[hit]]
        s[hit] = np.einsum("ij,ij->i", p[hit] - centres[j[hit]], q)
        same[hit] = accept(s[hit, None] * q, n[hit], q, True)
    return s, same, j


def locate(grid, meta, tree, foot, foot_n, cell_n):
    """The documented seam: the longest open z11 cut with a sheet-sized gap."""
    valid = (grid > 0).all(2)
    holes, _ = ndi.label(~valid, np.ones((3, 3)))
    region, _ = ndi.label(valid)
    main = np.bincount(region.ravel())[1:].argmax() + 1
    r, c = np.nonzero(valid[:, :-2] & ~valid[:, 1:-1] & valid[:, 2:])
    a, b = (grid[r, k][:, ::-1].astype("f8") for k in (c, c + 2))
    gap = np.linalg.norm(b - a, axis=1)
    (da, fa), (db, fb) = (tree.query(p, distance_upper_bound=SURFACE["radius_vox"]) for p in (a, b))
    comp = holes[r, c + 1]
    ok = (region[r, c] == main) & (region[r, c + 2] == main) & (gap > SEAM["gap_vox"])
    ok &= np.isfinite(da) & np.isfinite(db)
    counts = np.bincount(comp[ok], minlength=holes.max() + 1)
    ranked = np.argsort(-counts, kind="stable")[:5]
    candidates = []
    for i in ranked:
        rows, cols = np.nonzero(holes == i)
        candidates.append({
            "component": int(i),
            "nodes": len(rows),
            "mesh_rows": [int(rows.min()), int(rows.max())],
            "mesh_cols": [int(cols.min()), int(cols.max())],
            "row_crossings": int(np.count_nonzero(comp == i)),
            "counted_crossings": int(counts[i]),
            "median_gap_vox": median(gap[comp == i]),
        })
    seam = holes == ranked[0]
    sel = ok & (comp == ranked[0])
    # Gap along the mean z11 normal of the complete cells just left and right of the cut;
    # c is the left node, c + 1 the cut, c + 2 the right node.
    inner = sel & (c >= 1) & (c + 2 < cell_n.shape[1]) & (r < len(cell_n))
    n = cell_n[r[inner], c[inner] - 1] + cell_n[r[inner], c[inner] + 2]
    jump = dot(b[inner] - a[inner], n / np.linalg.norm(n, axis=1, keepdims=True))
    tangent = np.sqrt(np.maximum(gap[inner] ** 2 - jump**2, 0))
    qa, qb, na, nb = foot[fa[sel]], foot[fb[sel]], foot_n[fa[sel]], foot_n[fb[sel]]
    sa = np.einsum("ij,ij->i", a[sel] - qa, na)
    sb = np.einsum("ij,ij->i", b[sel] - qb, nb)
    m = na + nb
    apart = qb - qa
    height, width = meta["picture_frame"]["grid_full_hw"]
    top, left = meta["picture_frame"]["offset_yx"]
    rows, cols = np.nonzero(seam)
    py = height - 1 - top - rows * (height - 1) / (height // 4 - 1)
    px = cols * (width - 1) / (width // 4 - 1) - left
    mid = (a[sel] + b[sel]) / 2
    report = {
        "component": int(ranked[0]),
        "candidates": candidates,
        "picture_y": [round(float(py.min())), round(float(py.max()))],
        "picture_x": [round(float(px.min())), round(float(px.max()))],
        "native_zyx_min": np.round(mid.min(0), 1).tolist(),
        "native_zyx_max": np.round(mid.max(0), 1).tolist(),
        "z11_gap_vox": quantiles(gap[sel], (0.25, 0.5, 0.75)),
        "z11_jump_crossings": int(np.count_nonzero(np.isfinite(jump))),
        "z11_jump_along_normal_vox": quantiles(jump[np.isfinite(jump)], (0.25, 0.5, 0.75)),
        "z11_jump_tangential_vox": quantiles(tangent[np.isfinite(tangent)], (0.25, 0.5, 0.75)),
        "wsm_foot_separation_vox": quantiles(np.linalg.norm(apart, axis=1), (0.25, 0.5, 0.75)),
        "wsm_foot_separation_along_normal_vox": quantiles(
            dot(apart, m / np.linalg.norm(m, axis=1, keepdims=True)), (0.25, 0.5, 0.75)
        ),
        "offset_left_node_vox": quantiles(sa, (0.25, 0.5, 0.75)),
        "offset_right_node_vox": quantiles(sb, (0.25, 0.5, 0.75)),
        "wsm_between_sides_share": round(float(np.mean(sa * sb < 0)), 4),
        "wsm_within_1p5_of_left_share": round(float(np.mean(np.abs(sa) <= 1.5)), 4),
        "wsm_within_1p5_of_right_share": round(float(np.mean(np.abs(sb) <= 1.5)), 4),
    }
    return seam, report


def sides(seam, complete):
    """Signed cell distance from the seam (-left, +right) in rows where it is one run."""
    k = SEAM["band_nodes"]
    out = np.zeros(complete.shape, "i2")
    split = 0
    for r in np.flatnonzero(seam[: len(complete)].any(1)):
        cs = np.flatnonzero(seam[r])
        if cs[-1] - cs[0] != len(cs) - 1:
            split += 1
            continue
        left = np.flatnonzero(np.cumprod(complete[r, max(cs[0] - 1 - k, 0) : max(cs[0] - 1, 0)][::-1]))
        out[r, cs[0] - 2 - left] = -1 - left
        right = np.flatnonzero(np.cumprod(complete[r, cs[-1] + 1 : cs[-1] + 1 + k]))
        out[r, cs[-1] + 1 + right] = 1 + right
    return out, split


def bands(d):
    near = SEAM["near_nodes"]
    return {
        "left_near": (d < 0) & (d >= -near),
        "left_far": d < -near,
        "right_near": (d > 0) & (d <= near),
        "right_far": d > near,
    }


def tally(mask, s, same, outcome=None):
    out = {"n": int(np.count_nonzero(mask))}
    if outcome is not None:
        out |= {k: int(np.count_nonzero(outcome[mask] == i)) for i, k in enumerate(OUTCOMES)}
    return out | {
        "surface_same": int(np.count_nonzero(same[mask])),
        "offsets": bins(s[mask]),
        "median_signed_offset_vox": median(s[mask]),
    }


def review_rows(stratum, a, b, na, nb, mutual, accepted, pic_a=None, pic_b=None, dist=None):
    shift, oa, ob, cos = terms(a - b, na, nb)
    rows = []
    for k in range(len(a)):
        rows.append({
            "stratum": stratum,
            "seam_cells": "" if dist is None else int(dist[k]),
            **dict(zip(FIELDS[2:8], np.round(np.r_[a[k], b[k]], 3).tolist())),
            "z11_picture_y": "" if pic_a is None else int(pic_a[k, 0]),
            "z11_picture_x": "" if pic_a is None else int(pic_a[k, 1]),
            "wsm_picture_y": "" if pic_b is None else int(pic_b[k, 0]),
            "wsm_picture_x": "" if pic_b is None else int(pic_b[k, 1]),
            "shift_vox": round(float(shift[k]), 3),
            "offset_z11_normal_vox": round(float(oa[k]), 3),
            "offset_wsm_normal_vox": round(float(ob[k]), 3),
            "abs_cos": round(float(cos[k]), 5),
            "mutual": "" if mutual is None else int(mutual[k]),
            "accepted": int(accepted[k]),
        })
    return rows


def main():
    (meta_a, grid_a, A), (meta_b, grid_b, B) = load("z11"), load("wsm")
    for key in ("volume", "um_per_px"):
        if meta_a[key] != meta_b[key]:
            raise ValueError(f"sources differ in {key}")
    cell_a, check_a = check("z11", meta_a, grid_a, A)
    _, check_b = check("wsm", meta_b, grid_b, B)
    za, zb = A.pop("zyx").astype("f8"), B.pop("zyx").astype("f8")
    na, nb = A["normal_zyx"], B["normal_zyx"]

    # Point matching: nearest partner within max_shift (inclusive) in each direction.
    bound = np.nextafter(ACCEPT["max_shift_vox"], np.inf)
    da, ja = cKDTree(zb).query(za, distance_upper_bound=bound)
    db, jb = cKDTree(za).query(zb, distance_upper_bound=bound)
    wi = np.flatnonzero(np.isfinite(db))
    wj = jb[wi]
    wmut = ja[wj] == wi
    delta = za[wj] - zb[wi]
    if not np.allclose(np.linalg.norm(delta, axis=1), db[wi], rtol=0, atol=1e-9):
        raise ValueError("tree distances disagree with positions")
    wacc = accept(delta, na[wj], nb[wi], wmut)
    wnorm = accept(delta, na[wj], nb[wi], True)
    zi = np.flatnonzero(np.isfinite(da))
    zj = ja[zi]
    zacc = accept(za[zi] - zb[zj], na[zi], nb[zj], jb[zj] == zi)
    pairs = np.sort(wj[wacc] * len(zb) + wi[wacc])
    if not np.array_equal(pairs, np.sort(zi[zacc] * len(zb) + zj[zacc])):
        raise ValueError("accepted pairs differ between directions")
    out_a = np.zeros(len(za), "u1")
    out_a[zi] = 1 + zacc
    out_b = np.zeros(len(zb), "u1")
    out_b[wi] = 1 + wacc
    shift, oa, ob, cos = terms(delta, na[wj], nb[wi])
    raw = np.einsum("ij,ij->i", na[wj], nb[wi])
    del da, db, delta
    off = ACCEPT["max_normal_offset_vox"]
    rejected = ~wacc
    matching = {
        "z11_points": {k: int(np.count_nonzero(out_a == i)) for i, k in enumerate(OUTCOMES)},
        "wsm_points": {k: int(np.count_nonzero(out_b == i)) for i, k in enumerate(OUTCOMES)},
        "wsm_side_pairs": {
            "naive": len(wi),
            "mutual_only": int(np.count_nonzero(wmut)),
            "normal_only": int(np.count_nonzero(wnorm)),
            "conservative": int(np.count_nonzero(wacc)),
        },
        "failed_reasons_non_exclusive": {
            "not_mutual": int(np.count_nonzero(rejected & ~wmut)),
            "offset_z11_normal": int(np.count_nonzero(rejected & ~(oa <= off))),
            "offset_wsm_normal": int(np.count_nonzero(rejected & ~(ob <= off))),
            "abs_cos": int(np.count_nonzero(rejected & ~(cos >= ACCEPT["min_abs_cos"]))),
            "null_normal": int(np.count_nonzero(rejected & ~np.isfinite(cos))),
        },
        "abs_cos_naive": quantiles(cos),
        "abs_cos_accepted": quantiles(cos[wacc]),
        "abs_cos_below_min_naive": int(np.count_nonzero(cos < ACCEPT["min_abs_cos"])),
        "opposed_raw_normals_naive_share": round(float(np.mean(raw < 0)), 5),
        "offset_z11_normal_naive_vox": quantiles(oa, (0.5, 0.9, 0.99)),
        "shift_naive_vox": quantiles(shift, (0.5, 0.9, 0.99)),
    }

    # Surface tests against complete-cell centres of the other mesh.
    ra, ca, pa, ca_n = cells(grid_a)
    _, _, pb, cb_n = cells(grid_b)
    tree_a, tree_b = cKDTree(pa), cKDTree(pb)
    s_a, same_a, _ = surface(za, na, tree_b, pb, cb_n)
    s_b, same_b, foot_b = surface(zb, nb, tree_a, pa, ca_n)
    s_c, same_c, foot_c = surface(pa, ca_n, tree_b, pb, cb_n)
    surfaces = {
        "z11_points_vs_wsm_surface": {"same": int(same_a.sum()), "offsets": bins(s_a)},
        "wsm_points_vs_z11_surface": {"same": int(same_b.sum()), "offsets": bins(s_b)},
        "z11_cells_vs_wsm_surface": {"same": int(same_c.sum()), "offsets": bins(s_c)},
    }
    post_hoc = {
        "note": "Added after the first scored run; outside the frozen protocol.",
        "z11_points_signed_offset_within_3_vox": quantiles(
            s_a[np.abs(s_a) <= 3], (0.05, 0.25, 0.5, 0.75, 0.95)
        ),
        "z11_points_by_picture_x_third": [],
    }
    x, edges = A["picture_yx"][:, 1], np.linspace(0, meta_a["size_hw"][1], 4).round()
    for lo, hi in itertools.pairwise(edges):
        m = (x >= lo) & (x < hi)
        post_hoc["z11_points_by_picture_x_third"].append({
            "picture_x": [int(lo), int(hi)],
            "n": int(m.sum()),
            "same": int(same_a[m].sum()),
            "offsets": bins(s_a[m]),
        })

    # The seam and its two sides.
    cell_n = np.full((len(grid_a) - 1, grid_a.shape[1] - 1, 3), np.nan)
    cell_n[ra, ca] = ca_n
    seam, seam_report = locate(grid_a, meta_a, tree_b, pb, cb_n, cell_n)
    side_map, split = sides(seam, ~np.isnan(cell_n[..., 0]))
    d_cells = side_map[ra, ca]
    band_c, band_a = bands(d_cells), bands(side_map[cell_a[:, 0], cell_a[:, 1]])
    band_b = bands(np.append(d_cells, 0)[foot_b])  # nearest complete z11 cell; miss -> 0
    seam_report |= {
        "one_run_rows": int(np.count_nonzero(seam[: len(side_map)].any(1))) - split,
        "split_rows_excluded": split,
        "sides": {
            name: {
                "z11_cells": tally(band_c[name], s_c, same_c),
                "z11_points": tally(band_a[name], s_a, same_a, out_a),
                "wsm_points": tally(band_b[name], s_b, same_b, out_b),
            }
            for name in band_c
        },
    }

    # Labels, only now: z11 labels at WSM ink partners and z11 classes on the same sheet.
    lab = A["label"][wj]
    rules = {
        "naive": np.ones(len(wi), bool),
        "mutual_only": wmut,
        "normal_only": wnorm,
        "conservative": wacc,
    }
    labels = {
        k: {
            "pairs": int(m.sum()),
            "z11_ink": int(np.sum(lab[m] == 1)),
            "z11_background": int(np.sum(lab[m] == 0)),
        }
        for k, m in rules.items()
    }
    for name, value in (("ink", 1), ("background", 0)):
        m = same_a & (A["label"] == value)
        labels[f"z11_{name}_on_same_sheet"] = {
            "points": int(m.sum()),
            "with_accepted_wsm_ink": int(np.count_nonzero(m & (out_a == 2))),
        }
    for name, m in band_a.items():
        z = A["label"][m]
        hit = A["label"][jb[band_b[name] & (out_b == 2)]]
        labels[f"seam_{name}"] = {
            "z11_ink": int(np.sum(z == 1)),
            "z11_background": int(np.sum(z == 0)),
            "z11_ink_accepted": int(np.sum(z[out_a[m] == 2] == 1)),
            "z11_background_accepted": int(np.sum(z[out_a[m] == 2] == 0)),
            "wsm_accepted_on_z11_ink": int(np.sum(hit == 1)),
            "wsm_accepted_on_z11_background": int(np.sum(hit == 0)),
        }

    # Deterministic review sample: no labels, native coordinates only.
    plan = PLAN["review"]
    rng = np.random.default_rng(plan["seed"])

    def pick(pool, n):
        return np.sort(rng.choice(pool, min(n, len(pool)), replace=False)) if len(pool) else pool

    rows = []
    for stratum, pool in (("accepted", np.flatnonzero(wacc)), ("rejected", np.flatnonzero(~wacc))):
        k = pick(pool, plan["pairs"])
        i, j = wi[k], wj[k]
        rows += review_rows(
            stratum, za[j], zb[i], na[j], nb[i], wmut[k], wacc[k],
            A["picture_yx"][j], B["picture_yx"][i],
        )
    for name in ("left_near", "right_near"):
        for flag in (True, False):
            pool = np.flatnonzero(band_c[name] & np.isfinite(s_c) & (same_c == flag))
            k = pick(pool, plan["seam"])
            q = foot_c[k]
            rows += review_rows(
                f"seam_{name}_{'same' if flag else 'off'}",
                pa[k], pb[q], ca_n[k], cb_n[q], None, same_c[k], dist=d_cells[k],
            )

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "seam-review.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "protocol_sha256": digest(PROTOCOL),
        "revision": PLAN["revision"],
        "checks": {"z11": check_a, "wsm": check_b},
        "matching": matching,
        "surfaces": surfaces,
        "seam": seam_report,
        "labels": labels,
        "review": {"rows": len(rows), "strata": Counter(r["stratum"] for r in rows)},
        "post_hoc": post_hoc,
    }
    (RESULTS / "seam.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("matching", "surfaces")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
