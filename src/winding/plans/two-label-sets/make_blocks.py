"""make_blocks.py HOME: training blocks of 512 x 512 pixels with both versions of their labels, for real_labels.py.

HOME/stage0 is domenicor046/reader-v2-labels unpacked (the labels as published), HOME/stage2 is evilaliv3/vesuvius-supervised-labels
unpacked (Giovanni Pellerano's corrected ones), HOME/rebuild-inputs.csv and HOME/shift-per-segment.csv are his tables. Only segments he
moved are used. The CT comes from the public native surface volumes, 17 planes around the plane of the label, as the readers take it.
Labels: 0 not supervised, 1 blank, 2 ink. The choice of blocks looks at both label sets alike and at nothing else."""
import csv, json, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, zarr

H = Path(sys.argv[1]); PER, SIZE, SEED = 64, 512, 2026
S3 = "https://vesuvius-challenge-open-data.s3.amazonaws.com/"
rows = lambda p: list(csv.DictReader(l for l in open(p, newline="") if not l.startswith("#")))
moved = {r["segment"]: r for r in rows(H / "shift-per-segment.csv") if abs(float(r["s0_to_s2_dy_px_at_origin"] or 0)) + abs(float(r["s0_to_s2_dx_px_at_origin"] or 0)) > 0}


def get(url):
    for k in range(6):
        try:
            return urllib.request.urlopen(url, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404): return None
        except OSError: pass
        time.sleep(1 + 3 * k)
    raise SystemExit(url)


def tree(root, seg, kind):
    hit = sorted(root.rglob(f"{seg}*{kind}*.zarr")) or sorted(p for p in root.rglob(f"*{kind}*.zarr") if seg in str(p))
    if not hit: return None
    a = zarr.open(str(hit[0]), mode="r"); a = a if hasattr(a, "shape") else a["0"]
    return np.asarray(a[a.shape[0] // 2]) > 127, a.shape


def both(seg, box):
    """The corrected trees are cut to a box of the canvas, the published ones cover all of it."""
    out = []
    for root in (H / "stage0", H / "stage2"):
        ink, sup = tree(root, seg, "inklabels"), tree(root, seg, "supervision_mask")
        if ink is None or sup is None: return None
        out.append(np.where(sup[0], 1 + ink[0].astype("u1"), 0).astype("u1"))
    if out[0].shape != out[1].shape:
        y0, y1, x0, x1 = map(int, box.split())
        if out[1].shape != (y1 - y0, x1 - x0) or y1 > out[0].shape[0] or x1 > out[0].shape[1]: return None
        whole = np.zeros_like(out[0]); whole[y0:y1, x0:x1] = out[1]; out[1] = whole
    return out


pool, info = {}, {}
for r in rows(H / "rebuild-inputs.csv"):
    seg = r["segment"]
    if seg not in moved: continue
    l = both(seg, r["box"])
    if l is None: print("left out, not in both sets or another canvas:", r["scroll"], seg, flush=True); continue
    a, b = l; info[seg] = (r, a, b); m = moved[seg]
    grid = [(y, x) for y in range(0, a.shape[0] - SIZE + 1, SIZE) for x in range(0, a.shape[1] - SIZE + 1, SIZE)]
    ok = [(seg, y, x) for y, x in grid if min((v[y:y + SIZE, x:x + SIZE] > 0).mean() for v in (a, b)) >= .5 and min((v[y:y + SIZE, x:x + SIZE] == 2).mean() for v in (a, b)) >= .02]
    pool.setdefault(r["scroll"], []).extend(ok); print(f"{r['scroll']:6s} {seg[:44]:44s} {a.shape} blocks {len(ok):4d} moved by {float(m['s0_to_s2_dy_px_at_origin']):+.2f} {float(m['s0_to_s2_dx_px_at_origin']):+.2f} px (down, right)", flush=True)
rng = np.random.default_rng(SEED); pick = [(s, *v[i]) for s, v in sorted(pool.items()) for i in np.sort(rng.permutation(len(v))[:PER])]
print({s: (len(v), min(len(v), PER)) for s, v in sorted(pool.items())})
meta = {seg: json.loads(get(S3 + urllib.parse.quote(info[seg][0]["sv_key"]) + "/0/.zarray")) for seg in {p[1] for p in pick}}


def ct(p):
    _, seg, y, x = p; r, a = info[seg][0], meta[seg]; u = S3 + urllib.parse.quote(r["sv_key"]) + "/0/"; dz, h, w = a["shape"]; cz, ch, cw = a["chunks"]; assert cz == dz and a["compressor"] is None and a["dtype"] == "|u1", (seg, a)
    z = int(r["plane_z"]); out = np.zeros((17, SIZE, SIZE), "u1"); sep = a.get("dimension_separator", ".")
    for j in range(y // ch, (y + SIZE - 1) // ch + 1):
        for i in range(x // cw, (x + SIZE - 1) // cw + 1):
            b = get(u + sep.join(("0", str(j), str(i))))
            if b is None: continue
            t = np.frombuffer(b, "u1").reshape(dz, ch, cw)[z - 8:z + 9]; y0, x0 = max(y, j * ch), max(x, i * cw); y1, x1 = min(y + SIZE, (j + 1) * ch), min(x + SIZE, (i + 1) * cw)
            out[:, y0 - y:y1 - y, x0 - x:x1 - x] = t[:, y0 - j * ch:y1 - j * ch, x0 - i * cw:x1 - i * cw]
    return out


t = time.time(); C = np.lib.format.open_memmap(H / "ct.npy", "w+", "u1", (len(pick), 17, SIZE, SIZE)); L = np.zeros((len(pick), 2, SIZE, SIZE), "u1")
with ThreadPoolExecutor(12) as ex:
    for k, v in enumerate(ex.map(ct, pick)): C[k] = v
for k, (_, seg, y, x) in enumerate(pick): L[k] = [v[y:y + SIZE, x:x + SIZE] for v in info[seg][1:]]
C.flush(); np.save(H / "labels.npy", L); (H / "blocks.json").write_text(json.dumps([dict(scroll=s, segment=g, y=int(y), x=int(x), depth=meta[g]["shape"][0], plane=int(info[g][0]["plane_z"])) for s, g, y, x in pick]))
print(f"{len(pick)} blocks, papyrus in {np.mean([(c[8] > 0).mean() for c in C]):.0%}, {time.time() - t:.0f} s")
