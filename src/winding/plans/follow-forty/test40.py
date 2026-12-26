"""test40.py PART PARTS: AnonymousCat's 40 registered walks in PHerc0139 (papyrus-ridge-tracer 554d9be, contact139/recovery).
From every start of his: our surface (follow_sheet.py as released in v0.21.0), and his own two, checked against his digests.
The methods get the rounded start and the CT, nothing else. The walk is only stored beside them."""
import csv, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE = Path.home() / "Documents/postel/onesheet_fit/cat40"; R = HERE / "ridge/continuation/contact139"
sys.path[:0] = [str(HERE), str(HERE / "tool"), str(R / "recovery"), str(R)]
import follow_sheet as fs
import surface
from contact_ct import blocks, box, read_remote, BLOCK
from recover import recover
from dev import crop, V

part, parts = map(int, sys.argv[1:3]); (HERE / "test").mkdir(exist_ok=True); volume = fs.Volume(V, 0)
jobs = []
for sample, lock in (("draw", "predictions.json"), ("second", "second_predictions.json")):
    d = HERE / "public/inputs" / sample; keys = json.loads((R / "recovery" / lock).read_text()); walks = np.load(d / "test.npz")
    for r in csv.DictReader(open(d / "starts.csv")):
        jobs.append((sample, int(r["nr"]), np.array([int(r[k]) for k in "xyz"]), walks[r["nr"]], keys))
with ThreadPoolExecutor(8) as pool:
    for sample, nr, seed, walk, keys in jobs[part::parts]:
        out = HERE / f"test/{sample}_{nr:02d}.npz"
        if out.exists(): continue
        t = time.time(); start = seed[::-1].astype(float)
        place, known, agree = fs.sheet(volume, start); t1 = time.time()
        for how in ("near", "all"):  # only the blocks near the sheet first; everything if the digest differs
            coarse, _ = crop(seed, 1, pool)
            normal = surface.seed_frame(coarse[0], (seed[::-1] - 0.5) / 2 - coarse[1])[0][2] if how == "near" else None
            fine, n = crop(seed, 0, pool, normal)
            base, info = surface.model(seed, coarse, fine); edit = recover(seed, base, coarse, fine)
            got = sha256(base.tobytes()).hexdigest(); same = got in json.dumps(keys)
            if same: break
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(walk, axis=0), axis=1))]; u = np.arange(0.0, s[-1])
        p = np.column_stack([np.interp(u, s, x) for x in walk.T])[:, ::-1]
        np.savez(out, ours=place.astype("f4"), known=known, his=base, edit=edit, seed=seed, start=start, agree=agree(1000 / 9.362), change=info["change90_vox"], ahead=p, digest=same, kind="?", fibre=f"{sample}{nr}")
        print(sample, nr, f"ours {t1 - t:.0f} s, his {time.time() - t1:.0f} s, {how} {n} blocks, digest {'same' if same else 'DIFFERENT'}", flush=True)
