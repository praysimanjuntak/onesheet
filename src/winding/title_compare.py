"""Claim 2 of plans/title-test.md: does Reader V5 show the same on the team's surface and on the fit's? title_compare.py READ TEAM RUN. All maps lie on the same grid."""

import json
import sys
from pathlib import Path

import numpy as np
import tifffile

R, team, run = Path(sys.argv[1]), sys.argv[2], sys.argv[3]


def maps(name):
    return {
        (
            "reverse"
            if "reverse" in f.stem
            else "forward"
            if "forward" in f.stem
            else "only"
        ): tifffile.imread(f).astype(float)
        for f in sorted(R.glob(f"{name}*.tif"))
        if f.stem
        in (
            name,
            f"{name}_forward",
            f"{name}_reverse",
            f"{name}-forward",
            f"{name}-reverse",
        )
    }


a = maps(team)
out = {}
for d in ("0", "-1", "1"):
    b = maps(f"{run}_{d}")
    for way in a:
        if way in b:
            x, y = a[way], b[way]
            assert x.shape == y.shape, (x.shape, y.shape)
            ok = (x > 0) & (y > 0)
            out[f"winding {d}, {way}"] = {
                "pixels": round(float(ok.mean()), 3),
                "correlation": round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 3),
            }
(R / f"compare_{run}.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
