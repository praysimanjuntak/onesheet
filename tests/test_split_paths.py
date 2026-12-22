import json

import numpy as np

from split_paths import export


def test_missing_normals_and_disagreement_break_strips(tmp_path):
    y, x = np.mgrid[1:5, 1:17]
    xyz = np.stack((x * 20.0, y * 20.0, np.where(x < 9, 100.0, 117.0)), axis=-1)
    axis = np.zeros_like(xyz)
    axis[..., 2] = 3
    axis[:, 3] = 0
    export(xyz, axis, tmp_path / "out", 10)
    cols = json.loads((tmp_path / "out/onesheet_strips.json").read_text())[
        "collections"
    ]
    pts = [[p["p"] for p in c["points"].values()] for c in cols.values()]
    assert len(pts) == 4 * 3 + 15
    assert all(len({x[2] for x in row}) == 1 for row in pts)
    assert all(p[0] != 80 for row in pts for p in row)
    assert [[20.0, 20.0, 100.0], [40.0, 20.0, 100.0], [60.0, 20.0, 100.0]] in pts
