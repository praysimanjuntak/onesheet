"""Make a single offline index of the delivered fitting masks, not XYZ or CT."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from bundle import DIST
from duet_gallery import image_uri
from pieces import quad_mask
from sources import digest
from split_mesh import FLAGS, INDEX, LABELS


def main():
    info = json.loads(INDEX.read_text())
    if info["sha256"] != digest(LABELS):
        raise ValueError("piece map checksum mismatch")
    entries = []
    flags = json.loads(FLAGS.read_text())
    with np.load(LABELS) as maps:
        for key, stats in info["patches"].items():
            labels = maps[key]
            removed = maps[key + "_removed"]
            q = quad_mask(labels)
            if (
                q.sum() != stats["quads"]
                or (removed | q).sum() != stats["raw_quads"]
                or (removed & q).any()
            ):
                raise ValueError("quad counts do not match the release")
            # Store the exact integer ID losslessly. 0=outside; 1=removed; >=2=piece+1.
            ids = np.where(q, labels[:-1, :-1] + 1, removed).astype("<u4")
            image = Image.fromarray(ids.view("u1").reshape(*ids.shape, 4)[:, :, :3])
            entries.append(
                [
                    key,
                    stats["cohort"],
                    stats["raw_quads"],
                    stats["quads"],
                    stats["pieces"],
                    image_uri(image),
                    flags[key],
                ]
            )
    template = Path(__file__).with_name("pieces.html.in").read_text()
    payload = json.dumps(entries, separators=(",", ":")).replace("<", "\\u003c")
    DIST.mkdir(exist_ok=True, parents=True)
    out = DIST / "onesheet-pieces.html"
    out.write_text(template.replace("/*MASKS*/", payload))
    print(out.name, len(entries), out.stat().st_size, digest(out))


if __name__ == "__main__":
    main()
