"""Out-of-domain control. Opposite fiber families need not sit at the same depth."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from bridge import HOME, features, inside, links
from sources import digest, fetch

PROTOCOL = Path(__file__).with_name("branch_protocol.json")


def source(plan, scroll, spec):
    files = json.loads(
        fetch(plan["list"] + scroll, HOME / (scroll + ".files.json")).read_text()
    )
    prefix = "spiral/" + scroll + "/fibers/"
    names = sorted(
        Path(f["path"]).name
        for f in files
        if f["path"].startswith(prefix) and f["path"].endswith(".json")
    )
    if len(names) != spec["count"]:
        raise ValueError("fiber list changed")

    def load(name):
        return fetch(plan["bucket"] + scroll + "/fibers/" + name, HOME / prefix / name)

    h = hashlib.sha256()
    result = {}
    with ThreadPoolExecutor(4) as pool:
        for p in pool.map(load, names):
            blob = p.read_bytes()
            h.update(hashlib.sha256(blob).digest())
            f = json.loads(blob)
            if (
                f.get("vc_open_data_coordinate_space")
                == scroll + "/" + spec["id"] + "@L0"
            ):
                result[p.name] = {
                    k: f.get(k, []) for k in ("branches", "adjacent_branches")
                }
    if h.hexdigest() != spec["digest"]:
        raise ValueError(f"unexpected {scroll} fiber data")
    return result


def branch_pairs(files):
    relations = {}
    for name, f in files.items():
        for kind, branches in f.items():
            for e in branches:
                other = e["branch_file"]
                if e.get("pending") or other not in files:
                    continue
                key = tuple(
                    sorted(
                        [
                            (name, tuple(e["control_point_position"])),
                            (other, tuple(e["branch_control_point_position"])),
                        ]
                    )
                )
                adjacent = kind == "adjacent_branches" or bool(e.get("adjacent"))
                if relations.setdefault(key, adjacent) != adjacent:
                    raise ValueError("contradictory branch metadata")
    return np.array([[a, b] for (_, a), (_, b) in relations], float) / 4, np.array(
        list(relations.values())
    )


def main():
    plan = json.loads(PROTOCOL.read_text())
    result = {"protocol_sha256": digest(PROTOCOL)}
    for name, spec in plan["scans"].items():
        files = source(plan, name, spec)
        edges, adjacent = branch_pairs(files)
        eligible = inside(edges[:, 1] - edges[:, 0])
        xyz = edges[eligible].reshape(-1, 3)
        volume = f"{name}/volumes/{spec['id']}-2.399um-0.2m-78keV-masked.zarr/2/"
        axes, strength = features(xyz, HOME / (name + "-branches.npz"), volume)
        joined = np.zeros(len(edges), bool)
        joined[eligible] = links(
            xyz, np.arange(len(xyz)).reshape(-1, 2), axes, strength
        )
        result[name] = {
            k: {
                "all": int(m.sum()),
                "eligible": int((eligible & m).sum()),
                "joined": int((joined & m).sum()),
            }
            for k, m in [("same", ~adjacent), ("adjacent", adjacent)]
        }
        print(name, result[name], flush=True)
    Path("results/branches.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
