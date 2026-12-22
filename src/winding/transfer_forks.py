"""Apply the 0332 choice unchanged on full-turn horizontal fibers from two other scans."""

import json
from pathlib import Path

import numpy as np

from branch_score import PROTOCOL as BRANCHES
from branch_score import source
from bridge import HOME, features, links
from forks import candidates, sample_blocks, sample_order
from sources import S3, digest, fetch

PROTOCOL = Path(__file__).with_name("transfer_protocol.json")


def evaluate(plan, scroll, spec, files):
    key, sha = plan[scroll]
    axis = fetch(
        S3 + scroll + "/representations/umbilicus/" + key,
        HOME / (scroll + ".axis.json"),
        sha,
    )
    centres = sorted(
        json.loads(axis.read_text())["control_points"], key=lambda p: p["z"]
    )
    x, y, z = np.array([[p[k] for k in "xyz"] for p in centres]).T / 4
    rng = np.random.default_rng(2212)
    groups = []
    full_turn = contributors = 0
    for name in files:
        meta = json.loads((HOME / "spiral" / scroll / "fibers" / name).read_text())
        family = meta.get("hv_classification", {})
        if (family.get("manual_tag") or family.get("automatic_tag")) != "H":
            continue
        xyz = np.asarray(meta["line_points"]) / 4
        dx = xyz[:, 0] - np.interp(xyz[:, 2], z, x)
        dy = xyz[:, 1] - np.interp(xyz[:, 2], z, y)
        turns = np.unwrap(np.arctan2(dy, dx)) / (2 * np.pi)
        if np.ptp(turns) < 1:
            continue
        full_turn += 1
        query = candidates(xyz, turns, step=12)
        if len(query):
            contributors += 1
            groups.extend(sample_blocks(query, rng))
    result = {"full_turn": full_turn, "contributing": contributors, "queries": 0}
    if not groups:
        return result
    samples, truth = sample_order(groups, rng)
    volume = f"{scroll}/volumes/{spec['id']}-2.399um-0.2m-78keV-masked.zarr/2/"
    xyz = samples.reshape(-1, 3)
    axes, strength = features(xyz, HOME / (scroll + "-transfer.npz"), volume)
    pairs = np.array([[0, 1], [0, 2]]) + 3 * np.arange(len(samples))[:, None, None]
    ok = links(xyz, pairs.reshape(-1, 2), axes, strength).reshape(-1, 2)
    dist = np.linalg.norm(samples[:, 1:] - samples[:, :1], axis=2)
    call = ok.sum(1) == 1
    row = np.arange(len(samples))
    result.update(
        queries=len(samples),
        decisions=int(call.sum()),
        wrong=int((call & (ok.argmax(1) != truth)).sum()),
        nearest_wrong=int((dist.argmin(1) != truth).sum()),
        nearest_wrong_on_decisions=int((call & (dist.argmin(1) != truth)).sum()),
        true_pass=int(ok[row, truth].sum()),
        false_pass=int(ok[row, 1 - truth].sum()),
    )
    return result


if __name__ == "__main__":
    plan = json.loads(PROTOCOL.read_text())
    base = json.loads(BRANCHES.read_text())
    result = {"protocol_sha256": digest(PROTOCOL)}
    for scroll, spec in base["scans"].items():
        result[scroll] = evaluate(plan, scroll, spec, source(base, scroll, spec))
        print(scroll, result[scroll], flush=True)
    Path("results/transfer-forks.json").write_text(json.dumps(result, indent=2) + "\n")
