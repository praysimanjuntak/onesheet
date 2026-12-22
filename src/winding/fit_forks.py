"""Read-only fork comparison using the two released PHerc0332 FR20 transforms on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

from fork_budget import compare
from forks import PROTOCOL as FORKS
from forks import ROOT
from sources import digest, fetch

PROTOCOL = Path(__file__).with_name("fit_forks_protocol.json")


def steps(radius, theta, pitch):
    # Short edges cannot make a revolution. A seam crossing is not a full turn.
    turn = (theta[:, 1:] - theta[:, :1]) / (2 * np.pi)
    return abs((radius[:, 1:] - radius[:, :1]) / pitch - (turn - np.rint(turn)))


def main(seed):
    import flatten_spiral_checkpoint as fit
    import sample_spiral
    import torch

    plan = json.loads(PROTOCOL.read_text())
    path = fetch(
        plan["source"] + seed + "/checkpoint_fitted.ckpt",
        ROOT / (seed + ".ckpt"),
        plan["seeds"][seed],
    )
    umbilicus = ROOT / "umbilicus.json"
    if digest(umbilicus) != json.loads(FORKS.read_text())["axis_sha256"]:
        raise ValueError("expected the 0332 reference axis")
    torch.set_num_threads(2)
    with np.load(ROOT / "forks.npz") as files:
        zyx = np.ascontiguousarray(files["xyz"][:, ::-1], dtype="f4")
    with torch.inference_mode():
        # FR20 also saves NumPy's uint32 RNG state. Keep the restricted loader on.
        with torch.serialization.safe_globals(
            [
                np.ndarray,
                np.dtype,
                np.dtypes.UInt32DType,
                np._core.multiarray._reconstruct,
            ]
        ):
            state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        state.pop("input_manifest", None)
        model = fit._build_model(
            state, fit._checkpoint_config(state), umbilicus, torch.device("cpu")
        )
        transform = model.get_slice_to_spiral_transform()
        xy = transform(torch.from_numpy(zyx))[:, 1:]
        theta, yx = sample_spiral.get_theta(xy)
        dr = float(model.get_dr_per_winding().item())
        score = steps(
            torch.linalg.norm(yx, dim=-1).numpy().reshape(-1, 3),
            theta.numpy().reshape(-1, 3),
            dr,
        )
    if not np.isfinite(score).all():
        raise ValueError("nonfinite spiral mapping")
    with np.load(ROOT / "scores.npz") as f:
        report = compare(f["truth"], f["line"], f["ct"], score)
    report.update(protocol_sha256=digest(PROTOCOL), seed=seed, dr=dr)
    np.save(ROOT / (seed + "-fr20.npy"), score)
    Path("results/forks-fr20-" + seed + ".json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", choices=["s1", "s2"])
    main(parser.parse_args().seed)
