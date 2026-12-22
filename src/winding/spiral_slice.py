"""Open any of six public PHerc0332 fits without reading checkpoint pickle or optimizer data."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from fast_spiral import fast_transform
from sources import fetch, session

PLAN = Path(__file__).with_name("spiral_protocol.json")
MODELS = json.loads(PLAN.read_text())["models"]
SOURCE = json.loads(Path(__file__).with_name("forks_protocol.json").read_text())
HOME = Path("data/winding/0332")
START, END = 690, 8395
KEYS = (
    "dr_per_winding_logit",
    "linear_logits",
    "flow_field._lr_num_phi",
    "flow_field._hr_num_phi",
    "flow_field._lr_offsets",
    "flow_field._hr_offsets",
    "flow_field.flows.0",
    "flow_field.flows.1",
    "gap_expander_params.logits",
    "gap_expander_params.winding_first_logit_idx",
)


def _bytes(t):
    return memoryview(t.detach().numpy()).cast("B")


def state_digest(state):
    """Villa checkpoint_io.model_state_sha256 for one epoch, without copying the HR lattice."""
    digest = hashlib.sha256(f"z_window|{START}|{END}\n".encode())
    for key, t in sorted(state.items()):
        digest.update(f"live/{key}|{t.dtype}|{tuple(t.shape)}\n".encode())
        digest.update(_bytes(t))
    return digest.hexdigest()


def _read(reader, dest):
    while dest:
        n = reader.readinto(dest[: 1 << 20])
        if not n:
            raise OSError("truncated checkpoint range")
        dest = dest[n:]


def fill(state, info, seed, url):
    if sys.byteorder != "little" or set(state) != set(KEYS):
        raise ValueError("expected the pinned little-endian Villa tensor layout")
    start = info["start"]
    length = info["offsets"][-1] + state[KEYS[-1]].nbytes
    span = f"bytes {start}-{start + length - 1}"
    headers = {"Range": span.replace(" ", "="), "Accept-Encoding": "identity"}
    with session().get(
        url, headers=headers, timeout=(10, 120), stream=True
    ) as response:
        response.raise_for_status()
        if (
            response.status_code != 206
            or response.headers.get("Content-Range") != f"{span}/{info['bytes']}"
        ):
            raise ValueError("server did not return the pinned checkpoint interval")
        cursor = 0
        for key, offset in zip(KEYS, info["offsets"], strict=True):
            # Skip only the intervening ZIP headers. No unpickling, even for metadata.
            _read(response.raw, memoryview(bytearray(offset - cursor)))
            data = _bytes(state[key])
            _read(response.raw, data)
            cursor = offset + len(data)
        if response.raw.read(1):
            raise ValueError("oversized checkpoint interval")
    if state_digest(state) != info["state"][seed - 1]:
        raise ValueError("Villa model_state_sha256 mismatch")
    return length


def public_fit(name, seed):
    """Read the exact team model for a named published fit. No model state is saved."""
    from transforms import SpiralAndTransform
    from umbilicus import json_umbilicus_z_to_yx

    if seed not in (1, 2):
        raise ValueError("expected seed 1 or 2")
    info = MODELS[name]
    path = fetch(
        SOURCE["root"] + "umbilicus/umbilicus.json",
        HOME / "umbilicus.json",
        SOURCE["axis_sha256"],
    )
    z = np.arange(START, END)
    axis = np.column_stack((z, json_umbilicus_z_to_yx(path)(z))).astype("f4")
    cfg = {
        "model_flow_field_type": "bspline_cylindrical",
        "model_num_flow_stages": 2,
        "model_flow_voxel_resolution": info["resolution"],
        "model_linear_z_resolution": 48,
        "model_initial_dr_per_winding": 20.0,
        "model_gap_expander_num_windings": 70,
        "model_gap_expander_logit_resolution": 24,
        "model_gap_expander_lr_scale": 0.3,
        "model_gap_expander_min_gap": 1.0,
        "model_gap_expander_softplus_bias": 4.0,
    }
    model = SpiralAndTransform(
        3,
        "rk4",
        torch.tensor([START - 160, -2000, -2000]),
        torch.tensor([END + 160, 2000, 2000]),
        torch.from_numpy(axis),
        cfg,
        # All six have a null cfg override but ACW at checkpoint top level.
        # This is not covered by Villa's named tensor digest.
        spiral_outward_sense="ACW",
    ).eval()
    url = f"{SOURCE['root']}{name}/results/s{seed}/checkpoint_fitted.ckpt"
    length = fill(model.state_dict(), info, seed, url)
    print(
        f"{name} s{seed}: verified {length:,} of {info['bytes']:,} bytes via model_state_sha256",
        flush=True,
    )
    return model, length


def grid(pitch, winding, z, rows):
    from sample_spiral import get_spiral_yxs

    yx = get_spiral_yxs(winding + 1, pitch, 20, group_by_winding=True, device="cpu")[-1]
    out = torch.empty((rows, len(yx), 3), dtype=torch.float32)
    out[..., 0] = (z + torch.arange(rows) * 20)[:, None]
    out[..., 1:] = yx
    return out


def main():
    from tifxyz import save_tifxyz

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=MODELS)
    cli.add_argument("seed", type=int, choices=(1, 2))
    cli.add_argument(
        "dest", type=Path, help="new .tifxyz folder for one winding in the L2 fit frame"
    )
    cli.add_argument("--winding", type=int, default=50)
    cli.add_argument("--z", type=int, default=2890, help="first spiral z, not source z")
    cli.add_argument("--rows", type=int, default=16)
    args = cli.parse_args()
    if args.dest.exists():
        cli.error("destination already exists")
    if not 1 <= args.winding <= 62 or not (
        args.rows >= 2 and START <= args.z and args.z + (args.rows - 1) * 20 < END
    ):
        cli.error(
            "use winding 1..62, >=2 rows and a spiral z interval inside [690,8395)"
        )
    torch.set_num_threads(1)
    with torch.inference_mode():
        model, _ = public_fit(args.name, args.seed)
        t = fast_transform(model)
        query = grid(model.get_dr_per_winding(), args.winding, args.z, args.rows)
        points = (
            torch.cat([t.inv(p) for p in query.view(-1, 3).split(8192)])
            .view_as(query)
            .numpy()
        )
    if not np.isfinite(points).all():
        raise ValueError("nonfinite geometry")
    points[(points[..., 0] < START) | (points[..., 0] >= END)] = -1
    args.dest.mkdir(parents=True)
    source = f"PHerc0332 20251211183505 L2 {args.name} s{args.seed} w{args.winding} z{args.z}"
    save_tifxyz(points, args.dest.parent, args.dest.name, 20, 9.596, source)
    print(f"{source}: {points.shape[:2]} vertices in {args.dest} (unflattened; not L0)")


if __name__ == "__main__":
    main()
