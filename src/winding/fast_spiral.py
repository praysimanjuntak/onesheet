"""Accelerate a frozen Villa BSplineCylindricalFlowField on CPU, in either direction."""

import ctypes as ct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import torch


class _Grid(ct.Structure):
    _fields_ = [
        ("values", ct.c_void_p),
        ("offset", ct.c_void_p),
        ("depth", ct.c_int64),
        ("rings", ct.c_int64),
    ]


@cache
def _kernel():
    source = Path(__file__).with_name("spiral_flow.cpp")
    with tempfile.TemporaryDirectory() as folder:
        lib = Path(folder) / "flow.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                source,
                "-o",
                lib,
            ],
            check=True,
        )
        fn = ct.CDLL(str(lib)).integrate
    fn.argtypes = [
        ct.POINTER(_Grid),
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_int,
        ct.c_int64,
        ct.c_void_p,
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def _cpu(t, dtype):
    if (
        t.device.type != "cpu"
        or t.dtype != dtype
        or t.layout != torch.strided
        or t.is_neg()
    ):
        raise ValueError(f"expected a CPU {dtype} tensor")


class _Flow:
    def __init__(self, field):
        self.stages = field.num_stages
        self.storage = []
        self.grids = (_Grid * 2)()
        for i, (name, values) in enumerate(zip(("lr", "hr"), field.flows, strict=True)):
            _cpu(values, torch.float32)
            sizes = getattr(field, f"_{name}_num_phi")
            offset = getattr(field, f"_{name}_offsets")
            _cpu(offset, torch.int64)
            if (
                values.ndim != 4
                or values.shape[:2] != (self.stages, 3)
                or values.shape[2] < 2
                or not values.is_contiguous()
                or offset.ndim != 1
                or len(offset) < 3
                or offset[0] != 0
                or offset[-1] != values.shape[-1]
                or not (offset[1:] > offset[:-1]).all()
                or not torch.equal(offset.diff(), sizes)
                or sizes[0] != 1
            ):
                raise ValueError("invalid packed cylindrical layout")
            # Retain storage, not a borrowed address into a replaceable Parameter.
            data, idx = values.detach(), offset.clone().contiguous()
            self.storage.append((data, idx))
            self.grids[i] = _Grid(
                data.data_ptr(), idx.data_ptr(), data.shape[2], len(idx) - 1
            )
        self.run = _kernel()

    def get_integrator(self):
        return self.integrate

    def integrate(self, points, h, n_steps, reverse=False):
        if torch.is_grad_enabled():
            raise RuntimeError(
                "CPU spiral is inference only; use torch.inference_mode()"
            )
        _cpu(points, torch.float32)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("expected normalized N x 3 ZYX")
        src = points.contiguous()
        out = torch.empty_like(src)

        def block(x, y):
            return self.run(
                self.grids,
                self.stages,
                n_steps,
                h,
                reverse,
                len(x),
                x.data_ptr(),
                y.data_ptr(),
            )

        # CDLL releases the GIL. Disjoint views keep every point's RK4 order unchanged.
        workers = min(torch.get_num_threads(), len(src) // 512)
        if workers < 2:
            failed = block(src, out)
        else:
            with ThreadPoolExecutor(workers) as pool:
                failed = any(
                    pool.map(
                        block, src.tensor_split(workers), out.tensor_split(workers)
                    )
                )
        if failed:
            raise ValueError("nonfinite flow result")
        return out


def fast_transform(model):
    """Return a fresh Villa transform; keep this model fixed while using it."""
    from flow_fields import BSplineCylindricalFlowField
    from transforms import IntegratedFlowDiffeomorphism

    if model.training or type(model.flow_field) is not BSplineCylindricalFlowField:
        raise ValueError("expected an eval-mode Villa bspline_cylindrical model")
    transform = model.get_slice_to_spiral_transform()
    (flow,) = (
        p for p in transform.inv.parts if isinstance(p, IntegratedFlowDiffeomorphism)
    )
    flow.flow_field = _Flow(model.flow_field)
    return transform
