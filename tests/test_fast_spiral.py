import pytest

torch = pytest.importorskip("torch")
_Flow = pytest.importorskip("fast_spiral")._Flow


def _field():
    from types import SimpleNamespace

    rng = torch.Generator().manual_seed(417)
    sizes = torch.tensor([1, 6, 13, 19])
    offsets = torch.tensor([0, 1, 7, 20, 39])
    return SimpleNamespace(
        num_stages=2,
        flows=[torch.randn(2, 3, 4, 39, generator=rng) * 0.02 for _ in range(2)],
        _lr_num_phi=sizes,
        _hr_num_phi=sizes,
        _lr_offsets=offsets,
        _hr_offsets=offsets,
    )


def test_invalid_packed_offsets_never_reach_native_code():
    field = _field()
    field._hr_offsets[2] = 100
    with pytest.raises(ValueError, match="layout"):
        _Flow(field)


def test_periodic_seam_clamped_rings_and_pinned_axis():
    flow = _Flow(_field())
    points = torch.tensor(
        [
            [0.2, 0.5, 0.5],
            [0.0, 0.5000001, 1.5],
            [0.0, 0.4999999, 1.5],
            [-1.0, 0.5, 1.5],
            [2.0, 0.5, 1.5],
        ]
    )
    with pytest.raises(RuntimeError, match="inference only"):
        flow.integrate(points, 1 / 3, 3)
    with torch.inference_mode():
        moved = flow.integrate(points, 1 / 3, 3)
        torch.testing.assert_close(moved[0], points[0], rtol=0, atol=0)
        torch.testing.assert_close(moved[1], moved[2], rtol=0, atol=1e-6)
        assert torch.isfinite(moved).all()
        with pytest.raises(ValueError, match="nonfinite"):
            flow.integrate(torch.full_like(points, float("nan")), 1 / 3, 3)


def test_parallel_uneven_slices_preserve_order_and_report_late_errors():
    flow = _Flow(_field())
    points = torch.rand(3, 2051, generator=torch.Generator().manual_seed(23)).T
    threads = torch.get_num_threads()
    try:
        with torch.inference_mode():
            for reverse, h in [(False, 1 / 3), (True, -1 / 3)]:
                torch.set_num_threads(1)
                expected = flow.integrate(points, h, 3, reverse)
                torch.set_num_threads(4)
                assert torch.equal(flow.integrate(points, h, 3, reverse), expected)
            points[-1, 2] = float("nan")
            with pytest.raises(ValueError, match="nonfinite"):
                flow.integrate(points, 1 / 3, 3)
    finally:
        torch.set_num_threads(threads)


def test_matches_villa_on_unordered_and_noncontiguous_points():
    villa = pytest.importorskip("flow_fields")
    with torch.inference_mode():
        rng = torch.Generator().manual_seed(431)
        field = villa.BSplineCylindricalFlowField([27, 35, 36], num_stages=2).eval()
        for slab in field.flows:
            slab.normal_(std=0.015, generator=rng)
        points = (torch.rand(3, 257, generator=rng) * 1.6 - 0.3).T
        stock, fast = field.get_integrator(), _Flow(field).get_integrator()
        for reverse, h in [(False, 1 / 3), (True, -1 / 3)]:
            torch.testing.assert_close(
                fast(points, h, 3, reverse),
                stock(points, h, 3, reverse),
                rtol=0,
                atol=2e-6,
            )
