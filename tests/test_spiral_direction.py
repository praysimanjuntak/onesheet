import pytest

torch = pytest.importorskip("torch")
transforms = pytest.importorskip("transforms")
fast_transform = pytest.importorskip("fast_spiral").fast_transform


@pytest.mark.parametrize("sense", ["ACW", "CW"])
def test_frozen_cpu_transform_keeps_the_model_sense_and_the_original_path(sense):
    cfg = {
        "model_initial_dr_per_winding": 10.0,
        "model_flow_voxel_resolution": 10,
        "model_flow_field_type": "bspline_cylindrical",
        "model_linear_z_resolution": 12,
        "model_gap_expander_num_windings": 8,
        "model_gap_expander_logit_resolution": 8,
        "model_gap_expander_lr_scale": 0.3,
    }
    z = torch.arange(160, dtype=torch.float32)
    axis = torch.stack([z, z * 0 + 75, z * 0 + 74], dim=1)
    with torch.inference_mode():
        model = transforms.SpiralAndTransform(
            2,
            "rk4",
            torch.tensor([0, -80, -80]),
            torch.tensor([160, 80, 80]),
            axis,
            cfg,
            spiral_outward_sense=sense,
        ).eval()
        model.flow_field.flows[1][:, 0] = 0.02
        original = model.get_slice_to_spiral_transform()
        fast = fast_transform(model)
        points = torch.tensor([[72.0, 75.0, 114.0], [25.0, 80.0, 28.0]])
        ref = original(points)
        assert (ref[0, 2] < 0).item() == (sense == "ACW")
        assert ref[0, 0] < points[0, 0]
        torch.testing.assert_close(fast(points), ref, rtol=0, atol=1e-4)
        torch.testing.assert_close(fast.inv(ref), points, rtol=0, atol=1e-4)
        torch.testing.assert_close(model.get_slice_to_spiral_transform()(points), ref)
