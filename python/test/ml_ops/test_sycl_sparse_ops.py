# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import open3d as o3d
import pytest

torch = pytest.importorskip("torch")
if not hasattr(o3d, "ml") or not o3d._build_config.get("BUILD_PYTORCH_OPS"):
    pytest.skip("Open3D built without PyTorch ops", allow_module_level=True)

import open3d.ml.torch as ml3d_torch  # noqa: E402

HAS_XPU = hasattr(torch, "xpu") and torch.xpu.is_available() and (
    o3d._build_config.get("BUILD_SYCL_MODULE", False))


def _make_sparse_coords(seed=0):
    rng = torch.Generator().manual_seed(seed)
    coords_b0 = torch.randint(0, 5, (32, 3), generator=rng, dtype=torch.int32)
    coords_b1 = torch.randint(0, 5, (25, 3), generator=rng, dtype=torch.int32)
    coords_b0 = torch.unique(coords_b0, dim=0)
    coords_b1 = torch.unique(coords_b1, dim=0)
    b0 = torch.zeros((coords_b0.shape[0], 1), dtype=torch.int32)
    b1 = torch.ones((coords_b1.shape[0], 1), dtype=torch.int32)
    return torch.cat([torch.cat([b0, coords_b0], dim=1),
                      torch.cat([b1, coords_b1], dim=1)],
                     dim=0).contiguous()


@pytest.mark.parametrize("device_str", ["cpu"] + (["xpu"] if HAS_XPU else []))
def test_build_submanifold_neighbors_3d_parity(device_str):
    coords_cpu = _make_sparse_coords(42)
    coords = coords_cpu.to(device_str)
    n_idx, k_idx, splits = torch.ops.open3d.build_submanifold_neighbors_3d(
        coords, [3, 3, 3], [1, 1, 1])

    assert n_idx.device.type == device_str
    assert k_idx.device.type == device_str
    assert splits.device.type == device_str
    assert splits.shape == (coords.shape[0] + 1,)
    assert int(splits[-1].item()) == n_idx.shape[0]

    # Compare against CPU reference.
    ref_n, ref_k, ref_s = torch.ops.open3d.build_submanifold_neighbors_3d(
        coords_cpu, [3, 3, 3], [1, 1, 1])
    assert torch.equal(splits.cpu(), ref_s)
    assert torch.equal(n_idx.cpu(), ref_n)
    assert torch.equal(k_idx.cpu(), ref_k)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device_str", ["cpu"] + (["xpu"] if HAS_XPU else []))
def test_sparse_grid_sample_3d(dtype, device_str):
    coords_cpu = _make_sparse_coords(7)
    n_pts = coords_cpu.shape[0]
    channels = 16
    torch.manual_seed(7)
    feats_cpu = torch.randn((n_pts, channels), dtype=torch.float32)
    queries_cpu = torch.rand((2, 40, 3), dtype=torch.float32) * 4.5

    ref = torch.ops.open3d.sparse_grid_sample_3d(feats_cpu, coords_cpu,
                                                 queries_cpu, "trilinear")
    out = torch.ops.open3d.sparse_grid_sample_3d(
        feats_cpu.to(device=device_str, dtype=dtype),
        coords_cpu.to(device_str),
        queries_cpu.to(device_str),
        "trilinear",
    )
    assert out.device.type == device_str
    assert out.dtype == dtype
    assert out.shape == (2, 40, channels)
    atol = 1e-4 if dtype == torch.float32 else 2e-2
    assert torch.allclose(out.float().cpu(), ref, atol=atol, rtol=atol)


@pytest.mark.skipif(not HAS_XPU, reason="Requires SYCL/XPU device")
@pytest.mark.parametrize("dtype,allow_tf32", [
    (torch.float32, False),
    (torch.float32, True),
    (torch.float16, False),
    (torch.bfloat16, False),
])
@pytest.mark.parametrize("channels", [16, 13])  # aligned (16) & unaligned (13)
def test_sparse_conv_sycl_dtypes_fwd_bwd(dtype, allow_tf32, channels):
    coords_cpu = _make_sparse_coords(123)
    n_pts = coords_cpu.shape[0]
    n_idx_cpu, k_idx_cpu, splits_cpu = (
        torch.ops.open3d.build_submanifold_neighbors_3d(coords_cpu, [3, 3, 3],
                                                        [1, 1, 1]))
    torch.manual_seed(123)
    filters_cpu = torch.randn((27, channels, channels),
                              dtype=torch.float32,
                              requires_grad=True)
    feats_cpu = torch.randn((n_pts, channels),
                            dtype=torch.float32,
                            requires_grad=True)
    empty_cpu = torch.empty((0,), dtype=torch.float32)
    grad_out_cpu = torch.randn((n_pts, channels), dtype=torch.float32)

    out_ref = ml3d_torch.ops.sparse_conv(
        filters_cpu, feats_cpu, empty_cpu, n_idx_cpu, k_idx_cpu, empty_cpu,
        splits_cpu, False, 64, False)
    out_ref.backward(grad_out_cpu)

    filters_xpu = filters_cpu.detach().to(device="xpu",
                                          dtype=dtype).requires_grad_(True)
    feats_xpu = feats_cpu.detach().to(device="xpu",
                                      dtype=dtype).requires_grad_(True)
    empty_xpu = torch.empty((0,), device="xpu", dtype=dtype)
    out_xpu = ml3d_torch.ops.sparse_conv(
        filters_xpu, feats_xpu, empty_xpu, n_idx_cpu.to("xpu"),
        k_idx_cpu.to("xpu"), empty_xpu, splits_cpu.to("xpu"), False, 64,
        allow_tf32)
    out_xpu.backward(grad_out_cpu.to(device="xpu", dtype=dtype))

    assert out_xpu.dtype == dtype
    assert filters_xpu.grad.dtype == dtype
    assert feats_xpu.grad.dtype == dtype

    atol = 1e-3 if (dtype == torch.float32 and not allow_tf32) else 5e-2
    rtol = 1e-3 if (dtype == torch.float32 and not allow_tf32) else 5e-2
    assert torch.allclose(out_xpu.detach().float().cpu(),
                          out_ref.detach(),
                          atol=atol,
                          rtol=rtol)
    assert torch.allclose(filters_xpu.grad.float().cpu(),
                          filters_cpu.grad,
                          atol=atol,
                          rtol=rtol)
    assert torch.allclose(feats_xpu.grad.float().cpu(),
                          feats_cpu.grad,
                          atol=atol,
                          rtol=rtol)
