// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <c10/xpu/XPUStream.h>
#include <torch/script.h>

#include <algorithm>
#include <tuple>

#include "open3d/ml/impl/misc/SubmanifoldNeighborsSYCL.h"
#include "open3d/ml/pytorch/TorchHelper.h"

using namespace open3d;
using namespace open3d::ml::impl;

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
BuildSubmanifoldNeighbors3DSYCL(const torch::Tensor& coords,
                                int kd,
                                int kh,
                                int kw,
                                int dd,
                                int dh,
                                int dw) {
    const auto device = coords.device();
    const int64_t num_points = coords.size(0);
    if (num_points == 0) {
        auto empty_idx =
                torch::empty({0}, torch::dtype(torch::kInt32).device(device));
        auto empty_kidx =
                torch::empty({0}, torch::dtype(torch::kUInt8).device(device));
        auto splits =
                torch::zeros({1}, torch::dtype(torch::kInt64).device(device));
        return std::make_tuple(empty_idx, empty_kidx, splits);
    }

    const int dev_idx =
            device.has_index() ? static_cast<int>(device.index()) : 0;
    sycl::queue& queue = c10::xpu::getCurrentXPUStream(dev_idx).queue();
    const core::Device o3d_device(core::Device::DeviceType::SYCL, dev_idx);
    core::sy::SYCLScopedQueue scoped_queue(o3d_device, queue);

    SparseCoordSYCLHashBackend backend(
            std::max<int64_t>(num_points, 16), sizeof(SparseCoordKey4),
            {sizeof(int32_t)}, o3d_device);

    torch::Tensor row_ids = torch::arange(
            num_points, torch::dtype(torch::kInt32).device(device));
    torch::Tensor tmp_buf_indices = torch::empty(
            {num_points}, torch::dtype(torch::kInt32).device(device));
    torch::Tensor tmp_masks = torch::empty(
            {num_points}, torch::dtype(torch::kBool).device(device));

    backend.Insert(coords.data_ptr<int32_t>(), {row_ids.data_ptr<int32_t>()},
                   reinterpret_cast<core::buf_index_t*>(
                           tmp_buf_indices.data_ptr<int32_t>()),
                   tmp_masks.data_ptr<bool>(), num_points);

    auto lookup = backend.GetDeviceLookup();

    torch::Tensor counts = torch::empty(
            {num_points}, torch::dtype(torch::kInt64).device(device));
    CountSubmanifoldNeighbors3DSYCL(queue, lookup, coords.data_ptr<int32_t>(),
                                    num_points, kd, kh, kw, dd, dh, dw,
                                    counts.data_ptr<int64_t>());

    torch::Tensor row_splits = torch::zeros(
            {num_points + 1}, torch::dtype(torch::kInt64).device(device));
    row_splits.slice(0, 1, num_points + 1).copy_(counts.cumsum(0));

    const int64_t total_neighbors = row_splits[num_points].item<int64_t>();
    torch::Tensor neighbors_index = torch::empty(
            {total_neighbors}, torch::dtype(torch::kInt32).device(device));
    torch::Tensor neighbors_kernel_index = torch::empty(
            {total_neighbors}, torch::dtype(torch::kUInt8).device(device));

    if (total_neighbors > 0) {
        ScatterSubmanifoldNeighbors3DSYCL(
                queue, lookup, coords.data_ptr<int32_t>(), num_points, kd, kh,
                kw, dd, dh, dw, row_splits.data_ptr<int64_t>(),
                neighbors_index.data_ptr<int32_t>(),
                neighbors_kernel_index.data_ptr<uint8_t>());
    }
    // Wait before backend destructs its USM buffers.
    queue.wait_and_throw();

    return std::make_tuple(neighbors_index, neighbors_kernel_index, row_splits);
}
