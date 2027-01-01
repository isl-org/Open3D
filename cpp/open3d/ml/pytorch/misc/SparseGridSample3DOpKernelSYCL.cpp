// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <c10/xpu/XPUStream.h>
#include <torch/script.h>

#include <algorithm>

#include "open3d/ml/impl/misc/SparseGridSample3DSYCL.h"
#include "open3d/ml/pytorch/TorchHelper.h"

using namespace open3d;
using namespace open3d::ml::impl;

template <class T>
torch::Tensor SparseGridSample3DSYCL(const torch::Tensor& feats,
                                     const torch::Tensor& coords,
                                     const torch::Tensor& query_points) {
    const auto device = feats.device();
    const int64_t num_points = coords.size(0);
    const int64_t num_channels = feats.size(1);
    const int64_t batch_size = query_points.size(0);
    const int64_t num_queries = query_points.size(1);

    torch::Tensor out =
            torch::zeros({batch_size, num_queries, num_channels},
                         torch::dtype(feats.dtype()).device(device));
    if (num_points == 0 || batch_size == 0 || num_queries == 0 ||
        num_channels == 0) {
        return out;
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

    using SyclT = TorchToSYCLType_t<T>;
    static_assert(sizeof(T) == sizeof(SyclT),
                  "Torch and SYCL scalar types must have matching sizes.");
    SparseGridSample3DKernelSYCL<SyclT>(
            queue, lookup, reinterpret_cast<const SyclT*>(feats.data_ptr<T>()),
            num_channels, query_points.data_ptr<float>(), batch_size,
            num_queries, reinterpret_cast<SyclT*>(out.data_ptr<T>()));

    // Wait before backend destructs its USM buffers.
    queue.wait_and_throw();
    return out;
}

#define INSTANTIATE(T)                                               \
    template torch::Tensor SparseGridSample3DSYCL<T>(                \
            const torch::Tensor&, const torch::Tensor&,              \
            const torch::Tensor&);

INSTANTIATE(float)
INSTANTIATE(at::Half)
INSTANTIATE(at::BFloat16)
