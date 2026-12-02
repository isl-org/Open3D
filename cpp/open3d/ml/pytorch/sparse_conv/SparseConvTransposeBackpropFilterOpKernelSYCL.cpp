// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
//
#include <c10/xpu/XPUStream.h>
#include <torch/script.h>

#include <vector>

#include "open3d/ml/impl/sparse_conv/SparseConvTransposeBackpropFilterSYCL.h"
#include "open3d/ml/pytorch/TorchHelper.h"

using namespace open3d::ml::impl;

template <class TFeat, class TOut, class TIndex, class TKernelIndex>
void SparseConvTransposeBackpropFilterSYCL(
        const torch::Tensor& filters,
        const torch::Tensor& out_importance,
        const torch::Tensor& inp_features,
        const torch::Tensor& inp_neighbors_importance_sum,
        const torch::Tensor& inp_neighbors_row_splits,
        const torch::Tensor& neighbors_index,
        const torch::Tensor& neighbors_kernel_index,
        const torch::Tensor& neighbors_importance,
        const torch::Tensor& neighbors_row_splits,
        const torch::Tensor& out_features_gradient,
        const bool normalize,
        const int64_t max_temp_mem_MB,
        const bool allow_tf32,
        torch::Tensor& filter_backprop) {
    std::vector<int> filter_dims;
    for (auto d : filters.sizes()) {
        filter_dims.push_back(d);
    }

    sycl::queue& queue = c10::xpu::getCurrentXPUStream().queue();
    const int texture_alignment = 64;

    auto device = filters.device();
    using SyclFeat = TorchToSYCLType_t<TFeat>;
    using SyclOut = TorchToSYCLType_t<TOut>;
    static_assert(sizeof(TFeat) == sizeof(SyclFeat) &&
                          sizeof(TOut) == sizeof(SyclOut),
                  "Torch and SYCL scalar types must have matching sizes.");

    RunSYCLWithTempMemory(
            device, max_temp_mem_MB,
            [&](void* temp_ptr, size_t& temp_size, size_t& max_temp_size) {
                SparseConvTransposeBackpropFilterSYCL<SyclFeat, SyclOut, TIndex,
                                                      TKernelIndex>(
                        queue, temp_ptr, temp_size, max_temp_size,
                        texture_alignment,
                        reinterpret_cast<SyclOut*>(
                                filter_backprop.data_ptr<TOut>()),
                        filter_dims, neighbors_row_splits.size(0) - 1,
                        out_importance.size(0)
                                ? reinterpret_cast<const SyclFeat*>(
                                          out_importance.data_ptr<TFeat>())
                                : nullptr,
                        inp_features.size(0),
                        reinterpret_cast<const SyclFeat*>(
                                inp_features.data_ptr<TFeat>()),
                        inp_neighbors_importance_sum.size(0)
                                ? reinterpret_cast<const SyclFeat*>(
                                          inp_neighbors_importance_sum
                                                  .data_ptr<TFeat>())
                                : nullptr,
                        inp_neighbors_row_splits.data_ptr<int64_t>(),
                        neighbors_index.size(0),
                        neighbors_index.data_ptr<TIndex>(),
                        neighbors_kernel_index.data_ptr<TKernelIndex>(),
                        neighbors_importance.size(0)
                                ? reinterpret_cast<const SyclFeat*>(
                                          neighbors_importance.data_ptr<TFeat>())
                                : nullptr,
                        neighbors_row_splits.data_ptr<int64_t>(),
                        reinterpret_cast<const SyclFeat*>(
                                out_features_gradient.data_ptr<TFeat>()),
                        normalize, allow_tf32);
            });
}
#define INSTANTIATE(TFeat, TOut, TIndex, TKernelIndex)                         \
    template void                                                              \
    SparseConvTransposeBackpropFilterSYCL<TFeat, TOut, TIndex, TKernelIndex>(  \
            const torch::Tensor& filters, const torch::Tensor& out_importance, \
            const torch::Tensor& inp_features,                                 \
            const torch::Tensor& inp_neighbors_importance_sum,                 \
            const torch::Tensor& inp_neighbors_row_splits,                     \
            const torch::Tensor& neighbors_index,                              \
            const torch::Tensor& neighbors_kernel_index,                       \
            const torch::Tensor& neighbors_importance,                         \
            const torch::Tensor& neighbors_row_splits,                         \
            const torch::Tensor& out_features_gradient, const bool normalize,  \
            const int64_t max_temp_mem_MB, const bool allow_tf32,              \
            torch::Tensor& filter_backprop);

INSTANTIATE(float, float, int32_t, uint8_t)
INSTANTIATE(at::Half, at::Half, int32_t, uint8_t)
INSTANTIATE(at::BFloat16, at::BFloat16, int32_t, uint8_t)
