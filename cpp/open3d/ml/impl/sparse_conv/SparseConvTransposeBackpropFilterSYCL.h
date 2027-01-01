// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// SYCL port of SparseConvTransposeBackpropFilter.cuh. See SparseConvSYCL.h's
// file header for general porting notes. Uses <ColumnMajor, RowMajor> GEMM
// (same combo as SparseConvBackpropFilter) and MultiplyAndCopyColumnsSYCL for
// the optional out_importance-weighted gradient copy.
#pragma once

#include "open3d/ml/impl/GemmSYCL.h"
#include "open3d/ml/impl/continuous_conv/ContinuousConvSYCLKernels.h"
#include "open3d/ml/impl/misc/MemoryAllocation.h"
#include "open3d/ml/impl/sparse_conv/SparseConvSYCLKernels.h"
#include "open3d/utility/Helper.h"

using open3d::utility::DivUp;

namespace open3d {
namespace ml {
namespace impl {

/// SYCL version of SparseConvTransposeBackpropFilterCUDA. See
/// SparseConvTransposeBackpropFilter.cuh for the full parameter
/// documentation; semantics are identical.
template <class TFeat, class TOut, class TIndex, class TKernelIndex>
void SparseConvTransposeBackpropFilterSYCL(
        sycl::queue& queue,
        void* temp,
        size_t& temp_size,
        size_t& max_temp_size,
        int texture_alignment,
        TOut* filter_backprop,
        const std::vector<int>& filter_dims,
        TIndex num_out,
        const TFeat* out_importance,
        TIndex num_inp,
        const TFeat* inp_features,
        const TFeat* inp_neighbors_importance_sum,
        const int64_t* inp_neighbors_row_splits,
        size_t neighbors_index_size,
        const TIndex* neighbors_index,
        const TKernelIndex* neighbors_kernel_index,
        const TFeat* neighbors_importance,
        const int64_t* neighbors_row_splits,
        const TFeat* out_features_gradient,
        bool normalize,
        bool allow_tf32) {
    static_assert(
            std::is_same_v<TFeat, TOut>,
            "SparseConvTransposeBackpropFilterSYCL requires TFeat == TOut.");
    const bool get_temp_size = !temp;

    if (get_temp_size) {
        temp = (char*)1;
        temp_size = std::numeric_limits<int64_t>::max();
    }

    MemoryAllocation mem_temp(temp, temp_size, texture_alignment);

    const int in_channels = filter_dims[filter_dims.size() - 2];
    const int out_channels = filter_dims[filter_dims.size() - 1];

    int num_kernel_elements = 1;
    for (size_t i = 0; i < filter_dims.size() - 2; ++i)
        num_kernel_elements *= filter_dims[i];

    const size_t min_num_cols_per_run = std::min(size_t(num_out), size_t(32));
    const size_t max_num_cols_per_run = num_out;
    size_t bytes_per_column =
            sizeof(TFeat) * (num_kernel_elements * in_channels);
    if (out_importance) bytes_per_column += sizeof(TFeat) * out_channels;
    const size_t min_temp_size_bytes = min_num_cols_per_run * bytes_per_column;
    const size_t max_temp_size_bytes = max_num_cols_per_run * bytes_per_column;

    if (get_temp_size) {
        std::pair<char*, size_t> tmp =
                mem_temp.Alloc<char>(min_temp_size_bytes);
        temp_size = mem_temp.MaxUsed();
        mem_temp.Free(tmp);
        mem_temp.Alloc<char>(max_temp_size_bytes);
        max_temp_size = mem_temp.MaxUsed();
        return;
    }

    std::pair<void*, size_t> mem_columns = mem_temp.AllocLargestSegment();

    if (mem_columns.second < min_temp_size_bytes) {
        std::stringstream ss;
        ss << "temp is too small " << mem_columns.second
           << " bytes. Expected at least " << min_temp_size_bytes << " bytes\n";
        throw std::runtime_error(ss.str());
    }

    size_t num_cols_per_run =
            std::min(mem_columns.second / bytes_per_column, size_t(num_out));
    if (num_cols_per_run >= 8) {
        num_cols_per_run &= ~size_t(7);
    }
    if (num_out > 0 && num_cols_per_run == 0) {
        throw std::runtime_error(
                "temp buffer too small to fit even one output column.");
    }

    sycl::event filter_backprop_fill_event = queue.fill(
            filter_backprop, TOut(0),
            size_t(num_kernel_elements) * in_channels * out_channels);

    // sycl-tla-backed GEMM: A=gradient (col-major), B=columns (row-major),
    // C=filter_backprop (col-major); matches SparseConvBackpropFilterSYCL.

    TFeat* columns = (TFeat*)mem_columns.first;
    TFeat* gradient = ((TFeat*)mem_columns.first) +
                      num_cols_per_run * num_kernel_elements * in_channels;

    // Every chunk's GEMM accumulates (beta=1) into the same filter_backprop
    // buffer, so chunk N+1's GEMM must depend on chunk N's GEMM completion
    // event (GemmColumnMajorSYCL returns a completion event without blocking —
    // GemmSYCL.h).  FillColumnTranspose and (when present)
    // MultiplyAndCopyColumnsSYCL also depend on the previous GEMM since they
    // reuse the `columns`/`gradient` scratch that GEMM was still reading.
    sycl::event prev_gemm_event;
    size_t begin = 0;
    while (begin < size_t(num_out)) {
        const size_t remaining = size_t(num_out) - begin;
        size_t num_cols_this_run = std::min(num_cols_per_run, remaining);
        if (num_cols_this_run > 8 && (num_cols_this_run & 7) != 0) {
            num_cols_this_run &= ~size_t(7);
        }
        const TIndex begin_idx = TIndex(begin);
        const TIndex end_idx = TIndex(begin + num_cols_this_run);

        sycl::event gradient_ready_event;
        if (out_importance) {
            gradient_ready_event = MultiplyAndCopyColumnsSYCL(
                    queue, out_channels, num_cols_this_run, gradient,
                    out_features_gradient + begin * out_channels,
                    out_importance + begin,
                    begin == 0 ? std::vector<sycl::event>{}
                               : std::vector<sycl::event>{prev_gemm_event});
        } else {
            gradient = const_cast<TFeat*>(out_features_gradient +
                                          begin * out_channels);
        }

        sycl::event fill_column_event = FillColumnTransposeSYCL<TFeat, TIndex,
                                                                TKernelIndex>(
                queue, columns, in_channels, begin_idx, end_idx, num_out,
                num_inp, inp_features, inp_neighbors_importance_sum,
                inp_neighbors_row_splits, neighbors_index_size, neighbors_index,
                neighbors_kernel_index, neighbors_importance,
                neighbors_row_splits, num_kernel_elements, normalize,
                begin == 0
                        ? std::vector<sycl::event>{filter_backprop_fill_event}
                        : std::vector<sycl::event>{prev_gemm_event});

        const int m = out_channels;
        const int k = static_cast<int>(num_cols_this_run);
        const int n = num_kernel_elements * in_channels;
        const float alpha = 1;
        const TFeat* const A = gradient;
        const int lda = m;
        const TFeat* const B = columns;
        const int ldb = n;
        const float beta = 1;
        TOut* C = filter_backprop;
        const int ldc = m;

        // GEMM reads both `gradient` (written by MultiplyAndCopyColumnsSYCL,
        // when out_importance is set) and `columns` (written by
        // FillColumnTransposeSYCL), so it depends on both events.
        prev_gemm_event =
                GemmColumnMajorSYCL<cutlass::layout::ColumnMajor,
                                    cutlass::layout::RowMajor, TFeat>(
                        queue, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                        allow_tf32,
                        out_importance
                                ? std::vector<sycl::event>{fill_column_event,
                                                           gradient_ready_event}
                                : std::vector<sycl::event>{fill_column_event});
        begin += num_cols_this_run;
    }
}

}  // namespace impl
}  // namespace ml
}  // namespace open3d
