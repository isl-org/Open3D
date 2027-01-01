// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// SYCL port of SparseConv.cuh. Structurally identical to the CUDA version:
// same two-pass temp-size query (see MemoryAllocation.h, reused verbatim -
// it is pure host-side bookkeeping, no CUDA/SYCL dependency), same
// chunked-GEMM loop over `num_cols_per_run` output points at a time. Only
// device-specific pieces changed: cudaStream_t -> sycl::queue&,
// cudaMemsetAsync -> queue.fill, CUTLASS 2.x device::Gemm -> the sycl-tla
// backed GemmColumnMajorSYCL shim (see GemmSYCL.h). Each chunk's FillColumn
// depends on the previous chunk's GEMM completion event (both write
// into/read from the shared `columns` scratch buffer); GemmColumnMajorSYCL
// does not block, so this event dependency is what keeps chunks correctly
// ordered.
#pragma once

#include "open3d/ml/impl/GemmSYCL.h"
#include "open3d/ml/impl/misc/MemoryAllocation.h"
#include "open3d/ml/impl/sparse_conv/SparseConvSYCLKernels.h"
#include "open3d/utility/Helper.h"

using open3d::utility::DivUp;

namespace open3d {
namespace ml {
namespace impl {

/// SYCL version of SparseConvComputeFeaturesCUDA. See SparseConv.cuh for the
/// full parameter documentation; semantics are identical.
template <class TFeat, class TOut, class TIndex, class TKernelIndex>
void SparseConvComputeFeaturesSYCL(sycl::queue& queue,
                                   void* temp,
                                   size_t& temp_size,
                                   size_t& max_temp_size,
                                   int texture_alignment,
                                   TOut* out_features,
                                   const std::vector<int>& filter_dims,
                                   const TFeat* filter,
                                   TIndex num_out,
                                   TIndex num_inp,
                                   const TFeat* inp_features,
                                   const TFeat* inp_importance,
                                   size_t neighbors_index_size,
                                   const TIndex* neighbors_index,
                                   const TKernelIndex* neighbors_kernel_index,
                                   const TFeat* neighbors_importance,
                                   const int64_t* neighbors_row_splits,
                                   bool normalize,
                                   bool allow_tf32) {
    static_assert(std::is_same_v<TFeat, TOut>,
                  "SparseConvComputeFeaturesSYCL requires TFeat == TOut.");
    const bool get_temp_size = !temp;

    if (get_temp_size) {
        temp = (char*)1;  // worst case alignment
        temp_size = std::numeric_limits<int64_t>::max();
    }

    MemoryAllocation mem_temp(temp, temp_size, texture_alignment);

    const int in_channels = filter_dims[filter_dims.size() - 2];
    const int out_channels = filter_dims[filter_dims.size() - 1];

    int num_kernel_elements = 1;
    for (size_t i = 0; i < filter_dims.size() - 2; ++i)
        num_kernel_elements *= filter_dims[i];

    // We want to allocate memory for at least 32 output points.
    const size_t min_num_cols_per_run = std::min(size_t(num_out), size_t(32));
    const size_t max_num_cols_per_run = num_out;
    const size_t bytes_per_column =
            sizeof(TFeat) * (num_kernel_elements * in_channels);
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

    sycl::event out_features_fill_event =
            queue.fill(out_features, TOut(0), size_t(num_out) * out_channels);

    size_t num_cols_per_run =
            std::min(mem_columns.second / bytes_per_column, size_t(num_out));
    // Round down to a multiple of 8 when possible so full chunks satisfy
    // GemmSYCL's 128-bit XMX alignment requirements (4 elements for fp32/tf32,
    // 8 elements for fp16/bf16). Only a final tail of <8 columns falls back.
    if (num_cols_per_run >= 8) {
        num_cols_per_run &= ~size_t(7);
    }
    if (num_out > 0 && num_cols_per_run == 0) {
        throw std::runtime_error(
                "temp buffer too small to fit even one output column.");
    }

    TFeat* columns = (TFeat*)mem_columns.first;

    // Each chunk's GEMM reads the `columns` buffer that chunk's FillColumn
    // just wrote, so it depends on that specific FillColumn event (via
    // GemmColumnMajorSYCL's ext_oneapi_submit_barrier, see GemmSYCL.h)
    // rather than assuming queue order. GemmColumnMajorSYCL does NOT block
    // before returning (see GemmSYCL.h), so the NEXT chunk's FillColumn --
    // which reuses the same `columns` scratch buffer -- must explicitly
    // depend on the previous chunk's GEMM event.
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

        sycl::event fill_column_event = FillColumnSYCL<TFeat, TIndex,
                                                       TKernelIndex>(
                queue, columns, in_channels, begin_idx, end_idx, num_out,
                num_inp, inp_features, inp_importance, neighbors_index_size,
                neighbors_index, neighbors_kernel_index, neighbors_importance,
                neighbors_row_splits, num_kernel_elements, normalize,
                begin == 0 ? std::vector<sycl::event>{out_features_fill_event}
                           : std::vector<sycl::event>{prev_gemm_event});

        // C(MxN) = A(MxK) * B(KxN); A=filter, B=columns, C=out_features.
        const int m = out_channels;
        const int k = num_kernel_elements * in_channels;
        const int n = static_cast<int>(num_cols_this_run);
        const float alpha = 1;
        const TFeat* const A = filter;
        const int lda = m;
        const TFeat* const B = columns;
        const int ldb = k;
        const float beta = 1;
        TOut* C = out_features + begin * out_channels;
        const int ldc = m;

        prev_gemm_event =
                GemmColumnMajorSYCL<cutlass::layout::ColumnMajor,
                                    cutlass::layout::ColumnMajor, TFeat>(
                        queue, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                        allow_tf32, {fill_column_event});
        begin += num_cols_this_run;
    }
}

}  // namespace impl
}  // namespace ml
}  // namespace open3d
