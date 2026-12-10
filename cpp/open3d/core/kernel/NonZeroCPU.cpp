// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <tbb/parallel_for.h>

#include <numeric>

#include "open3d/core/Indexer.h"
#include "open3d/core/kernel/NonZero.h"
#include "open3d/utility/Logging.h"
#include "open3d/utility/Parallel.h"

namespace open3d {
namespace core {
namespace kernel {

Tensor NonZeroCPU(const Tensor& src) {
    // Get flattened non-zero indices via parallel two-pass TBB scan/scatter.
    TensorIterator src_iter(src);
    const int64_t num_elements = src.NumElements();
    const int64_t num_dims = src.NumDims();
    if (num_elements == 0) {
        return Tensor({num_dims, 0}, core::Int64, src.GetDevice());
    }
    OPEN3D_ASSERT(src.GetDataPtr() != nullptr, "Internal error.");

    constexpr int64_t kChunkSize = 4096;
    const int64_t num_chunks = (num_elements + kChunkSize - 1) / kChunkSize;
    std::vector<int64_t> chunk_counts(static_cast<size_t>(num_chunks), 0);

    DISPATCH_DTYPE_TO_TEMPLATE_WITH_BOOL(src.GetDtype(), [&]() {
        tbb::parallel_for(
                tbb::blocked_range<int64_t>(0, num_chunks, 1),
                [&](const tbb::blocked_range<int64_t>& range) {
                    for (int64_t c = range.begin(); c < range.end(); ++c) {
                        const int64_t begin = c * kChunkSize;
                        const int64_t end =
                                std::min(begin + kChunkSize, num_elements);
                        int64_t count = 0;
                        for (int64_t idx = begin; idx < end; ++idx) {
                            const void* src_ptr = src_iter.GetPtr(idx);
                            if (*static_cast<const scalar_t*>(src_ptr) !=
                                scalar_t(0)) {
                                ++count;
                            }
                        }
                        chunk_counts[static_cast<size_t>(c)] = count;
                    }
                });
    });

    std::vector<int64_t> chunk_offsets(static_cast<size_t>(num_chunks), 0);
    int64_t num_non_zeros = 0;
    for (int64_t c = 0; c < num_chunks; ++c) {
        chunk_offsets[static_cast<size_t>(c)] = num_non_zeros;
        num_non_zeros += chunk_counts[static_cast<size_t>(c)];
    }

    SizeVector shape = src.GetShape();
    Tensor result({num_dims, num_non_zeros}, core::Int64, src.GetDevice());
    if (num_non_zeros == 0) {
        return result;
    }
    int64_t* result_ptr = result.GetDataPtr<int64_t>();

    DISPATCH_DTYPE_TO_TEMPLATE_WITH_BOOL(src.GetDtype(), [&]() {
        tbb::parallel_for(
                tbb::blocked_range<int64_t>(0, num_chunks, 1),
                [&](const tbb::blocked_range<int64_t>& range) {
                    for (int64_t c = range.begin(); c < range.end(); ++c) {
                        const int64_t begin = c * kChunkSize;
                        const int64_t end =
                                std::min(begin + kChunkSize, num_elements);
                        int64_t out_idx = chunk_offsets[static_cast<size_t>(c)];
                        for (int64_t idx = begin; idx < end; ++idx) {
                            const void* src_ptr = src_iter.GetPtr(idx);
                            if (*static_cast<const scalar_t*>(src_ptr) !=
                                scalar_t(0)) {
                                int64_t rem = idx;
                                for (int64_t dim = num_dims - 1; dim >= 0;
                                     --dim) {
                                    result_ptr[dim * num_non_zeros + out_idx] =
                                            rem % shape[dim];
                                    rem /= shape[dim];
                                }
                                ++out_idx;
                            }
                        }
                    }
                });
    });

    return result;
}

}  // namespace kernel
}  // namespace core
}  // namespace open3d
