// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <tbb/parallel_for.h>

#include <cstdint>
#include <cstring>
#if defined(_MSC_VER)
#include <intrin.h>
#pragma intrinsic(_InterlockedCompareExchange)
#pragma intrinsic(_InterlockedCompareExchange64)
#endif

#include "open3d/core/Dispatch.h"
#include "open3d/core/Indexer.h"
#include "open3d/core/Tensor.h"
#include "open3d/utility/Logging.h"
#include "open3d/utility/Parallel.h"

namespace open3d {
namespace core {
namespace kernel {

template <typename func_t>
void LaunchIndexReductionKernel(int64_t dim,
                                const Device& device,
                                const Tensor& index,
                                const Tensor& src,
                                Tensor& dst,
                                const func_t& element_kernel) {
    // index: [N,], src: [N, D], dst: [M, D]
    // In Indexer, output shape defines the actual primary strides.
    // However, in IndexAdd_, input dominates the iterations.
    // So put dst (output) at indexer's input, and src (input) at output.
    Indexer indexer({dst}, src, DtypePolicy::NONE);

    // Index is simply a 1D contiguous tensor, with a different stride
    // behavior to src. So use raw pointer for simplicity.
    auto index_ptr = index.GetDataPtr<int64_t>();

    int64_t broadcasting_elems = 1;
    for (int64_t d = 1; d < src.NumDims(); ++d) {
        broadcasting_elems *= src.GetShape(d);
    }
    auto element_func = [=](int64_t workload_idx) {
        int reduction_idx = workload_idx / broadcasting_elems;
        int broadcasting_idx = workload_idx % broadcasting_elems;

        const int64_t idx = index_ptr[reduction_idx];
        int64_t dst_idx = idx * broadcasting_elems + broadcasting_idx;

        void* src_ptr = indexer.GetOutputPtr(0, workload_idx);
        void* dst_ptr = indexer.GetInputPtr(0, dst_idx);
        // Note input and output is switched here to adapt to the indexer
        element_kernel(src_ptr, dst_ptr);
    };

    const int64_t num_workloads = indexer.NumWorkloads();
    if (num_workloads >= 4096) {
        tbb::parallel_for(
                tbb::blocked_range<int64_t>(0, num_workloads,
                                            utility::DefaultGrainSizeTBB()),
                [&](const tbb::blocked_range<int64_t>& range) {
                    for (int64_t d = range.begin(); d < range.end(); ++d) {
                        element_func(d);
                    }
                });
    } else {
        for (int64_t d = 0; d < num_workloads; ++d) {
            element_func(d);
        }
    }
}

template <typename scalar_t>
static void CPUAtomicSumKernel(const void* src, void* dst) {
    static_assert(sizeof(scalar_t) == 4 || sizeof(scalar_t) == 8,
                  "CPUAtomicSumKernel supports only 4- and 8-byte scalars.");
    const scalar_t val = *static_cast<const scalar_t*>(src);
    if constexpr (sizeof(scalar_t) == 4) {
#if defined(_MSC_VER)
        static_assert(sizeof(long) == 4, "Expected long to be 32 bits.");
        long volatile* dst_l = static_cast<long volatile*>(dst);
        long old_l = _InterlockedCompareExchange(dst_l, 0L, 0L);
        for (;;) {
            scalar_t old_v;
            std::memcpy(&old_v, &old_l, sizeof(scalar_t));
            scalar_t new_v = old_v + val;
            long new_l;
            std::memcpy(&new_l, &new_v, sizeof(scalar_t));
            long prev = _InterlockedCompareExchange(dst_l, new_l, old_l);
            if (prev == old_l) {
                break;
            }
            old_l = prev;
        }
#else
        uint32_t* dst_u = static_cast<uint32_t*>(dst);
        uint32_t old_u = __atomic_load_n(dst_u, __ATOMIC_RELAXED);
        uint32_t new_u;
        do {
            scalar_t old_v;
            std::memcpy(&old_v, &old_u, sizeof(scalar_t));
            scalar_t new_v = old_v + val;
            std::memcpy(&new_u, &new_v, sizeof(scalar_t));
        } while (!__atomic_compare_exchange_n(dst_u, &old_u, new_u, true,
                                              __ATOMIC_RELAXED,
                                              __ATOMIC_RELAXED));
#endif
    } else {
#if defined(_MSC_VER)
        __int64 volatile* dst_l = static_cast<__int64 volatile*>(dst);
        __int64 old_l = _InterlockedCompareExchange64(dst_l, 0LL, 0LL);
        for (;;) {
            scalar_t old_v;
            std::memcpy(&old_v, &old_l, sizeof(scalar_t));
            scalar_t new_v = old_v + val;
            __int64 new_l;
            std::memcpy(&new_l, &new_v, sizeof(scalar_t));
            __int64 prev = _InterlockedCompareExchange64(dst_l, new_l, old_l);
            if (prev == old_l) {
                break;
            }
            old_l = prev;
        }
#else
        uint64_t* dst_u = static_cast<uint64_t*>(dst);
        uint64_t old_u = __atomic_load_n(dst_u, __ATOMIC_RELAXED);
        uint64_t new_u;
        do {
            scalar_t old_v;
            std::memcpy(&old_v, &old_u, sizeof(scalar_t));
            scalar_t new_v = old_v + val;
            std::memcpy(&new_u, &new_v, sizeof(scalar_t));
        } while (!__atomic_compare_exchange_n(dst_u, &old_u, new_u, true,
                                              __ATOMIC_RELAXED,
                                              __ATOMIC_RELAXED));
#endif
    }
}

void IndexAddCPU_(int64_t dim,
                  const Tensor& index,
                  const Tensor& src,
                  Tensor& dst) {
    DISPATCH_FLOAT_DTYPE_TO_TEMPLATE(src.GetDtype(), [&]() {
        LaunchIndexReductionKernel(dim, src.GetDevice(), index, src, dst,
                                   [](const void* src, void* dst) {
                                       CPUAtomicSumKernel<scalar_t>(src, dst);
                                   });
    });
}

}  // namespace kernel
}  // namespace core
}  // namespace open3d
