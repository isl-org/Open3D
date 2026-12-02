// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Fused SYCL 3D submanifold sparse convolution neighbor builder reusing
// Open3D's in-tree SYCLHashBackend on the caller's sycl::queue.
#pragma once

#include <sycl/sycl.hpp>
#include <vector>

#include "open3d/core/Device.h"
#include "open3d/core/ParallelFor.h"
#include "open3d/core/SYCLContext.h"
#include "open3d/core/hashmap/Dispatch.h"
#include "open3d/core/hashmap/SYCL/SYCLHashBackend.h"

namespace open3d {
namespace ml {
namespace impl {

using SparseCoordKey4 = utility::MiniVec<int32_t, 4>;
using SparseCoordHash4 = utility::MiniVecHash<int32_t, 4>;
using SparseCoordEq4 = utility::MiniVecEq<int32_t, 4>;
using SparseCoordSYCLHashBackend =
        core::SYCLHashBackend<SparseCoordKey4, SparseCoordHash4, SparseCoordEq4>;

/// Pass 1: count valid neighbors per active voxel using \p lookup.
inline void CountSubmanifoldNeighbors3DSYCL(
        sycl::queue& queue,
        const core::SYCLHashDeviceLookup<SparseCoordKey4,
                                         SparseCoordHash4,
                                         SparseCoordEq4>& lookup,
        const int32_t* coords,
        int64_t num_points,
        int kd,
        int kh,
        int kw,
        int dd,
        int dh,
        int dw,
        int64_t* counts) {
    if (num_points <= 0) return;
    const int half_d = kd / 2;
    const int half_h = kh / 2;
    const int half_w = kw / 2;
    core::ParallelFor(queue, num_points, [=](int64_t i) {
        const int32_t b = coords[i * 4 + 0];
        const int32_t x = coords[i * 4 + 1];
        const int32_t y = coords[i * 4 + 2];
        const int32_t z = coords[i * 4 + 3];
        int64_t cnt = 0;
        for (int kx = 0; kx < kd; ++kx) {
            const int32_t nx = x + (kx - half_d) * dd;
            for (int ky = 0; ky < kh; ++ky) {
                const int32_t ny = y + (ky - half_h) * dh;
                for (int kz = 0; kz < kw; ++kz) {
                    const int32_t nz = z + (kz - half_w) * dw;
                    SparseCoordKey4 key(b, nx, ny, nz);
                    if (lookup.Find(key) !=
                        static_cast<core::buf_index_t>(-1)) {
                        ++cnt;
                    }
                }
            }
        }
        counts[i] = cnt;
    });
}

/// Pass 2: scatter valid neighbor indices and kernel indices into CSR arrays.
inline void ScatterSubmanifoldNeighbors3DSYCL(
        sycl::queue& queue,
        const core::SYCLHashDeviceLookup<SparseCoordKey4,
                                         SparseCoordHash4,
                                         SparseCoordEq4>& lookup,
        const int32_t* coords,
        int64_t num_points,
        int kd,
        int kh,
        int kw,
        int dd,
        int dh,
        int dw,
        const int64_t* row_splits,
        int32_t* neighbors_index,
        uint8_t* neighbors_kernel_index) {
    if (num_points <= 0) return;
    const int half_d = kd / 2;
    const int half_h = kh / 2;
    const int half_w = kw / 2;
    core::ParallelFor(queue, num_points, [=](int64_t i) {
        const int32_t b = coords[i * 4 + 0];
        const int32_t x = coords[i * 4 + 1];
        const int32_t y = coords[i * 4 + 2];
        const int32_t z = coords[i * 4 + 3];
        int64_t out_pos = row_splits[i];
        int k_idx = 0;
        for (int kx = 0; kx < kd; ++kx) {
            const int32_t nx = x + (kx - half_d) * dd;
            for (int ky = 0; ky < kh; ++ky) {
                const int32_t ny = y + (ky - half_h) * dh;
                for (int kz = 0; kz < kw; ++kz, ++k_idx) {
                    const int32_t nz = z + (kz - half_w) * dw;
                    SparseCoordKey4 key(b, nx, ny, nz);
                    const core::buf_index_t bi = lookup.Find(key);
                    if (bi != static_cast<core::buf_index_t>(-1)) {
                        const int32_t row_idx = *static_cast<const int32_t*>(
                                lookup.accessor.GetValuePtr(bi, 0));
                        neighbors_index[out_pos] = row_idx;
                        neighbors_kernel_index[out_pos] =
                                static_cast<uint8_t>(k_idx);
                        ++out_pos;
                    }
                }
            }
        }
    });
}

}  // namespace impl
}  // namespace ml
}  // namespace open3d
