// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Fused SYCL sparse 3D trilinear grid sampler reusing Open3D's in-tree
// SYCLHashBackend on the caller's sycl::queue.
#pragma once

#include <sycl/sycl.hpp>

#include "open3d/core/ParallelFor.h"
#include "open3d/ml/impl/misc/SubmanifoldNeighborsSYCL.h"

namespace open3d {
namespace ml {
namespace impl {

/// For each query point [b, l] in [B, L, 3], probes all 8 surrounding sparse
/// voxel corners via \p lookup and writes normalized trilinearly interpolated
/// features to \p out ([B, L, C]). Empty corners are ignored; if all 8 corners
/// are empty, writes 0.
template <class T>
inline void SparseGridSample3DKernelSYCL(
        sycl::queue& queue,
        const core::SYCLHashDeviceLookup<SparseCoordKey4,
                                         SparseCoordHash4,
                                         SparseCoordEq4>& lookup,
        const T* feats,
        int64_t num_channels,
        const float* query_points,
        int64_t batch_size,
        int64_t num_queries,
        T* out) {
    const int64_t total_queries = batch_size * num_queries;
    if (total_queries <= 0 || num_channels <= 0) return;

    core::ParallelFor(queue, total_queries, [=](int64_t idx) {
        const int32_t b = static_cast<int32_t>(idx / num_queries);
        const float qx = query_points[idx * 3 + 0];
        const float qy = query_points[idx * 3 + 1];
        const float qz = query_points[idx * 3 + 2];

        T* out_row = out + idx * num_channels;
        // Largest float strictly below INT32_MAX - 1 so x0 + 1 cannot overflow.
        constexpr float kMaxCoord = 2147483520.0f;
        constexpr float kMinCoord = -2147483648.0f;
        if (!sycl::isfinite(qx) || !sycl::isfinite(qy) || !sycl::isfinite(qz)) {
            for (int64_t c = 0; c < num_channels; ++c) {
                out_row[c] = static_cast<T>(0.0f);
            }
            return;
        }
        const float x0_f = sycl::floor(qx);
        const float y0_f = sycl::floor(qy);
        const float z0_f = sycl::floor(qz);
        if (x0_f < kMinCoord || x0_f > kMaxCoord || y0_f < kMinCoord ||
            y0_f > kMaxCoord || z0_f < kMinCoord || z0_f > kMaxCoord) {
            for (int64_t c = 0; c < num_channels; ++c) {
                out_row[c] = static_cast<T>(0.0f);
            }
            return;
        }
        const int32_t x0 = static_cast<int32_t>(x0_f);
        const int32_t y0 = static_cast<int32_t>(y0_f);
        const int32_t z0 = static_cast<int32_t>(z0_f);

        const float fx = qx - x0_f;
        const float fy = qy - y0_f;
        const float fz = qz - z0_f;
        const float wx[2] = {1.0f - fx, fx};
        const float wy[2] = {1.0f - fy, fy};
        const float wz[2] = {1.0f - fz, fz};

        int32_t corner_rows[8];
        float corner_w[8];
        float w_sum = 0.0f;
        int k = 0;
        for (int dx = 0; dx < 2; ++dx) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dz = 0; dz < 2; ++dz, ++k) {
                    const SparseCoordKey4 key(b, x0 + dx, y0 + dy, z0 + dz);
                    const core::buf_index_t bi = lookup.Find(key);
                    if (bi != static_cast<core::buf_index_t>(-1)) {
                        const float w = wx[dx] * wy[dy] * wz[dz];
                        corner_rows[k] = *static_cast<const int32_t*>(
                                lookup.accessor.GetValuePtr(bi, 0));
                        corner_w[k] = w;
                        w_sum += w;
                    } else {
                        corner_rows[k] = -1;
                        corner_w[k] = 0.0f;
                    }
                }
            }
        }

        if (w_sum <= 0.0f) {
            for (int64_t c = 0; c < num_channels; ++c) {
                out_row[c] = static_cast<T>(0.0f);
            }
            return;
        }
        const float inv_w_sum = 1.0f / w_sum;
        for (int64_t c = 0; c < num_channels; ++c) {
            float acc = 0.0f;
            for (int corner = 0; corner < 8; ++corner) {
                if (corner_rows[corner] >= 0) {
                    acc += corner_w[corner] *
                           static_cast<float>(
                                   feats[static_cast<int64_t>(
                                                 corner_rows[corner]) *
                                                 num_channels +
                                         c]);
                }
            }
            out_row[c] = static_cast<T>(acc * inv_w_sum);
        }
    });
}

}  // namespace impl
}  // namespace ml
}  // namespace open3d
