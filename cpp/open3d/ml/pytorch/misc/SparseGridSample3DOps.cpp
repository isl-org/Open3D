// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <torch/script.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_map>

#include "open3d/ml/pytorch/TorchHelper.h"

#ifdef BUILD_SYCL_MODULE
template <class T>
torch::Tensor SparseGridSample3DSYCL(const torch::Tensor& feats,
                                     const torch::Tensor& coords,
                                     const torch::Tensor& query_points);
#endif

namespace {

struct GridCoord4 {
    int32_t b, x, y, z;
    bool operator==(const GridCoord4& o) const {
        return b == o.b && x == o.x && y == o.y && z == o.z;
    }
};

struct GridCoord4Hash {
    size_t operator()(const GridCoord4& c) const {
        uint64_t h = 14695981039346656037ULL;
        const int32_t vals[4] = {c.b, c.x, c.y, c.z};
        for (int i = 0; i < 4; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(vals[i]));
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

template <class T>
torch::Tensor SparseGridSample3DCPU(const torch::Tensor& feats,
                                    const torch::Tensor& coords,
                                    const torch::Tensor& query_points) {
    const int64_t num_points = coords.size(0);
    const int64_t num_channels = feats.size(1);
    const int64_t batch_size = query_points.size(0);
    const int64_t num_queries = query_points.size(1);

    torch::Tensor out = torch::zeros({batch_size, num_queries, num_channels},
                                     torch::dtype(feats.dtype()));
    if (num_points == 0 || batch_size == 0 || num_queries == 0 ||
        num_channels == 0) {
        return out;
    }

    const int32_t* cptr = coords.data_ptr<int32_t>();
    std::unordered_map<GridCoord4, int32_t, GridCoord4Hash> table;
    table.reserve(static_cast<size_t>(num_points * 2));
    for (int64_t i = 0; i < num_points; ++i) {
        table.emplace(GridCoord4{cptr[i * 4 + 0], cptr[i * 4 + 1],
                                 cptr[i * 4 + 2], cptr[i * 4 + 3]},
                      static_cast<int32_t>(i));
    }

    const T* fptr = feats.data_ptr<T>();
    const float* qptr = query_points.data_ptr<float>();
    T* optr = out.data_ptr<T>();

    const int64_t total_queries = batch_size * num_queries;
    for (int64_t idx = 0; idx < total_queries; ++idx) {
        const int32_t b = static_cast<int32_t>(idx / num_queries);
        const float qx = qptr[idx * 3 + 0];
        const float qy = qptr[idx * 3 + 1];
        const float qz = qptr[idx * 3 + 2];

        // Largest float strictly below INT32_MAX - 1 so x0 + 1 cannot overflow.
        constexpr float kMaxCoord = 2147483520.0f;
        constexpr float kMinCoord = -2147483648.0f;
        if (!std::isfinite(qx) || !std::isfinite(qy) || !std::isfinite(qz)) {
            continue;
        }
        const float x0_f = std::floor(qx);
        const float y0_f = std::floor(qy);
        const float z0_f = std::floor(qz);
        if (x0_f < kMinCoord || x0_f > kMaxCoord || y0_f < kMinCoord ||
            y0_f > kMaxCoord || z0_f < kMinCoord || z0_f > kMaxCoord) {
            continue;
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
                    auto it = table.find(
                            GridCoord4{b, x0 + dx, y0 + dy, z0 + dz});
                    if (it != table.end()) {
                        const float w = wx[dx] * wy[dy] * wz[dz];
                        corner_rows[k] = it->second;
                        corner_w[k] = w;
                        w_sum += w;
                    } else {
                        corner_rows[k] = -1;
                        corner_w[k] = 0.0f;
                    }
                }
            }
        }
        if (w_sum <= 0.0f) continue;

        const float inv_w_sum = 1.0f / w_sum;
        T* out_row = optr + idx * num_channels;
        for (int64_t c = 0; c < num_channels; ++c) {
            float acc = 0.0f;
            for (int corner = 0; corner < 8; ++corner) {
                if (corner_rows[corner] >= 0) {
                    acc += corner_w[corner] *
                           static_cast<float>(
                                   fptr[static_cast<int64_t>(
                                                corner_rows[corner]) *
                                                num_channels +
                                        c]);
                }
            }
            out_row[c] = static_cast<T>(acc * inv_w_sum);
        }
    }
    return out;
}

}  // namespace

torch::Tensor SparseGridSample3D(torch::Tensor feats,
                                 torch::Tensor coords,
                                 torch::Tensor query_points,
                                 std::string mode) {
    TORCH_CHECK(mode == "trilinear",
                "sparse_grid_sample_3d currently supports mode='trilinear'.");
    CHECK_TYPE(coords, kInt32);
    CHECK_TYPE(query_points, kFloat32);
    CHECK_SAME_DEVICE_TYPE(feats, coords, query_points);
    TORCH_CHECK(feats.dim() == 2, "feats must have shape [N, C].");
    TORCH_CHECK(coords.dim() == 2 && coords.size(1) == 4 &&
                        coords.size(0) == feats.size(0),
                "coords must have shape [N, 4] matching feats.size(0).");
    TORCH_CHECK(query_points.dim() == 3 && query_points.size(2) == 3,
                "query_points must have shape [B, L, 3].");

    feats = feats.contiguous();
    coords = coords.contiguous();
    query_points = query_points.contiguous();
    const auto& feat_dtype = feats.dtype();

#define CALL(T, fn)                            \
    if (CompareTorchDtype<T>(feat_dtype)) {    \
        return fn<T>(feats, coords, query_points); \
    }

    if (feats.is_xpu()) {
#ifdef BUILD_SYCL_MODULE
        CALL(float, SparseGridSample3DSYCL)
        CALL(at::Half, SparseGridSample3DSYCL)
        CALL(at::BFloat16, SparseGridSample3DSYCL)
#else
        TORCH_CHECK(false,
                    "sparse_grid_sample_3d was not compiled with SYCL "
                    "support.");
#endif
    } else if (feats.is_cpu()) {
        CALL(float, SparseGridSample3DCPU)
        CALL(at::Half, SparseGridSample3DCPU)
        CALL(at::BFloat16, SparseGridSample3DCPU)
    } else {
        TORCH_CHECK(false,
                    "sparse_grid_sample_3d currently supports CPU and XPU "
                    "devices.");
    }
#undef CALL

    TORCH_CHECK(false, "sparse_grid_sample_3d does not support dtype " +
                               feats.toString());
    return torch::Tensor();
}

static auto registry = torch::RegisterOperators(
        "open3d::sparse_grid_sample_3d(Tensor feats, Tensor coords, "
        "Tensor query_points, str mode='trilinear') -> Tensor",
        &SparseGridSample3D);
