// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <torch/script.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "open3d/ml/pytorch/TorchHelper.h"

#ifdef BUILD_SYCL_MODULE
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
BuildSubmanifoldNeighbors3DSYCL(const torch::Tensor& coords,
                                int kd,
                                int kh,
                                int kw,
                                int dd,
                                int dh,
                                int dw);
#endif

namespace {

struct Coord4 {
    int32_t b, x, y, z;
    bool operator==(const Coord4& o) const {
        return b == o.b && x == o.x && y == o.y && z == o.z;
    }
};

struct Coord4Hash {
    size_t operator()(const Coord4& c) const {
        uint64_t h = 14695981039346656037ULL;
        const int32_t vals[4] = {c.b, c.x, c.y, c.z};
        for (int i = 0; i < 4; ++i) {
            h ^= static_cast<uint64_t>(static_cast<uint32_t>(vals[i]));
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
BuildSubmanifoldNeighbors3DCPU(const torch::Tensor& coords,
                               int kd,
                               int kh,
                               int kw,
                               int dd,
                               int dh,
                               int dw) {
    const int64_t num_points = coords.size(0);
    const int32_t* cptr = coords.data_ptr<int32_t>();

    std::unordered_map<Coord4, int32_t, Coord4Hash> table;
    table.reserve(static_cast<size_t>(num_points * 2));
    for (int64_t i = 0; i < num_points; ++i) {
        Coord4 key{cptr[i * 4 + 0], cptr[i * 4 + 1], cptr[i * 4 + 2],
                   cptr[i * 4 + 3]};
        table.emplace(key, static_cast<int32_t>(i));
    }

    const int half_d = kd / 2;
    const int half_h = kh / 2;
    const int half_w = kw / 2;

    torch::Tensor row_splits =
            torch::zeros({num_points + 1}, torch::dtype(torch::kInt64));
    int64_t* splits_ptr = row_splits.data_ptr<int64_t>();
    std::vector<int32_t> n_idx;
    std::vector<uint8_t> k_idx_vec;
    n_idx.reserve(static_cast<size_t>(num_points) * 8);
    k_idx_vec.reserve(static_cast<size_t>(num_points) * 8);

    for (int64_t i = 0; i < num_points; ++i) {
        const int32_t b = cptr[i * 4 + 0];
        const int32_t x = cptr[i * 4 + 1];
        const int32_t y = cptr[i * 4 + 2];
        const int32_t z = cptr[i * 4 + 3];
        int k_idx = 0;
        for (int kx = 0; kx < kd; ++kx) {
            const int32_t nx = x + (kx - half_d) * dd;
            for (int ky = 0; ky < kh; ++ky) {
                const int32_t ny = y + (ky - half_h) * dh;
                for (int kz = 0; kz < kw; ++kz, ++k_idx) {
                    const int32_t nz = z + (kz - half_w) * dw;
                    auto it = table.find(Coord4{b, nx, ny, nz});
                    if (it != table.end()) {
                        n_idx.push_back(it->second);
                        k_idx_vec.push_back(static_cast<uint8_t>(k_idx));
                    }
                }
            }
        }
        splits_ptr[i + 1] = static_cast<int64_t>(n_idx.size());
    }

    torch::Tensor neighbors_index = torch::empty(
            {static_cast<int64_t>(n_idx.size())}, torch::dtype(torch::kInt32));
    torch::Tensor neighbors_kernel_index =
            torch::empty({static_cast<int64_t>(k_idx_vec.size())},
                         torch::dtype(torch::kUInt8));
    if (!n_idx.empty()) {
        std::memcpy(neighbors_index.data_ptr<int32_t>(), n_idx.data(),
                    n_idx.size() * sizeof(int32_t));
        std::memcpy(neighbors_kernel_index.data_ptr<uint8_t>(),
                    k_idx_vec.data(), k_idx_vec.size() * sizeof(uint8_t));
    }
    return std::make_tuple(neighbors_index, neighbors_kernel_index, row_splits);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
BuildSubmanifoldNeighbors3D(torch::Tensor coords,
                            std::vector<int64_t> kernel_size,
                            std::vector<int64_t> dilation) {
    CHECK_TYPE(coords, kInt32);
    TORCH_CHECK(coords.dim() == 2 && coords.size(1) == 4,
                "coords must have shape [N, 4] (batch, x, y, z).");
    TORCH_CHECK(kernel_size.size() == 3,
                "kernel_size must have 3 elements [kD, kH, kW].");
    TORCH_CHECK(dilation.size() == 3,
                "dilation must have 3 elements [dD, dH, dW].");
    for (int i = 0; i < 3; ++i) {
        TORCH_CHECK(kernel_size[i] > 0 && kernel_size[i] <= 255,
                    "kernel_size entries must be in [1, 255].");
        TORCH_CHECK(dilation[i] > 0 &&
                            dilation[i] <= std::numeric_limits<int>::max(),
                    "dilation entries must be in [1, INT_MAX].");
    }
    TORCH_CHECK(kernel_size[0] * kernel_size[1] * kernel_size[2] <= 255,
                "kernel_size entries must be positive with product <= 255.");
    const int kd = static_cast<int>(kernel_size[0]);
    const int kh = static_cast<int>(kernel_size[1]);
    const int kw = static_cast<int>(kernel_size[2]);
    const int dd = static_cast<int>(dilation[0]);
    const int dh = static_cast<int>(dilation[1]);
    const int dw = static_cast<int>(dilation[2]);

    coords = coords.contiguous();
    if (coords.is_xpu()) {
#ifdef BUILD_SYCL_MODULE
        return BuildSubmanifoldNeighbors3DSYCL(coords, kd, kh, kw, dd, dh, dw);
#else
        TORCH_CHECK(false,
                    "build_submanifold_neighbors_3d was not compiled with "
                    "SYCL support.");
#endif
    } else if (coords.is_cpu()) {
        return BuildSubmanifoldNeighbors3DCPU(coords, kd, kh, kw, dd, dh, dw);
    } else {
        TORCH_CHECK(false,
                    "build_submanifold_neighbors_3d currently supports CPU and "
                    "XPU devices.");
    }
}

static auto registry = torch::RegisterOperators(
        "open3d::build_submanifold_neighbors_3d(Tensor coords, "
        "int[] kernel_size=[3, 3, 3], int[] dilation=[1, 1, 1]) "
        "-> (Tensor neighbors_index, Tensor neighbors_kernel_index, "
        "Tensor neighbors_row_splits)",
        &BuildSubmanifoldNeighbors3D);
