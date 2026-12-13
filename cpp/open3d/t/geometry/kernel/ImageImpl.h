// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <limits>

#include "open3d/core/CUDAUtils.h"
#include "open3d/core/Dispatch.h"
#include "open3d/core/Indexer.h"
#include "open3d/core/Tensor.h"
#include "open3d/t/geometry/kernel/GeometryIndexer.h"
#include "open3d/t/geometry/kernel/GeometryMacros.h"

namespace open3d {
namespace t {
namespace geometry {
namespace kernel {
namespace image {

#if !defined(__CUDACC__) && !defined(__HIPCC__)
using std::isinf;
using std::isnan;
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
void ToCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void ToSYCL
#else
void ToCPU
#endif
        (const core::Tensor& src,
         core::Tensor& dst,
         double scale,
         double offset) {
    core::Indexer indexer({src}, dst, core::DtypePolicy::NONE);
    // elem_t: corresponds to dst_dtype.
    // scalar_t: corresponds to src_dtype.
    // calc_t: calculation type for intermediate results.
#define LINEAR_SATURATE(elem_t, calc_t)                                        \
    elem_t limits[2] = {std::numeric_limits<elem_t>::min(),                    \
                        std::numeric_limits<elem_t>::max()};                   \
    calc_t c_scale = static_cast<calc_t>(scale);                               \
    calc_t c_offset = static_cast<calc_t>(offset);                             \
    DISPATCH_DTYPE_TO_TEMPLATE(src.GetDtype(), [&]() {                         \
        core::ParallelFor(                                                     \
                src.GetDevice(), indexer.NumWorkloads(),                       \
                [=] OPEN3D_DEVICE(int64_t workload_idx) {                      \
                    auto src_ptr =                                             \
                            indexer.GetInputPtr<scalar_t>(0, workload_idx);    \
                    auto dst_ptr = indexer.GetOutputPtr<elem_t>(workload_idx); \
                    calc_t out = static_cast<calc_t>(*src_ptr) * c_scale +     \
                                 c_offset;                                     \
                    out = out < limits[0] ? limits[0] : out;                   \
                    out = out > limits[1] ? limits[1] : out;                   \
                    *dst_ptr = static_cast<elem_t>(out);                       \
                });                                                            \
    });
    core::Dtype dst_dtype = dst.GetDtype();
    if (dst_dtype == core::Float32) {
        LINEAR_SATURATE(float, float)
    } else if (dst_dtype == core::Float64) {
        LINEAR_SATURATE(double, double)
    } else if (dst_dtype == core::Int8) {
        LINEAR_SATURATE(int8_t, float)
    } else if (dst_dtype == core::UInt8) {
        LINEAR_SATURATE(uint8_t, float)
    } else if (dst_dtype == core::Int16) {
        LINEAR_SATURATE(int16_t, float)
    } else if (dst_dtype == core::UInt16) {
        LINEAR_SATURATE(uint16_t, float)
    } else if (dst_dtype == core::Int32) {
        LINEAR_SATURATE(int32_t, double)
    } else if (dst_dtype == core::UInt32) {
        LINEAR_SATURATE(uint32_t, double)
    } else if (dst_dtype == core::Int64) {
        LINEAR_SATURATE(int64_t, double)
    } else if (dst_dtype == core::UInt64) {
        LINEAR_SATURATE(uint64_t, double)
    }
#undef LINEAR_SATURATE
}

#if defined(__CUDACC__) || defined(__HIPCC__)
void ClipTransformCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void ClipTransformSYCL
#else
void ClipTransformCPU
#endif
        (const core::Tensor& src,
         core::Tensor& dst,
         float scale,
         float min_value,
         float max_value,
         float clip_fill) {
    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_indexer(dst, 2);

    int64_t rows = src.GetShape(0);
    int64_t cols = dst.GetShape(1);
    int64_t n = rows * cols;

    DISPATCH_DTYPE_TO_TEMPLATE(src.GetDtype(), [&]() {
        core::ParallelFor(src.GetDevice(), n,
                          [=] OPEN3D_DEVICE(int64_t workload_idx) {
                              int64_t y = workload_idx / cols;
                              int64_t x = workload_idx % cols;

                              float in = static_cast<float>(
                                      *src_indexer.GetDataPtr<scalar_t>(x, y));
                              float out = in / scale;
                              out = out <= min_value ? clip_fill : out;
                              out = out >= max_value ? clip_fill : out;
                              *dst_indexer.GetDataPtr<float>(x, y) = out;
                          });
    });
}

// Reimplementation of the reference:
// https://github.com/mp3guy/ICPCUDA/blob/master/Cuda/pyrdown.cu#L41
#if defined(__CUDACC__) || defined(__HIPCC__)
void PyrDownDepthCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void PyrDownDepthSYCL
#else
void PyrDownDepthCPU
#endif
        (const core::Tensor& src,
         core::Tensor& dst,
         float depth_diff,
         float invalid_fill) {
    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_indexer(dst, 2);

    int rows = src_indexer.GetShape(0);
    int cols = src_indexer.GetShape(1);

    int rows_down = dst_indexer.GetShape(0);
    int cols_down = dst_indexer.GetShape(1);
    int n = rows_down * cols_down;

    // Gaussian filter window size
    // Gaussian filter weights
    const int gkernel_size = 5;
    const int gkernel_size_2 = gkernel_size / 2;
    const float gweights[3] = {0.375f, 0.25f, 0.0625f};

#if !defined(__CUDACC__) && !defined(__HIPCC__)
    using std::abs;
    using std::max;
    using std::min;
#endif

    core::ParallelFor(
            src.GetDevice(), n, [=] OPEN3D_DEVICE(int64_t workload_idx) {
                int y = workload_idx / cols_down;
                int x = workload_idx % cols_down;

                int y_src = 2 * y;
                int x_src = 2 * x;

                float v_center = *src_indexer.GetDataPtr<float>(x_src, y_src);
                if (v_center == invalid_fill) {
                    *dst_indexer.GetDataPtr<float>(x, y) = invalid_fill;
                    return;
                }

                int x_min = max(0, x_src - gkernel_size_2);
                int y_min = max(0, y_src - gkernel_size_2);

                int x_max = min(cols - 1, x_src + gkernel_size_2);
                int y_max = min(rows - 1, y_src + gkernel_size_2);

                float v_sum = 0;
                float w_sum = 0;
                for (int yk = y_min; yk <= y_max; ++yk) {
                    for (int xk = x_min; xk <= x_max; ++xk) {
                        float v = *src_indexer.GetDataPtr<float>(xk, yk);
                        int dy = abs(yk - y_src);
                        int dx = abs(xk - x_src);

                        if (v != invalid_fill &&
                            abs(v - v_center) < depth_diff) {
                            float w = gweights[dx] * gweights[dy];
                            v_sum += w * v;
                            w_sum += w;
                        }
                    }
                }

                *dst_indexer.GetDataPtr<float>(x, y) =
                        w_sum == 0 ? invalid_fill : v_sum / w_sum;
            });
}

// Workaround for lack of Intel GPU bilateral filter, Sobel filter, ImageResize
// and Gaussian filter support in IPP.
#if defined(SYCL_LANGUAGE_VERSION)
void FilterBilateralSYCL(const core::Tensor& src,
                         core::Tensor& dst,
                         int kernel_size,
                         float value_sigma,
                         float dist_sigma) {
    if (src.GetDtype() != core::Float32 && src.GetDtype() != core::UInt8) {
        utility::LogError("SYCL bilateral filter does not support dtype {}.",
                          src.GetDtype().ToString());
    }

    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_indexer(dst, 2);

    const int rows = src_indexer.GetShape(0);
    const int cols = src_indexer.GetShape(1);
    const int radius = kernel_size / 2;
    const float inv_value_sigma_squared = 0.5f / (value_sigma * value_sigma);
    const float inv_dist_sigma_squared = 0.5f / (dist_sigma * dist_sigma);

    using std::exp;
    DISPATCH_DTYPE_TO_TEMPLATE(src.GetDtype(), [&]() {
        core::ParallelFor(
                src.GetDevice(), static_cast<int64_t>(rows) * cols,
                [=] OPEN3D_DEVICE(int64_t workload_idx) {
                    const int y = workload_idx / cols;
                    const int x = workload_idx % cols;
                    const float center = static_cast<float>(
                            *src_indexer.GetDataPtr<scalar_t>(x, y));
                    float value_sum = 0.0f;
                    float weight_sum = 0.0f;

                    for (int dy = -radius; dy <= radius; ++dy) {
                        const int sample_y = y + dy;
                        if (sample_y < 0 || sample_y >= rows) continue;
                        for (int dx = -radius; dx <= radius; ++dx) {
                            const int sample_x = x + dx;
                            if (sample_x < 0 || sample_x >= cols) continue;
                            const float sample = static_cast<float>(
                                    *src_indexer.GetDataPtr<scalar_t>(
                                            sample_x, sample_y));
                            const float spatial_distance =
                                    static_cast<float>(dx * dx + dy * dy);
                            const float value_distance = sample - center;
                            const float weight = exp(
                                    -spatial_distance * inv_dist_sigma_squared -
                                    value_distance * value_distance *
                                            inv_value_sigma_squared);
                            value_sum += weight * sample;
                            weight_sum += weight;
                        }
                    }
                    *dst_indexer.GetDataPtr<scalar_t>(x, y) =
                            static_cast<scalar_t>(value_sum / weight_sum);
                });
    });
}
#endif

template <typename scalar_t, typename output_t>
void FilterSobelSYCLImpl(const core::Tensor& src,
                         core::Tensor& dst_dx,
                         core::Tensor& dst_dy,
                         int kernel_size) {
    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_dx_indexer(dst_dx, 2);
    NDArrayIndexer dst_dy_indexer(dst_dy, 2);

    const int rows = src_indexer.GetShape(0);
    const int cols = src_indexer.GetShape(1);
    const int radius = kernel_size / 2;
    const float derivative_3[3] = {-1.0f, 0.0f, 1.0f};
    const float smoothing_3[3] = {1.0f, 2.0f, 1.0f};
    const float derivative_5[5] = {-1.0f, -2.0f, 0.0f, 2.0f, 1.0f};
    const float smoothing_5[5] = {1.0f, 4.0f, 6.0f, 4.0f, 1.0f};

    core::ParallelFor(
            src.GetDevice(), static_cast<int64_t>(rows) * cols,
            [=] OPEN3D_DEVICE(int64_t workload_idx) {
                const int y = workload_idx / cols;
                const int x = workload_idx % cols;
                float value_dx = 0.0f;
                float value_dy = 0.0f;

                for (int ky = -radius; ky <= radius; ++ky) {
                    const int sample_y =
                            std::max(0, std::min(rows - 1, y + ky));
                    for (int kx = -radius; kx <= radius; ++kx) {
                        const int sample_x =
                                std::max(0, std::min(cols - 1, x + kx));
                        const float sample = static_cast<float>(
                                *src_indexer.GetDataPtr<scalar_t>(sample_x,
                                                                  sample_y));
                        const int ix = kx + radius;
                        const int iy = ky + radius;
                        const float* derivative_coefficients =
                                kernel_size == 3 ? derivative_3 : derivative_5;
                        const float* smoothing_coefficients =
                                kernel_size == 3 ? smoothing_3 : smoothing_5;
                        value_dx += sample * derivative_coefficients[ix] *
                                    smoothing_coefficients[iy];
                        value_dy += sample * smoothing_coefficients[ix] *
                                    derivative_coefficients[iy];
                    }
                }
                *dst_dx_indexer.GetDataPtr<output_t>(x, y) =
                        static_cast<output_t>(value_dx);
                *dst_dy_indexer.GetDataPtr<output_t>(x, y) =
                        static_cast<output_t>(value_dy);
            });
}

#if defined(SYCL_LANGUAGE_VERSION)
void FilterSobelSYCL(const core::Tensor& src,
                     core::Tensor& dst_dx,
                     core::Tensor& dst_dy,
                     int kernel_size) {
    if (src.GetDtype() == core::Float32) {
        FilterSobelSYCLImpl<float, float>(src, dst_dx, dst_dy, kernel_size);
    } else if (src.GetDtype() == core::UInt8) {
        FilterSobelSYCLImpl<uint8_t, int16_t>(src, dst_dx, dst_dy, kernel_size);
    } else {
        utility::LogError("SYCL Sobel filter does not support dtype {}.",
                          src.GetDtype().ToString());
    }
}
#endif

#if defined(SYCL_LANGUAGE_VERSION)
template <typename scalar_t>
void FilterGaussianSYCLImpl(const core::Tensor& src,
                            core::Tensor& dst,
                            int kernel_size,
                            float sigma) {
    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_indexer(dst, 2);
    const int rows = src_indexer.GetShape(0);
    const int cols = src_indexer.GetShape(1);
    const int radius = kernel_size / 2;

    core::ParallelFor(
            src.GetDevice(), static_cast<int64_t>(rows) * cols,
            [=] OPEN3D_DEVICE(int64_t workload_idx) {
                const int y = workload_idx / cols;
                const int x = workload_idx % cols;
                float value_sum = 0.0f;
                float weight_sum = 0.0f;
                for (int ky = -radius; ky <= radius; ++ky) {
                    const int sample_y =
                            std::max(0, std::min(rows - 1, y + ky));
                    for (int kx = -radius; kx <= radius; ++kx) {
                        const int sample_x =
                                std::max(0, std::min(cols - 1, x + kx));
                        const float distance =
                                static_cast<float>(kx * kx + ky * ky);
                        const float weight =
                                exp(-distance / (2.0f * sigma * sigma));
                        value_sum += weight *
                                     static_cast<float>(
                                             *src_indexer.GetDataPtr<scalar_t>(
                                                     sample_x, sample_y));
                        weight_sum += weight;
                    }
                }
                *dst_indexer.GetDataPtr<scalar_t>(x, y) =
                        static_cast<scalar_t>(value_sum / weight_sum);
            });
}

void FilterGaussianSYCL(const core::Tensor& src,
                        core::Tensor& dst,
                        int kernel_size,
                        float sigma) {
    if (src.GetDtype() == core::Float32) {
        FilterGaussianSYCLImpl<float>(src, dst, kernel_size, sigma);
    } else if (src.GetDtype() == core::UInt8) {
        FilterGaussianSYCLImpl<uint8_t>(src, dst, kernel_size, sigma);
    } else if (src.GetDtype() == core::UInt16) {
        FilterGaussianSYCLImpl<uint16_t>(src, dst, kernel_size, sigma);
    } else {
        utility::LogError("SYCL Gaussian filter does not support dtype {}.",
                          src.GetDtype().ToString());
    }
}

template <typename scalar_t>
void ResizeNearestSYCLImpl(const core::Tensor& src,
                           core::Tensor& dst,
                           float sampling_rate) {
    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_indexer(dst, 2);
    const int src_rows = src_indexer.GetShape(0);
    const int src_cols = src_indexer.GetShape(1);
    const int dst_rows = dst_indexer.GetShape(0);
    const int dst_cols = dst_indexer.GetShape(1);

    core::ParallelFor(
            src.GetDevice(), static_cast<int64_t>(dst_rows) * dst_cols,
            [=] OPEN3D_DEVICE(int64_t workload_idx) {
                const int y = workload_idx / dst_cols;
                const int x = workload_idx % dst_cols;
                const int source_y = std::min(
                        src_rows - 1, static_cast<int>(y / sampling_rate));
                const int source_x = std::min(
                        src_cols - 1, static_cast<int>(x / sampling_rate));
                *dst_indexer.GetDataPtr<scalar_t>(x, y) =
                        *src_indexer.GetDataPtr<scalar_t>(source_x, source_y);
            });
}

void ResizeNearestSYCL(const core::Tensor& src,
                       core::Tensor& dst,
                       float sampling_rate) {
    if (src.GetDtype() == core::Float32) {
        ResizeNearestSYCLImpl<float>(src, dst, sampling_rate);
    } else if (src.GetDtype() == core::UInt8) {
        ResizeNearestSYCLImpl<uint8_t>(src, dst, sampling_rate);
    } else if (src.GetDtype() == core::UInt16) {
        ResizeNearestSYCLImpl<uint16_t>(src, dst, sampling_rate);
    } else {
        utility::LogError("SYCL nearest resize does not support dtype {}.",
                          src.GetDtype().ToString());
    }
}
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
void CreateVertexMapCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void CreateVertexMapSYCL
#else
void CreateVertexMapCPU
#endif
        (const core::Tensor& src,
         core::Tensor& dst,
         const core::Tensor& intrinsics,
         float invalid_fill) {
    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_indexer(dst, 2);
    TransformIndexer ti(intrinsics, core::Tensor::Eye(4, core::Float64,
                                                      core::Device("CPU:0")));

    int64_t rows = src.GetShape(0);
    int64_t cols = src.GetShape(1);
    int64_t n = rows * cols;

#if !defined(__CUDACC__) && !defined(__HIPCC__)
    using std::isinf;
    using std::isnan;
#endif

    core::ParallelFor(
            src.GetDevice(), n, [=] OPEN3D_DEVICE(int64_t workload_idx) {
                auto is_invalid = [invalid_fill] OPEN3D_DEVICE(float v) {
                    if (isinf(invalid_fill)) return isinf(v);
                    if (isnan(invalid_fill)) return isnan(v);
                    return v == invalid_fill;
                };

                int64_t y = workload_idx / cols;
                int64_t x = workload_idx % cols;

                float d = *src_indexer.GetDataPtr<float>(x, y);

                float* vertex = dst_indexer.GetDataPtr<float>(x, y);
                if (!is_invalid(d)) {
                    ti.Unproject(static_cast<float>(x), static_cast<float>(y),
                                 d, vertex + 0, vertex + 1, vertex + 2);
                } else {
                    vertex[0] = invalid_fill;
                    vertex[1] = invalid_fill;
                    vertex[2] = invalid_fill;
                }
            });
}
#if defined(__CUDACC__) || defined(__HIPCC__)
void CreateNormalMapCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void CreateNormalMapSYCL
#else
void CreateNormalMapCPU
#endif
        (const core::Tensor& src, core::Tensor& dst, float invalid_fill) {
    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_indexer(dst, 2);

    int64_t rows = src_indexer.GetShape(0);
    int64_t cols = src_indexer.GetShape(1);
    int64_t n = rows * cols;

    core::ParallelFor(
            src.GetDevice(), n, [=] OPEN3D_DEVICE(int64_t workload_idx) {
                int64_t y = workload_idx / cols;
                int64_t x = workload_idx % cols;

                float* normal = dst_indexer.GetDataPtr<float>(x, y);

                if (y < rows - 1 && x < cols - 1) {
                    float* v00 = src_indexer.GetDataPtr<float>(x, y);
                    float* v10 = src_indexer.GetDataPtr<float>(x + 1, y);
                    float* v01 = src_indexer.GetDataPtr<float>(x, y + 1);

                    if ((v00[0] == invalid_fill && v00[1] == invalid_fill &&
                         v00[2] == invalid_fill) ||
                        (v01[0] == invalid_fill && v01[1] == invalid_fill &&
                         v01[2] == invalid_fill) ||
                        (v10[0] == invalid_fill && v10[1] == invalid_fill &&
                         v10[2] == invalid_fill)) {
                        normal[0] = invalid_fill;
                        normal[1] = invalid_fill;
                        normal[2] = invalid_fill;
                        return;
                    }

                    float dx0 = v01[0] - v00[0];
                    float dy0 = v01[1] - v00[1];
                    float dz0 = v01[2] - v00[2];

                    float dx1 = v10[0] - v00[0];
                    float dy1 = v10[1] - v00[1];
                    float dz1 = v10[2] - v00[2];

                    normal[0] = dy0 * dz1 - dz0 * dy1;
                    normal[1] = dz0 * dx1 - dx0 * dz1;
                    normal[2] = dx0 * dy1 - dy0 * dx1;

                    constexpr float EPSILON = 1e-5f;
                    float normal_norm =
                            sqrt(normal[0] * normal[0] + normal[1] * normal[1] +
                                 normal[2] * normal[2]);
                    normal_norm = std::max(normal_norm, EPSILON);
                    normal[0] /= normal_norm;
                    normal[1] /= normal_norm;
                    normal[2] /= normal_norm;
                } else {
                    normal[0] = invalid_fill;
                    normal[1] = invalid_fill;
                    normal[2] = invalid_fill;
                }
            });
}

#if defined(__CUDACC__) || defined(__HIPCC__)
void ColorizeDepthCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void ColorizeDepthSYCL
#else
void ColorizeDepthCPU
#endif
        (const core::Tensor& src,
         core::Tensor& dst,
         float scale,
         float min_value,
         float max_value) {
    NDArrayIndexer src_indexer(src, 2);
    NDArrayIndexer dst_indexer(dst, 2);

    int64_t rows = src.GetShape(0);
    int64_t cols = dst.GetShape(1);
    int64_t n = rows * cols;

    float inv_interval = 255.0f / (max_value - min_value);
    DISPATCH_DTYPE_TO_TEMPLATE(src.GetDtype(), [&]() {
        core::ParallelFor(
                src.GetDevice(), n, [=] OPEN3D_DEVICE(int64_t workload_idx) {
                    int64_t y = workload_idx / cols;
                    int64_t x = workload_idx % cols;

                    float in = static_cast<float>(
                            *src_indexer.GetDataPtr<scalar_t>(x, y));
                    float out = in / scale;
                    out = out <= min_value ? min_value : out;
                    out = out >= max_value ? max_value : out;

                    int idx =
                            static_cast<int>(inv_interval * (out - min_value));
                    uint8_t* out_ptr = dst_indexer.GetDataPtr<uint8_t>(x, y);
                    out_ptr[0] = turbo_srgb_bytes[idx][0];
                    out_ptr[1] = turbo_srgb_bytes[idx][1];
                    out_ptr[2] = turbo_srgb_bytes[idx][2];
                });
    });
}

}  // namespace image
}  // namespace kernel
}  // namespace geometry
}  // namespace t
}  // namespace open3d
