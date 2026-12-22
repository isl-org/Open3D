// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// GPU kernels for the image operations of NPPImage.h on ROCm, which has no
// NPP. They follow the NPP calls in NPPImage.cpp: replicated borders, the
// filter kernel applied as a correlation anchored at its center, and integer
// filter results truncated after saturation.

#include <cmath>
#include <limits>
#include <type_traits>

#include "open3d/core/CUDAUtils.h"
#include "open3d/core/Dtype.h"
#include "open3d/core/ParallelFor.h"
#include "open3d/core/Tensor.h"
#include "open3d/t/geometry/Image.h"
#include "open3d/t/geometry/kernel/NPPImage.h"
#include "open3d/utility/Logging.h"

namespace open3d {
namespace t {
namespace geometry {
namespace npp {

namespace {

/// Strided (rows, cols, channels) view of an image tensor.
template <typename T>
struct ImageView {
    T *data;
    int rows;
    int cols;
    int channels;
    int64_t row_stride;
    int64_t col_stride;
    int64_t channel_stride;

    OPEN3D_HOST_DEVICE T &At(int r, int c, int ch) const {
        return data[r * row_stride + c * col_stride + ch * channel_stride];
    }

    /// Read with replicated borders.
    OPEN3D_HOST_DEVICE T AtClamped(int r, int c, int ch) const {
        r = r < 0 ? 0 : (r >= rows ? rows - 1 : r);
        c = c < 0 ? 0 : (c >= cols ? cols - 1 : c);
        return At(r, c, ch);
    }
};

template <typename T>
ImageView<T> MakeView(const core::Tensor &im) {
    return {static_cast<T *>(const_cast<void *>(im.GetDataPtr())),
            static_cast<int>(im.GetShape(0)),
            static_cast<int>(im.GetShape(1)),
            static_cast<int>(im.GetShape(2)),
            im.GetStride(0),
            im.GetStride(1),
            im.GetStride(2)};
}

/// Saturate, then truncate toward zero (NPP's filter output conversion).
template <typename T>
OPEN3D_HOST_DEVICE T SaturateTruncate(float v) {
    if (std::is_floating_point<T>::value) {
        return static_cast<T>(v);
    }
    const float lo = static_cast<float>(std::numeric_limits<T>::lowest());
    const float hi = static_cast<float>(std::numeric_limits<T>::max());
    return static_cast<T>(v < lo ? lo : (v > hi ? hi : v));
}

/// Saturate, then round half away from zero (NPP's resize and color
/// conversion output).
template <typename T>
OPEN3D_HOST_DEVICE T SaturateRound(float v) {
    if (std::is_floating_point<T>::value) {
        return static_cast<T>(v);
    }
    return SaturateTruncate<T>(v < 0 ? v - 0.5f : v + 0.5f);
}

void CheckSameDevice(const core::Tensor &a, const core::Tensor &b) {
    if (a.GetDevice() != b.GetDevice()) {
        utility::LogError(
                "src_im and dst_im are not on the same device, got {} and {}.",
                a.GetDevice().ToString(), b.GetDevice().ToString());
    }
}

/// Calls f with a value of the C++ type of dtype (Bool as uint8_t).
template <typename F>
void DispatchImageDtype(core::Dtype dtype, const char *op, F f) {
    if (dtype == core::Bool || dtype == core::UInt8) {
        f(uint8_t());
    } else if (dtype == core::UInt16) {
        f(uint16_t());
    } else if (dtype == core::Int32) {
        f(int32_t());
    } else if (dtype == core::Float32) {
        f(float());
    } else {
        utility::LogError("npp::{}(): Unsupported dtype {}", op,
                          dtype.ToString());
    }
}

template <typename T>
void RGBToGrayImpl(const core::Tensor &src_im, core::Tensor &dst_im) {
    ImageView<T> src = MakeView<T>(src_im);
    ImageView<T> dst = MakeView<T>(dst_im);
    core::ParallelFor(src_im.GetDevice(), int64_t(dst.rows) * dst.cols,
                      [=] OPEN3D_DEVICE(int64_t idx) {
                          int r = idx / dst.cols;
                          int c = idx % dst.cols;
                          float gray = 0.299f * float(src.At(r, c, 0)) +
                                       0.587f * float(src.At(r, c, 1)) +
                                       0.114f * float(src.At(r, c, 2));
                          dst.At(r, c, 0) = SaturateRound<T>(gray);
                      });
}

template <typename T>
void DilateImpl(const core::Tensor &src_im,
                core::Tensor &dst_im,
                int kernel_size) {
    ImageView<T> src = MakeView<T>(src_im);
    ImageView<T> dst = MakeView<T>(dst_im);
    const int anchor = kernel_size / 2;
    core::ParallelFor(
            src_im.GetDevice(), int64_t(dst.rows) * dst.cols * dst.channels,
            [=] OPEN3D_DEVICE(int64_t idx) {
                int ch = idx % dst.channels;
                int c = (idx / dst.channels) % dst.cols;
                int r = idx / (int64_t(dst.channels) * dst.cols);
                T v = src.AtClamped(r - anchor, c - anchor, ch);
                for (int i = 0; i < kernel_size; ++i) {
                    for (int j = 0; j < kernel_size; ++j) {
                        T s = src.AtClamped(r + i - anchor, c + j - anchor, ch);
                        v = s > v ? s : v;
                    }
                }
                dst.At(r, c, ch) = v;
            });
}

template <typename T>
void FilterImpl(const core::Tensor &src_im,
                core::Tensor &dst_im,
                const core::Tensor &kernel) {
    ImageView<T> src = MakeView<T>(src_im);
    ImageView<T> dst = MakeView<T>(dst_im);
    const int kernel_rows = static_cast<int>(kernel.GetShape(0));
    const int kernel_cols = static_cast<int>(kernel.GetShape(1));
    const int anchor_r = kernel_rows / 2;
    const int anchor_c = kernel_cols / 2;
    const float *weights = kernel.GetDataPtr<float>();
    core::ParallelFor(
            src_im.GetDevice(), int64_t(dst.rows) * dst.cols * dst.channels,
            [=] OPEN3D_DEVICE(int64_t idx) {
                int ch = idx % dst.channels;
                int c = (idx / dst.channels) % dst.cols;
                int r = idx / (int64_t(dst.channels) * dst.cols);
                float sum = 0;
                for (int i = 0; i < kernel_rows; ++i) {
                    for (int j = 0; j < kernel_cols; ++j) {
                        sum += weights[i * kernel_cols + j] *
                               float(src.AtClamped(r + i - anchor_r,
                                                   c + j - anchor_c, ch));
                    }
                }
                dst.At(r, c, ch) = SaturateTruncate<T>(sum);
            });
}

template <typename T>
void FilterBilateralImpl(const core::Tensor &src_im,
                         core::Tensor &dst_im,
                         int kernel_size,
                         float value_sigma,
                         float distance_sigma) {
    ImageView<T> src = MakeView<T>(src_im);
    ImageView<T> dst = MakeView<T>(dst_im);
    const int radius = kernel_size / 2;
    const float value_coef = -0.5f / (value_sigma * value_sigma);
    const float distance_coef = -0.5f / (distance_sigma * distance_sigma);
    core::ParallelFor(
            src_im.GetDevice(), int64_t(dst.rows) * dst.cols,
            [=] OPEN3D_DEVICE(int64_t idx) {
                int r = idx / dst.cols;
                int c = idx % dst.cols;
                float sum[3] = {0, 0, 0};
                float weight_sum = 0;
                for (int dr = -radius; dr <= radius; ++dr) {
                    for (int dc = -radius; dc <= radius; ++dc) {
                        float value_dist2 = 0;
                        for (int ch = 0; ch < dst.channels; ++ch) {
                            float d = float(src.AtClamped(r + dr, c + dc, ch)) -
                                      float(src.At(r, c, ch));
                            value_dist2 += d * d;
                        }
                        float w =
                                expf(float(dr * dr + dc * dc) * distance_coef +
                                     value_dist2 * value_coef);
                        for (int ch = 0; ch < dst.channels; ++ch) {
                            sum[ch] += w *
                                       float(src.AtClamped(r + dr, c + dc, ch));
                        }
                        weight_sum += w;
                    }
                }
                for (int ch = 0; ch < dst.channels; ++ch) {
                    dst.At(r, c, ch) =
                            SaturateTruncate<T>(sum[ch] / weight_sum);
                }
            });
}

template <typename T, typename T_out>
void FilterSobelImpl(const core::Tensor &src_im,
                     core::Tensor &dst_im_dx,
                     core::Tensor &dst_im_dy,
                     int kernel_size) {
    ImageView<T> src = MakeView<T>(src_im);
    ImageView<T_out> dst_dx = MakeView<T_out>(dst_im_dx);
    ImageView<T_out> dst_dy = MakeView<T_out>(dst_im_dy);
    const int radius = kernel_size / 2;
    core::ParallelFor(src_im.GetDevice(), int64_t(src.rows) * src.cols,
                      [=] OPEN3D_DEVICE(int64_t idx) {
                          const float derivative_3[3] = {-1, 0, 1};
                          const float smoothing_3[3] = {1, 2, 1};
                          const float derivative_5[5] = {-1, -2, 0, 2, 1};
                          const float smoothing_5[5] = {1, 4, 6, 4, 1};
                          const float *derivative =
                                  radius == 1 ? derivative_3 : derivative_5;
                          const float *smoothing =
                                  radius == 1 ? smoothing_3 : smoothing_5;
                          int r = idx / src.cols;
                          int c = idx % src.cols;
                          float dx = 0;
                          float dy = 0;
                          for (int i = -radius; i <= radius; ++i) {
                              for (int j = -radius; j <= radius; ++j) {
                                  float s =
                                          float(src.AtClamped(r + i, c + j, 0));
                                  dx += s * derivative[j + radius] *
                                        smoothing[i + radius];
                                  dy += s * smoothing[j + radius] *
                                        derivative[i + radius];
                              }
                          }
                          dst_dx.At(r, c, 0) = SaturateTruncate<T_out>(dx);
                          dst_dy.At(r, c, 0) = SaturateTruncate<T_out>(dy);
                      });
}

OPEN3D_HOST_DEVICE inline float CubicWeight(float x) {
    // Catmull-Rom (a = -0.5).
    const float a = -0.5f;
    x = fabsf(x);
    if (x <= 1) {
        return ((a + 2) * x - (a + 3)) * x * x + 1;
    } else if (x < 2) {
        return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
    }
    return 0;
}

OPEN3D_HOST_DEVICE inline float LanczosWeight(float x) {
    // Three lobes.
    const float a = 3;
    const float pi = 3.14159265358979f;
    x = fabsf(x);
    if (x < 1e-6f) {
        return 1;
    } else if (x >= a) {
        return 0;
    }
    return a * sinf(pi * x) * sinf(pi * x / a) / (pi * pi * x * x);
}

template <typename T>
void ResizeImpl(const core::Tensor &src_im,
                core::Tensor &dst_im,
                t::geometry::Image::InterpType interp_type) {
    using InterpType = t::geometry::Image::InterpType;
    ImageView<T> src = MakeView<T>(src_im);
    ImageView<T> dst = MakeView<T>(dst_im);
    const float scale_r = float(src.rows) / dst.rows;
    const float scale_c = float(src.cols) / dst.cols;
    const int64_t n = int64_t(dst.rows) * dst.cols * dst.channels;
    const core::Device device = src_im.GetDevice();

    if (interp_type == InterpType::Nearest) {
        core::ParallelFor(device, n, [=] OPEN3D_DEVICE(int64_t idx) {
            int ch = idx % dst.channels;
            int c = (idx / dst.channels) % dst.cols;
            int r = idx / (int64_t(dst.channels) * dst.cols);
            int sr = int(r * scale_r);
            sr = sr < src.rows ? sr : src.rows - 1;
            int sc = int(c * scale_c);
            sc = sc < src.cols ? sc : src.cols - 1;
            dst.At(r, c, ch) = src.At(sr, sc, ch);
        });
    } else if (interp_type == InterpType::Super) {
        if (scale_r < 1 || scale_c < 1) {
            utility::LogError(
                    "npp::Resize(): Super interpolation only supports "
                    "downsampling.");
        }
        core::ParallelFor(device, n, [=] OPEN3D_DEVICE(int64_t idx) {
            int ch = idx % dst.channels;
            int c = (idx / dst.channels) % dst.cols;
            int r = idx / (int64_t(dst.channels) * dst.cols);
            // Average over the source area the destination pixel covers.
            float r0 = r * scale_r, r1 = (r + 1) * scale_r;
            float c0 = c * scale_c, c1 = (c + 1) * scale_c;
            int r_end = int(ceilf(r1)), c_end = int(ceilf(c1));
            r_end = r_end < src.rows ? r_end : src.rows;
            c_end = c_end < src.cols ? c_end : src.cols;
            float sum = 0;
            for (int sr = int(r0); sr < r_end; ++sr) {
                float wr = fminf(r1, sr + 1.0f) - fmaxf(r0, float(sr));
                for (int sc = int(c0); sc < c_end; ++sc) {
                    float wc = fminf(c1, sc + 1.0f) - fmaxf(c0, float(sc));
                    sum += wr * wc * float(src.At(sr, sc, ch));
                }
            }
            dst.At(r, c, ch) = SaturateRound<T>(sum / (scale_r * scale_c));
        });
    } else if (interp_type == InterpType::Linear ||
               interp_type == InterpType::Cubic ||
               interp_type == InterpType::Lanczos) {
        // Separable filter on pixel centers: 2, 4 or 6 taps per axis.
        const int taps = interp_type == InterpType::Linear  ? 2
                         : interp_type == InterpType::Cubic ? 4
                                                            : 6;
        core::ParallelFor(device, n, [=] OPEN3D_DEVICE(int64_t idx) {
            int ch = idx % dst.channels;
            int c = (idx / dst.channels) % dst.cols;
            int r = idx / (int64_t(dst.channels) * dst.cols);
            float fr = (r + 0.5f) * scale_r - 0.5f;
            float fc = (c + 0.5f) * scale_c - 0.5f;
            int base_r = int(floorf(fr)) - taps / 2 + 1;
            int base_c = int(floorf(fc)) - taps / 2 + 1;
            float sum = 0;
            float weight_sum = 0;
            for (int i = 0; i < taps; ++i) {
                float dr = fr - (base_r + i);
                float wr = taps == 2   ? fmaxf(0.0f, 1 - fabsf(dr))
                           : taps == 4 ? CubicWeight(dr)
                                       : LanczosWeight(dr);
                for (int j = 0; j < taps; ++j) {
                    float dc = fc - (base_c + j);
                    float wc = taps == 2   ? fmaxf(0.0f, 1 - fabsf(dc))
                               : taps == 4 ? CubicWeight(dc)
                                           : LanczosWeight(dc);
                    sum += wr * wc *
                           float(src.AtClamped(base_r + i, base_c + j, ch));
                    weight_sum += wr * wc;
                }
            }
            dst.At(r, c, ch) = SaturateRound<T>(sum / weight_sum);
        });
    } else {
        utility::LogError("Invalid interpolation type {}.",
                          static_cast<int>(interp_type));
    }
}

}  // namespace

void RGBToGray(const core::Tensor &src_im, core::Tensor &dst_im) {
    CheckSameDevice(src_im, dst_im);
    core::CUDAScopedDevice scoped_device(src_im.GetDevice());
    DispatchImageDtype(src_im.GetDtype(), "RGBToGray", [&](auto v) {
        RGBToGrayImpl<decltype(v)>(src_im, dst_im);
    });
}

void Resize(const open3d::core::Tensor &src_im,
            open3d::core::Tensor &dst_im,
            t::geometry::Image::InterpType interp_type) {
    CheckSameDevice(src_im, dst_im);
    core::CUDAScopedDevice scoped_device(src_im.GetDevice());
    DispatchImageDtype(src_im.GetDtype(), "Resize", [&](auto v) {
        ResizeImpl<decltype(v)>(src_im, dst_im, interp_type);
    });
}

void Dilate(const core::Tensor &src_im, core::Tensor &dst_im, int kernel_size) {
    CheckSameDevice(src_im, dst_im);
    core::CUDAScopedDevice scoped_device(src_im.GetDevice());
    DispatchImageDtype(src_im.GetDtype(), "Dilate", [&](auto v) {
        DilateImpl<decltype(v)>(src_im, dst_im, kernel_size);
    });
}

void Filter(const open3d::core::Tensor &src_im,
            open3d::core::Tensor &dst_im,
            const open3d::core::Tensor &kernel) {
    CheckSameDevice(src_im, dst_im);
    core::CUDAScopedDevice scoped_device(src_im.GetDevice());
    core::Tensor kernel_f32 =
            kernel.To(src_im.GetDevice(), core::Float32).Contiguous();
    DispatchImageDtype(src_im.GetDtype(), "Filter", [&](auto v) {
        FilterImpl<decltype(v)>(src_im, dst_im, kernel_f32);
    });
}

void FilterBilateral(const core::Tensor &src_im,
                     core::Tensor &dst_im,
                     int kernel_size,
                     float value_sigma,
                     float distance_sigma) {
    CheckSameDevice(src_im, dst_im);
    core::CUDAScopedDevice scoped_device(src_im.GetDevice());
    DispatchImageDtype(src_im.GetDtype(), "FilterBilateral", [&](auto v) {
        FilterBilateralImpl<decltype(v)>(src_im, dst_im, kernel_size,
                                         value_sigma, distance_sigma);
    });
}

void FilterGaussian(const core::Tensor &src_im,
                    core::Tensor &dst_im,
                    int kernel_size,
                    float sigma) {
    CheckSameDevice(src_im, dst_im);
    core::CUDAScopedDevice scoped_device(src_im.GetDevice());

    // The same kernel as the NPP path: a normalized separable Gaussian.
    core::Tensor dist =
            core::Tensor::Arange(static_cast<float>(-kernel_size / 2),
                                 static_cast<float>(kernel_size / 2 + 1), 1.0f,
                                 core::Float32, src_im.GetDevice());
    core::Tensor logval = (dist * dist).Mul(-0.5f / (sigma * sigma));
    core::Tensor mask = logval.Exp();
    mask = mask / mask.Sum({0});
    mask = mask.View({kernel_size, 1});
    core::Tensor kernel = mask.Matmul(mask.T()).Contiguous();
    Filter(src_im, dst_im, kernel);
}

void FilterSobel(const core::Tensor &src_im,
                 core::Tensor &dst_im_dx,
                 core::Tensor &dst_im_dy,
                 int kernel_size) {
    CheckSameDevice(src_im, dst_im_dx);
    CheckSameDevice(src_im, dst_im_dy);
    core::CUDAScopedDevice scoped_device(src_im.GetDevice());
    if (kernel_size != 3 && kernel_size != 5) {
        utility::LogError("Unsupported size {} for NPP FilterSobel",
                          kernel_size);
    }
    auto dtype = src_im.GetDtype();
    if (dtype == core::UInt8) {
        FilterSobelImpl<uint8_t, int16_t>(src_im, dst_im_dx, dst_im_dy,
                                          kernel_size);
    } else if (dtype == core::Float32) {
        FilterSobelImpl<float, float>(src_im, dst_im_dx, dst_im_dy,
                                      kernel_size);
    } else {
        utility::LogError("npp::FilterSobel(): Unsupported dtype {}",
                          dtype.ToString());
    }
}

}  // namespace npp
}  // namespace geometry
}  // namespace t
}  // namespace open3d
