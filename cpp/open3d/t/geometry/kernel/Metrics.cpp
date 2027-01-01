// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <vector>

#include "open3d/core/Tensor.h"
#include "open3d/t/geometry/Geometry.h"
#include "open3d/utility/Logging.h"

namespace open3d {
namespace t {
namespace geometry {

namespace {
float ComputePercentile(std::vector<float> &buf, float p) {
    const size_t n = buf.size();
    const double raw_idx =
            std::ceil((static_cast<double>(p) / 100.0) * static_cast<double>(n)) -
            1.0;
    const size_t idx =
            std::min(n - 1, static_cast<size_t>(std::max(0.0, raw_idx)));
    std::nth_element(buf.begin(), buf.begin() + idx, buf.end());
    return buf[idx];
}
}  // namespace

core::Tensor NormalizeNormalRows(const core::Tensor &normals) {
    core::Tensor nf =
            normals.To(core::Device("CPU:0"), core::Float32).Contiguous();
    core::Tensor norms =
            (nf * nf).Sum({-1}, true).Sqrt().Clip_(1e-12f, INFINITY);
    return nf / norms;
}

core::Tensor ComputeMetricsCommon(core::Tensor distance12,
                                  core::Tensor distance21,
                                  std::vector<Metric> metrics,
                                  MetricParameters params,
                                  core::Tensor normal_cos12,
                                  core::Tensor normal_cos21) {
    for (float p : params.percentiles) {
        if (!std::isfinite(p) || p <= 0.0f || p > 100.0f) {
            utility::LogError(
                    "MetricParameters::percentiles values must be in (0, 100], "
                    "got {}.",
                    p);
        }
    }

    int64_t n_metrics = 0;
    bool need_percentiles = false;
    for (Metric metric : metrics) {
        switch (metric) {
            case Metric::ChamferDistance:
            case Metric::HausdorffDistance:
                n_metrics +=
                        1 + static_cast<int64_t>(params.percentiles.size());
                if (!params.percentiles.empty()) {
                    need_percentiles = true;
                }
                break;
            case Metric::FScore:
                n_metrics += static_cast<int64_t>(params.fscore_radius.size());
                break;
            case Metric::NormalConsistency:
                n_metrics += 1;
                break;
        }
    }

    const core::Device out_device = distance12.GetDevice();
    core::Tensor d12_cpu = distance12.To(core::Device("CPU:0"), core::Float32)
                                   .Reshape({-1})
                                   .Contiguous();
    core::Tensor d21_cpu = distance21.To(core::Device("CPU:0"), core::Float32)
                                   .Reshape({-1})
                                   .Contiguous();
    const size_t n12 = static_cast<size_t>(d12_cpu.NumElements());
    const size_t n21 = static_cast<size_t>(d21_cpu.NumElements());
    const float *p_distance12 = d12_cpu.GetDataPtr<float>();
    const float *p_distance21 = d21_cpu.GetDataPtr<float>();

    std::vector<float> buf12;
    std::vector<float> buf21;
    if (need_percentiles) {
        if (n12 == 0 || n21 == 0) {
            utility::LogError(
                    "Cannot compute percentiles on empty distance tensors.");
        }
        buf12.assign(p_distance12, p_distance12 + n12);
        buf21.assign(p_distance21, p_distance21 + n21);
    }

    std::vector<float> out_values;
    out_values.reserve(static_cast<size_t>(n_metrics));

    for (Metric metric : metrics) {
        switch (metric) {
            case Metric::ChamferDistance: {
                float metric_val = d21_cpu.Mean({-1}).Item<float>() +
                                   d12_cpu.Mean({-1}).Item<float>();
                out_values.push_back(metric_val);
                for (float p : params.percentiles) {
                    out_values.push_back(ComputePercentile(buf12, p) +
                                         ComputePercentile(buf21, p));
                }
                break;
            }
            case Metric::HausdorffDistance: {
                float metric_val = std::max(d12_cpu.Max({-1}).Item<float>(),
                                            d21_cpu.Max({-1}).Item<float>());
                out_values.push_back(metric_val);
                for (float p : params.percentiles) {
                    out_values.push_back(
                            std::max(ComputePercentile(buf12, p),
                                     ComputePercentile(buf21, p)));
                }
                break;
            }
            case Metric::FScore: {
                for (float radius : params.fscore_radius) {
                    // Workaround since we don't have Tensor::CountNonZeros
                    float precision = 0., recall = 0.;
                    for (size_t i = 0; i < n12; ++i)
                        precision += p_distance12[i] < radius;
                    precision *= 100.f / n12;
                    for (size_t i = 0; i < n21; ++i)
                        recall += p_distance21[i] < radius;
                    recall *= 100.f / n21;
                    float fscore = 0.0f;
                    if (precision + recall > 0) {
                        fscore = 2 * precision * recall / (precision + recall);
                    }
                    out_values.push_back(fscore);
                }
                break;
            }
            case Metric::NormalConsistency: {
                if (normal_cos12.NumElements() == 0 ||
                    normal_cos21.NumElements() == 0) {
                    utility::LogError(
                            "Metric::NormalConsistency requires non-empty "
                            "normal cosine tensors.");
                }
                float nc12 = normal_cos12.To(core::Device("CPU:0"),
                                             core::Float32)
                                     .Reshape({-1})
                                     .Mean({-1})
                                     .Item<float>();
                float nc21 = normal_cos21.To(core::Device("CPU:0"),
                                             core::Float32)
                                     .Reshape({-1})
                                     .Mean({-1})
                                     .Item<float>();
                out_values.push_back(0.5f * (nc12 + nc21));
                break;
            }
        }
    }
    return core::Tensor(out_values, {n_metrics}, core::Float32, out_device);
}
}  // namespace geometry
}  // namespace t
}  // namespace open3d
