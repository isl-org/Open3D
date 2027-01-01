// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
#pragma once

#include <vector>

#include "open3d/core/Tensor.h"
#include "open3d/t/geometry/Geometry.h"
namespace open3d {
namespace t {
namespace geometry {

/// Normalizes rows of a (N, 3) normal tensor to unit length as Float32 on CPU
/// with a 1e-12 epsilon floor to avoid division by zero.
core::Tensor NormalizeNormalRows(const core::Tensor& normals);

/// Common code for computing geometry metrics from pairwise point distances.
/// This function expects Euclidean distances as input and returns the requested
/// metrics between point clouds / meshes. Optional normal cosine tensors
/// (|n_src · n_nn|) are required when Metric::NormalConsistency is requested
/// (Mescheder et al., CVPR 2019).
core::Tensor ComputeMetricsCommon(core::Tensor distance12,
                                  core::Tensor distance21,
                                  std::vector<Metric> metrics,
                                  MetricParameters params,
                                  core::Tensor normal_cos12 = core::Tensor(),
                                  core::Tensor normal_cos21 = core::Tensor());
}  // namespace geometry
}  // namespace t
}  // namespace open3d
