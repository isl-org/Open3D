// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#pragma once

#include "open3d/core/Tensor.h"

namespace open3d {
namespace t {
namespace geometry {
namespace kernel {
namespace trianglemesh {

void NormalizeNormalsCPU(core::Tensor& normals);

void ComputeTriangleNormalsCPU(const core::Tensor& vertices,
                               const core::Tensor& triangles,
                               core::Tensor& normals);

void ComputeVertexNormalsCPU(const core::Tensor& triangles,
                             const core::Tensor& triangle_normals,
                             core::Tensor& vertex_normals);

void ComputeVertexNormalsCreaseCPU(const core::Tensor& vertices,
                                   const core::Tensor& triangles,
                                   double crease_angle_deg,
                                   core::Tensor& new_triangles,
                                   core::Tensor& vertex_gather_indices,
                                   core::Tensor& vertex_normals);

void ComputeTriangleAreasCPU(const core::Tensor& vertices,
                             const core::Tensor& triangles,
                             core::Tensor& triangle_areas);

std::array<core::Tensor, 3> SamplePointsUniformlyCPU(
        const core::Tensor& triangles,
        const core::Tensor& vertices,
        const core::Tensor& triangle_areas,
        const core::Tensor& vertex_normals,
        const core::Tensor& vertex_colors,
        const core::Tensor& triangle_normals,
        const core::Tensor& texture_uvs,
        const core::Tensor& albedo,
        size_t number_of_points);

void CompactVerticesCPU(core::Tensor& vertices,
                        core::Tensor& triangles,
                        core::Tensor& gather_indices);

void RemoveDuplicatedTrianglesCPU(const core::Tensor& vertices,
                                  const core::Tensor& triangles,
                                  double area_eps,
                                  core::Tensor& keep_indices);

void RepairNonManifoldEdgesCPU(const core::Tensor& triangles,
                               core::Tensor& new_triangles,
                               core::Tensor& vertex_gather_indices);

void RemoveSmallConnectedComponentsCPU(const core::Tensor& vertices,
                                       const core::Tensor& triangles,
                                       double min_area,
                                       int64_t min_faces,
                                       core::Tensor& keep_indices);

std::pair<core::Tensor, core::Tensor> SimplifyQuadricDecimationCPU(
        const core::Tensor& vertices,
        const core::Tensor& triangles,
        int64_t target_number_of_triangles,
        double maximum_error,
        double boundary_weight,
        double lambda_edge_length,
        double lambda_skinny,
        int max_passes);

void OrientTrianglesCPU(const core::Tensor& vertices,
                        core::Tensor& triangles,
                        const core::Tensor& ref_face_normals);

int ComputeChartsCPU(const core::Tensor& vertices,
                     const core::Tensor& triangles,
                     double threshold_cone_half_angle_rad,
                     int refine_iterations,
                     int global_iterations,
                     double smooth_strength,
                     double area_penalty_weight,
                     double perimeter_area_ratio_weight,
                     core::Tensor& chart_ids);

#ifdef BUILD_SYCL_MODULE
void NormalizeNormalsSYCL(core::Tensor& normals);

void ComputeTriangleNormalsSYCL(const core::Tensor& vertices,
                                const core::Tensor& triangles,
                                core::Tensor& normals);

void ComputeVertexNormalsSYCL(const core::Tensor& triangles,
                              const core::Tensor& triangle_normals,
                              core::Tensor& vertex_normals);

void ComputeVertexNormalsCreaseSYCL(const core::Tensor& vertices,
                                    const core::Tensor& triangles,
                                    double crease_angle_deg,
                                    core::Tensor& new_triangles,
                                    core::Tensor& vertex_gather_indices,
                                    core::Tensor& vertex_normals);

void ComputeTriangleAreasSYCL(const core::Tensor& vertices,
                              const core::Tensor& triangles,
                              core::Tensor& triangle_areas);

void CompactVerticesSYCL(core::Tensor& vertices,
                         core::Tensor& triangles,
                         core::Tensor& gather_indices);

void RemoveDuplicatedTrianglesSYCL(const core::Tensor& vertices,
                                   const core::Tensor& triangles,
                                   double area_eps,
                                   core::Tensor& keep_indices);

void RepairNonManifoldEdgesSYCL(const core::Tensor& triangles,
                                core::Tensor& new_triangles,
                                core::Tensor& vertex_gather_indices);

void RemoveSmallConnectedComponentsSYCL(const core::Tensor& vertices,
                                        const core::Tensor& triangles,
                                        double min_area,
                                        int64_t min_faces,
                                        core::Tensor& keep_indices);

std::pair<core::Tensor, core::Tensor> SimplifyQuadricDecimationSYCL(
        const core::Tensor& vertices,
        const core::Tensor& triangles,
        int64_t target_number_of_triangles,
        double maximum_error,
        double boundary_weight,
        double lambda_edge_length,
        double lambda_skinny,
        int max_passes);

void OrientTrianglesSYCL(const core::Tensor& vertices,
                         core::Tensor& triangles,
                         const core::Tensor& ref_face_normals);

int ComputeChartsSYCL(const core::Tensor& vertices,
                      const core::Tensor& triangles,
                      double threshold_cone_half_angle_rad,
                      int refine_iterations,
                      int global_iterations,
                      double smooth_strength,
                      double area_penalty_weight,
                      double perimeter_area_ratio_weight,
                      core::Tensor& chart_ids);
#endif

#ifdef BUILD_CUDA_MODULE
void NormalizeNormalsCUDA(core::Tensor& normals);

void ComputeTriangleNormalsCUDA(const core::Tensor& vertices,
                                const core::Tensor& triangles,
                                core::Tensor& normals);

void ComputeVertexNormalsCUDA(const core::Tensor& triangles,
                              const core::Tensor& triangle_normals,
                              core::Tensor& vertex_normals);

void ComputeVertexNormalsCreaseCUDA(const core::Tensor& vertices,
                                    const core::Tensor& triangles,
                                    double crease_angle_deg,
                                    core::Tensor& new_triangles,
                                    core::Tensor& vertex_gather_indices,
                                    core::Tensor& vertex_normals);

void ComputeTriangleAreasCUDA(const core::Tensor& vertices,
                              const core::Tensor& triangles,
                              core::Tensor& triangle_areas);

void CompactVerticesCUDA(core::Tensor& vertices,
                         core::Tensor& triangles,
                         core::Tensor& gather_indices);

void RemoveDuplicatedTrianglesCUDA(const core::Tensor& vertices,
                                   const core::Tensor& triangles,
                                   double area_eps,
                                   core::Tensor& keep_indices);

void RepairNonManifoldEdgesCUDA(const core::Tensor& triangles,
                                core::Tensor& new_triangles,
                                core::Tensor& vertex_gather_indices);

void RemoveSmallConnectedComponentsCUDA(const core::Tensor& vertices,
                                        const core::Tensor& triangles,
                                        double min_area,
                                        int64_t min_faces,
                                        core::Tensor& keep_indices);

std::pair<core::Tensor, core::Tensor> SimplifyQuadricDecimationCUDA(
        const core::Tensor& vertices,
        const core::Tensor& triangles,
        int64_t target_number_of_triangles,
        double maximum_error,
        double boundary_weight,
        double lambda_edge_length,
        double lambda_skinny,
        int max_passes);

void OrientTrianglesCUDA(const core::Tensor& vertices,
                         core::Tensor& triangles,
                         const core::Tensor& ref_face_normals);

int ComputeChartsCUDA(const core::Tensor& vertices,
                      const core::Tensor& triangles,
                      double threshold_cone_half_angle_rad,
                      int refine_iterations,
                      int global_iterations,
                      double smooth_strength,
                      double area_penalty_weight,
                      double perimeter_area_ratio_weight,
                      core::Tensor& chart_ids);
#endif

}  // namespace trianglemesh
}  // namespace kernel
}  // namespace geometry
}  // namespace t
}  // namespace open3d
