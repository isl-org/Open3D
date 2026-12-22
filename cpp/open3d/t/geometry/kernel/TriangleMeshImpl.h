// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "open3d/Macro.h"
#include "open3d/core/CUDAUtils.h"
#include "open3d/core/Dispatch.h"
#include "open3d/core/Dtype.h"
#include "open3d/core/ParallelFor.h"
#include "open3d/core/Tensor.h"
#include "open3d/core/linalg/kernel/Matrix.h"
#include "open3d/t/geometry/kernel/GeometryMacros.h"
#include "open3d/t/geometry/kernel/TriangleMesh.h"
#include "open3d/utility/Logging.h"

namespace open3d {
namespace t {
namespace geometry {
namespace kernel {
namespace trianglemesh {

#if defined(SYCL_LANGUAGE_VERSION)
using sycl::isnan;
#elif defined(__CUDACC__) || defined(__HIPCC__)
using ::isnan;  // CUDA provides host/device isnan() in the global namespace.
#else
#include <cmath>
using std::isnan;  // CPU only
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
void NormalizeNormalsCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void NormalizeNormalsSYCL
#else
void NormalizeNormalsCPU
#endif
        (core::Tensor& normals) {
    const core::Dtype dtype = normals.GetDtype();
    const int64_t n = normals.GetLength();

    DISPATCH_FLOAT_DTYPE_TO_TEMPLATE(dtype, [&]() {
        scalar_t* ptr = normals.GetDataPtr<scalar_t>();

        core::ParallelFor(normals.GetDevice(), n,
                          [=] OPEN3D_DEVICE(int64_t workload_idx) {
                              int64_t idx = 3 * workload_idx;
                              scalar_t x = ptr[idx];
                              scalar_t y = ptr[idx + 1];
                              scalar_t z = ptr[idx + 2];
                              if (trianglemesh::isnan(x)) {
                                  x = 0.0;
                                  y = 0.0;
                                  z = 1.0;
                              } else {
                                  scalar_t norm = sqrt(x * x + y * y + z * z);
                                  if (norm > 0) {
                                      x /= norm;
                                      y /= norm;
                                      z /= norm;
                                  }
                                  ptr[idx] = x;
                                  ptr[idx + 1] = y;
                                  ptr[idx + 2] = z;
                              }
                          });
    });
}

#if defined(__CUDACC__) || defined(__HIPCC__)
void ComputeTriangleNormalsCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void ComputeTriangleNormalsSYCL
#else
void ComputeTriangleNormalsCPU
#endif
        (const core::Tensor& vertices,
         const core::Tensor& triangles,
         core::Tensor& normals) {
    const core::Dtype dtype = normals.GetDtype();
    const int64_t n = normals.GetLength();
    const int64_t num_vertices = vertices.GetLength();
    const core::Tensor triangles_d = triangles.To(core::Int64);

    DISPATCH_FLOAT_DTYPE_TO_TEMPLATE(dtype, [&]() {
        scalar_t* normal_ptr = normals.GetDataPtr<scalar_t>();
        const int64_t* triangle_ptr = triangles_d.GetDataPtr<int64_t>();
        const scalar_t* vertex_ptr = vertices.GetDataPtr<scalar_t>();

        core::ParallelFor(
                normals.GetDevice(), n,
                [=] OPEN3D_DEVICE(int64_t workload_idx) {
                    int64_t idx = 3 * workload_idx;

                    int64_t triangle_id1 = triangle_ptr[idx];
                    int64_t triangle_id2 = triangle_ptr[idx + 1];
                    int64_t triangle_id3 = triangle_ptr[idx + 2];
                    OPEN3D_ASSERT(triangle_id1 >= 0 &&
                                          triangle_id1 < num_vertices &&
                                          triangle_id2 >= 0 &&
                                          triangle_id2 < num_vertices &&
                                          triangle_id3 >= 0 &&
                                          triangle_id3 < num_vertices,
                                  "Triangle vertex index is out of range.");

                    scalar_t v01[3], v02[3];
                    v01[0] = vertex_ptr[3 * triangle_id2] -
                             vertex_ptr[3 * triangle_id1];
                    v01[1] = vertex_ptr[3 * triangle_id2 + 1] -
                             vertex_ptr[3 * triangle_id1 + 1];
                    v01[2] = vertex_ptr[3 * triangle_id2 + 2] -
                             vertex_ptr[3 * triangle_id1 + 2];
                    v02[0] = vertex_ptr[3 * triangle_id3] -
                             vertex_ptr[3 * triangle_id1];
                    v02[1] = vertex_ptr[3 * triangle_id3 + 1] -
                             vertex_ptr[3 * triangle_id1 + 1];
                    v02[2] = vertex_ptr[3 * triangle_id3 + 2] -
                             vertex_ptr[3 * triangle_id1 + 2];

                    core::linalg::kernel::cross_3x1(v01, v02, &normal_ptr[idx]);
                });
    });
}

#if defined(__CUDACC__) || defined(__HIPCC__)
void ComputeTriangleAreasCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void ComputeTriangleAreasSYCL
#else
void ComputeTriangleAreasCPU
#endif
        (const core::Tensor& vertices,
         const core::Tensor& triangles,
         core::Tensor& triangle_areas) {
    const int64_t n = triangle_areas.GetLength();
    const core::Dtype dtype = triangle_areas.GetDtype();
    const int64_t num_vertices = vertices.GetLength();
    const core::Tensor triangles_d = triangles.To(core::Int64);

    DISPATCH_FLOAT_DTYPE_TO_TEMPLATE(dtype, [&]() {
        scalar_t* area_ptr = triangle_areas.GetDataPtr<scalar_t>();
        const int64_t* triangle_ptr = triangles_d.GetDataPtr<int64_t>();
        const scalar_t* vertex_ptr = vertices.GetDataPtr<scalar_t>();

        core::ParallelFor(
                triangle_areas.GetDevice(), n,
                [=] OPEN3D_DEVICE(int64_t workload_idx) {
                    int64_t idx = 3 * workload_idx;

                    int64_t triangle_id1 = triangle_ptr[idx];
                    int64_t triangle_id2 = triangle_ptr[idx + 1];
                    int64_t triangle_id3 = triangle_ptr[idx + 2];
                    OPEN3D_ASSERT(triangle_id1 >= 0 &&
                                          triangle_id1 < num_vertices &&
                                          triangle_id2 >= 0 &&
                                          triangle_id2 < num_vertices &&
                                          triangle_id3 >= 0 &&
                                          triangle_id3 < num_vertices,
                                  "Triangle vertex index is out of range.");

                    scalar_t v01[3], v02[3];
                    v01[0] = vertex_ptr[3 * triangle_id2] -
                             vertex_ptr[3 * triangle_id1];
                    v01[1] = vertex_ptr[3 * triangle_id2 + 1] -
                             vertex_ptr[3 * triangle_id1 + 1];
                    v01[2] = vertex_ptr[3 * triangle_id2 + 2] -
                             vertex_ptr[3 * triangle_id1 + 2];
                    v02[0] = vertex_ptr[3 * triangle_id3] -
                             vertex_ptr[3 * triangle_id1];
                    v02[1] = vertex_ptr[3 * triangle_id3 + 1] -
                             vertex_ptr[3 * triangle_id1 + 1];
                    v02[2] = vertex_ptr[3 * triangle_id3 + 2] -
                             vertex_ptr[3 * triangle_id1 + 2];

                    area_ptr[workload_idx] =
                            0.5 * core::linalg::kernel::cross_mag_3x1(v01, v02);
                });
    });
}

}  // namespace trianglemesh
}  // namespace kernel
}  // namespace geometry
}  // namespace t
}  // namespace open3d
