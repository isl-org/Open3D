// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include "open3d/geometry/TriangleMesh.h"
#include "open3d/io/TriangleMeshIO.h"
#include "open3d/utility/FileSystem.h"
#include "tests/Tests.h"

namespace open3d {
namespace tests {

static void CheckTriangleMeshRoundTrip(const std::string& extension) {
    geometry::TriangleMesh tm_gt;
    tm_gt.vertices_ = {{0, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    tm_gt.triangles_ = {{0, 1, 2}};
    tm_gt.ComputeVertexNormals();

    const std::string path =
            utility::filesystem::GetTempDirectoryPath() + "/tmp." + extension;
    ASSERT_TRUE(io::WriteTriangleMesh(path, tm_gt));

    geometry::TriangleMesh tm_test;
    ASSERT_TRUE(io::ReadTriangleMesh(path, tm_test));

    ExpectEQ(tm_gt.vertices_, tm_test.vertices_);
    ExpectEQ(tm_gt.triangles_, tm_test.triangles_);
    ExpectEQ(tm_gt.vertex_normals_, tm_test.vertex_normals_);
}

TEST(FileGLTF, WriteReadTriangleMeshFromGLTF) {
    CheckTriangleMeshRoundTrip("gltf");
}

TEST(FileGLTF, WriteReadTriangleMeshFromGLB) {
    CheckTriangleMeshRoundTrip("glb");
}

}  // namespace tests
}  // namespace open3d
