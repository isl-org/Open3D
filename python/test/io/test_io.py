# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import json

import open3d as o3d
import numpy as np


def test_in_memory_xyz():
    # Reading/Writing bytes from bytes object
    pcb0 = b"1.0000000000 2.0000000000 3.0000000000\n4.0000000000 5.0000000000 6.0000000000\n7.0000000000 8.0000000000 9.0000000000\n"
    pc0 = o3d.io.read_point_cloud_from_bytes(pcb0, "mem::xyz")
    assert len(pc0.points) == 3
    pcb1 = o3d.io.write_point_cloud_to_bytes(pc0, "mem::xyz")
    assert len(pcb1) == len(pcb0)
    pc1 = o3d.io.read_point_cloud_from_bytes(pcb1, "mem::xyz")
    assert len(pc1.points) == 3
    # Reading/Writing bytes from PointCloud
    pc2 = o3d.geometry.PointCloud()
    pc2_points = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
    pc2.points = o3d.utility.Vector3dVector(pc2_points)
    pcb2 = o3d.io.write_point_cloud_to_bytes(pc2, "mem::xyz")
    assert len(pcb2) == len(pcb0)
    pc3 = o3d.io.read_point_cloud_from_bytes(pcb2, "mem::xyz")
    assert len(pc3.points) == 3
    np.testing.assert_allclose(np.asarray(pc3.points), pc2_points)


def test_gltf_vertex_alignment(tmp_path):
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        o3d.utility.Vector3iVector([[0, 1, 2]]))
    path = tmp_path / "triangle.gltf"
    assert o3d.io.write_triangle_mesh(path, mesh)

    gltf = json.loads(path.read_text())
    primitive = gltf["meshes"][0]["primitives"][0]
    indices = gltf["accessors"][primitive["indices"]]
    positions = gltf["accessors"][primitive["attributes"]["POSITION"]]
    # Padding after the three uint16 indices must be outside their buffer view.
    assert gltf["bufferViews"][indices["bufferView"]]["byteLength"] == 6
    view = gltf["bufferViews"][positions["bufferView"]]
    offset = view.get("byteOffset", 0) + positions.get("byteOffset", 0)
    assert offset % 4 == 0
