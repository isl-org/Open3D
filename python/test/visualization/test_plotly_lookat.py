# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import numpy as np
import pytest
import open3d as o3d

pytest.importorskip("plotly")
pytest.importorskip("dash")


def _cloud(points):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))


def _center(geometries, lookat):
    with np.errstate(divide="raise", invalid="raise"):
        figure = o3d.visualization.get_plotly_fig(geometries, lookat=lookat)
    center = figure.layout.scene.camera.center
    return [center.x, center.y, center.z]


def test_lookat_uses_scene_bounds_independent_of_grouping():
    points = [[2., 3., 4.], [3., 3., 6.], [6., 11., 12.]]
    for scene in ([_cloud(points)], [_cloud([p]) for p in points]):
        np.testing.assert_allclose(_center(scene, [4, 7, 8]), [0, 0, 0])
        np.testing.assert_allclose(_center(scene, [5, 5, 12]), [.25, -.25, .5])


def test_lookat_flat_axis_and_empty_geometry():
    plane = _cloud([[2., 3., 4.], [6., 11., 4.]])
    scene = [plane, o3d.geometry.PointCloud()]
    np.testing.assert_allclose(_center(scene, [5, 5, 4]), [.25, -.25, 0])
    np.testing.assert_allclose(_center([plane], None), [0, 0, 0])
