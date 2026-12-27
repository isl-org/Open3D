# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import numpy as np
import open3d as o3d
import pytest


def test_create_from_rgbd_image_stride():
    color = np.arange(45, dtype=np.uint8).reshape(3, 5, 3)
    depth = np.ones((3, 5), dtype=np.float32)
    image = o3d.geometry.RGBDImage()
    image.color = o3d.geometry.Image(color)
    image.depth = o3d.geometry.Image(depth)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(5, 3, 1, 1, 0, 0)
    create = o3d.geometry.PointCloud.create_from_rgbd_image
    dense = create(image, intrinsic, np.eye(4), False)
    coarse = create(image, intrinsic, stride=2)
    expected = np.asarray(dense.points).reshape(3, 5, 3)[::2, ::2]
    np.testing.assert_allclose(coarse.points, expected.reshape(-1, 3))
    np.testing.assert_allclose(coarse.colors,
                               color[::2, ::2].reshape(-1, 3) / 255)
    with pytest.raises(RuntimeError, match="Stride"):
        create(image, intrinsic, stride=-1)
