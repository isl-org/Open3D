# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import numpy as np
import open3d as o3d


def test_minimal_oriented_bounding_box_nearly_flat_hull():
    points = np.array([
        [403.33333446, -382.64956665, 279.99999327],
        [-446.66665649, 446.66666561, 20.00000632],
        [-413.33334351, 413.33333355, 219.9999987],
        [-443.33334351, 443.33333291, 40.00000255],
    ])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    box = cloud.get_minimal_oriented_bounding_box()

    # A box of volume 2.95 encloses this thin, non-planar tetrahedron.
    assert 0 < box.volume() < 2.95
    offsets = (points - box.center) @ box.R
    assert np.all(np.abs(offsets) <= box.extent / 2 + 1e-6)
