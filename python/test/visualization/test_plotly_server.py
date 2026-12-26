# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

from unittest.mock import patch

import pytest
import open3d as o3d

pytest.importorskip("plotly")
dash = pytest.importorskip("dash")


def test_plotly_server_title_and_port():
    """Build the real Dash app without starting a blocking server."""
    cloud = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector([[0., 0., 0.], [1., 1., 1.]]))
    with patch.object(dash.Dash, "run", autospec=True) as run:
        app, figure = o3d.visualization.draw_plotly_server(
            [cloud], window_name="Point cloud", port=8061)

    run.assert_called_once_with(app, debug=False, port=8061)
    assert app.title == "Point cloud"
    assert len(figure.data) == 1
