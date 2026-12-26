# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------

import importlib.util
from pathlib import Path
import sys
import threading
from unittest.mock import Mock, patch


def test_run_sync_propagates_errors_and_keeps_processing():
    """Exercise the real worker without starting a native GUI."""
    stop = threading.Event()
    fake_o3d = Mock()
    app = fake_o3d.visualization.gui.Application.instance
    app.run_one_tick.side_effect = lambda: not stop.wait(0.005)
    source = Path(
        __file__).parents[2] / "open3d/visualization/async_event_loop.py"
    spec = importlib.util.spec_from_file_location("isolated_gui_loop", source)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"open3d": fake_o3d}):
        spec.loader.exec_module(module)
    loop = module.async_event_loop
    error = ValueError("callback failed")
    results = []

    def fail():
        raise error

    def call():
        try:
            loop.run_sync(fail)
        except ValueError as exc:
            results.append(exc)
        results.append(loop.run_sync(lambda: error))
        results.append(loop.run_sync(pow, 2, 3))

    # Bound the wait even if the worker exits before delivering a result.
    caller = threading.Thread(target=call, daemon=True)
    try:
        caller.start()
        caller.join(timeout=5)
        assert not caller.is_alive()
        assert results == [error, error, 8]
    finally:
        stop.set()
        loop._thread.join(timeout=5)
