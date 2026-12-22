# ----------------------------------------------------------------------------
# -                        Open3D: www.open3d.org                            -
# ----------------------------------------------------------------------------
# Copyright (c) 2018-2026 www.open3d.org
# SPDX-License-Identifier: MIT
# ----------------------------------------------------------------------------
"""Torch specific machine learning functions."""
import os as _os
import sys as _sys
from packaging.version import parse as _verp
import torch as _torch
from open3d import _build_config

if not _build_config["Pytorch_VERSION"]:
    raise ImportError('Open3D was not built with PyTorch support!')
_o3d_torch_version = _verp(_build_config["Pytorch_VERSION"])
# Check match with PyTorch version, any patch level is OK
if _verp(_torch.__version__).release[:2] != _o3d_torch_version.release[:2]:
    match_torch_ver = '.'.join(
        str(v) for v in _o3d_torch_version.release[:2] + ('*',))
    raise RuntimeError('Version mismatch: Open3D needs PyTorch version {}, but '
                       'version {} is installed!'.format(
                           match_torch_ver, _torch.__version__))

# Precompiled wheels at
# https://github.com/isl-org/open3d_downloads/releases/tag/torch1.8.2
# have been compiled with '-Xcompiler -fno-gnu-unique' and have an additional
# attribute that we test here. Print a warning if the attribute is missing.
if (_build_config["BUILD_CUDA_MODULE"] and
        not hasattr(_torch, "_TORCH_NVCC_FLAGS") and
        _verp(_torch.__version__) < _verp("1.9.0")):
    print("""
--------------------------------------------------------------------------------

 Using the Open3D PyTorch ops with CUDA 11 and PyTorch version < 1.9 may have
 stability issues!

 We recommend to compile PyTorch from source with compile flags
   '-Xcompiler -fno-gnu-unique'

 or use the PyTorch wheels at
   https://github.com/isl-org/open3d_downloads/releases/tag/torch1.8.2


 Ignore this message if PyTorch has been compiled with the aforementioned
 flags.

 See https://github.com/isl-org/Open3D/issues/3324 and
 https://github.com/pytorch/pytorch/issues/52663 for more information on this
 problem.

--------------------------------------------------------------------------------
""")

# Single open3d_torch_ops.so now serves all backends (CPU/CUDA/SYCL); warn
# (don't fail, there's no other variant to fall back to) if the installed
# PyTorch's CUDA runtime doesn't match what Open3D's ops were built against,
# since loading may still succeed but behave incorrectly downstream.
if (_build_config["BUILD_CUDA_MODULE"] and _build_config["CUDA_VERSION"] and
        _torch.cuda.is_available() and
        _torch.version.cuda != _build_config["CUDA_VERSION"]):
    print("Warning: Open3D was built with CUDA {} but PyTorch was built with "
          "CUDA {}. The PyTorch ops may fail to load or behave incorrectly. "
          "Consider installing PyTorch with CUDA {}.".format(
              _build_config["CUDA_VERSION"], _torch.version.cuda,
              _build_config["CUDA_VERSION"]))

_lib_path = []
# allow overriding the path to the op library with an env var.
if 'OPEN3D_TORCH_OP_LIB' in _os.environ:
    _lib_path.append(_os.environ['OPEN3D_TORCH_OP_LIB'])

_this_dir = _os.path.dirname(__file__)
_package_root = _os.path.join(_this_dir, '..', '..')
_lib_ext = {'linux': '.so', 'darwin': '.dylib', 'win32': '.dll'}[_sys.platform]
_lib_suffix = '_debug' if _build_config['CMAKE_BUILD_TYPE'] == 'Debug' else ''
_lib_name = 'open3d_torch_ops' + _lib_suffix + _lib_ext
_lib_path.append(_os.path.join(_package_root, _lib_name))

# On Windows add DLL search directories so Open3D.dll and SYCL runtime DLLs
# are found when torch loads the ops. SYCL/oneAPI runtime DLLs come from
# pip-installed torch+xpu packages (intel-sycl-rt, intel-opencl-rt,
# onemkl-sycl-*, intel-openmp, ...), not from a system oneAPI install. These
# are data-only wheels (no importable Python module) that pip installs under
# "<sys.prefix>/Library/bin" on Windows (verified by inspecting the
# intel-sycl-rt wheel: its DLLs are stored at
# "intel_sycl_rt-<ver>.data/data/Library/bin/*.dll", which pip's "data"
# install scheme maps to "<sys.prefix>/Library/bin").
_dll_dirs = []
if _sys.platform == 'win32':
    _dll_dirs.append(_os.add_dll_directory(_os.path.abspath(_package_root)))
    if _build_config.get('BUILD_SYCL_MODULE', False):
        # torch/lib holds torch.dll, torch_xpu.dll and other bundled DLLs.
        _torch_lib = _os.path.join(_os.path.dirname(_torch.__file__), 'lib')
        if _os.path.isdir(_torch_lib):
            _dll_dirs.append(_os.add_dll_directory(
                _os.path.abspath(_torch_lib)))
        # <sys.prefix>/Library/bin holds the Intel oneAPI/SYCL runtime DLLs
        # (sycl9.dll, pi_*.dll, libmkl_sycl_*.dll, libiomp5md.dll, ...).
        _sycl_rt_bin = _os.path.join(_sys.prefix, 'Library', 'bin')
        if _os.path.isdir(_sycl_rt_bin):
            _dll_dirs.append(
                _os.add_dll_directory(_os.path.abspath(_sycl_rt_bin)))

_load_except = None
_loaded = False
for _lp in _lib_path:
    try:
        _torch.ops.load_library(_lp)
        _torch.classes.load_library(_lp)
        _loaded = True
        break
    except Exception as ex:
        _load_except = ex
        if not _os.path.isfile(_lp):
            print('The op library at "{}" was not found. Make sure that '
                  'BUILD_PYTORCH_OPS was enabled.'.format(
                      _os.path.realpath(_lp)))

for _dd in _dll_dirs:
    _dd.close()

if not _loaded:
    raise _load_except

from . import layers
from . import ops
from . import classes

# put contrib at the same level
from open3d.ml import contrib

# The framework independent modules (configs, datasets, vis) and the framework
# specific modules from Open3D-ML pull in the Open3D-ML dependencies (the `ml`
# extra), so they are imported on first use to keep the ops and layers usable
# without them.
_LAZY_SUBMODULES = ("configs", "datasets", "vis", "models", "modules",
                    "pipelines", "dataloaders")


def __getattr__(name):
    if name in _LAZY_SUBMODULES:
        import importlib
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_SUBMODULES))
