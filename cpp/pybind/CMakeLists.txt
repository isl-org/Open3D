if (NOT Python3_EXECUTABLE)
    message(FATAL_ERROR "Python 3 not found in top level file")
endif()

# We need to get python version to configure some meta files
set(PYTHON_VERSION "${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}")


pybind11_add_module(pybind)

add_subdirectory(camera)
add_subdirectory(core)
add_subdirectory(data)
add_subdirectory(geometry)
add_subdirectory(io)
add_subdirectory(ml)
add_subdirectory(pipelines)
add_subdirectory(t)
add_subdirectory(t/geometry)
add_subdirectory(t/io)
add_subdirectory(t/pipelines)
add_subdirectory(utility)
add_subdirectory(visualization)

target_sources(pybind PRIVATE
    docstring.cpp
    open3d_pybind.cpp
    pybind_utils.cpp
)

# Include with `#include "pybind/geometry/xxx.h`
target_include_directories(pybind PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/.."
)

# Suppress Pybind11 warnings
target_include_directories(pybind SYSTEM PRIVATE
    ${PYBIND11_INCLUDE_DIR}
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)

open3d_show_and_abort_on_warning(pybind)
open3d_set_global_properties(pybind)
target_link_libraries(pybind PRIVATE Open3D::Open3D)


if (WIN32)
    target_link_options(pybind PUBLIC "/force:multiple")
    # TODO(Sameer): Only export PyInit_pybind, open3d_core_cuda_device_count
elseif (APPLE)
    # Symbol names in Apple's -exported_symbols_list must carry the leading
    # underscore that the C ABI prepends to all extern "C" symbols on macOS.
    # ld-prime (Xcode 16+) is strict about this; older ld-classic was lenient.
    file(GENERATE OUTPUT pybind.map CONTENT
        [=[_PyInit_pybind
_open3d_core_cuda_device_count
        ]=])
    target_link_options(pybind PRIVATE $<$<CONFIG:Release>:
        -Wl,-exported_symbols_list
        "${CMAKE_CURRENT_BINARY_DIR}/pybind.map" >)
elseif (UNIX)   # Linux
    file(GENERATE OUTPUT pybind.map CONTENT
        [=[{
    global:
        PyInit_pybind;
        open3d_core_cuda_device_count;
    local:
        *;
};]=])
    target_link_options(pybind PRIVATE $<$<CONFIG:Release>:
        "-Wl,--version-script=${CMAKE_CURRENT_BINARY_DIR}/pybind.map" >)
    target_link_options(pybind PRIVATE "-flto=auto")
endif()


# At `make`: open3d.so (or the equivalents) will be created at
# PYTHON_COMPILED_MODULE_DIR. The default location is
# `build/lib/${CMAKE_BUILD_TYPE}/Python`
set(PYTHON_COMPILED_MODULE_DIR
    "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/Python")

if (UNIX AND NOT APPLE)
    # Use RPATH instead of RUNPATH in pybind so that needed libc++.so can find child dependant libc++abi.so in RPATH
    # https://stackoverflow.com/questions/69662319/managing-secondary-dependencies-of-shared-libraries
    target_link_options(pybind PRIVATE "LINKER:--disable-new-dtags")
endif()
set_target_properties(pybind PROPERTIES
                      FOLDER "Python"
                      LIBRARY_OUTPUT_DIRECTORY "${PYTHON_COMPILED_MODULE_DIR}"
                      ARCHIVE_OUTPUT_DIRECTORY "${PYTHON_COMPILED_MODULE_DIR}")

if (BUILD_SHARED_LIBS)
    if (WIN32)    # CMake does not add soversion suffix to WIN32 DLLs
        set(_libopen3d_soname "Open3D.dll")
    elseif(APPLE)
        set(_libopen3d_soname "libOpen3D.${OPEN3D_ABI_VERSION}.dylib")
    else()
        set(_libopen3d_soname "libOpen3D.so.${OPEN3D_ABI_VERSION}")
    endif()
    # Use Open3D::Open3D so this works for both in-tree and IMPORTED targets.
    add_custom_command(TARGET pybind POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:Open3D::Open3D> $<TARGET_FILE_DIR:pybind>/${_libopen3d_soname}
    )
endif()
# Include additional libraries that may be absent from the user system (TBB).
# Linux GUI wheels with legacy Filament bundle LLVM libc++/libc++abi via ldd in
# package_linux_wheel_runtime.sh (see make_python_package.cmake).
# Prefer TBB::tbb; fall back to Open3D::tbb from an installed devel package.
if (TARGET TBB::tbb)
    set(PYTHON_EXTRA_LIBRARIES $<TARGET_FILE:TBB::tbb>)
elseif (TARGET Open3D::tbb)
    set(PYTHON_EXTRA_LIBRARIES $<TARGET_FILE:Open3D::tbb>)
else()
    message(FATAL_ERROR "TBB target required to package Python wheel extras")
endif()
# Note: Open3D no longer links libomp. TBB (packaged above via
# PYTHON_EXTRA_LIBRARIES) is the only threading runtime shipped in the wheel,
# which avoids the multiple-OpenMP-runtime crashes seen when another Python
# package (e.g. PyTorch) loads its own libomp.

# Use `make python-package` to create the python package in the build directory
# The python package will be created at PYTHON_PACKAGE_DST_DIR. It contains:
# 1) Pure-python code and misc files, copied from python/package
# 2) The compiled python-C++ module, i.e. open3d.so (or the equivalents)
# 3) Configured files and supporting files
# Note: `make python-package` clears PYTHON_COMPILED_MODULE_DIR first every time
set(PYTHON_PACKAGE_SRC_DIR "${PROJECT_SOURCE_DIR}/python")
set(PYTHON_PACKAGE_DST_DIR "${CMAKE_BINARY_DIR}/lib/python_package")
message(STATUS "PYPI_PACKAGE_NAME: ${PYPI_PACKAGE_NAME}")

set(PYTHON_PACKAGE_USES_STATIC_LIBCXX_STDABI OFF)
if(FILAMENT_USE_STATIC_LIBCXX_STDABI OR
   OPEN3D_FILAMENT_USES_STATIC_LIBCXX_STDABI)
    set(PYTHON_PACKAGE_USES_STATIC_LIBCXX_STDABI ON)
endif()


# add the open3d python module first
set(COMPILED_MODULE_PATH_LIST $<TARGET_FILE:pybind>)
# add the open3d DSO / DLL if shared
if (BUILD_SHARED_LIBS)
    list(APPEND COMPILED_MODULE_PATH_LIST $<TARGET_FILE_DIR:pybind>/${_libopen3d_soname})
endif()

set(GENERATED_OUTPUTS "")

# add additional optional compiled modules
if (BUILD_TENSORFLOW_OPS)
    list(APPEND COMPILED_MODULE_PATH_LIST $<TARGET_FILE:open3d_tf_ops> )
    add_custom_command(OUTPUT "${CMAKE_BINARY_DIR}/lib/ml/tf/python/ops/ops.py"
            COMMAND ${Python3_EXECUTABLE} generate_tf_ops_wrapper.py --input "${PYTHON_PACKAGE_SRC_DIR}/open3d/ml/tf/python/ops/ops.py.in" --output "${CMAKE_BINARY_DIR}/lib/ml/tf/python/ops/ops.py" --lib $<TARGET_FILE:open3d_tf_ops>
                        DEPENDS open3d_tf_ops
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                        COMMENT "Generating python ops.py" )

    list(APPEND GENERATED_OUTPUTS "${CMAKE_BINARY_DIR}/lib/ml/tf/python/ops/ops.py")
    # find tensorflow to get some info for the _build_config.py
    find_package(Tensorflow)
endif()

# add additional optional compiled modules
if (BUILD_PYTORCH_OPS)
    list( APPEND COMPILED_MODULE_PATH_LIST $<TARGET_FILE:open3d_torch_ops> )
    set(DEPENDENCIES_DIR "$<TARGET_FILE_DIR:TBB::tbb>")
    add_custom_command( OUTPUT "${CMAKE_BINARY_DIR}/lib/ml/torch/python/ops.py" "${CMAKE_BINARY_DIR}/lib/ml/torch/python/return_types.py"
            COMMAND ${Python3_EXECUTABLE} generate_torch_ops_wrapper.py --input_ops_py_in "${PYTHON_PACKAGE_SRC_DIR}/open3d/ml/torch/python/ops.py.in" --input_return_types_py_in "${PYTHON_PACKAGE_SRC_DIR}/open3d/ml/torch/python/return_types.py.in" --output_dir "${CMAKE_BINARY_DIR}/lib/ml/torch/python/" --lib $<TARGET_FILE:open3d_torch_ops> --tensorflow_ops_dir "${CMAKE_CURRENT_SOURCE_DIR}/../open3d/ml/tensorflow" --dependencies_dir "${DEPENDENCIES_DIR}" --open3d_lib_dir "$<TARGET_FILE_DIR:Open3D::Open3D>"
                        DEPENDS open3d_torch_ops
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                        COMMENT "Generating python ops.py and return_types.py" )

    list(APPEND GENERATED_OUTPUTS "${CMAKE_BINARY_DIR}/lib/ml/torch/python/ops.py" "${CMAKE_BINARY_DIR}/lib/ml/torch/python/return_types.py")
    # get the pytorch version information again here for _build_config.py
    # because it is not safe to call find_package(Pytorch) again.
    execute_process(
        COMMAND ${Python3_EXECUTABLE} "-c"
                "import torch; print(torch.__version__, end='')"
        OUTPUT_VARIABLE Pytorch_VERSION)
endif()

if (BUNDLE_OPEN3D_ML)
    # OPEN3D_ML_ROOT is located in the top level CMakeLists.txt, which also
    # decides whether Open3D-ML can be bundled.
    ExternalProject_Add(
        open3d_ml
        PREFIX "${CMAKE_BINARY_DIR}/open3d_ml"
        GIT_REPOSITORY "${OPEN3D_ML_ROOT}"
        GIT_TAG "${OPEN3D_ML_VERSION}"
        GIT_SHALLOW
        BUILD_IN_SOURCE ON
        # do not configure
        CONFIGURE_COMMAND ""
        # do not build
        BUILD_COMMAND ""
        # do not install
        INSTALL_COMMAND ""
        )
    list(APPEND GENERATED_OUTPUTS open3d_ml)
endif()

configure_file("_build_config.py.in"
               "${CMAKE_BINARY_DIR}/lib/_build_config.py.in")
file(GENERATE
    OUTPUT "${PYTHON_COMPILED_MODULE_DIR}/_build_config.py"
    INPUT "${CMAKE_BINARY_DIR}/lib/_build_config.py.in"
)

add_custom_target(python-package
    COMMAND ${CMAKE_COMMAND}
            -DPYTHON_PACKAGE_SRC_DIR=${PYTHON_PACKAGE_SRC_DIR}
            -DPYTHON_PACKAGE_DST_DIR=${PYTHON_PACKAGE_DST_DIR}
            -DPYTHON_COMPILED_MODULE_DIR=${PYTHON_COMPILED_MODULE_DIR}
            -DPYTHON_VERSION=${PYTHON_VERSION}
            "-DCOMPILED_MODULE_PATH_LIST=${COMPILED_MODULE_PATH_LIST}"
            "-DPYTHON_EXTRA_LIBRARIES=${PYTHON_EXTRA_LIBRARIES}"
            -DWITH_STUBGEN=${WITH_STUBGEN}
            -DIGNORE_STUBGEN_ERRORS=${IGNORE_STUBGEN_ERRORS}
            -DBUILD_JUPYTER_EXTENSION=${BUILD_JUPYTER_EXTENSION}
            -DBUILD_TENSORFLOW_OPS=${BUILD_TENSORFLOW_OPS}
            -DBUILD_PYTORCH_OPS=${BUILD_PYTORCH_OPS}
            -DBUNDLE_OPEN3D_ML=${BUNDLE_OPEN3D_ML}
            -DOPEN3D_ML_ROOT=${OPEN3D_ML_ROOT}
            -DBUILD_GUI=${BUILD_GUI}
            -DBUILD_CUDA_MODULE=${BUILD_CUDA_MODULE}
            -DBUILD_SYCL_MODULE=${BUILD_SYCL_MODULE}
            -DPYTHON_PACKAGE_USES_STATIC_LIBCXX_STDABI=${PYTHON_PACKAGE_USES_STATIC_LIBCXX_STDABI}
            -DGUI_RESOURCE_DIR=${GUI_RESOURCE_DIR}
            -DPROJECT_EMAIL=${PROJECT_EMAIL}
            -DPROJECT_HOMEPAGE_URL=${PROJECT_HOMEPAGE_URL}
            -DPROJECT_DOCS=${PROJECT_DOCS}
            -DPROJECT_CODE=${PROJECT_CODE}
            -DPROJECT_ISSUES=${PROJECT_ISSUES}
            -DPROJECT_VERSION=${OPEN3D_VERSION_FULL}
            -DPROJECT_DESCRIPTION=${PROJECT_DESCRIPTION}
            -DPROJECT_VERSION_THREE_NUMBER=${PROJECT_VERSION_THREE_NUMBER}
            -DPYPI_PACKAGE_NAME=${PYPI_PACKAGE_NAME}
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/make_python_package.cmake
    VERBATIM
    DEPENDS ${GENERATED_OUTPUTS}
)

# Use `make pip-package` to create the pip package in the build directory
add_custom_target(pip-package
    COMMAND ${Python3_EXECUTABLE} setup.py bdist_wheel --dist-dir pip_package
    COMMAND echo "pip wheel created at ${PYTHON_PACKAGE_DST_DIR}/pip_package"
    WORKING_DIRECTORY ${PYTHON_PACKAGE_DST_DIR}
    DEPENDS python-package
)

# An imported libOpen3D can have different RealSense settings than this build.
if(APPLE AND OPEN3D_USE_INSTALLED_LIBRARY)
    get_target_property(_installed_open3d Open3D::Open3D LOCATION)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_installed_open3d}")
    execute_process(COMMAND otool -arch all -L "${_installed_open3d}"
                    OUTPUT_VARIABLE _open3d_deps COMMAND_ERROR_IS_FATAL ANY)
    string(REGEX MATCH "libusb-1[.]0([.]0)?[.]dylib" _wheel_libusb "${_open3d_deps}")
elseif(APPLE AND BUILD_LIBREALSENSE AND NOT USE_SYSTEM_LIBREALSENSE)
    set(_wheel_libusb ON)
endif()

# Homebrew's libusb may require a newer macOS than the wheel supports.
# Build a shared copy for the wheel's deployment target and architectures.
if(_wheel_libusb)
    include(ExternalProject)
    set(_libusb_archive libusb-1.0.30.tar.bz2)
    set(_libusb_prefix "${CMAKE_CURRENT_BINARY_DIR}/wheel-libusb")
    set(_libusb_cflags "-O2 -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}")
    foreach(arch IN LISTS CMAKE_OSX_ARCHITECTURES)
        string(APPEND _libusb_cflags " -arch ${arch}")
    endforeach()
    ExternalProject_Add(
        ext_wheel_libusb
        PREFIX "${_libusb_prefix}"
        EXCLUDE_FROM_ALL ON
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE  # Preserve generated Autotools file order.
        URL https://github.com/libusb/libusb/releases/download/v1.0.30/${_libusb_archive}
        URL_HASH SHA256=fea36f34f9156400209595e300840767ab1a385ede1dc7ee893015aea9c6dbaf
        DOWNLOAD_DIR "${OPEN3D_THIRD_PARTY_DOWNLOAD_DIR}/libusb"
        CONFIGURE_COMMAND <SOURCE_DIR>/configure --prefix=<INSTALL_DIR> --disable-static
            "CC=${CMAKE_C_COMPILER}" "CFLAGS=${_libusb_cflags}"
        BUILD_COMMAND make
        INSTALL_COMMAND make install
            COMMAND ${CMAKE_COMMAND} -E copy <SOURCE_DIR>/COPYING <SOURCE_DIR>/AUTHORS
                <DOWNLOAD_DIR>/${_libusb_archive} <INSTALL_DIR>/
    )
    add_custom_target(package-macos-wheel-runtime
        COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/package_macos_wheel_runtime.sh"
            "${PYTHON_PACKAGE_DST_DIR}/open3d" "${_libusb_prefix}" "${_libusb_archive}"
        DEPENDS python-package ext_wheel_libusb
        VERBATIM)
    add_dependencies(pip-package package-macos-wheel-runtime)
endif()

# Use `make install-pip-package` to install pip wheel package to the current
# python environment.
add_custom_target(install-pip-package
    COMMAND ${CMAKE_COMMAND}
            -DPYTHON_PACKAGE_DST_DIR=${PYTHON_PACKAGE_DST_DIR}
            -DPython3_EXECUTABLE=${Python3_EXECUTABLE}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/make_install_pip_package.cmake
    DEPENDS pip-package
)

# FOR DEBUGGING ONLY Use `make install-python-package` to build and install
# python package in the current python environment. This is substantially
# faster than `make install-pip-package`. However this approach does not create
# wheel or egg files and does not take care of dependencies thus not suitable
# for deployment.
# Ref: https://stackoverflow.com/a/33791008/1255535
add_custom_target(install-python-package
    COMMAND ${Python3_EXECUTABLE} setup.py install --single-version-externally-managed --root=/
    WORKING_DIRECTORY ${PYTHON_PACKAGE_DST_DIR}
    DEPENDS python-package
)