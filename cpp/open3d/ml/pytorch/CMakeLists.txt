if(BUILD_CUDA_MODULE)
    message(STATUS "Building PyTorch ops with CUDA")
elseif(BUILD_SYCL_MODULE)
    message(STATUS "Building PyTorch ops with SYCL")
else()
    message(STATUS "Building PyTorch ops")
endif()

if(BUILD_SYCL_MODULE)
    # Work around an upstream variable-name collision: oneMKL's MKLConfig.cmake
    # (pulled in transitively while configuring Open3D's own SYCL core target)
    # sets a directory-scope (non-cache) variable literally named
    # `SYCL_COMPILER` to the boolean ON as an internal MKL feature flag. This
    # shadows the unrelated `SYCL_COMPILER` *cache* variable (the SYCL
    # compiler executable path) that both Open3D's IntelSYCL detection and
    # PyTorch's own FindSYCLToolkit.cmake (invoked below via
    # find_package(Pytorch) -> find_package(Torch) -> Caffe2Config.cmake ->
    # public/xpu.cmake) rely on. With the shadow in place,
    # FindSYCLToolkit.cmake's `execute_process(COMMAND ${SYCL_COMPILER}
    # --version ...)` runs "ON --version" instead of the compiler, producing
    # an empty version string and a hard CMake error. Unsetting the local
    # shadow here lets `${SYCL_COMPILER}` fall back to the correct cached
    # compiler path again.
    unset(SYCL_COMPILER)
endif()

# PyTorch's CMake configuration disables CMAKE_CUDA_ARCHITECTURES. Preserve
# Open3D's selection so it can be applied to this target after find_package.
set(OPEN3D_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
find_package(Pytorch REQUIRED)

if (Python3_VERSION VERSION_GREATER_EQUAL 3.9 AND Pytorch_VERSION VERSION_LESS 1.8.0)
    message(FATAL_ERROR "Please update to PyTorch 1.8.0+ to build PyTorch Ops "
    "with Python >=3.9 to prevent a segmentation fault. See "
    "https://github.com/pytorch/pytorch/issues/50014 for details")
endif()

add_library(open3d_torch_ops SHARED)
if (BUILD_CUDA_MODULE)
    set_property(TARGET open3d_torch_ops PROPERTY CUDA_ARCHITECTURES
                 "${OPEN3D_CUDA_ARCHITECTURES}")
endif()

target_sources(open3d_torch_ops PRIVATE
    continuous_conv/ContinuousConvBackpropFilterOpKernel.cpp
    continuous_conv/ContinuousConvOpKernel.cpp
    continuous_conv/ContinuousConvOps.cpp
    continuous_conv/ContinuousConvTransposeBackpropFilterOpKernel.cpp
    continuous_conv/ContinuousConvTransposeOpKernel.cpp
    continuous_conv/ContinuousConvTransposeOps.cpp
)

target_sources(open3d_torch_ops PRIVATE
    sparse_conv/SparseConvBackpropFilterOpKernel.cpp
    sparse_conv/SparseConvOpKernel.cpp
    sparse_conv/SparseConvOps.cpp
    sparse_conv/SparseConvTransposeBackpropFilterOpKernel.cpp
    sparse_conv/SparseConvTransposeOpKernel.cpp
    sparse_conv/SparseConvTransposeOps.cpp
)

target_sources(open3d_torch_ops PRIVATE
    misc/BuildSpatialHashTableOpKernel.cpp
    misc/BuildSpatialHashTableOps.cpp
    misc/FixedRadiusSearchOpKernel.cpp
    misc/FixedRadiusSearchOps.cpp
    misc/InvertNeighborsListOpKernel.cpp
    misc/InvertNeighborsListOps.cpp
    misc/KnnSearchOpKernel.cpp
    misc/KnnSearchOps.cpp
    misc/NmsOps.cpp
    misc/RadiusSearchOpKernel.cpp
    misc/RadiusSearchOps.cpp
    misc/RaggedToDenseOpKernel.cpp
    misc/RaggedToDenseOps.cpp
    misc/ReduceSubarraysSumOpKernel.cpp
    misc/ReduceSubarraysSumOps.cpp
    misc/RoiPoolOps.cpp
    misc/SparseGridSample3DOps.cpp
    misc/SubmanifoldNeighborsOps.cpp
    misc/VoxelizeOpKernel.cpp
    misc/VoxelizeOps.cpp
    misc/VoxelPoolingOpKernel.cpp
    misc/VoxelPoolingOps.cpp
)

target_sources(open3d_torch_ops PRIVATE
    ragged_tensor/RaggedTensor.cpp)

target_sources(open3d_torch_ops PRIVATE
    pointnet/BallQueryKernelCPU.cpp
    pointnet/BallQueryOps.cpp
    pointnet/InterpolateKernelCPU.cpp
    pointnet/InterpolateOps.cpp
    pointnet/SamplingKernelCPU.cpp
    pointnet/SamplingOps.cpp
    pvcnn/TrilinearDevoxelizeOps.cpp
)

target_sources(open3d_torch_ops PRIVATE
    ../contrib/Nms.cpp
    ../contrib/RoiPool.cpp
)

if (BUILD_CUDA_MODULE)
    target_sources(open3d_torch_ops PRIVATE
        continuous_conv/ContinuousConvBackpropFilterOpKernel.cu
        continuous_conv/ContinuousConvOpKernel.cu
        continuous_conv/ContinuousConvTransposeBackpropFilterOpKernel.cu
        continuous_conv/ContinuousConvTransposeOpKernel.cu
    )

    target_sources(open3d_torch_ops PRIVATE
        sparse_conv/SparseConvBackpropFilterOpKernel.cu
        sparse_conv/SparseConvOpKernel.cu
        sparse_conv/SparseConvTransposeBackpropFilterOpKernel.cu
        sparse_conv/SparseConvTransposeOpKernel.cu
    )

    target_sources(open3d_torch_ops PRIVATE
        misc/BuildSpatialHashTableOpKernel.cu
        misc/FixedRadiusSearchOpKernel.cu
        misc/InvertNeighborsListOpKernel.cu
        misc/RaggedToDenseOpKernel.cu
        misc/ReduceSubarraysSumOpKernel.cu
        misc/VoxelizeOpKernel.cu
    )

    target_sources(open3d_torch_ops PRIVATE
        pointnet/BallQueryKernel.cu
        pointnet/InterpolateKernel.cu
        pointnet/SamplingKernel.cu
        pvcnn/TrilinearDevoxelizeKernel.cu
    )

    target_sources(open3d_torch_ops PRIVATE
        ../impl/continuous_conv/ContinuousConvCUDAKernels.cu
        ../impl/sparse_conv/SparseConvCUDAKernels.cu
    )

    target_sources(open3d_torch_ops PRIVATE
        ../contrib/BallQuery.cu
        ../contrib/InterpolatePoints.cu
        ../contrib/Nms.cu
        ../contrib/RoiPoolKernel.cu
        ../contrib/TrilinearDevoxelize.cu
    )
endif()

if (BUILD_SYCL_MODULE)
    # Convolution op SYCL kernels (use sycl-tla for GEMM)
    open3d_sycl_target_sources(open3d_torch_ops PRIVATE
        continuous_conv/ContinuousConvBackpropFilterOpKernelSYCL.cpp
        continuous_conv/ContinuousConvOpKernelSYCL.cpp
        continuous_conv/ContinuousConvTransposeBackpropFilterOpKernelSYCL.cpp
        continuous_conv/ContinuousConvTransposeOpKernelSYCL.cpp
    )

    open3d_sycl_target_sources(open3d_torch_ops PRIVATE
        sparse_conv/SparseConvBackpropFilterOpKernelSYCL.cpp
        sparse_conv/SparseConvOpKernelSYCL.cpp
        sparse_conv/SparseConvTransposeBackpropFilterOpKernelSYCL.cpp
        sparse_conv/SparseConvTransposeOpKernelSYCL.cpp
    )

    # Misc op SYCL kernels (use oneDPL for scan/sort)
    open3d_sycl_target_sources(open3d_torch_ops PRIVATE
        misc/BuildSpatialHashTableOpKernelSYCL.cpp
        misc/FixedRadiusSearchOpKernelSYCL.cpp
        misc/InvertNeighborsListOpKernelSYCL.cpp
        misc/KnnSearchOpKernelSYCL.cpp
        misc/RaggedToDenseOpKernelSYCL.cpp
        misc/ReduceSubarraysSumOpKernelSYCL.cpp
        misc/SparseGridSample3DOpKernelSYCL.cpp
        misc/SubmanifoldNeighborsOpKernelSYCL.cpp
        misc/VoxelizeOpKernelSYCL.cpp
    )

    # PointNet and PVCNN SYCL kernels
    open3d_sycl_target_sources(open3d_torch_ops PRIVATE
        pointnet/BallQueryKernelSYCL.cpp
        pointnet/InterpolateKernelSYCL.cpp
        pointnet/SamplingKernelSYCL.cpp
        pvcnn/TrilinearDevoxelizeKernelSYCL.cpp
    )

    # Contrib SYCL kernels (nms, roi_pool)
    open3d_sycl_target_sources(open3d_torch_ops PRIVATE
        ../contrib/NmsSYCL.cpp
        ../contrib/RoiPoolKernelSYCL.cpp
    )

    # Shared impl SYCL kernel files (GEMM shim, im2col, normalizer reductions).
    # GemmSYCL.cpp holds the only sycl-tla template instantiation, keeping the
    # heavy CUTLASS/CuTe compile cost out of the conv op TUs above.
    open3d_sycl_target_sources(open3d_torch_ops PRIVATE
        ../impl/GemmSYCL.cpp
        ../impl/continuous_conv/ContinuousConvSYCLKernels.cpp
        ../impl/sparse_conv/SparseConvSYCLKernels.cpp
    )
    # Prevent host glibc _FORTIFY_SOURCE from lowering memcpy inside SYCL
    # device kernels (e.g. cutlass::bfloat16_t bitcasts) to __memcpy_chk.
    if (UNIX)
        set_property(
            SOURCE ../impl/GemmSYCL.cpp
            APPEND PROPERTY COMPILE_OPTIONS "-U_FORTIFY_SOURCE"
        )
    endif()

    target_link_libraries(open3d_torch_ops PRIVATE
        Open3D::3rdparty_sycl_tla
        Open3D::3rdparty_sycl
        ${TORCH_LIBRARIES}
    )
endif()

open3d_show_and_abort_on_warning(open3d_torch_ops)
open3d_set_global_properties(open3d_torch_ops)

# PyTorch 2.13+ requires C++20
set_property(TARGET open3d_torch_ops PROPERTY CXX_STANDARD 20)
set_property(TARGET open3d_torch_ops PROPERTY CXX_STANDARD_REQUIRED ON)

if (MSVC)
    # PyTorch's bundled fmt (v11+) requires /utf-8 for Unicode support on MSVC.
    target_compile_options(open3d_torch_ops PRIVATE /utf-8)
endif()

# One open3d_torch_ops.so per configure; CPU/CUDA/SYCL paths dispatch inside *Ops.cpp.
get_target_property(TORCH_OPS_DIR open3d_torch_ops LIBRARY_OUTPUT_DIRECTORY)
set_target_properties(open3d_torch_ops PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${TORCH_OPS_DIR}"
    ARCHIVE_OUTPUT_DIRECTORY "${TORCH_OPS_DIR}"
    RUNTIME_OUTPUT_DIRECTORY "${TORCH_OPS_DIR}")

# Do not add "lib" prefix
set_target_properties(open3d_torch_ops PROPERTIES PREFIX "")
set_target_properties(open3d_torch_ops PROPERTIES DEBUG_POSTFIX "_debug")
# Note: BUILD_RPATH/INSTALL_RPATH are already set by open3d_set_global_properties()
# above, matching libOpen3D/pybind. This lets open3d_torch_ops (and the SYCL/oneAPI
# runtime DSOs it needs, e.g. libsycl.so, libsvml.so) resolve against the same
# Python virtual env lib/ folder that libOpen3D and pybind use, instead of only
# the narrower "$ORIGIN/.." (used to just find TBB) that used to be set here.

target_include_directories(open3d_torch_ops SYSTEM PRIVATE
    ${PROJECT_SOURCE_DIR}/cpp
    ${TORCH_INCLUDE_DIRS}
)

target_link_libraries(open3d_torch_ops PRIVATE
    torch_cpu
    Open3D::Open3D
    Open3D::3rdparty_eigen3
    Open3D::3rdparty_nanoflann
    TBB::tbb
)
if (TARGET Open3D::3rdparty_parallelstl)
    target_link_libraries(open3d_torch_ops PRIVATE
        Open3D::3rdparty_parallelstl
    )
endif()
if (TARGET Open3D::3rdparty_onedpl)
    target_link_libraries(open3d_torch_ops PRIVATE
        Open3D::3rdparty_onedpl
    )
endif()

if (BUILD_CUDA_MODULE)
    target_link_libraries(open3d_torch_ops PRIVATE
        Open3D::3rdparty_cutlass
        ${TORCH_LIBRARIES}
        CUDA::cuda_driver
    )

    if (TARGET Open3D::3rdparty_cub)
        target_link_libraries(open3d_torch_ops PRIVATE
            Open3D::3rdparty_cub
        )
    endif()
endif()

install(TARGETS open3d_torch_ops EXPORT Open3DTorchOps
    LIBRARY DESTINATION ${Open3D_INSTALL_LIB_DIR}
)
install(EXPORT Open3DTorchOps NAMESPACE ${PROJECT_NAME}:: DESTINATION ${Open3D_INSTALL_CMAKE_DIR})

if (BUILD_SHARED_LIBS AND UNIX)
file(CONFIGURE OUTPUT open3d_torch_ops.pc.in
         CONTENT [=[
prefix=${pcfiledir}/../..
libdir=${prefix}/lib
includedir=${prefix}/include/

Name: Open3D PyTorch Ops
Description: @PROJECT_DESCRIPTION@ This library contains 3D ML Ops for use with PyTorch.
URL: @PROJECT_HOMEPAGE_URL@
Version: @PROJECT_VERSION@
Requires: Open3D = @PROJECT_VERSION@
Cflags:
Libs: -lopen3d_torch_ops -ltbb]=]  @ONLY NEWLINE_STYLE LF)
    file(GENERATE OUTPUT open3d_torch_ops.pc INPUT
        "${CMAKE_CURRENT_BINARY_DIR}/open3d_torch_ops.pc.in"
        TARGET open3d_torch_ops)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/open3d_torch_ops.pc"
        DESTINATION "${Open3D_INSTALL_LIB_DIR}/pkgconfig")
endif()
