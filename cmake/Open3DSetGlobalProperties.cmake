# Make hardening flags
include(Open3DMakeHardeningFlags)
open3d_make_hardening_flags(HARDENING_CFLAGS HARDENING_LDFLAGS)
open3d_make_hardening_definitions(HARDENING_DEFINITIONS)
message(STATUS "Using security hardening compiler flags: ${HARDENING_CFLAGS}")
message(STATUS "Using security hardening linker flags: ${HARDENING_LDFLAGS}")
message(STATUS "Using security hardening compiler definitions: ${HARDENING_DEFINITIONS}")

# open3d_enable_strip(target)
#
# Enable binary strip. Only effective on Linux or macOS.
function(open3d_enable_strip target)
    # Strip unnecessary sections of the binary on Linux/macOS for Release builds
    # (from pybind11)
    # macOS: -x: strip local symbols
    # Linux: defaults
    if(NOT DEVELOPER_BUILD AND UNIX AND CMAKE_STRIP)
        get_target_property(target_type ${target} TYPE)
        if(target_type MATCHES MODULE_LIBRARY|SHARED_LIBRARY|EXECUTABLE)
            add_custom_command(TARGET ${target} POST_BUILD
                COMMAND $<IF:$<CONFIG:Release>,${CMAKE_STRIP},true>
                        $<$<PLATFORM_ID:Darwin>:-x> $<TARGET_FILE:${target}>
                        COMMAND_EXPAND_LISTS)
        endif()
    endif()
endfunction()

# RPATH handling (see below). We don't install targets such as pybind, so BUILD_RPATH must be relative as well.
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

# open3d_set_global_properties(target)
#
# Sets important project-related properties to <target>.
function(open3d_set_global_properties target)
    # Tell CMake we want a compiler that supports C++17 features
    target_compile_features(${target} PUBLIC cxx_std_17)

    # Detect compiler id and version for utility::CompilerInfo
    # - OPEN3D_CXX_STANDARD
    # - OPEN3D_CXX_COMPILER_ID
    # - OPEN3D_CXX_COMPILER_VERSION
    # - OPEN3D_CUDA_COMPILER_ID       # Empty if not BUILD_CUDA_MODULE
    # - OPEN3D_CUDA_COMPILER_VERSION  # Empty if not BUILD_CUDA_MODULE
    if (NOT CMAKE_CXX_STANDARD)
        message(FATAL_ERROR "CMAKE_CXX_STANDARD must be defined globally.")
    endif()
    target_compile_definitions(${target} PRIVATE OPEN3D_CXX_STANDARD="${CMAKE_CXX_STANDARD}")
    target_compile_definitions(${target} PRIVATE OPEN3D_CXX_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}")
    target_compile_definitions(${target} PRIVATE OPEN3D_CXX_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}")
    if (BUILD_CUDA_MODULE)
        target_compile_definitions(${target} PRIVATE OPEN3D_CUDA_COMPILER_ID="${CMAKE_CUDA_COMPILER_ID}")
        target_compile_definitions(${target} PRIVATE OPEN3D_CUDA_COMPILER_VERSION="${CMAKE_CUDA_COMPILER_VERSION}")
    endif()

    # std::filesystem (C++17) or std::experimental::filesystem (C++14)
    #
    # Ref: https://en.cppreference.com/w/cpp/filesystem:
    #      Using this library may require additional compiler/linker options.
    #      GNU implementation prior to 9.1 requires linking with -lstdc++fs and
    #      LLVM implementation prior to LLVM 9.0 requires linking with -lc++fs.
    # Ref: https://gitlab.kitware.com/cmake/cmake/-/issues/17834
    #      It's non-trivial to determine the link flags for CMake.
    #
    # The linkage can be "-lstdc++fs" or "-lc++fs" or ""(empty). In our
    # experiments, the behaviour doesn't quite match the specifications.
    #
    # - On Ubuntu 20.04:
    #   - "-lstdc++fs" works with with GCC 7/10 and Clang 7/12
    #   - "" does not work with GCC 7/10 and Clang 7/12
    #
    # - On latest macOS/Windows with the default compiler:
    #   - "" works.
    if(UNIX AND NOT APPLE)
        target_link_libraries(${target} PRIVATE stdc++fs)
    endif()

    # Colorize GCC/Clang terminal outputs
    if (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fdiagnostics-color=always>)
    elseif (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fcolor-diagnostics>)
    endif()

    target_include_directories(${target} PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/cpp>
        $<INSTALL_INTERFACE:${Open3D_INSTALL_INCLUDE_DIR}>
    )

    # Required for static linking zeromq
    target_compile_definitions(${target} PRIVATE ZMQ_STATIC)

    # Propagate build configuration into source code
    if (BUILD_CUDA_MODULE)
        target_compile_definitions(${target} PRIVATE BUILD_CUDA_MODULE)
        if (ENABLE_CACHED_CUDA_MANAGER)
            target_compile_definitions(${target} PRIVATE ENABLE_CACHED_CUDA_MANAGER)
        endif()
        if (USE_HIP)
            target_compile_definitions(${target} PRIVATE USE_HIP)
            # Host .cpp across the tree include CUDAUtils.h -> <cuda.h>. Put the
            # hip_compat shim dir + cpp root + the ROCm include dir on EVERY
            # target (not just the .cu-bearing GPU libs) so those CUDA-spelled
            # includes resolve to the HIP runtime under the host compiler too.
            target_include_directories(${target} PRIVATE
                "${PROJECT_SOURCE_DIR}/cpp/open3d/core/hip/hip_compat"
                "${PROJECT_SOURCE_DIR}/cpp")
            # rocThrust's compiler.h auto-detects the backend from __CUDACC__
            # / __HIPCC__; without an explicit override it can pin to the wrong
            # backend. THRUST_DEVICE_SYSTEM_HIP == 5 (thrust/detail/config/
            # device_system.h); pin it directly so auto-detect is bypassed.
            # __CUDACC__ is deliberately NOT defined (CUDAToHIP.h explains why;
            # the device guards are extended to ||__HIPCC__ at each site).
            # Applies to .cu TUs and host .cpp alike.
            target_compile_definitions(${target} PRIVATE
                THRUST_DEVICE_SYSTEM=5)
            find_package(hip QUIET)
            if (TARGET hip::host)
                target_link_libraries(${target} PRIVATE hip::host)
            endif()
        endif()
    endif()
    if (BUILD_ISPC_MODULE)
        target_compile_definitions(${target} PRIVATE BUILD_ISPC_MODULE)
    endif()
    if (BUILD_SYCL_MODULE)
        target_compile_definitions(${target} PRIVATE BUILD_SYCL_MODULE)
        if (ENABLE_SYCL_UNIFIED_SHARED_MEMORY)
            target_compile_definitions(${target} PRIVATE ENABLE_SYCL_UNIFIED_SHARED_MEMORY)
        endif()
    endif()
    if (BUILD_GUI)
        target_compile_definitions(${target} PRIVATE BUILD_GUI)
    endif()
    if (BUILD_AZURE_KINECT)
        target_compile_definitions(${target} PRIVATE BUILD_AZURE_KINECT)
    endif()
    if (BUILD_LIBREALSENSE)
        target_compile_definitions(${target} PRIVATE BUILD_LIBREALSENSE)
    endif()
    if (BUILD_WEBRTC)
        target_compile_definitions(${target} PRIVATE BUILD_WEBRTC)
    endif()
    if (USE_BLAS)
        target_compile_definitions(${target} PRIVATE USE_BLAS)
    endif()
    if (WITH_IPP)
        target_compile_definitions(${target} PRIVATE WITH_IPP)
    endif()
    if (GLIBCXX_USE_CXX11_ABI)
        target_compile_definitions(${target} PUBLIC _GLIBCXX_USE_CXX11_ABI=1)
    else()
        target_compile_definitions(${target} PUBLIC _GLIBCXX_USE_CXX11_ABI=0)
    endif()

    if(UNIX)
        # 3rdparty sources (e.g. PoissonRecon, VTK) contain `#pragma omp ...`
        # which is unknown to the compiler since Open3D does not enable OpenMP.
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wno-unknown-pragmas>")
    endif()
    if(WIN32)
        target_compile_definitions(${target} PRIVATE
            _CRT_SECURE_NO_DEPRECATE
            _CRT_NONSTDC_NO_DEPRECATE
            _SCL_SECURE_NO_WARNINGS
        )
        if(MSVC)
            target_compile_definitions(${target} PRIVATE NOMINMAX _USE_MATH_DEFINES _ENABLE_EXTENDED_ALIGNED_STORAGE)
            target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
            if(BUILD_SYCL_MODULE)
                # icx mishandles MSVC STL's `_Guarded_by_` SAL annotation (via
                # oneDPL <execution>); it is a static-analysis no-op, so empty it.
                # Must be target_compile_options (not definitions) and must not use
                # $<COMPILE_LANGUAGE:CXX>: CMake mishandles the parentheses in both.
                target_compile_options(${target} PRIVATE "-D_Guarded_by_(x)=")
            endif()
            # Multi-thread compile, two ways to enable
            # Option 1, at build time: cmake --build . --parallel %NUMBER_OF_PROCESSORS%
            # https://stackoverflow.com/questions/36633074/set-the-number-of-threads-in-a-cmake-build
            # Option 2, at configure time: add /MP flag, no need to use Option 1
            # https://docs.microsoft.com/en-us/cpp/build/reference/mp-build-with-multiple-processes?view=vs-2019
            # Note: /MP is not compatible with the Intel oneAPI DPC++/C++
            # compiler (icx) when SYCL offloading (-fsycl) is enabled, and
            # clang-cl ignores it with a warning
            if(NOT BUILD_SYCL_MODULE AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
                target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/MP>)
            endif()
            if(BUILD_GUI)
                # GLEW and Open3D make direct OpenGL calls and link to opengl32.lib;
                # Filament needs to link through bluegl.lib.
                # See https://github.com/google/filament/issues/652
                target_link_options(${target} PRIVATE /force:multiple)
            endif()
            # The examples' .pdb files use up a lot of space and cause us to run
            # out of space on Github Actions. Compressing gives us another couple of GB.
            target_link_options(${target} PRIVATE /pdbcompress)
        else()
            # Non-MSVC Windows toolchains (the clang driver used for HIP) get
            # neither the MSVC defines above nor the /DWIN32 CMake adds for MSVC.
            target_compile_definitions(${target} PRIVATE NOMINMAX _USE_MATH_DEFINES WIN32)
        endif()
    elseif(APPLE)
        target_compile_definitions(${target} PRIVATE UNIX APPLE)
    elseif(UNIX)
        target_compile_definitions(${target} PRIVATE UNIX)
    endif()
    if(LINUX_AARCH64)
        target_compile_definitions(${target} PRIVATE LINUX_AARCH64)
    endif()
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--expt-extended-lambda>")

    # Require 64-bit indexing in vectorized code
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:ISPC>:--addressing=64>)

    # Set architecture flag
    if(LINUX_AARCH64)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:ISPC>:--arch=aarch64>)
    else()
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:ISPC>:--arch=x86-64>)
    endif()

    # IEEE-compliant FP for IntelLLVM / icx (SYCL on Windows and Linux).
    # -fno-fast-math: preserve NaN handling. -no-ftz : icx
    # enables FTZ/DAZ at -O1+, which zeroes denormals (e.g. RGB packed into a
    # float in PCD). Windows icx is clang-cl; prefix with /clang: so the
    # GNU-style flags take effect.
    if(WIN32)
        set(opt-prefix /clang:)
    else()
        set(opt-prefix "")
    endif()
    target_compile_options(${target} PRIVATE
        $<$<AND:$<CXX_COMPILER_ID:IntelLLVM>,$<NOT:$<COMPILE_LANGUAGE:ISPC>>>:${opt-prefix}-fno-fast-math>
        $<$<AND:$<CXX_COMPILER_ID:IntelLLVM>,$<NOT:$<COMPILE_LANGUAGE:ISPC>>>:${opt-prefix}-no-ftz>
    )
    # should be /Qftz- for WIN32?

    # Enable strip
    open3d_enable_strip(${target})

    # Harderning flags
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${HARDENING_CFLAGS}>")
    target_link_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${HARDENING_LDFLAGS}>")
    target_compile_definitions(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${HARDENING_DEFINITIONS}>")

    # RPATH handling. Check current folder, one folder above (cpu/pybind ->
    # libtbb) and the lib sibling folder (bin/Open3D -> lib/libOpen3D).  Also
    # check the Python virtual env /lib folder for 3rd party dependency
    # libraries installed with `pip install` (e.g. Intel oneAPI SYCL runtime
    # .so's, or venv-installed CUDA runtime libs). "../../../" covers the flat
    # wheel layout (site-packages/open3d/<module>.so -> <venv>/lib);
    # "../../../../" covers one extra level of nesting
    # (site-packages/open3d/<subdir>/<module>.so -> <venv>/lib) in case a
    # future wheel layout reintroduces a subdirectory (the single flat .so
    # layout used today doesn't need it, but this RPATH entry is harmless to
    # keep for forward compatibility).
    if (APPLE)
    # Add options to cover the various ways in which open3d shared lib or apps can be installed wrt dependent DSOs
        set_target_properties(${target} PROPERTIES 
            INSTALL_RPATH "@loader_path;@loader_path/../;@loader_path/../lib/:@loader_path/../../../:@loader_path/../../../../"
    # pybind with open3d shared lib is copied, not cmake-installed, so we need to add .. to build rpath 
            BUILD_RPATH "@loader_path;@loader_path/../;@loader_path/../lib/:@loader_path/../../../:@loader_path/../../../../")
    elseif(UNIX)
        # INSTALL_RPATH for C++ binaries.
        set_target_properties(${target} PROPERTIES 
            INSTALL_RPATH "$ORIGIN;$ORIGIN/../;$ORIGIN/../lib/;$ORIGIN/../../../;$ORIGIN/../../../../"
        # BUILD_RPATH for Python wheel libs and app.
            BUILD_RPATH "$ORIGIN;$ORIGIN/../;$ORIGIN/../lib/;$ORIGIN/../../../;$ORIGIN/../../../../")
    endif()

    # HIP: retag this target's .cu sources to the HIP language so they compile
    # with hipcc/clang, force-include the CUDA->HIP compat header on them, and
    # add the toolkit-include shim dir (hip_compat) so the CUDA-spelled
    # <cuda.h>/<cuda_runtime.h>/<cub/cub.cuh> includes resolve to HIP. Every GPU
    # library calls open3d_set_global_properties after its target_sources, so
    # the .cu sources are present here; the CUDA build never enters this branch.
    if (USE_HIP)
        open3d_set_hip_properties(${target})
    endif()

endfunction()


# open3d_set_hip_properties(target)
#
# Mark a target's CUDA-spelled .cu sources LANGUAGE HIP and wire up the compat
# layer (force-include + shim include dir). No-op for targets with no .cu.
function(open3d_set_hip_properties target)
    get_target_property(target_sources_list ${target} SOURCES)
    if (NOT target_sources_list)
        return()
    endif()
    set(hip_sources)
    foreach(src ${target_sources_list})
        if (src MATCHES "\\.cu$")
            list(APPEND hip_sources ${src})
        endif()
    endforeach()
    if (NOT hip_sources)
        return()
    endif()
    set_source_files_properties(${hip_sources} TARGET_DIRECTORY ${target}
                                PROPERTIES LANGUAGE HIP)
    set_target_properties(${target} PROPERTIES
        HIP_ARCHITECTURES "${CMAKE_HIP_ARCHITECTURES}")
    # The hip_compat shim dir + cpp root are already on the include path for
    # every target (open3d_set_global_properties). Force-include the compat
    # header on the HIP TUs so its aliases precede any use regardless of each
    # file's include order (clang-cl spells -include as /FI).
    set(compat_header ${PROJECT_SOURCE_DIR}/cpp/open3d/core/hip/CUDAToHIP.h)
    if (CMAKE_HIP_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:HIP>:/FI${compat_header}>")
    else()
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${compat_header}>")
    endif()
endfunction()
