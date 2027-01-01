// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

#if defined(__CUDACC__)
#include <cub/cub.cuh>
#elif defined(SYCL_LANGUAGE_VERSION)
#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/execution>
#include <oneapi/dpl/numeric>

#include "open3d/core/SYCLContext.h"
#else
#include <tbb/parallel_sort.h>

#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#pragma intrinsic(_InterlockedCompareExchange)
#pragma intrinsic(_InterlockedCompareExchange64)
#pragma intrinsic(_InterlockedExchange)
#pragma intrinsic(_InterlockedExchangeAdd)
#pragma intrinsic(_InterlockedOr)
#endif
#endif

#include "open3d/Macro.h"
#include "open3d/core/CUDAUtils.h"
#include "open3d/core/Dispatch.h"
#include "open3d/core/Dtype.h"
#include "open3d/core/ParallelFor.h"
#include "open3d/core/Tensor.h"
#include "open3d/core/linalg/kernel/Matrix.h"
#include "open3d/t/geometry/kernel/GeometryMacros.h"
#include "open3d/t/geometry/kernel/TriangleMesh.h"
#include "open3d/utility/Logging.h"

namespace open3d {
namespace t {
namespace geometry {
namespace kernel {
namespace trianglemesh {

#if defined(SYCL_LANGUAGE_VERSION)
using sycl::isnan;
#elif defined(__CUDACC__)
using ::isnan;  // CUDA provides host/device isnan() in the global namespace.
#else
#include <cmath>
using std::isnan;  // CPU only
#endif

#if defined(__CUDACC__)
void NormalizeNormalsCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void NormalizeNormalsSYCL
#else
void NormalizeNormalsCPU
#endif
        (core::Tensor& normals) {
    const core::Dtype dtype = normals.GetDtype();
    const int64_t n = normals.GetLength();

    DISPATCH_FLOAT_DTYPE_TO_TEMPLATE(dtype, [&]() {
        scalar_t* ptr = normals.GetDataPtr<scalar_t>();

        core::ParallelFor(normals.GetDevice(), n,
                          [=] OPEN3D_DEVICE(int64_t workload_idx) {
                              int64_t idx = 3 * workload_idx;
                              scalar_t x = ptr[idx];
                              scalar_t y = ptr[idx + 1];
                              scalar_t z = ptr[idx + 2];
                              if (trianglemesh::isnan(x)) {
                                  x = 0.0;
                                  y = 0.0;
                                  z = 1.0;
                              } else {
                                  scalar_t norm = sqrt(x * x + y * y + z * z);
                                  if (norm > 0) {
                                      x /= norm;
                                      y /= norm;
                                      z /= norm;
                                  }
                                  ptr[idx] = x;
                                  ptr[idx + 1] = y;
                                  ptr[idx + 2] = z;
                              }
                          });
    });
}

#if defined(__CUDACC__)
void ComputeTriangleNormalsCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void ComputeTriangleNormalsSYCL
#else
void ComputeTriangleNormalsCPU
#endif
        (const core::Tensor& vertices,
         const core::Tensor& triangles,
         core::Tensor& normals) {
    const core::Dtype dtype = normals.GetDtype();
    const int64_t n = normals.GetLength();
    const int64_t num_vertices = vertices.GetLength();
    const core::Tensor triangles_d = triangles.To(core::Int64);

    DISPATCH_FLOAT_DTYPE_TO_TEMPLATE(dtype, [&]() {
        scalar_t* normal_ptr = normals.GetDataPtr<scalar_t>();
        const int64_t* triangle_ptr = triangles_d.GetDataPtr<int64_t>();
        const scalar_t* vertex_ptr = vertices.GetDataPtr<scalar_t>();

        core::ParallelFor(
                normals.GetDevice(), n,
                [=] OPEN3D_DEVICE(int64_t workload_idx) {
                    int64_t idx = 3 * workload_idx;

                    int64_t triangle_id1 = triangle_ptr[idx];
                    int64_t triangle_id2 = triangle_ptr[idx + 1];
                    int64_t triangle_id3 = triangle_ptr[idx + 2];
                    OPEN3D_ASSERT(triangle_id1 >= 0 &&
                                          triangle_id1 < num_vertices &&
                                          triangle_id2 >= 0 &&
                                          triangle_id2 < num_vertices &&
                                          triangle_id3 >= 0 &&
                                          triangle_id3 < num_vertices,
                                  "Triangle vertex index is out of range.");

                    scalar_t v01[3], v02[3];
                    v01[0] = vertex_ptr[3 * triangle_id2] -
                             vertex_ptr[3 * triangle_id1];
                    v01[1] = vertex_ptr[3 * triangle_id2 + 1] -
                             vertex_ptr[3 * triangle_id1 + 1];
                    v01[2] = vertex_ptr[3 * triangle_id2 + 2] -
                             vertex_ptr[3 * triangle_id1 + 2];
                    v02[0] = vertex_ptr[3 * triangle_id3] -
                             vertex_ptr[3 * triangle_id1];
                    v02[1] = vertex_ptr[3 * triangle_id3 + 1] -
                             vertex_ptr[3 * triangle_id1 + 1];
                    v02[2] = vertex_ptr[3 * triangle_id3 + 2] -
                             vertex_ptr[3 * triangle_id1 + 2];

                    core::linalg::kernel::cross_3x1(v01, v02, &normal_ptr[idx]);
                });
    });
}

#if defined(__CUDACC__)
void ComputeTriangleAreasCUDA
#elif defined(SYCL_LANGUAGE_VERSION)
void ComputeTriangleAreasSYCL
#else
void ComputeTriangleAreasCPU
#endif
        (const core::Tensor& vertices,
         const core::Tensor& triangles,
         core::Tensor& triangle_areas) {
    const int64_t n = triangle_areas.GetLength();
    const core::Dtype dtype = triangle_areas.GetDtype();
    const int64_t num_vertices = vertices.GetLength();
    const core::Tensor triangles_d = triangles.To(core::Int64);

    DISPATCH_FLOAT_DTYPE_TO_TEMPLATE(dtype, [&]() {
        scalar_t* area_ptr = triangle_areas.GetDataPtr<scalar_t>();
        const int64_t* triangle_ptr = triangles_d.GetDataPtr<int64_t>();
        const scalar_t* vertex_ptr = vertices.GetDataPtr<scalar_t>();

        core::ParallelFor(
                triangle_areas.GetDevice(), n,
                [=] OPEN3D_DEVICE(int64_t workload_idx) {
                    int64_t idx = 3 * workload_idx;

                    int64_t triangle_id1 = triangle_ptr[idx];
                    int64_t triangle_id2 = triangle_ptr[idx + 1];
                    int64_t triangle_id3 = triangle_ptr[idx + 2];
                    OPEN3D_ASSERT(triangle_id1 >= 0 &&
                                          triangle_id1 < num_vertices &&
                                          triangle_id2 >= 0 &&
                                          triangle_id2 < num_vertices &&
                                          triangle_id3 >= 0 &&
                                          triangle_id3 < num_vertices,
                                  "Triangle vertex index is out of range.");

                    scalar_t v01[3], v02[3];
                    v01[0] = vertex_ptr[3 * triangle_id2] -
                             vertex_ptr[3 * triangle_id1];
                    v01[1] = vertex_ptr[3 * triangle_id2 + 1] -
                             vertex_ptr[3 * triangle_id1 + 1];
                    v01[2] = vertex_ptr[3 * triangle_id2 + 2] -
                             vertex_ptr[3 * triangle_id1 + 2];
                    v02[0] = vertex_ptr[3 * triangle_id3] -
                             vertex_ptr[3 * triangle_id1];
                    v02[1] = vertex_ptr[3 * triangle_id3 + 1] -
                             vertex_ptr[3 * triangle_id1 + 1];
                    v02[2] = vertex_ptr[3 * triangle_id3 + 2] -
                             vertex_ptr[3 * triangle_id1 + 2];

                    area_ptr[workload_idx] =
                            0.5 * core::linalg::kernel::cross_mag_3x1(v01, v02);
                });
    });
}

// ============================================================================
// Single-source flat parallel primitives (C++17 safe: CPU / SYCL / CUDA)
// ============================================================================
namespace {
namespace impl {

template <typename T>
OPEN3D_HOST_DEVICE inline T DevMin(T a, T b) {
    return a < b ? a : b;
}

template <typename T>
OPEN3D_HOST_DEVICE inline T DevMax(T a, T b) {
    return a > b ? a : b;
}

template <typename T>
OPEN3D_HOST_DEVICE inline T DevClamp(T x, T lo, T hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

template <typename T>
OPEN3D_HOST_DEVICE inline T DevSqrt(T x) {
#if defined(SYCL_LANGUAGE_VERSION)
    return sycl::sqrt(x);
#elif defined(__CUDA_ARCH__)
    return ::sqrt(x);
#else
    return std::sqrt(x);
#endif
}

template <typename T>
OPEN3D_HOST_DEVICE inline T DevAcos(T x) {
#if defined(SYCL_LANGUAGE_VERSION)
    return sycl::acos(x);
#elif defined(__CUDA_ARCH__)
    return ::acos(x);
#else
    return std::acos(x);
#endif
}

template <typename T>
OPEN3D_HOST_DEVICE inline T DevFabs(T x) {
#if defined(SYCL_LANGUAGE_VERSION)
    return sycl::fabs(x);
#elif defined(__CUDA_ARCH__)
    return ::fabs(x);
#else
    return std::fabs(x);
#endif
}

OPEN3D_HOST_DEVICE inline uint32_t AtomicLoadU32(const uint32_t* addr) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 700
    uint32_t val;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
#else
    return atomicOr(const_cast<uint32_t*>(addr), 0u);
#endif
#elif defined(SYCL_LANGUAGE_VERSION)
    return sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(
                   *const_cast<uint32_t*>(addr))
            .load();
#elif defined(_MSC_VER)
    static_assert(sizeof(long) == sizeof(uint32_t),
                  "Expected long to be 32 bits.");
    return static_cast<uint32_t>(_InterlockedOr(
            reinterpret_cast<long volatile*>(const_cast<uint32_t*>(addr)), 0L));
#else
    return __atomic_load_n(addr, __ATOMIC_RELAXED);
#endif
}

OPEN3D_HOST_DEVICE inline void AtomicStoreU32(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 700
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(val));
#else
    atomicExch(addr, val);
#endif
#elif defined(SYCL_LANGUAGE_VERSION)
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*addr)
            .store(val);
#elif defined(_MSC_VER)
    static_assert(sizeof(long) == sizeof(uint32_t),
                  "Expected long to be 32 bits.");
    _InterlockedExchange(reinterpret_cast<long volatile*>(addr),
                         static_cast<long>(val));
#else
    __atomic_store_n(addr, val, __ATOMIC_RELAXED);
#endif
}

OPEN3D_HOST_DEVICE inline void AtomicSetFlagI32(int32_t* addr) {
    uint32_t* uaddr = reinterpret_cast<uint32_t*>(addr);
    if (AtomicLoadU32(uaddr) == 0u) {
        AtomicStoreU32(uaddr, 1u);
    }
}

OPEN3D_HOST_DEVICE inline uint32_t AtomicFetchMinU32(uint32_t* addr,
                                                   uint32_t val) {
#if defined(__CUDA_ARCH__)
    return atomicMin(addr, val);
#elif defined(SYCL_LANGUAGE_VERSION)
    return sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(*addr)
            .fetch_min(val);
#elif defined(_MSC_VER)
    static_assert(sizeof(long) == sizeof(uint32_t),
                  "Expected long to be 32 bits.");
    long prev = _InterlockedOr(reinterpret_cast<long volatile*>(addr), 0L);
    while (val < static_cast<uint32_t>(prev)) {
        long cur = _InterlockedCompareExchange(
                reinterpret_cast<long volatile*>(addr),
                static_cast<long>(val), prev);
        if (cur == prev) {
            return static_cast<uint32_t>(prev);
        }
        prev = cur;
    }
    return static_cast<uint32_t>(prev);
#else
    uint32_t prev = __atomic_load_n(addr, __ATOMIC_RELAXED);
    while (val < prev &&
           !__atomic_compare_exchange_n(addr, &prev, val, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return prev;
#endif
}

OPEN3D_HOST_DEVICE inline uint64_t AtomicFetchMinU64(uint64_t* addr,
                                                   uint64_t val) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint64_t>(
            atomicMin(reinterpret_cast<unsigned long long*>(addr),
                      static_cast<unsigned long long>(val)));
#elif defined(SYCL_LANGUAGE_VERSION)
    return sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(*addr)
            .fetch_min(val);
#elif defined(_MSC_VER)
    __int64 prev = _InterlockedCompareExchange64(
            reinterpret_cast<__int64 volatile*>(addr), 0LL, 0LL);
    while (val < static_cast<uint64_t>(prev)) {
        __int64 cur = _InterlockedCompareExchange64(
                reinterpret_cast<__int64 volatile*>(addr),
                static_cast<__int64>(val), prev);
        if (cur == prev) {
            return static_cast<uint64_t>(prev);
        }
        prev = cur;
    }
    return static_cast<uint64_t>(prev);
#else
    uint64_t prev = __atomic_load_n(addr, __ATOMIC_RELAXED);
    while (val < prev &&
           !__atomic_compare_exchange_n(addr, &prev, val, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
    return prev;
#endif
}

OPEN3D_HOST_DEVICE inline uint32_t AtomicCASU32(uint32_t* addr,
                                                uint32_t expected,
                                                uint32_t desired) {
#if defined(__CUDA_ARCH__)
    return atomicCAS(addr, expected, desired);
#elif defined(SYCL_LANGUAGE_VERSION)
    uint32_t exp = expected;
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*addr)
            .compare_exchange_strong(exp, desired);
    return exp;
#elif defined(_MSC_VER)
    static_assert(sizeof(long) == sizeof(uint32_t),
                  "Expected long to be 32 bits.");
    return static_cast<uint32_t>(_InterlockedCompareExchange(
            reinterpret_cast<long volatile*>(addr),
            static_cast<long>(desired), static_cast<long>(expected)));
#else
    uint32_t exp = expected;
    __atomic_compare_exchange_n(addr, &exp, desired, false, __ATOMIC_RELAXED,
                                __ATOMIC_RELAXED);
    return exp;
#endif
}

OPEN3D_HOST_DEVICE inline int32_t AtomicFetchAddI32(int32_t* addr,
                                                  int32_t val) {
#if defined(__CUDA_ARCH__)
    return atomicAdd(addr, val);
#elif defined(SYCL_LANGUAGE_VERSION)
    return sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(*addr)
            .fetch_add(val);
#elif defined(_MSC_VER)
    static_assert(sizeof(long) == sizeof(int32_t),
                  "Expected long to be 32 bits.");
    return static_cast<int32_t>(_InterlockedExchangeAdd(
            reinterpret_cast<long volatile*>(addr), static_cast<long>(val)));
#else
    return __atomic_fetch_add(addr, val, __ATOMIC_RELAXED);
#endif
}

OPEN3D_HOST_DEVICE inline void AtomicFetchAddF64(double* addr, double val) {
#if defined(__CUDA_ARCH__)
    atomicAdd(addr, val);
#elif defined(SYCL_LANGUAGE_VERSION)
    uint64_t* uaddr = reinterpret_cast<uint64_t*>(addr);
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space>
            aref(*uaddr);
    uint64_t old_u = aref.load();
    uint64_t new_u;
    do {
        double old_v = sycl::bit_cast<double>(old_u);
        double new_v = old_v + val;
        new_u = sycl::bit_cast<uint64_t>(new_v);
    } while (!aref.compare_exchange_weak(old_u, new_u));
#elif defined(_MSC_VER)
    uint64_t* uaddr = reinterpret_cast<uint64_t*>(addr);
    __int64 old_i = _InterlockedCompareExchange64(
            reinterpret_cast<__int64 volatile*>(uaddr), 0LL, 0LL);
    for (;;) {
        double old_v;
        std::memcpy(&old_v, &old_i, sizeof(double));
        double new_v = old_v + val;
        __int64 new_i;
        std::memcpy(&new_i, &new_v, sizeof(double));
        __int64 prev = _InterlockedCompareExchange64(
                reinterpret_cast<__int64 volatile*>(uaddr), new_i, old_i);
        if (prev == old_i) {
            break;
        }
        old_i = prev;
    }
#else
    uint64_t* uaddr = reinterpret_cast<uint64_t*>(addr);
    uint64_t old_u = __atomic_load_n(uaddr, __ATOMIC_RELAXED);
    uint64_t new_u;
    do {
        double old_v;
        std::memcpy(&old_v, &old_u, sizeof(double));
        double new_v = old_v + val;
        std::memcpy(&new_u, &new_v, sizeof(double));
    } while (!__atomic_compare_exchange_n(
            uaddr, &old_u, new_u, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
#endif
}

OPEN3D_HOST_DEVICE inline uint32_t FloatToOrderedU32(float f) {
#if defined(__CUDA_ARCH__)
    uint32_t bits = static_cast<uint32_t>(__float_as_uint(f));
#elif defined(SYCL_LANGUAGE_VERSION)
    uint32_t bits = sycl::bit_cast<uint32_t>(f);
#else
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(float));
#endif
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

OPEN3D_HOST_DEVICE inline float OrderedU32ToFloat(uint32_t u) {
    uint32_t mask = (u & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    uint32_t bits = u ^ mask;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#elif defined(SYCL_LANGUAGE_VERSION)
    return sycl::bit_cast<float>(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

OPEN3D_HOST_DEVICE inline uint64_t SplitMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

OPEN3D_HOST_DEVICE inline uint64_t HashSortedTriple(int32_t a,
                                                    int32_t b,
                                                    int32_t c) {
    uint64_t h = SplitMix64(static_cast<uint64_t>(static_cast<uint32_t>(a)));
    h = SplitMix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(b)));
    h = SplitMix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(c)));
    return h & 0x7FFFFFFFFFFFFFFFULL;
}

inline void SortPairsUint64Int32(const core::Device& device,
                                 uint64_t* keys,
                                 int32_t* vals,
                                 int64_t n) {
    if (n <= 1) return;
#if defined(__CUDACC__)
    core::CUDAScopedDevice scoped_device(device);
    core::Tensor keys_out({n}, core::UInt64, device);
    core::Tensor vals_out({n}, core::Int32, device);
    uint64_t* keys_out_ptr = keys_out.GetDataPtr<uint64_t>();
    int32_t* vals_out_ptr = vals_out.GetDataPtr<int32_t>();
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, keys, keys_out_ptr,
                                    vals, vals_out_ptr, n, 0, 64,
                                    core::cuda::GetStream());
    core::Tensor temp({static_cast<int64_t>(temp_bytes)}, core::UInt8, device);
    cub::DeviceRadixSort::SortPairs(temp.GetDataPtr(), temp_bytes, keys,
                                    keys_out_ptr, vals, vals_out_ptr, n, 0, 64,
                                    core::cuda::GetStream());
    core::ParallelFor(device, n, [=] OPEN3D_DEVICE(int64_t i) {
        keys[i] = keys_out_ptr[i];
        vals[i] = vals_out_ptr[i];
    });
#elif defined(SYCL_LANGUAGE_VERSION)
    sycl::queue queue = core::sy::GetQueue(device);
    queue.ext_oneapi_submit_barrier();
    auto policy = oneapi::dpl::execution::make_device_policy(queue);
    oneapi::dpl::sort_by_key(policy, keys, keys + n, vals,
                             [](uint64_t a, uint64_t b) { return a < b; });
    queue.wait_and_throw();
#else
    std::vector<std::pair<uint64_t, int32_t>> pairs(static_cast<size_t>(n));
    core::ParallelFor(device, n, [&](int64_t i) {
        pairs[static_cast<size_t>(i)] = {keys[i], vals[i]};
    });
    tbb::parallel_sort(pairs.begin(), pairs.end(),
                       [](const std::pair<uint64_t, int32_t>& a,
                          const std::pair<uint64_t, int32_t>& b) {
                           return a.first < b.first ||
                                  (a.first == b.first && a.second < b.second);
                       });
    core::ParallelFor(device, n, [&](int64_t i) {
        keys[i] = pairs[static_cast<size_t>(i)].first;
        vals[i] = pairs[static_cast<size_t>(i)].second;
    });
#endif
}

inline int64_t ExclusiveScanInt32(const core::Device& device,
                                  const int32_t* in,
                                  int32_t* out,
                                  int64_t n) {
    if (n <= 0) return 0;
#if defined(__CUDACC__)
    core::CUDAScopedDevice scoped_device(device);
    size_t temp_bytes = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, in, out, n,
                                  core::cuda::GetStream());
    core::Tensor temp({static_cast<int64_t>(temp_bytes)}, core::UInt8, device);
    cub::DeviceScan::ExclusiveSum(temp.GetDataPtr(), temp_bytes, in, out, n,
                                  core::cuda::GetStream());
    int32_t last_in = 0, last_out = 0;
    cudaMemcpyAsync(&last_in, in + n - 1, sizeof(int32_t),
                    cudaMemcpyDeviceToHost, core::cuda::GetStream());
    cudaMemcpyAsync(&last_out, out + n - 1, sizeof(int32_t),
                    cudaMemcpyDeviceToHost, core::cuda::GetStream());
    cudaStreamSynchronize(core::cuda::GetStream());
    return static_cast<int64_t>(last_in) + static_cast<int64_t>(last_out);
#elif defined(SYCL_LANGUAGE_VERSION)
    sycl::queue queue = core::sy::GetQueue(device);
    queue.ext_oneapi_submit_barrier();
    auto policy = oneapi::dpl::execution::make_device_policy(queue);
    oneapi::dpl::exclusive_scan(policy, in, in + n, out, int32_t(0));
    queue.wait_and_throw();
    int32_t last_in = 0, last_out = 0;
    queue.memcpy(&last_in, in + n - 1, sizeof(int32_t));
    queue.memcpy(&last_out, out + n - 1, sizeof(int32_t));
    queue.wait_and_throw();
    return static_cast<int64_t>(last_in) + static_cast<int64_t>(last_out);
#else
    constexpr int64_t kChunk = 4096;
    const int64_t num_chunks = (n + kChunk - 1) / kChunk;
    std::vector<int64_t> chunk_sums(static_cast<size_t>(num_chunks), 0);
    core::ParallelFor(device, num_chunks, [&](int64_t c) {
        const int64_t b = c * kChunk;
        const int64_t e = DevMin(b + kChunk, n);
        int64_t s = 0;
        for (int64_t i = b; i < e; ++i) {
            s += in[i];
        }
        chunk_sums[static_cast<size_t>(c)] = s;
    });
    int64_t total = 0;
    for (int64_t c = 0; c < num_chunks; ++c) {
        int64_t s = chunk_sums[static_cast<size_t>(c)];
        chunk_sums[static_cast<size_t>(c)] = total;
        total += s;
    }
    core::ParallelFor(device, num_chunks, [&](int64_t c) {
        const int64_t b = c * kChunk;
        const int64_t e = DevMin(b + kChunk, n);
        int32_t acc = static_cast<int32_t>(chunk_sums[static_cast<size_t>(c)]);
        for (int64_t i = b; i < e; ++i) {
            int32_t v = in[i];
            out[i] = acc;
            acc += v;
        }
    });
    return total;
#endif
}

struct EdgeCSR {
    int64_t num_edges = 0;
    core::Tensor edge_endpoints;       // {E, 2} Int32
    core::Tensor edge2corner_offsets;  // {E + 1} Int32
    core::Tensor edge2corner_val;      // {3F} Int32
    core::Tensor corner2edge;          // {3F} Int32
};

inline EdgeCSR BuildEdgeCSR(const core::Device& device,
                            const int32_t* tris_ptr,
                            int64_t num_tris) {
    EdgeCSR csr;
    if (num_tris <= 0) {
        csr.edge_endpoints = core::Tensor({0, 2}, core::Int32, device);
        csr.edge2corner_offsets = core::Tensor::Zeros({1}, core::Int32, device);
        csr.edge2corner_val = core::Tensor({0}, core::Int32, device);
        csr.corner2edge = core::Tensor({0}, core::Int32, device);
        return csr;
    }
    const int64_t num_corners = 3 * num_tris;
    core::Tensor keys({num_corners}, core::UInt64, device);
    core::Tensor vals({num_corners}, core::Int32, device);
    uint64_t* keys_ptr = keys.GetDataPtr<uint64_t>();
    int32_t* vals_ptr = vals.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        const int64_t f = c / 3;
        const int64_t k = c % 3;
        const int32_t u = tris_ptr[3 * f + k];
        const int32_t v = tris_ptr[3 * f + ((k + 1) % 3)];
        const uint32_t lo = static_cast<uint32_t>(u < v ? u : v);
        const uint32_t hi = static_cast<uint32_t>(u < v ? v : u);
        keys_ptr[c] = (static_cast<uint64_t>(lo) << 32) | hi;
        vals_ptr[c] = static_cast<int32_t>(c);
    });

    SortPairsUint64Int32(device, keys_ptr, vals_ptr, num_corners);

    core::Tensor is_new({num_corners}, core::Int32, device);
    core::Tensor sorted_eid({num_corners}, core::Int32, device);
    int32_t* is_new_ptr = is_new.GetDataPtr<int32_t>();
    int32_t* sorted_eid_ptr = sorted_eid.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        is_new_ptr[c] = (c > 0 && keys_ptr[c] != keys_ptr[c - 1]) ? 1 : 0;
    });

    const int64_t num_edges =
            ExclusiveScanInt32(device, is_new_ptr, sorted_eid_ptr, num_corners) +
            1;
    csr.num_edges = num_edges;
    csr.edge_endpoints = core::Tensor({num_edges, 2}, core::Int32, device);
    csr.edge2corner_offsets = core::Tensor({num_edges + 1}, core::Int32, device);
    csr.corner2edge = core::Tensor({num_corners}, core::Int32, device);
    csr.edge2corner_val = vals;

    int32_t* ep_ptr = csr.edge_endpoints.GetDataPtr<int32_t>();
    int32_t* off_ptr = csr.edge2corner_offsets.GetDataPtr<int32_t>();
    int32_t* c2e_ptr = csr.corner2edge.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        const int32_t eid = sorted_eid_ptr[c] + is_new_ptr[c];
        c2e_ptr[vals_ptr[c]] = eid;
        if (c == 0 || keys_ptr[c] != keys_ptr[c - 1]) {
            off_ptr[eid] = static_cast<int32_t>(c);
            const uint64_t key = keys_ptr[c];
            ep_ptr[2 * eid] = static_cast<int32_t>(key >> 32);
            ep_ptr[2 * eid + 1] = static_cast<int32_t>(key & 0xFFFFFFFFULL);
        }
        if (c == num_corners - 1) {
            off_ptr[num_edges] = static_cast<int32_t>(num_corners);
        }
    });

    return csr;
}

template <bool HAS_PARITY>
OPEN3D_HOST_DEVICE inline void FindRootAndParity(const uint32_t* state,
                                                 uint32_t x,
                                                 uint32_t& root_out,
                                                 uint32_t& parity_out) {
    uint32_t p = 0;
    uint32_t cur = x;
    while (true) {
        uint32_t s = AtomicLoadU32(&state[cur]);
        uint32_t par = s >> 1;
        if constexpr (HAS_PARITY) {
            p ^= (s & 1u);
        }
        if (par == cur) {
            root_out = cur;
            parity_out = p;
            return;
        }
        cur = par;
    }
}

template <bool HAS_PARITY>
inline void SolveSignedUnionFind(const core::Device& device,
                                 uint32_t* state_ptr,
                                 int64_t num_nodes,
                                 const int32_t* edge_u,
                                 const int32_t* edge_v,
                                 const uint8_t* edge_rel_parity,
                                 int64_t num_edges) {
    if (num_nodes <= 0) return;
    core::ParallelFor(device, num_nodes, [=] OPEN3D_DEVICE(int64_t i) {
        state_ptr[i] = static_cast<uint32_t>(i) << 1;
    });
    if (num_edges <= 0) return;

    core::Tensor changed_t({1}, core::Int32, device);
    int32_t* changed_ptr = changed_t.GetDataPtr<int32_t>();

    for (int iter = 0; iter < 64; ++iter) {
        changed_t.Fill(0);
        core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t e) {
            const int32_t u = edge_u[e];
            const int32_t v = edge_v[e];
            if (u < 0 || v < 0) return;
            uint32_t ru, pu, rv, pv;
            FindRootAndParity<HAS_PARITY>(state_ptr, static_cast<uint32_t>(u),
                                          ru, pu);
            FindRootAndParity<HAS_PARITY>(state_ptr, static_cast<uint32_t>(v),
                                          rv, pv);
            if (ru != rv) {
                if (ru > rv) {
                    uint32_t tr = ru;
                    ru = rv;
                    rv = tr;
                    uint32_t tp = pu;
                    pu = pv;
                    pv = tp;
                }
                const uint32_t rel =
                        HAS_PARITY && edge_rel_parity
                                ? static_cast<uint32_t>(edge_rel_parity[e] & 1u)
                                : 0u;
                const uint32_t new_par = HAS_PARITY ? ((pu ^ pv ^ rel) & 1u) : 0u;
                const uint32_t target = (ru << 1) | new_par;
                bool did_change = false;
                if constexpr (!HAS_PARITY) {
                    const uint32_t prev =
                            AtomicFetchMinU32(&state_ptr[rv], target);
                    did_change = (target < prev);
                } else {
                    const uint32_t expected = rv << 1;
                    did_change = (AtomicCASU32(&state_ptr[rv], expected,
                                               target) == expected);
                }
                if (did_change) {
                    AtomicSetFlagI32(changed_ptr);
                }
            }
        });

        core::ParallelFor(device, num_nodes, [=] OPEN3D_DEVICE(int64_t i) {
            uint32_t r, p;
            FindRootAndParity<HAS_PARITY>(state_ptr, static_cast<uint32_t>(i),
                                          r, p);
            AtomicStoreU32(&state_ptr[i],
                           (r << 1) | (HAS_PARITY ? (p & 1u) : 0u));
        });

        if (changed_t.Item<int32_t>() == 0) {
            break;
        }
    }
}

inline void CompactVerticesImpl(core::Tensor& vertices,
                                core::Tensor& triangles,
                                core::Tensor& gather_indices) {
    const core::Device device = vertices.GetDevice();
    const int64_t num_verts = vertices.GetLength();
    const int64_t num_tris = triangles.GetLength();
    if (num_verts == 0) {
        gather_indices = core::Tensor({0}, core::Int64, device);
        return;
    }
    if (num_tris == 0) {
        vertices = core::Tensor({0, 3}, vertices.GetDtype(), device);
        gather_indices = core::Tensor({0}, core::Int64, device);
        return;
    }

    const core::Dtype tri_dtype = triangles.GetDtype();
    core::Tensor tris_i32 = triangles.To(core::Int32).Contiguous();
    int32_t* tris_ptr = tris_i32.GetDataPtr<int32_t>();

    core::Tensor used = core::Tensor::Zeros({num_verts}, core::Int32, device);
    int32_t* used_ptr = used.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_tris * 3, [=] OPEN3D_DEVICE(int64_t c) {
        const int32_t v = tris_ptr[c];
        if (v >= 0 && v < num_verts) {
            used_ptr[v] = 1;
        }
    });

    core::Tensor new_vid({num_verts}, core::Int32, device);
    int32_t* new_vid_ptr = new_vid.GetDataPtr<int32_t>();
    const int64_t num_kept =
            ExclusiveScanInt32(device, used_ptr, new_vid_ptr, num_verts);

    gather_indices = core::Tensor({num_kept}, core::Int64, device);
    int64_t* gather_ptr = gather_indices.GetDataPtr<int64_t>();
    core::ParallelFor(device, num_verts, [=] OPEN3D_DEVICE(int64_t v) {
        if (used_ptr[v] != 0) {
            gather_ptr[new_vid_ptr[v]] = v;
        }
    });

    core::ParallelFor(device, num_tris * 3, [=] OPEN3D_DEVICE(int64_t c) {
        const int32_t v = tris_ptr[c];
        if (v >= 0 && v < num_verts) {
            tris_ptr[c] = new_vid_ptr[v];
        }
    });

    vertices = vertices.IndexGet({gather_indices});
    triangles = (tri_dtype == core::Int32) ? tris_i32 : tris_i32.To(tri_dtype);
}

inline void RemoveDuplicatedTrianglesImpl(const core::Tensor& vertices,
                                          const core::Tensor& triangles,
                                          double area_eps,
                                          core::Tensor& keep_indices) {
    const core::Device device = triangles.GetDevice();
    const int64_t num_tris = triangles.GetLength();
    if (num_tris == 0) {
        keep_indices = core::Tensor({0}, core::Int64, device);
        return;
    }

    core::Tensor tris_i32 = triangles.To(core::Int32).Contiguous();
    core::Tensor verts_f64 = vertices.To(core::Float64).Contiguous();
    const int32_t* tris_ptr = tris_i32.GetDataPtr<int32_t>();
    const double* verts_ptr = verts_f64.GetDataPtr<double>();

    core::Tensor keys({num_tris}, core::UInt64, device);
    core::Tensor vals({num_tris}, core::Int32, device);
    core::Tensor sorted_tri({num_tris, 3}, core::Int32, device);
    uint64_t* keys_ptr = keys.GetDataPtr<uint64_t>();
    int32_t* vals_ptr = vals.GetDataPtr<int32_t>();
    int32_t* st_ptr = sorted_tri.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        int32_t a = tris_ptr[3 * f];
        int32_t b = tris_ptr[3 * f + 1];
        int32_t c = tris_ptr[3 * f + 2];
        bool bad = (a == b || b == c || a == c);
        if (!bad) {
            const double* p0 = verts_ptr + 3 * a;
            const double* p1 = verts_ptr + 3 * b;
            const double* p2 = verts_ptr + 3 * c;
            const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1],
                         e1z = p1[2] - p0[2];
            const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1],
                         e2z = p2[2] - p0[2];
            const double cx = e1y * e2z - e1z * e2y;
            const double cy = e1z * e2x - e1x * e2z;
            const double cz = e1x * e2y - e1y * e2x;
            const double area = 0.5 * DevSqrt(cx * cx + cy * cy + cz * cz);
            if (area <= area_eps) {
                bad = true;
            }
        }
        int32_t s0 = a, s1 = b, s2 = c;
        if (s0 > s1) {
            int32_t t = s0;
            s0 = s1;
            s1 = t;
        }
        if (s1 > s2) {
            int32_t t = s1;
            s1 = s2;
            s2 = t;
        }
        if (s0 > s1) {
            int32_t t = s0;
            s0 = s1;
            s1 = t;
        }
        st_ptr[3 * f] = s0;
        st_ptr[3 * f + 1] = s1;
        st_ptr[3 * f + 2] = s2;
        keys_ptr[f] = bad ? 0xFFFFFFFFFFFFFFFFULL : HashSortedTriple(s0, s1, s2);
        vals_ptr[f] = static_cast<int32_t>(f);
    });

    SortPairsUint64Int32(device, keys_ptr, vals_ptr, num_tris);

    core::Tensor keep_flag = core::Tensor::Zeros({num_tris}, core::Int32, device);
    int32_t* keep_flag_ptr = keep_flag.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t i) {
        const uint64_t h = keys_ptr[i];
        if (h == 0xFFFFFFFFFFFFFFFFULL) return;
        const int32_t fi = vals_ptr[i];
        const int32_t a0 = st_ptr[3 * fi];
        const int32_t a1 = st_ptr[3 * fi + 1];
        const int32_t a2 = st_ptr[3 * fi + 2];

        // Scan equal-hash run to keep the smallest original face index.
        int64_t j = i - 1;
        while (j >= 0 && keys_ptr[j] == h) {
            const int32_t fj = vals_ptr[j];
            if (fj < fi && st_ptr[3 * fj] == a0 && st_ptr[3 * fj + 1] == a1 &&
                st_ptr[3 * fj + 2] == a2) {
                return;
            }
            --j;
        }
        j = i + 1;
        while (j < num_tris && keys_ptr[j] == h) {
            const int32_t fj = vals_ptr[j];
            if (fj < fi && st_ptr[3 * fj] == a0 && st_ptr[3 * fj + 1] == a1 &&
                st_ptr[3 * fj + 2] == a2) {
                return;
            }
            ++j;
        }
        keep_flag_ptr[fi] = 1;
    });

    core::Tensor offsets({num_tris}, core::Int32, device);
    int32_t* off_ptr = offsets.GetDataPtr<int32_t>();
    const int64_t num_kept =
            ExclusiveScanInt32(device, keep_flag_ptr, off_ptr, num_tris);

    keep_indices = core::Tensor({num_kept}, core::Int64, device);
    int64_t* keep_ptr = keep_indices.GetDataPtr<int64_t>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        if (keep_flag_ptr[f] != 0) {
            keep_ptr[off_ptr[f]] = f;
        }
    });
}

inline void RepairNonManifoldEdgesImpl(const core::Tensor& triangles,
                                       core::Tensor& new_triangles,
                                       core::Tensor& vertex_gather_indices) {
    const core::Device device = triangles.GetDevice();
    const core::Dtype tri_dtype = triangles.GetDtype();
    const int64_t num_tris = triangles.GetLength();
    if (num_tris == 0) {
        new_triangles = triangles.Clone();
        vertex_gather_indices = core::Tensor({0}, core::Int64, device);
        return;
    }

    core::Tensor tris_i32 = triangles.To(core::Int32).Contiguous();
    const int32_t* tris_ptr = tris_i32.GetDataPtr<int32_t>();
    EdgeCSR csr = BuildEdgeCSR(device, tris_ptr, num_tris);

    const int64_t num_edges = csr.num_edges;
    const int32_t* off_ptr = csr.edge2corner_offsets.GetDataPtr<int32_t>();
    const int32_t* val_ptr = csr.edge2corner_val.GetDataPtr<int32_t>();

    // Up to 2 union pairs per manifold edge (count == 2).
    core::Tensor uf_u({2 * num_edges}, core::Int32, device);
    core::Tensor uf_v({2 * num_edges}, core::Int32, device);
    int32_t* uf_u_ptr = uf_u.GetDataPtr<int32_t>();
    int32_t* uf_v_ptr = uf_v.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
        const int32_t s = off_ptr[eid];
        const int32_t e = off_ptr[eid + 1];
        if (e - s != 2) {
            uf_u_ptr[2 * eid] = -1;
            uf_v_ptr[2 * eid] = -1;
            uf_u_ptr[2 * eid + 1] = -1;
            uf_v_ptr[2 * eid + 1] = -1;
            return;
        }
        const int32_t c0 = val_ptr[s];
        const int32_t c1 = val_ptr[s + 1];
        const int32_t f0 = c0 / 3, k0 = c0 % 3;
        const int32_t f1 = c1 / 3, k1 = c1 % 3;
        const int32_t n0 = 3 * f0 + ((k0 + 1) % 3);
        const int32_t n1 = 3 * f1 + ((k1 + 1) % 3);
        const int32_t u0 = tris_ptr[c0];
        const int32_t u1 = tris_ptr[c1];
        if (u0 == u1) {
            uf_u_ptr[2 * eid] = c0;
            uf_v_ptr[2 * eid] = c1;
            uf_u_ptr[2 * eid + 1] = n0;
            uf_v_ptr[2 * eid + 1] = n1;
        } else {
            uf_u_ptr[2 * eid] = c0;
            uf_v_ptr[2 * eid] = n1;
            uf_u_ptr[2 * eid + 1] = n0;
            uf_v_ptr[2 * eid + 1] = c1;
        }
    });

    const int64_t num_corners = 3 * num_tris;
    core::Tensor uf_state({num_corners}, core::UInt32, device);
    uint32_t* state_ptr = uf_state.GetDataPtr<uint32_t>();
    SolveSignedUnionFind<false>(device, state_ptr, num_corners, uf_u_ptr,
                                uf_v_ptr, nullptr, 2 * num_edges);

    core::Tensor is_root({num_corners}, core::Int32, device);
    int32_t* is_root_ptr = is_root.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        is_root_ptr[c] = ((state_ptr[c] >> 1) == static_cast<uint32_t>(c)) ? 1 : 0;
    });

    core::Tensor root_vid({num_corners}, core::Int32, device);
    int32_t* root_vid_ptr = root_vid.GetDataPtr<int32_t>();
    const int64_t num_new_verts =
            ExclusiveScanInt32(device, is_root_ptr, root_vid_ptr, num_corners);

    vertex_gather_indices = core::Tensor({num_new_verts}, core::Int64, device);
    int64_t* gather_ptr = vertex_gather_indices.GetDataPtr<int64_t>();
    core::Tensor new_tris_i32({num_tris, 3}, core::Int32, device);
    int32_t* new_tris_ptr = new_tris_i32.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        const uint32_t r = state_ptr[c] >> 1;
        const int32_t vid = root_vid_ptr[r];
        new_tris_ptr[c] = vid;
        if (is_root_ptr[c] != 0) {
            gather_ptr[vid] = static_cast<int64_t>(tris_ptr[c]);
        }
    });

    new_triangles = (tri_dtype == core::Int32) ? new_tris_i32
                                               : new_tris_i32.To(tri_dtype);
}

inline void RemoveSmallConnectedComponentsImpl(const core::Tensor& vertices,
                                               const core::Tensor& triangles,
                                               double min_area,
                                               int64_t min_faces,
                                               core::Tensor& keep_indices) {
    const core::Device device = triangles.GetDevice();
    const int64_t num_tris = triangles.GetLength();
    if (num_tris == 0) {
        keep_indices = core::Tensor({0}, core::Int64, device);
        return;
    }

    core::Tensor tris_i32 = triangles.To(core::Int32).Contiguous();
    core::Tensor verts_f64 = vertices.To(core::Float64).Contiguous();
    const int32_t* tris_ptr = tris_i32.GetDataPtr<int32_t>();
    const double* verts_ptr = verts_f64.GetDataPtr<double>();

    EdgeCSR csr = BuildEdgeCSR(device, tris_ptr, num_tris);
    const int64_t num_corners = 3 * num_tris;
    const int32_t* off_ptr = csr.edge2corner_offsets.GetDataPtr<int32_t>();
    const int32_t* val_ptr = csr.edge2corner_val.GetDataPtr<int32_t>();
    const int32_t* c2e_ptr = csr.corner2edge.GetDataPtr<int32_t>();

    // For each corner c, union its face with the first corner's face on its edge.
    core::Tensor uf_u({num_corners}, core::Int32, device);
    core::Tensor uf_v({num_corners}, core::Int32, device);
    int32_t* uf_u_ptr = uf_u.GetDataPtr<int32_t>();
    int32_t* uf_v_ptr = uf_v.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        const int32_t eid = c2e_ptr[c];
        const int32_t c0 = val_ptr[off_ptr[eid]];
        const int32_t f0 = c0 / 3;
        const int32_t f1 = static_cast<int32_t>(c / 3);
        if (f0 != f1) {
            uf_u_ptr[c] = f0;
            uf_v_ptr[c] = f1;
        } else {
            uf_u_ptr[c] = -1;
            uf_v_ptr[c] = -1;
        }
    });

    core::Tensor uf_state({num_tris}, core::UInt32, device);
    uint32_t* state_ptr = uf_state.GetDataPtr<uint32_t>();
    SolveSignedUnionFind<false>(device, state_ptr, num_tris, uf_u_ptr, uf_v_ptr,
                                nullptr, num_corners);

    core::Tensor is_root({num_tris}, core::Int32, device);
    int32_t* is_root_ptr = is_root.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        is_root_ptr[f] = ((state_ptr[f] >> 1) == static_cast<uint32_t>(f)) ? 1 : 0;
    });

    core::Tensor root_cid({num_tris}, core::Int32, device);
    int32_t* root_cid_ptr = root_cid.GetDataPtr<int32_t>();
    const int64_t num_comps =
            ExclusiveScanInt32(device, is_root_ptr, root_cid_ptr, num_tris);

    core::Tensor comp_area = core::Tensor::Zeros({num_comps}, core::Float64, device);
    core::Tensor comp_faces = core::Tensor::Zeros({num_comps}, core::Int32, device);
    double* ca_ptr = comp_area.GetDataPtr<double>();
    int32_t* cf_ptr = comp_faces.GetDataPtr<int32_t>();

    constexpr int64_t kChunk = 256;
    const int64_t num_chunks = (num_tris + kChunk - 1) / kChunk;
    core::ParallelFor(device, num_chunks, [=] OPEN3D_DEVICE(int64_t ch) {
        const int64_t begin = ch * kChunk;
        const int64_t end = DevMin(begin + kChunk, num_tris);
        int32_t cur_cid = -1;
        double acc_area = 0.0;
        int32_t acc_faces = 0;
        for (int64_t f = begin; f < end; ++f) {
            const int32_t cid = root_cid_ptr[state_ptr[f] >> 1];
            const int32_t a = tris_ptr[3 * f];
            const int32_t b = tris_ptr[3 * f + 1];
            const int32_t c = tris_ptr[3 * f + 2];
            const double* p0 = verts_ptr + 3 * a;
            const double* p1 = verts_ptr + 3 * b;
            const double* p2 = verts_ptr + 3 * c;
            const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1],
                         e1z = p1[2] - p0[2];
            const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1],
                         e2z = p2[2] - p0[2];
            const double cx = e1y * e2z - e1z * e2y;
            const double cy = e1z * e2x - e1x * e2z;
            const double cz = e1x * e2y - e1y * e2x;
            const double area = 0.5 * DevSqrt(cx * cx + cy * cy + cz * cz);
            if (cid == cur_cid) {
                acc_area += area;
                acc_faces += 1;
            } else {
                if (cur_cid >= 0) {
                    AtomicFetchAddF64(&ca_ptr[cur_cid], acc_area);
                    AtomicFetchAddI32(&cf_ptr[cur_cid], acc_faces);
                }
                cur_cid = cid;
                acc_area = area;
                acc_faces = 1;
            }
        }
        if (cur_cid >= 0) {
            AtomicFetchAddF64(&ca_ptr[cur_cid], acc_area);
            AtomicFetchAddI32(&cf_ptr[cur_cid], acc_faces);
        }
    });

    core::Tensor any_kept = core::Tensor::Zeros({1}, core::Int32, device);
    int32_t* any_ptr = any_kept.GetDataPtr<int32_t>();
    core::Tensor keep_comp = core::Tensor::Zeros({num_comps}, core::Int32, device);
    int32_t* kc_ptr = keep_comp.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_comps, [=] OPEN3D_DEVICE(int64_t cid) {
        if (ca_ptr[cid] >= min_area &&
            static_cast<int64_t>(cf_ptr[cid]) >= min_faces) {
            kc_ptr[cid] = 1;
            AtomicSetFlagI32(any_ptr);
        }
    });

    if (any_kept.Item<int32_t>() == 0 && num_comps > 0) {
        core::Tensor ca_cpu = comp_area.To(core::Device()).Contiguous();
        const double* ca_host = ca_cpu.GetDataPtr<double>();
        int64_t best_cid = 0;
        for (int64_t c = 1; c < num_comps; ++c) {
            if (ca_host[c] > ca_host[best_cid]) {
                best_cid = c;
            }
        }
        keep_comp.Slice(0, best_cid, best_cid + 1).Fill(1);
    }

    core::Tensor keep_flag({num_tris}, core::Int32, device);
    int32_t* kf_ptr = keep_flag.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        const int32_t cid = root_cid_ptr[state_ptr[f] >> 1];
        kf_ptr[f] = kc_ptr[cid];
    });

    core::Tensor offsets({num_tris}, core::Int32, device);
    int32_t* off_out_ptr = offsets.GetDataPtr<int32_t>();
    const int64_t num_kept =
            ExclusiveScanInt32(device, kf_ptr, off_out_ptr, num_tris);

    keep_indices = core::Tensor({num_kept}, core::Int64, device);
    int64_t* keep_ptr = keep_indices.GetDataPtr<int64_t>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        if (kf_ptr[f] != 0) {
            keep_ptr[off_out_ptr[f]] = f;
        }
    });
}

inline void OrientTrianglesImpl(const core::Tensor& vertices,
                                core::Tensor& triangles,
                                const core::Tensor& ref_face_normals) {
    const core::Device device = triangles.GetDevice();
    const core::Dtype tri_dtype = triangles.GetDtype();
    const int64_t num_tris = triangles.GetLength();
    if (num_tris == 0) return;

    core::Tensor tris_i32 = triangles.To(core::Int32).Contiguous();
    core::Tensor verts_f64 = vertices.To(core::Float64).Contiguous();
    int32_t* tris_ptr = tris_i32.GetDataPtr<int32_t>();
    const double* verts_ptr = verts_f64.GetDataPtr<double>();

    const bool has_ref = ref_face_normals.NumElements() > 0;
    if (has_ref) {
        if (ref_face_normals.GetDevice() != device) {
            utility::LogError(
                    "OrientTriangles: ref_face_normals device ({}) does not "
                    "match mesh device ({}).",
                    ref_face_normals.GetDevice().ToString(), device.ToString());
        }
        if (ref_face_normals.GetShape() != core::SizeVector{num_tris, 3}) {
            utility::LogError(
                    "OrientTriangles: ref_face_normals must have shape {{{}, "
                    "3}}, got {}.",
                    num_tris, ref_face_normals.GetShape().ToString());
        }
    }
    core::Tensor ref_f64 =
            has_ref ? ref_face_normals.To(core::Float64).Contiguous()
                    : core::Tensor({0}, core::Float64, device);
    const double* ref_ptr = has_ref ? ref_f64.GetDataPtr<double>() : nullptr;

    EdgeCSR csr = BuildEdgeCSR(device, tris_ptr, num_tris);
    const int64_t num_edges = csr.num_edges;
    const int32_t* off_ptr = csr.edge2corner_offsets.GetDataPtr<int32_t>();
    const int32_t* val_ptr = csr.edge2corner_val.GetDataPtr<int32_t>();

    core::Tensor uf_u({num_edges}, core::Int32, device);
    core::Tensor uf_v({num_edges}, core::Int32, device);
    core::Tensor uf_rel({num_edges}, core::UInt8, device);
    int32_t* uf_u_ptr = uf_u.GetDataPtr<int32_t>();
    int32_t* uf_v_ptr = uf_v.GetDataPtr<int32_t>();
    uint8_t* uf_rel_ptr = uf_rel.GetDataPtr<uint8_t>();

    core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
        const int32_t s = off_ptr[eid];
        const int32_t e = off_ptr[eid + 1];
        if (e - s != 2) {
            uf_u_ptr[eid] = -1;
            uf_v_ptr[eid] = -1;
            uf_rel_ptr[eid] = 0;
            return;
        }
        const int32_t c0 = val_ptr[s];
        const int32_t c1 = val_ptr[s + 1];
        const int32_t f0 = c0 / 3;
        const int32_t f1 = c1 / 3;
        if (f0 == f1) {
            uf_u_ptr[eid] = -1;
            uf_v_ptr[eid] = -1;
            uf_rel_ptr[eid] = 0;
            return;
        }
        uf_u_ptr[eid] = f0;
        uf_v_ptr[eid] = f1;
        uf_rel_ptr[eid] = (tris_ptr[c0] == tris_ptr[c1]) ? 1 : 0;
    });

    core::Tensor uf_state({num_tris}, core::UInt32, device);
    uint32_t* state_ptr = uf_state.GetDataPtr<uint32_t>();
    SolveSignedUnionFind<true>(device, state_ptr, num_tris, uf_u_ptr, uf_v_ptr,
                               uf_rel_ptr, num_edges);

    core::Tensor is_root({num_tris}, core::Int32, device);
    int32_t* is_root_ptr = is_root.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        is_root_ptr[f] = ((state_ptr[f] >> 1) == static_cast<uint32_t>(f)) ? 1 : 0;
    });
    core::Tensor root_cid({num_tris}, core::Int32, device);
    int32_t* root_cid_ptr = root_cid.GetDataPtr<int32_t>();
    const int64_t num_comps =
            ExclusiveScanInt32(device, is_root_ptr, root_cid_ptr, num_tris);

    core::Tensor comp_bnd = core::Tensor::Zeros({num_comps}, core::Int32, device);
    core::Tensor comp_vol = core::Tensor::Zeros({num_comps}, core::Float64, device);
    core::Tensor comp_vote =
            core::Tensor::Zeros({num_comps}, core::Float64, device);
    int32_t* cb_ptr = comp_bnd.GetDataPtr<int32_t>();
    double* cv_ptr = comp_vol.GetDataPtr<double>();
    double* cvote_ptr = comp_vote.GetDataPtr<double>();

    core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
        const int32_t s = off_ptr[eid];
        const int32_t e = off_ptr[eid + 1];
        if (e - s == 1) {
            const int32_t f0 = val_ptr[s] / 3;
            const int32_t cid = root_cid_ptr[state_ptr[f0] >> 1];
            AtomicFetchAddI32(&cb_ptr[cid], 1);
        }
    });

    double cx_mean = 0.0, cy_mean = 0.0, cz_mean = 0.0;
    if (!has_ref && vertices.GetLength() > 0) {
        core::Tensor mean_v = verts_f64.Mean({0});
        core::Tensor mean_cpu = mean_v.To(core::Device());
        const double* mp = mean_cpu.GetDataPtr<double>();
        cx_mean = mp[0];
        cy_mean = mp[1];
        cz_mean = mp[2];
    }

    constexpr int64_t kOrientChunk = 256;
    const int64_t num_orient_chunks =
            (num_tris + kOrientChunk - 1) / kOrientChunk;
    core::ParallelFor(device, num_orient_chunks, [=] OPEN3D_DEVICE(int64_t ch) {
        const int64_t begin = ch * kOrientChunk;
        const int64_t end = DevMin(begin + kOrientChunk, num_tris);
        int32_t cur_cid = -1;
        double acc_vol = 0.0;
        double acc_vote = 0.0;
        for (int64_t f = begin; f < end; ++f) {
            const uint32_t st = state_ptr[f];
            const int32_t cid = root_cid_ptr[st >> 1];
            const bool par = (st & 1u) != 0;
            const int32_t i0 = tris_ptr[3 * f];
            const int32_t i1 = tris_ptr[3 * f + (par ? 2 : 1)];
            const int32_t i2 = tris_ptr[3 * f + (par ? 1 : 2)];
            const double* p0 = verts_ptr + 3 * i0;
            const double* p1 = verts_ptr + 3 * i1;
            const double* p2 = verts_ptr + 3 * i2;

            const double c12x = p1[1] * p2[2] - p1[2] * p2[1];
            const double c12y = p1[2] * p2[0] - p1[0] * p2[2];
            const double c12z = p1[0] * p2[1] - p1[1] * p2[0];
            const double vol =
                    (p0[0] * c12x + p0[1] * c12y + p0[2] * c12z) / 6.0;

            const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1],
                         e1z = p1[2] - p0[2];
            const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1],
                         e2z = p2[2] - p0[2];
            const double nx = e1y * e2z - e1z * e2y;
            const double ny = e1z * e2x - e1x * e2z;
            const double nz = e1x * e2y - e1y * e2x;

            double vote = 0.0;
            if (has_ref) {
                const double* rn = ref_ptr + 3 * f;
                vote = nx * rn[0] + ny * rn[1] + nz * rn[2];
            } else {
                const double gx = (p0[0] + p1[0] + p2[0]) / 3.0 - cx_mean;
                const double gy = (p0[1] + p1[1] + p2[1]) / 3.0 - cy_mean;
                const double gz = (p0[2] + p1[2] + p2[2]) / 3.0 - cz_mean;
                vote = nx * gx + ny * gy + nz * gz;
            }
            if (cid == cur_cid) {
                acc_vol += vol;
                acc_vote += vote;
            } else {
                if (cur_cid >= 0) {
                    AtomicFetchAddF64(&cv_ptr[cur_cid], acc_vol);
                    AtomicFetchAddF64(&cvote_ptr[cur_cid], acc_vote);
                }
                cur_cid = cid;
                acc_vol = vol;
                acc_vote = vote;
            }
        }
        if (cur_cid >= 0) {
            AtomicFetchAddF64(&cv_ptr[cur_cid], acc_vol);
            AtomicFetchAddF64(&cvote_ptr[cur_cid], acc_vote);
        }
    });

    core::Tensor comp_flip({num_comps}, core::Int32, device);
    int32_t* cf_ptr = comp_flip.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_comps, [=] OPEN3D_DEVICE(int64_t cid) {
        if (cb_ptr[cid] == 0) {
            cf_ptr[cid] = (cv_ptr[cid] < 0.0) ? 1 : 0;
        } else {
            cf_ptr[cid] = (cvote_ptr[cid] < 0.0) ? 1 : 0;
        }
    });

    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        const uint32_t st = state_ptr[f];
        const int32_t cid = root_cid_ptr[st >> 1];
        const int32_t par = static_cast<int32_t>(st & 1u);
        if ((par ^ cf_ptr[cid]) != 0) {
            const int32_t tmp = tris_ptr[3 * f + 1];
            tris_ptr[3 * f + 1] = tris_ptr[3 * f + 2];
            tris_ptr[3 * f + 2] = tmp;
        }
    });

    triangles = (tri_dtype == core::Int32) ? tris_i32 : tris_i32.To(tri_dtype);
}

// ============================================================================
// Quadric Error Metric (QEM) Simplification (non-manifold, link-condition)
// ============================================================================
struct Quadric3d {
    double q[10];  // a2, ab, ac, ad, b2, bc, bd, c2, cd, d2
};

OPEN3D_HOST_DEVICE inline double EvalQuadric(const Quadric3d& Q,
                                             double x,
                                             double y,
                                             double z) {
    return Q.q[0] * x * x + 2.0 * Q.q[1] * x * y + 2.0 * Q.q[2] * x * z +
           2.0 * Q.q[3] * x + Q.q[4] * y * y + 2.0 * Q.q[5] * y * z +
           2.0 * Q.q[6] * y + Q.q[7] * z * z + 2.0 * Q.q[8] * z + Q.q[9];
}

OPEN3D_HOST_DEVICE inline bool SolveQuadric3x3(const Quadric3d& Q,
                                               const double* p_u,
                                               const double* p_v,
                                               double* p_out,
                                               double& err_out) {
    const double trace = Q.q[0] + Q.q[4] + Q.q[7];
    const double reg = DevMax(1e-12, 1e-6 * trace);
    const double a00 = Q.q[0] + reg, a01 = Q.q[1], a02 = Q.q[2];
    const double a11 = Q.q[4] + reg, a12 = Q.q[5];
    const double a22 = Q.q[7] + reg;
    const double b0 = -Q.q[3], b1 = -Q.q[6], b2 = -Q.q[8];

    const double c00 = a11 * a22 - a12 * a12;
    const double c01 = a02 * a12 - a01 * a22;
    const double c02 = a01 * a12 - a02 * a11;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;

    if (DevFabs(det) > 1e-18) {
        const double inv = 1.0 / det;
        const double c11 = a00 * a22 - a02 * a02;
        const double c12 = a01 * a02 - a00 * a12;
        const double c22 = a00 * a11 - a01 * a01;
        const double x = (c00 * b0 + c01 * b1 + c02 * b2) * inv;
        const double y = (c01 * b0 + c11 * b1 + c12 * b2) * inv;
        const double z = (c02 * b0 + c12 * b1 + c22 * b2) * inv;
        // Guard against wild extrapolation far outside the edge bounding box.
        const double dx = p_v[0] - p_u[0], dy = p_v[1] - p_u[1],
                     dz = p_v[2] - p_u[2];
        const double elen2 = dx * dx + dy * dy + dz * dz;
        const double mx = 0.5 * (p_u[0] + p_v[0]);
        const double my = 0.5 * (p_u[1] + p_v[1]);
        const double mz = 0.5 * (p_u[2] + p_v[2]);
        const double d2 = (x - mx) * (x - mx) + (y - my) * (y - my) +
                          (z - mz) * (z - mz);
        if (d2 <= 4.0 * DevMax(elen2, 1e-12)) {
            p_out[0] = x;
            p_out[1] = y;
            p_out[2] = z;
            err_out = DevMax(0.0, EvalQuadric(Q, x, y, z));
            return true;
        }
    }

    // Fallback: best of u, v, midpoint.
    const double mx = 0.5 * (p_u[0] + p_v[0]);
    const double my = 0.5 * (p_u[1] + p_v[1]);
    const double mz = 0.5 * (p_u[2] + p_v[2]);
    const double eu = DevMax(0.0, EvalQuadric(Q, p_u[0], p_u[1], p_u[2]));
    const double ev = DevMax(0.0, EvalQuadric(Q, p_v[0], p_v[1], p_v[2]));
    const double em = DevMax(0.0, EvalQuadric(Q, mx, my, mz));
    if (eu <= ev && eu <= em) {
        p_out[0] = p_u[0];
        p_out[1] = p_u[1];
        p_out[2] = p_u[2];
        err_out = eu;
    } else if (ev <= em) {
        p_out[0] = p_v[0];
        p_out[1] = p_v[1];
        p_out[2] = p_v[2];
        err_out = ev;
    } else {
        p_out[0] = mx;
        p_out[1] = my;
        p_out[2] = mz;
        err_out = em;
    }
    return true;
}

inline std::pair<core::Tensor, core::Tensor> SimplifyQuadricDecimationImpl(
        const core::Tensor& vertices,
        const core::Tensor& triangles,
        int64_t target_number_of_triangles,
        double maximum_error,
        double boundary_weight,
        double lambda_edge_length,
        double lambda_skinny,
        int max_passes) {
    const core::Device device = vertices.GetDevice();
    const core::Dtype vert_dtype = vertices.GetDtype();
    const core::Dtype tri_dtype = triangles.GetDtype();
    const int64_t num_verts = vertices.GetLength();
    const int64_t num_tris = triangles.GetLength();

    if (num_tris <= target_number_of_triangles || num_tris == 0 ||
        num_verts == 0) {
        return {vertices.Clone(), triangles.Clone()};
    }

    core::Tensor pos_f64 = vertices.To(core::Float64).Contiguous();
    core::Tensor tris_i32 = triangles.To(core::Int32).Contiguous();
    double* pos_ptr = pos_f64.GetDataPtr<double>();
    int32_t* tris_ptr = tris_i32.GetDataPtr<int32_t>();

    // Initial edge CSR to detect true open boundary edges (count == 1).
    EdgeCSR init_csr = BuildEdgeCSR(device, tris_ptr, num_tris);
    core::Tensor vert_is_bnd =
            core::Tensor::Zeros({num_verts}, core::Int32, device);
    int32_t* bnd_ptr = vert_is_bnd.GetDataPtr<int32_t>();

    core::Tensor quadrics =
            core::Tensor::Zeros({num_verts, 10}, core::Float64, device);
    double* q_ptr = quadrics.GetDataPtr<double>();

    // Accumulate face plane quadrics weighted by triangle area.
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        const int32_t i0 = tris_ptr[3 * f];
        const int32_t i1 = tris_ptr[3 * f + 1];
        const int32_t i2 = tris_ptr[3 * f + 2];
        const double* p0 = pos_ptr + 3 * i0;
        const double* p1 = pos_ptr + 3 * i1;
        const double* p2 = pos_ptr + 3 * i2;
        const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1],
                     e1z = p1[2] - p0[2];
        const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1],
                     e2z = p2[2] - p0[2];
        double nx = e1y * e2z - e1z * e2y;
        double ny = e1z * e2x - e1x * e2z;
        double nz = e1x * e2y - e1y * e2x;
        const double norm = DevSqrt(nx * nx + ny * ny + nz * nz);
        if (norm <= 1e-18) return;
        const double area = 0.5 * norm;
        const double inv = 1.0 / norm;
        nx *= inv;
        ny *= inv;
        nz *= inv;
        const double d = -(nx * p0[0] + ny * p0[1] + nz * p0[2]);
        const double vals[10] = {
                area * nx * nx, area * nx * ny, area * nx * nz, area * nx * d,
                area * ny * ny, area * ny * nz, area * ny * d,  area * nz * nz,
                area * nz * d,  area * d * d};
        const int32_t vids[3] = {i0, i1, i2};
        for (int k = 0; k < 3; ++k) {
            double* dst = q_ptr + 10 * vids[k];
            for (int m = 0; m < 10; ++m) {
                AtomicFetchAddF64(&dst[m], vals[m]);
            }
        }
    });

    // Boundary edge perpendicular plane quadrics (count == 1 only).
    {
        const int32_t* ep_ptr = init_csr.edge_endpoints.GetDataPtr<int32_t>();
        const int32_t* off_ptr =
                init_csr.edge2corner_offsets.GetDataPtr<int32_t>();
        const int32_t* val_ptr = init_csr.edge2corner_val.GetDataPtr<int32_t>();
        core::ParallelFor(device, init_csr.num_edges,
                          [=] OPEN3D_DEVICE(int64_t eid) {
                              const int32_t s = off_ptr[eid];
                              const int32_t e = off_ptr[eid + 1];
                              if (e - s != 1) return;
                              const int32_t u = ep_ptr[2 * eid];
                              const int32_t v = ep_ptr[2 * eid + 1];
                              AtomicSetFlagI32(&bnd_ptr[u]);
                              AtomicSetFlagI32(&bnd_ptr[v]);
                              const int32_t f = val_ptr[s] / 3;
                              const int32_t i0 = tris_ptr[3 * f];
                              const int32_t i1 = tris_ptr[3 * f + 1];
                              const int32_t i2 = tris_ptr[3 * f + 2];
                              const double* p0 = pos_ptr + 3 * i0;
                              const double* p1 = pos_ptr + 3 * i1;
                              const double* p2 = pos_ptr + 3 * i2;
                              const double fnx = (p1[1] - p0[1]) * (p2[2] - p0[2]) -
                                                 (p1[2] - p0[2]) * (p2[1] - p0[1]);
                              const double fny = (p1[2] - p0[2]) * (p2[0] - p0[0]) -
                                                 (p1[0] - p0[0]) * (p2[2] - p0[2]);
                              const double fnz = (p1[0] - p0[0]) * (p2[1] - p0[1]) -
                                                 (p1[1] - p0[1]) * (p2[0] - p0[0]);
                              const double* pu = pos_ptr + 3 * u;
                              const double* pv = pos_ptr + 3 * v;
                              const double ex = pv[0] - pu[0],
                                           ey = pv[1] - pu[1],
                                           ez = pv[2] - pu[2];
                              double bnx = ey * fnz - ez * fny;
                              double bny = ez * fnx - ex * fnz;
                              double bnz = ex * fny - ey * fnx;
                              const double bn =
                                      DevSqrt(bnx * bnx + bny * bny + bnz * bnz);
                              if (bn <= 1e-18) return;
                              bnx /= bn;
                              bny /= bn;
                              bnz /= bn;
                              const double elen2 = ex * ex + ey * ey + ez * ez;
                              const double w = boundary_weight * elen2;
                              const double d =
                                      -(bnx * pu[0] + bny * pu[1] + bnz * pu[2]);
                              const double vals[10] = {
                                      w * bnx * bnx, w * bnx * bny, w * bnx * bnz,
                                      w * bnx * d,   w * bny * bny, w * bny * bnz,
                                      w * bny * d,   w * bnz * bnz, w * bnz * d,
                                      w * d * d};
                              for (int m = 0; m < 10; ++m) {
                                  AtomicFetchAddF64(&q_ptr[10 * u + m], vals[m]);
                                  AtomicFetchAddF64(&q_ptr[10 * v + m], vals[m]);
                              }
                          });
    }

    core::Tensor tri_alive =
            core::Tensor::Ones({num_tris}, core::Int32, device);
    int32_t* alive_ptr = tri_alive.GetDataPtr<int32_t>();
    core::Tensor vert_redirect({num_verts}, core::Int32, device);
    int32_t* redir_ptr = vert_redirect.GetDataPtr<int32_t>();

    // Progressive error threshold (CuMesh / Kobbelt et al. 1998) so near-planar
    // regions collapse before high-frequency crease/grill edges enter the MIS.
    double pass_thresh = (maximum_error < 1e-8) ? maximum_error : 1e-8;

    // Reusable working buffers for active faces
    int64_t active_faces = num_tris;
    for (int pass = 0;
         pass < max_passes && active_faces > target_number_of_triangles;
         ++pass) {
        const double cur_thresh =
                (pass_thresh < maximum_error) ? pass_thresh : maximum_error;
        // Gather active face indices
        core::Tensor active_off({num_tris}, core::Int32, device);
        int32_t* aoff_ptr = active_off.GetDataPtr<int32_t>();
        active_faces =
                ExclusiveScanInt32(device, alive_ptr, aoff_ptr, num_tris);
        if (active_faces <= target_number_of_triangles || active_faces <= 0) {
            break;
        }

        core::Tensor active_tris({active_faces, 3}, core::Int32, device);
        int32_t* at_ptr = active_tris.GetDataPtr<int32_t>();
        core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
            if (alive_ptr[f] != 0) {
                const int32_t idx = aoff_ptr[f];
                at_ptr[3 * idx] = tris_ptr[3 * f];
                at_ptr[3 * idx + 1] = tris_ptr[3 * f + 1];
                at_ptr[3 * idx + 2] = tris_ptr[3 * f + 2];
            }
        });

        EdgeCSR csr = BuildEdgeCSR(device, at_ptr, active_faces);
        const int64_t num_edges = csr.num_edges;
        if (num_edges == 0) break;
        const int32_t* ep_ptr = csr.edge_endpoints.GetDataPtr<int32_t>();
        const int32_t* eoff_ptr =
                csr.edge2corner_offsets.GetDataPtr<int32_t>();

        // Build vert2face CSR for active faces
        const int64_t num_corners = 3 * active_faces;
        core::Tensor vf_keys({num_corners}, core::UInt64, device);
        core::Tensor vf_vals({num_corners}, core::Int32, device);
        uint64_t* vfk_ptr = vf_keys.GetDataPtr<uint64_t>();
        int32_t* vfv_ptr = vf_vals.GetDataPtr<int32_t>();
        core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
            vfk_ptr[c] = static_cast<uint64_t>(
                    static_cast<uint32_t>(at_ptr[c]));
            vfv_ptr[c] = static_cast<int32_t>(c / 3);
        });
        SortPairsUint64Int32(device, vfk_ptr, vfv_ptr, num_corners);

        core::Tensor v2f_begin({num_verts}, core::Int32, device);
        core::Tensor v2f_end({num_verts}, core::Int32, device);
        v2f_begin.Fill(0);
        v2f_end.Fill(0);
        int32_t* vb_ptr = v2f_begin.GetDataPtr<int32_t>();
        int32_t* ve_ptr = v2f_end.GetDataPtr<int32_t>();
        core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t i) {
            const uint64_t v = vfk_ptr[i];
            if (i == 0 || vfk_ptr[i - 1] != v) {
                vb_ptr[v] = static_cast<int32_t>(i);
            }
            if (i == num_corners - 1 || vfk_ptr[i + 1] != v) {
                ve_ptr[v] = static_cast<int32_t>(i + 1);
            }
        });

        core::Tensor face_best({active_faces}, core::UInt64, device);
        face_best.Fill(0xFFFFFFFFFFFFFFFFULL);
        uint64_t* fbest_ptr = face_best.GetDataPtr<uint64_t>();
        core::Tensor edge_opt({num_edges, 3}, core::Float64, device);
        core::Tensor edge_valid =
                core::Tensor::Zeros({num_edges}, core::Int32, device);
        double* eopt_ptr = edge_opt.GetDataPtr<double>();
        int32_t* ev_ptr = edge_valid.GetDataPtr<int32_t>();

        core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
            const int32_t u = ep_ptr[2 * eid];
            const int32_t v = ep_ptr[2 * eid + 1];
            const int32_t edge_deg = eoff_ptr[eid + 1] - eoff_ptr[eid];
            const int32_t bu = vb_ptr[u], eu = ve_ptr[u];
            const int32_t bv = vb_ptr[v], ev = ve_ptr[v];
            if (eu - bu > 32 || ev - bv > 32) return;
            if (bnd_ptr[u] != 0 && bnd_ptr[v] != 0 && edge_deg != 1) return;

            // Link-condition check: count distinct common 1-ring neighbors
            int32_t nbrs_u[64];
            int32_t nu = 0;
            for (int32_t idx = bu; idx < eu; ++idx) {
                const int32_t f = vfv_ptr[idx];
                for (int k = 0; k < 3; ++k) {
                    const int32_t w = at_ptr[3 * f + k];
                    if (w == u || w == v) continue;
                    bool dup = false;
                    for (int32_t j = 0; j < nu; ++j) {
                        if (nbrs_u[j] == w) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup && nu < 64) nbrs_u[nu++] = w;
                }
            }
            int32_t common = 0;
            for (int32_t j = 0; j < nu; ++j) {
                const int32_t w = nbrs_u[j];
                bool in_v = false;
                for (int32_t idx = bv; idx < ev && !in_v; ++idx) {
                    const int32_t f = vfv_ptr[idx];
                    if (at_ptr[3 * f] == w || at_ptr[3 * f + 1] == w ||
                        at_ptr[3 * f + 2] == w) {
                        in_v = true;
                    }
                }
                if (in_v) ++common;
            }
            if (common != edge_deg) return;

            Quadric3d Q;
            for (int m = 0; m < 10; ++m) {
                Q.q[m] = q_ptr[10 * u + m] + q_ptr[10 * v + m];
            }
            double p_opt[3];
            double qem_err = 0.0;
            SolveQuadric3x3(Q, pos_ptr + 3 * u, pos_ptr + 3 * v, p_opt,
                            qem_err);

            // Normal flip & bounded equilateral shape check (1.0 - mu) over incident faces
            double sum_skinny = 0.0;
            int32_t cnt_skinny = 0;
            for (int side = 0; side < 2; ++side) {
                const int32_t vert = (side == 0) ? u : v;
                const int32_t b = (side == 0) ? bu : bv;
                const int32_t e = (side == 0) ? eu : ev;
                for (int32_t idx = b; idx < e; ++idx) {
                    const int32_t f = vfv_ptr[idx];
                    const int32_t a = at_ptr[3 * f];
                    const int32_t b_v = at_ptr[3 * f + 1];
                    const int32_t c = at_ptr[3 * f + 2];
                    if ((a == u || b_v == u || c == u) &&
                        (a == v || b_v == v || c == v)) {
                        continue;
                    }
                    const double* oa = pos_ptr + 3 * a;
                    const double* ob = pos_ptr + 3 * b_v;
                    const double* oc = pos_ptr + 3 * c;
                    const double oe1x = ob[0] - oa[0], oe1y = ob[1] - oa[1],
                                 oe1z = ob[2] - oa[2];
                    const double oe2x = oc[0] - oa[0], oe2y = oc[1] - oa[1],
                                 oe2z = oc[2] - oa[2];
                    const double onx = oe1y * oe2z - oe1z * oe2y;
                    const double ony = oe1z * oe2x - oe1x * oe2z;
                    const double onz = oe1x * oe2y - oe1y * oe2x;
                    const double onorm =
                            DevSqrt(onx * onx + ony * ony + onz * onz);

                    const double* na = (a == vert) ? p_opt : oa;
                    const double* nb = (b_v == vert) ? p_opt : ob;
                    const double* nc = (c == vert) ? p_opt : oc;
                    const double ne1x = nb[0] - na[0], ne1y = nb[1] - na[1],
                                 ne1z = nb[2] - na[2];
                    const double ne2x = nc[0] - na[0], ne2y = nc[1] - na[1],
                                 ne2z = nc[2] - na[2];
                    const double nnx = ne1y * ne2z - ne1z * ne2y;
                    const double nny = ne1z * ne2x - ne1x * ne2z;
                    const double nnz = ne1x * ne2y - ne1y * ne2x;
                    const double nnorm =
                            DevSqrt(nnx * nnx + nny * nny + nnz * nnz);
                    if (nnorm <= 1e-18) return;
                    if (onorm > 1e-18) {
                        const double dot = (onx * nnx + ony * nny + onz * nnz) /
                                           (onorm * nnorm);
                        if (dot < 0.0) return;
                    }
                    const double ne3x = nc[0] - nb[0], ne3y = nc[1] - nb[1],
                                 ne3z = nc[2] - nb[2];
                    const double l2_sum =
                            ne1x * ne1x + ne1y * ne1y + ne1z * ne1z +
                            ne2x * ne2x + ne2y * ne2y + ne2z * ne2z +
                            ne3x * ne3x + ne3y * ne3y + ne3z * ne3z;
                    const double mu = DevClamp(
                            (3.4641016151377544 * nnorm) /
                                    DevMax(l2_sum, 1e-18),
                            0.0, 1.0);
                    sum_skinny += (1.0 - mu);
                    ++cnt_skinny;
                }
            }

            const double mean_skinny =
                    (cnt_skinny > 0) ? (sum_skinny / cnt_skinny) : 0.0;
            const double* pu = pos_ptr + 3 * u;
            const double* pv = pos_ptr + 3 * v;
            const double elen2 = (pv[0] - pu[0]) * (pv[0] - pu[0]) +
                                 (pv[1] - pu[1]) * (pv[1] - pu[1]) +
                                 (pv[2] - pu[2]) * (pv[2] - pu[2]);
            const double total_err = qem_err + lambda_edge_length * elen2 +
                                     lambda_skinny * mean_skinny * elen2;
            if (total_err > cur_thresh) return;

            eopt_ptr[3 * eid] = p_opt[0];
            eopt_ptr[3 * eid + 1] = p_opt[1];
            eopt_ptr[3 * eid + 2] = p_opt[2];
            ev_ptr[eid] = 1;
            const uint64_t ckey =
                    (static_cast<uint64_t>(
                             FloatToOrderedU32(static_cast<float>(total_err)))
                     << 32) |
                    static_cast<uint64_t>(static_cast<uint32_t>(eid));
            // 1-ring face-disjoint MIS propagation (CuMesh simplify.cu):
            // prevents two opposite edges of a thin strut from collapsing
            // simultaneously in the same pass.
            for (int32_t idx = bu; idx < eu; ++idx) {
                AtomicFetchMinU64(&fbest_ptr[vfv_ptr[idx]], ckey);
            }
            for (int32_t idx = bv; idx < ev; ++idx) {
                AtomicFetchMinU64(&fbest_ptr[vfv_ptr[idx]], ckey);
            }
        });

        core::ParallelFor(device, num_verts, [=] OPEN3D_DEVICE(int64_t v) {
            redir_ptr[v] = static_cast<int32_t>(v);
        });

        core::Tensor is_sel({num_edges}, core::Int32, device);
        core::Tensor sel_off({num_edges}, core::Int32, device);
        int32_t* isel_ptr = is_sel.GetDataPtr<int32_t>();
        int32_t* soff_ptr = sel_off.GetDataPtr<int32_t>();
        core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
            if (ev_ptr[eid] == 0) {
                isel_ptr[eid] = 0;
                return;
            }
            const int32_t u = ep_ptr[2 * eid];
            const int32_t v = ep_ptr[2 * eid + 1];
            bool won = true;
            const int32_t bu = vb_ptr[u], eu = ve_ptr[u];
            for (int32_t idx = bu; idx < eu; ++idx) {
                if ((fbest_ptr[vfv_ptr[idx]] & 0xFFFFFFFFULL) !=
                    static_cast<uint64_t>(eid)) {
                    won = false;
                    break;
                }
            }
            if (won) {
                const int32_t bv = vb_ptr[v], ev = ve_ptr[v];
                for (int32_t idx = bv; idx < ev; ++idx) {
                    if ((fbest_ptr[vfv_ptr[idx]] & 0xFFFFFFFFULL) !=
                        static_cast<uint64_t>(eid)) {
                        won = false;
                        break;
                    }
                }
            }
            isel_ptr[eid] = won ? 1 : 0;
        });

        const int64_t num_sel =
                ExclusiveScanInt32(device, isel_ptr, soff_ptr, num_edges);
        if (num_sel == 0) {
            if (cur_thresh >= maximum_error) {
                break;
            }
            pass_thresh = (pass_thresh * 10.0 < maximum_error)
                                  ? pass_thresh * 10.0
                                  : maximum_error;
            continue;
        }

        core::Tensor sel_eids({num_sel}, core::Int32, device);
        int32_t* seids_ptr = sel_eids.GetDataPtr<int32_t>();
        const int64_t max_collapses = DevMax<int64_t>(
                1, (active_faces - target_number_of_triangles) / 2);

        if (num_sel > max_collapses) {
            core::Tensor sel_keys({num_sel}, core::UInt64, device);
            uint64_t* skeys_ptr = sel_keys.GetDataPtr<uint64_t>();
            core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
                if (isel_ptr[eid] != 0) {
                    const int32_t idx = soff_ptr[eid];
                    seids_ptr[idx] = static_cast<int32_t>(eid);
                    const int32_t u = ep_ptr[2 * eid];
                    skeys_ptr[idx] = fbest_ptr[vfv_ptr[vb_ptr[u]]];
                }
            });
            SortPairsUint64Int32(device, skeys_ptr, seids_ptr, num_sel);
        } else {
            core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
                if (isel_ptr[eid] != 0) {
                    seids_ptr[soff_ptr[eid]] = static_cast<int32_t>(eid);
                }
            });
        }

        const int64_t num_apply = DevMin(num_sel, max_collapses);
        core::ParallelFor(device, num_apply, [=] OPEN3D_DEVICE(int64_t i) {
            const int32_t eid = seids_ptr[i];
            const int32_t u = ep_ptr[2 * eid];
            const int32_t v = ep_ptr[2 * eid + 1];
            pos_ptr[3 * u] = eopt_ptr[3 * eid];
            pos_ptr[3 * u + 1] = eopt_ptr[3 * eid + 1];
            pos_ptr[3 * u + 2] = eopt_ptr[3 * eid + 2];
            for (int m = 0; m < 10; ++m) {
                q_ptr[10 * u + m] += q_ptr[10 * v + m];
            }
            bnd_ptr[u] |= bnd_ptr[v];
            redir_ptr[v] = u;
        });

        core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
            if (alive_ptr[f] == 0) return;
            const int32_t a = redir_ptr[tris_ptr[3 * f]];
            const int32_t b = redir_ptr[tris_ptr[3 * f + 1]];
            const int32_t c = redir_ptr[tris_ptr[3 * f + 2]];
            tris_ptr[3 * f] = a;
            tris_ptr[3 * f + 1] = b;
            tris_ptr[3 * f + 2] = c;
            if (a == b || b == c || a == c) {
                alive_ptr[f] = 0;
            }
        });

        if (num_apply * 2 * 100 < active_faces && cur_thresh < maximum_error) {
            pass_thresh = (pass_thresh * 10.0 < maximum_error)
                                  ? pass_thresh * 10.0
                                  : maximum_error;
        }
    }

    // Compact surviving triangles and vertices
    core::Tensor final_off({num_tris}, core::Int32, device);
    int32_t* foff_ptr = final_off.GetDataPtr<int32_t>();
    const int64_t final_faces =
            ExclusiveScanInt32(device, alive_ptr, foff_ptr, num_tris);

    core::Tensor out_tris_i32({final_faces, 3}, core::Int32, device);
    int32_t* ot_ptr = out_tris_i32.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        if (alive_ptr[f] != 0) {
            const int32_t idx = foff_ptr[f];
            ot_ptr[3 * idx] = tris_ptr[3 * f];
            ot_ptr[3 * idx + 1] = tris_ptr[3 * f + 1];
            ot_ptr[3 * idx + 2] = tris_ptr[3 * f + 2];
        }
    });

    core::Tensor gather_idx;
    core::Tensor out_verts =
            (vert_dtype == core::Float64) ? pos_f64 : pos_f64.To(vert_dtype);
    core::Tensor out_tris = (tri_dtype == core::Int32)
                                    ? out_tris_i32
                                    : out_tris_i32.To(tri_dtype);
    CompactVerticesImpl(out_verts, out_tris, gather_idx);
    return {out_verts, out_tris};
}

// ============================================================================
// ComputeCharts (normal-cone graph contraction + connected-component split)
// ============================================================================
inline int ComputeChartsImpl(const core::Tensor& vertices,
                             const core::Tensor& triangles,
                             double threshold_cone_half_angle_rad,
                             int /*refine_iterations*/,
                             int /*global_iterations*/,
                             double /*smooth_strength*/,
                             double area_penalty_weight,
                             double perimeter_area_ratio_weight,
                             core::Tensor& chart_ids) {
    const core::Device device = triangles.GetDevice();
    const int64_t num_tris = triangles.GetLength();
    if (num_tris == 0) {
        chart_ids = core::Tensor({0}, core::Int32, device);
        return 0;
    }

    core::Tensor tris_i32 = triangles.To(core::Int32).Contiguous();
    core::Tensor verts_f64 = vertices.To(core::Float64).Contiguous();
    const int32_t* tris_ptr = tris_i32.GetDataPtr<int32_t>();
    const double* verts_ptr = verts_f64.GetDataPtr<double>();

    core::Tensor chart_id({num_tris}, core::Int32, device);
    core::Tensor chart_n({num_tris, 3}, core::Float64, device);
    core::Tensor face_n({num_tris, 3}, core::Float64, device);
    core::Tensor chart_cone =
            core::Tensor::Zeros({num_tris}, core::Float64, device);
    core::Tensor face_area({num_tris}, core::Float64, device);
    core::Tensor chart_area({num_tris}, core::Float64, device);
    core::Tensor chart_perim({num_tris}, core::Float64, device);

    int32_t* cid_ptr = chart_id.GetDataPtr<int32_t>();
    double* fn_ptr = face_n.GetDataPtr<double>();
    double* cn_ptr = chart_n.GetDataPtr<double>();
    double* cc_ptr = chart_cone.GetDataPtr<double>();
    double* fa_ptr = face_area.GetDataPtr<double>();
    double* ca_ptr = chart_area.GetDataPtr<double>();
    double* cp_ptr = chart_perim.GetDataPtr<double>();

    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        cid_ptr[f] = static_cast<int32_t>(f);
        const double* p0 = verts_ptr + 3 * tris_ptr[3 * f];
        const double* p1 = verts_ptr + 3 * tris_ptr[3 * f + 1];
        const double* p2 = verts_ptr + 3 * tris_ptr[3 * f + 2];
        const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1],
                     e1z = p1[2] - p0[2];
        const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1],
                     e2z = p2[2] - p0[2];
        const double e3x = p2[0] - p1[0], e3y = p2[1] - p1[1],
                     e3z = p2[2] - p1[2];
        double nx = e1y * e2z - e1z * e2y;
        double ny = e1z * e2x - e1x * e2z;
        double nz = e1x * e2y - e1y * e2x;
        const double norm = DevSqrt(nx * nx + ny * ny + nz * nz);
        if (norm > 1e-18) {
            nx /= norm;
            ny /= norm;
            nz /= norm;
        } else {
            nx = 0.0;
            ny = 0.0;
            nz = 1.0;
        }
        fn_ptr[3 * f] = nx;
        fn_ptr[3 * f + 1] = ny;
        fn_ptr[3 * f + 2] = nz;
        cn_ptr[3 * f] = nx;
        cn_ptr[3 * f + 1] = ny;
        cn_ptr[3 * f + 2] = nz;
        fa_ptr[f] = 0.5 * norm;
        ca_ptr[f] = 0.5 * norm;
        cp_ptr[f] = DevSqrt(e1x * e1x + e1y * e1y + e1z * e1z) +
                    DevSqrt(e2x * e2x + e2y * e2y + e2z * e2z) +
                    DevSqrt(e3x * e3x + e3y * e3y + e3z * e3z);
    });

    EdgeCSR csr = BuildEdgeCSR(device, tris_ptr, num_tris);
    const int64_t num_edges = csr.num_edges;
    const int32_t* ep_ptr = csr.edge_endpoints.GetDataPtr<int32_t>();
    const int32_t* off_ptr = csr.edge2corner_offsets.GetDataPtr<int32_t>();
    const int32_t* val_ptr = csr.edge2corner_val.GetDataPtr<int32_t>();

    core::Tensor edge_f0({num_edges}, core::Int32, device);
    core::Tensor edge_f1({num_edges}, core::Int32, device);
    core::Tensor edge_len({num_edges}, core::Float64, device);
    int32_t* ef0_ptr = edge_f0.GetDataPtr<int32_t>();
    int32_t* ef1_ptr = edge_f1.GetDataPtr<int32_t>();
    double* elen_ptr = edge_len.GetDataPtr<double>();

    core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
        const int32_t s = off_ptr[eid];
        const int32_t e = off_ptr[eid + 1];
        if (e - s != 2) {
            ef0_ptr[eid] = -1;
            ef1_ptr[eid] = -1;
            elen_ptr[eid] = 0.0;
            return;
        }
        ef0_ptr[eid] = val_ptr[s] / 3;
        ef1_ptr[eid] = val_ptr[s + 1] / 3;
        const double* pu = verts_ptr + 3 * ep_ptr[2 * eid];
        const double* pv = verts_ptr + 3 * ep_ptr[2 * eid + 1];
        const double dx = pv[0] - pu[0], dy = pv[1] - pu[1],
                     dz = pv[2] - pu[2];
        elen_ptr[eid] = DevSqrt(dx * dx + dy * dy + dz * dz);
    });

    core::Tensor chart_best({num_tris}, core::UInt64, device);
    core::Tensor chart_redir({num_tris}, core::Int32, device);
    core::Tensor cc_inv_u32({num_tris}, core::UInt32, device);
    core::Tensor pair_keys({num_edges}, core::UInt64, device);
    core::Tensor pair_eids({num_edges}, core::Int32, device);
    core::Tensor pair_flag({num_edges}, core::Int32, device);
    core::Tensor pair_off({num_edges}, core::Int32, device);
    uint64_t* cbest_ptr = chart_best.GetDataPtr<uint64_t>();
    int32_t* credir_ptr = chart_redir.GetDataPtr<int32_t>();
    uint32_t* cc_u32_ptr = cc_inv_u32.GetDataPtr<uint32_t>();
    uint64_t* pkeys_ptr = pair_keys.GetDataPtr<uint64_t>();
    int32_t* peids_ptr = pair_eids.GetDataPtr<int32_t>();
    int32_t* pflag_ptr = pair_flag.GetDataPtr<int32_t>();
    int32_t* poff_ptr = pair_off.GetDataPtr<int32_t>();

    // Converge until 0 merges occur (CuMesh atlas.cu) rather than capping at 32.
    for (int iter = 0; iter < 512; ++iter) {
        // 1. Collect & deduplicate inter-chart edges (c0 < c1) to sum total
        // shared boundary length per chart pair.
        core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
            const int32_t f0 = ef0_ptr[eid];
            const int32_t f1 = ef1_ptr[eid];
            if (f0 < 0 || f1 < 0) {
                pflag_ptr[eid] = 0;
                return;
            }
            const int32_t c0 = cid_ptr[f0];
            const int32_t c1 = cid_ptr[f1];
            pflag_ptr[eid] = (c0 != c1) ? 1 : 0;
        });
        const int64_t num_inter =
                ExclusiveScanInt32(device, pflag_ptr, poff_ptr, num_edges);
        if (num_inter == 0) break;

        core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
            if (pflag_ptr[eid] == 0) return;
            const int32_t c0 = cid_ptr[ef0_ptr[eid]];
            const int32_t c1 = cid_ptr[ef1_ptr[eid]];
            const uint32_t lo = static_cast<uint32_t>(DevMin(c0, c1));
            const uint32_t hi = static_cast<uint32_t>(DevMax(c0, c1));
            const int32_t idx = poff_ptr[eid];
            pkeys_ptr[idx] = (static_cast<uint64_t>(lo) << 32) | hi;
            peids_ptr[idx] = static_cast<int32_t>(eid);
        });
        SortPairsUint64Int32(device, pkeys_ptr, peids_ptr, num_inter);

        core::Tensor uniq_flag({num_inter}, core::Int32, device);
        core::Tensor uniq_off({num_inter}, core::Int32, device);
        int32_t* uf_ptr = uniq_flag.GetDataPtr<int32_t>();
        int32_t* uo_ptr = uniq_off.GetDataPtr<int32_t>();
        core::ParallelFor(device, num_inter, [=] OPEN3D_DEVICE(int64_t i) {
            uf_ptr[i] = (i == 0 || pkeys_ptr[i] != pkeys_ptr[i - 1]) ? 1 : 0;
        });
        const int64_t num_pairs =
                ExclusiveScanInt32(device, uf_ptr, uo_ptr, num_inter);

        core::Tensor pair_start({num_pairs + 1}, core::Int32, device);
        core::Tensor pair_shared({num_pairs}, core::Float64, device);
        core::Tensor pair_valid =
                core::Tensor::Zeros({num_pairs}, core::Int32, device);
        int32_t* ps_ptr = pair_start.GetDataPtr<int32_t>();
        double* psh_ptr = pair_shared.GetDataPtr<double>();
        int32_t* pv_ptr = pair_valid.GetDataPtr<int32_t>();
        core::ParallelFor(device, num_inter, [=] OPEN3D_DEVICE(int64_t i) {
            if (uf_ptr[i] != 0) {
                ps_ptr[uo_ptr[i]] = static_cast<int32_t>(i);
            }
            if (i == num_inter - 1) {
                ps_ptr[num_pairs] = static_cast<int32_t>(num_inter);
            }
        });

        chart_best.Fill(0xFFFFFFFFFFFFFFFFULL);
        core::ParallelFor(device, num_pairs, [=] OPEN3D_DEVICE(int64_t pid) {
            const uint64_t key = pkeys_ptr[ps_ptr[pid]];
            const int32_t c0 = static_cast<int32_t>(key >> 32);
            const int32_t c1 = static_cast<int32_t>(key & 0xFFFFFFFFULL);
            double slen = 0.0;
            for (int32_t j = ps_ptr[pid]; j < ps_ptr[pid + 1]; ++j) {
                slen += elen_ptr[peids_ptr[j]];
            }
            psh_ptr[pid] = slen;

            const double a0 = DevMax(ca_ptr[c0], 1e-18);
            const double a1 = DevMax(ca_ptr[c1], 1e-18);
            double mx = a0 * cn_ptr[3 * c0] + a1 * cn_ptr[3 * c1];
            double my = a0 * cn_ptr[3 * c0 + 1] + a1 * cn_ptr[3 * c1 + 1];
            double mz = a0 * cn_ptr[3 * c0 + 2] + a1 * cn_ptr[3 * c1 + 2];
            const double mn = DevSqrt(mx * mx + my * my + mz * mz);
            if (mn <= 1e-18) return;
            mx /= mn;
            my /= mn;
            mz /= mn;

            const double dot0 = DevClamp(
                    cn_ptr[3 * c0] * mx + cn_ptr[3 * c0 + 1] * my +
                            cn_ptr[3 * c0 + 2] * mz,
                    -1.0, 1.0);
            const double dot1 = DevClamp(
                    cn_ptr[3 * c1] * mx + cn_ptr[3 * c1 + 1] * my +
                            cn_ptr[3 * c1 + 2] * mz,
                    -1.0, 1.0);
            const double th = DevMax(cc_ptr[c0] + DevAcos(dot0),
                                     cc_ptr[c1] + DevAcos(dot1));
            if (th > threshold_cone_half_angle_rad) return;

            const double a_sum = a0 + a1;
            const double p_merged =
                    DevMax(0.0, cp_ptr[c0] + cp_ptr[c1] - 2.0 * slen);
            const double cost =
                    th + area_penalty_weight * a_sum +
                    perimeter_area_ratio_weight * (p_merged * p_merged / a_sum);
            pv_ptr[pid] = 1;
            const uint64_t ckey =
                    (static_cast<uint64_t>(
                             FloatToOrderedU32(static_cast<float>(cost)))
                     << 32) |
                    static_cast<uint64_t>(static_cast<uint32_t>(pid));
            AtomicFetchMinU64(&cbest_ptr[c0], ckey);
            AtomicFetchMinU64(&cbest_ptr[c1], ckey);
        });

        core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t i) {
            credir_ptr[i] = static_cast<int32_t>(i);
        });

        core::Tensor merged_cnt = core::Tensor::Zeros({1}, core::Int32, device);
        int32_t* mc_ptr = merged_cnt.GetDataPtr<int32_t>();

        core::ParallelFor(device, num_pairs, [=] OPEN3D_DEVICE(int64_t pid) {
            if (pv_ptr[pid] == 0) return;
            const uint64_t key = pkeys_ptr[ps_ptr[pid]];
            const int32_t c0 = static_cast<int32_t>(key >> 32);
            const int32_t c1 = static_cast<int32_t>(key & 0xFFFFFFFFULL);
            if ((cbest_ptr[c0] & 0xFFFFFFFFULL) ==
                        static_cast<uint64_t>(pid) &&
                (cbest_ptr[c1] & 0xFFFFFFFFULL) ==
                        static_cast<uint64_t>(pid)) {
                ca_ptr[c0] = ca_ptr[c0] + ca_ptr[c1];
                cp_ptr[c0] = DevMax(0.0, cp_ptr[c0] + cp_ptr[c1] -
                                                 2.0 * psh_ptr[pid]);
                credir_ptr[c1] = c0;
                AtomicFetchAddI32(mc_ptr, 1);
            }
        });

        if (merged_cnt.Item<int32_t>() == 0) break;

        core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
            cid_ptr[f] = credir_ptr[cid_ptr[f]];
        });

        // Recompute exact chart normal and tight max_f acos(n_chart . n_f)
        // from member faces (eliminating triangle-inequality cone drift).
        chart_n.Fill(0.0);
        cc_inv_u32.Fill(0xFFFFFFFFu);
        core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
            const int32_t c = cid_ptr[f];
            const double w = DevMax(fa_ptr[f], 1e-18);
            AtomicFetchAddF64(&cn_ptr[3 * c], w * fn_ptr[3 * f]);
            AtomicFetchAddF64(&cn_ptr[3 * c + 1], w * fn_ptr[3 * f + 1]);
            AtomicFetchAddF64(&cn_ptr[3 * c + 2], w * fn_ptr[3 * f + 2]);
        });
        core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t c) {
            const double nx = cn_ptr[3 * c];
            const double ny = cn_ptr[3 * c + 1];
            const double nz = cn_ptr[3 * c + 2];
            const double n = DevSqrt(nx * nx + ny * ny + nz * nz);
            if (n > 1e-18) {
                cn_ptr[3 * c] = nx / n;
                cn_ptr[3 * c + 1] = ny / n;
                cn_ptr[3 * c + 2] = nz / n;
            }
        });
        core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
            const int32_t c = cid_ptr[f];
            const double d = DevClamp(
                    cn_ptr[3 * c] * fn_ptr[3 * f] +
                            cn_ptr[3 * c + 1] * fn_ptr[3 * f + 1] +
                            cn_ptr[3 * c + 2] * fn_ptr[3 * f + 2],
                    -1.0, 1.0);
            const float ang = static_cast<float>(DevAcos(d));
            AtomicFetchMinU32(&cc_u32_ptr[c], ~FloatToOrderedU32(ang));
        });
        core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t c) {
            const uint32_t inv = cc_u32_ptr[c];
            if (inv != 0xFFFFFFFFu) {
                cc_ptr[c] = static_cast<double>(OrderedU32ToFloat(~inv));
            }
        });
    }

    // Connected-component split within each chart ID via SolveSignedUnionFind
    core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
        const int32_t f0 = ef0_ptr[eid];
        const int32_t f1 = ef1_ptr[eid];
        if (f0 >= 0 && f1 >= 0 && cid_ptr[f0] != cid_ptr[f1]) {
            ef0_ptr[eid] = -1;
            ef1_ptr[eid] = -1;
        }
    });
    core::Tensor uf_state({num_tris}, core::UInt32, device);
    uint32_t* state_ptr = uf_state.GetDataPtr<uint32_t>();
    SolveSignedUnionFind<false>(device, state_ptr, num_tris, ef0_ptr, ef1_ptr,
                                nullptr, num_edges);

    core::Tensor is_root({num_tris}, core::Int32, device);
    int32_t* is_root_ptr = is_root.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        is_root_ptr[f] = ((state_ptr[f] >> 1) == static_cast<uint32_t>(f)) ? 1 : 0;
    });
    core::Tensor root_cid({num_tris}, core::Int32, device);
    int32_t* root_cid_ptr = root_cid.GetDataPtr<int32_t>();
    const int64_t num_charts =
            ExclusiveScanInt32(device, is_root_ptr, root_cid_ptr, num_tris);

    chart_ids = core::Tensor({num_tris}, core::Int32, device);
    int32_t* out_ptr = chart_ids.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        out_ptr[f] = root_cid_ptr[state_ptr[f] >> 1];
    });
    return static_cast<int>(num_charts);
}

// ============================================================================
// ComputeVertexNormalsCrease (crease-angle splitting + angle-weighted normals)
// ============================================================================
inline void ComputeVertexNormalsCreaseImpl(
        const core::Tensor& vertices,
        const core::Tensor& triangles,
        double crease_angle_deg,
        core::Tensor& new_triangles,
        core::Tensor& vertex_gather_indices,
        core::Tensor& vertex_normals) {
    const core::Device device = vertices.GetDevice();
    const core::Dtype vert_dtype = vertices.GetDtype();
    const core::Dtype tri_dtype = triangles.GetDtype();
    const int64_t num_tris = triangles.GetLength();
    if (num_tris == 0) {
        new_triangles = triangles.Clone();
        vertex_gather_indices =
                core::Tensor::Arange(0, vertices.GetLength(), 1, core::Int64,
                                     device);
        vertex_normals =
                core::Tensor::Zeros({vertices.GetLength(), 3}, vert_dtype,
                                    device);
        return;
    }

    core::Tensor verts_f64 = vertices.To(core::Float64).Contiguous();
    core::Tensor tris_i32 = triangles.To(core::Int32).Contiguous();
    const double* verts_ptr = verts_f64.GetDataPtr<double>();
    const int32_t* tris_ptr = tris_i32.GetDataPtr<int32_t>();

    // Unit face normals
    core::Tensor unit_fn({num_tris, 3}, core::Float64, device);
    double* fn_ptr = unit_fn.GetDataPtr<double>();
    core::ParallelFor(device, num_tris, [=] OPEN3D_DEVICE(int64_t f) {
        const double* p0 = verts_ptr + 3 * tris_ptr[3 * f];
        const double* p1 = verts_ptr + 3 * tris_ptr[3 * f + 1];
        const double* p2 = verts_ptr + 3 * tris_ptr[3 * f + 2];
        const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1],
                     e1z = p1[2] - p0[2];
        const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1],
                     e2z = p2[2] - p0[2];
        double nx = e1y * e2z - e1z * e2y;
        double ny = e1z * e2x - e1x * e2z;
        double nz = e1x * e2y - e1y * e2x;
        const double norm = DevSqrt(nx * nx + ny * ny + nz * nz);
        if (norm > 1e-18) {
            nx /= norm;
            ny /= norm;
            nz /= norm;
        } else {
            nx = 0.0;
            ny = 0.0;
            nz = 0.0;
        }
        fn_ptr[3 * f] = nx;
        fn_ptr[3 * f + 1] = ny;
        fn_ptr[3 * f + 2] = nz;
    });

    EdgeCSR csr = BuildEdgeCSR(device, tris_ptr, num_tris);
    const int64_t num_edges = csr.num_edges;
    const int32_t* off_ptr = csr.edge2corner_offsets.GetDataPtr<int32_t>();
    const int32_t* val_ptr = csr.edge2corner_val.GetDataPtr<int32_t>();

    const double cos_thresh =
            std::cos(crease_angle_deg * 3.14159265358979323846 / 180.0);

    core::Tensor uf_u({2 * num_edges}, core::Int32, device);
    core::Tensor uf_v({2 * num_edges}, core::Int32, device);
    int32_t* uf_u_ptr = uf_u.GetDataPtr<int32_t>();
    int32_t* uf_v_ptr = uf_v.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_edges, [=] OPEN3D_DEVICE(int64_t eid) {
        const int32_t s = off_ptr[eid];
        const int32_t e = off_ptr[eid + 1];
        if (e - s != 2) {
            uf_u_ptr[2 * eid] = -1;
            uf_v_ptr[2 * eid] = -1;
            uf_u_ptr[2 * eid + 1] = -1;
            uf_v_ptr[2 * eid + 1] = -1;
            return;
        }
        const int32_t c0 = val_ptr[s];
        const int32_t c1 = val_ptr[s + 1];
        const int32_t f0 = c0 / 3, k0 = c0 % 3;
        const int32_t f1 = c1 / 3, k1 = c1 % 3;
        const double dot = fn_ptr[3 * f0] * fn_ptr[3 * f1] +
                           fn_ptr[3 * f0 + 1] * fn_ptr[3 * f1 + 1] +
                           fn_ptr[3 * f0 + 2] * fn_ptr[3 * f1 + 2];
        if (dot < cos_thresh) {
            uf_u_ptr[2 * eid] = -1;
            uf_v_ptr[2 * eid] = -1;
            uf_u_ptr[2 * eid + 1] = -1;
            uf_v_ptr[2 * eid + 1] = -1;
            return;
        }
        const int32_t n0 = 3 * f0 + ((k0 + 1) % 3);
        const int32_t n1 = 3 * f1 + ((k1 + 1) % 3);
        if (tris_ptr[c0] == tris_ptr[c1]) {
            uf_u_ptr[2 * eid] = c0;
            uf_v_ptr[2 * eid] = c1;
            uf_u_ptr[2 * eid + 1] = n0;
            uf_v_ptr[2 * eid + 1] = n1;
        } else {
            uf_u_ptr[2 * eid] = c0;
            uf_v_ptr[2 * eid] = n1;
            uf_u_ptr[2 * eid + 1] = n0;
            uf_v_ptr[2 * eid + 1] = c1;
        }
    });

    const int64_t num_corners = 3 * num_tris;
    core::Tensor uf_state({num_corners}, core::UInt32, device);
    uint32_t* state_ptr = uf_state.GetDataPtr<uint32_t>();
    SolveSignedUnionFind<false>(device, state_ptr, num_corners, uf_u_ptr,
                                uf_v_ptr, nullptr, 2 * num_edges);

    core::Tensor is_root({num_corners}, core::Int32, device);
    int32_t* is_root_ptr = is_root.GetDataPtr<int32_t>();
    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        is_root_ptr[c] =
                ((state_ptr[c] >> 1) == static_cast<uint32_t>(c)) ? 1 : 0;
    });

    core::Tensor root_vid({num_corners}, core::Int32, device);
    int32_t* root_vid_ptr = root_vid.GetDataPtr<int32_t>();
    const int64_t num_new_verts =
            ExclusiveScanInt32(device, is_root_ptr, root_vid_ptr, num_corners);

    vertex_gather_indices = core::Tensor({num_new_verts}, core::Int64, device);
    int64_t* gather_ptr = vertex_gather_indices.GetDataPtr<int64_t>();
    core::Tensor new_tris_i32({num_tris, 3}, core::Int32, device);
    int32_t* new_tris_ptr = new_tris_i32.GetDataPtr<int32_t>();

    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        const uint32_t r = state_ptr[c] >> 1;
        const int32_t vid = root_vid_ptr[r];
        new_tris_ptr[c] = vid;
        if (is_root_ptr[c] != 0) {
            gather_ptr[vid] = static_cast<int64_t>(tris_ptr[c]);
        }
    });

    core::Tensor vn_f64 =
            core::Tensor::Zeros({num_new_verts, 3}, core::Float64, device);
    double* vn_ptr = vn_f64.GetDataPtr<double>();

    core::ParallelFor(device, num_corners, [=] OPEN3D_DEVICE(int64_t c) {
        const int64_t f = c / 3;
        const int64_t k = c % 3;
        const double* pk = verts_ptr + 3 * tris_ptr[c];
        const double* pnext = verts_ptr + 3 * tris_ptr[3 * f + ((k + 1) % 3)];
        const double* pprev = verts_ptr + 3 * tris_ptr[3 * f + ((k + 2) % 3)];
        const double e1x = pnext[0] - pk[0], e1y = pnext[1] - pk[1],
                     e1z = pnext[2] - pk[2];
        const double e2x = pprev[0] - pk[0], e2y = pprev[1] - pk[1],
                     e2z = pprev[2] - pk[2];
        const double l1 = DevSqrt(e1x * e1x + e1y * e1y + e1z * e1z);
        const double l2 = DevSqrt(e2x * e2x + e2y * e2y + e2z * e2z);
        if (l1 <= 1e-18 || l2 <= 1e-18) return;
        const double dot =
                DevClamp((e1x * e2x + e1y * e2y + e1z * e2z) / (l1 * l2), -1.0,
                         1.0);
        const double angle = DevAcos(dot);
        const int32_t vid = new_tris_ptr[c];
        AtomicFetchAddF64(&vn_ptr[3 * vid], angle * fn_ptr[3 * f]);
        AtomicFetchAddF64(&vn_ptr[3 * vid + 1], angle * fn_ptr[3 * f + 1]);
        AtomicFetchAddF64(&vn_ptr[3 * vid + 2], angle * fn_ptr[3 * f + 2]);
    });

    new_triangles = (tri_dtype == core::Int32) ? new_tris_i32
                                               : new_tris_i32.To(tri_dtype);
    vertex_normals =
            (vert_dtype == core::Float64) ? vn_f64 : vn_f64.To(vert_dtype);
}

}  // namespace impl
}  // namespace

#if defined(__CUDACC__)
#define TMESH_BACKEND_SUFFIX CUDA
#elif defined(SYCL_LANGUAGE_VERSION)
#define TMESH_BACKEND_SUFFIX SYCL
#else
#define TMESH_BACKEND_SUFFIX CPU
#endif

#define TMESH_CONCAT_INNER(a, b) a##b
#define TMESH_CONCAT(a, b) TMESH_CONCAT_INNER(a, b)
#define TMESH_FN(name) TMESH_CONCAT(name, TMESH_BACKEND_SUFFIX)

void TMESH_FN(CompactVertices)(core::Tensor& vertices,
                               core::Tensor& triangles,
                               core::Tensor& gather_indices) {
    impl::CompactVerticesImpl(vertices, triangles, gather_indices);
}

void TMESH_FN(RemoveDuplicatedTriangles)(const core::Tensor& vertices,
                                         const core::Tensor& triangles,
                                         double area_eps,
                                         core::Tensor& keep_indices) {
    impl::RemoveDuplicatedTrianglesImpl(vertices, triangles, area_eps,
                                        keep_indices);
}

void TMESH_FN(RepairNonManifoldEdges)(const core::Tensor& triangles,
                                      core::Tensor& new_triangles,
                                      core::Tensor& vertex_gather_indices) {
    impl::RepairNonManifoldEdgesImpl(triangles, new_triangles,
                                     vertex_gather_indices);
}

void TMESH_FN(RemoveSmallConnectedComponents)(const core::Tensor& vertices,
                                              const core::Tensor& triangles,
                                              double min_area,
                                              int64_t min_faces,
                                              core::Tensor& keep_indices) {
    impl::RemoveSmallConnectedComponentsImpl(vertices, triangles, min_area,
                                             min_faces, keep_indices);
}

std::pair<core::Tensor, core::Tensor> TMESH_FN(SimplifyQuadricDecimation)(
        const core::Tensor& vertices,
        const core::Tensor& triangles,
        int64_t target_number_of_triangles,
        double maximum_error,
        double boundary_weight,
        double lambda_edge_length,
        double lambda_skinny,
        int max_passes) {
    return impl::SimplifyQuadricDecimationImpl(
            vertices, triangles, target_number_of_triangles, maximum_error,
            boundary_weight, lambda_edge_length, lambda_skinny, max_passes);
}

void TMESH_FN(OrientTriangles)(const core::Tensor& vertices,
                               core::Tensor& triangles,
                               const core::Tensor& ref_face_normals) {
    impl::OrientTrianglesImpl(vertices, triangles, ref_face_normals);
}

int TMESH_FN(ComputeCharts)(const core::Tensor& vertices,
                            const core::Tensor& triangles,
                            double threshold_cone_half_angle_rad,
                            int refine_iterations,
                            int global_iterations,
                            double smooth_strength,
                            double area_penalty_weight,
                            double perimeter_area_ratio_weight,
                            core::Tensor& chart_ids) {
    return impl::ComputeChartsImpl(
            vertices, triangles, threshold_cone_half_angle_rad,
            refine_iterations, global_iterations, smooth_strength,
            area_penalty_weight, perimeter_area_ratio_weight, chart_ids);
}

void TMESH_FN(ComputeVertexNormalsCrease)(const core::Tensor& vertices,
                                          const core::Tensor& triangles,
                                          double crease_angle_deg,
                                          core::Tensor& new_triangles,
                                          core::Tensor& vertex_gather_indices,
                                          core::Tensor& vertex_normals) {
    impl::ComputeVertexNormalsCreaseImpl(vertices, triangles, crease_angle_deg,
                                         new_triangles, vertex_gather_indices,
                                         vertex_normals);
}

#undef TMESH_FN
#undef TMESH_CONCAT
#undef TMESH_CONCAT_INNER
#undef TMESH_BACKEND_SUFFIX

}  // namespace trianglemesh
}  // namespace kernel
}  // namespace geometry
}  // namespace t
}  // namespace open3d
