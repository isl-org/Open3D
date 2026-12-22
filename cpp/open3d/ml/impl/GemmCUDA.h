// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------

// Column-major GEMM shim for the CUDA conv ops, matching the calling
// convention of GemmSYCL.h's GemmColumnMajorSYCL<LA,LB>():
//     D = alpha * A * B + beta * C
// with A(MxK), B(KxN), C/D(MxN) all column-major (C and D are the same buffer
// — accumulate in place — matching existing Open3D CUDA conv usage).
//
// Backend: CUTLASS v4.2.1 device::Gemm (v2-compatibility shim, kept in v4).
// - OperatorClass: OpClassSimt (SIMT FP32; no Tensor Cores, no alignment req).
// - ArchTag: Sm86. This is NOT an Ampere-specific optimization — CUTLASS's
//   OpClassSimt tile defaults (128x128x8, 2 stages) are the same for every
//   ArchTag, so any tag from the SIMT-supporting range would compile to
//   identical device code. Sm86 is used purely as an arbitrary-but-safe
//   placeholder satisfying CUTLASS's template requirement for *some* ArchTag;
//   the actual PTX target arch is set separately via nvcc's -arch flag, which
//   is what determines which GPUs the kernel can run on.
// The calling .cuh files previously instantiated this Gemm type inline; this
// shim moves it here so the call sites mirror the GemmColumnMajorSYCL pattern.

#pragma once

#if defined(USE_HIP)
#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <type_traits>
#include <unordered_map>

// On ROCm the GEMM runs through hipBLAS. These tags keep the CUTLASS layout
// names that the call sites pass as template arguments.
namespace cutlass {
namespace layout {
struct ColumnMajor {};
struct RowMajor {};
}  // namespace layout
}  // namespace cutlass
#else
#include <cuda_runtime_api.h>
#include <cutlass/arch/arch.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/layout/matrix.h>
#endif

#include <stdexcept>

namespace open3d {
namespace ml {
namespace impl {

#if defined(USE_HIP)
/// Returns a hipBLAS handle for the current device, one per thread. The
/// handles live until the process exits.
inline hipblasHandle_t GetHipblasHandle() {
    static thread_local std::unordered_map<int, hipblasHandle_t> handles;
    int device;
    if (hipGetDevice(&device) != hipSuccess) {
        throw std::runtime_error("hipGetDevice failed.");
    }
    auto it = handles.find(device);
    if (it == handles.end()) {
        hipblasHandle_t handle;
        if (hipblasCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("hipblasCreate failed.");
        }
        it = handles.emplace(device, handle).first;
    }
    return it->second;
}

/// Runs alpha * A * B + beta * C with hipBLAS. A is (M x K, LayoutA), B is
/// (K x N, LayoutB), C/D is (M x N, ColumnMajor). C and D are the same buffer
/// (in-place accumulation).
template <class LayoutA = cutlass::layout::ColumnMajor,
          class LayoutB = cutlass::layout::ColumnMajor>
void GemmColumnMajorCUDA(const hipStream_t& stream,
                         int m,
                         int n,
                         int k,
                         float alpha,
                         const float* A,
                         int lda,
                         const float* B,
                         int ldb,
                         float beta,
                         float* C,
                         int ldc) {
    // A row-major operand is the transpose of a column-major one.
    const hipblasOperation_t op_a =
            std::is_same<LayoutA, cutlass::layout::RowMajor>::value
                    ? HIPBLAS_OP_T
                    : HIPBLAS_OP_N;
    const hipblasOperation_t op_b =
            std::is_same<LayoutB, cutlass::layout::RowMajor>::value
                    ? HIPBLAS_OP_T
                    : HIPBLAS_OP_N;
    hipblasHandle_t handle = GetHipblasHandle();
    if (hipblasSetStream(handle, stream) != HIPBLAS_STATUS_SUCCESS ||
        hipblasSgemm(handle, op_a, op_b, m, n, k, &alpha, A, lda, B, ldb, &beta,
                     C, ldc) != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("hipBLAS GEMM failed.");
    }
}
#else

/// Runs alpha * A * B + beta * C on CUDA via CUTLASS device::Gemm.
/// A is (M x K, LayoutA), B is (K x N, LayoutB), C/D is (M x N, ColumnMajor).
/// C and D are the same buffer (in-place accumulation).
template <class LayoutA = cutlass::layout::ColumnMajor,
          class LayoutB = cutlass::layout::ColumnMajor>
void GemmColumnMajorCUDA(const cudaStream_t& stream,
                         int m,
                         int n,
                         int k,
                         float alpha,
                         const float* A,
                         int lda,
                         const float* B,
                         int ldb,
                         float beta,
                         float* C,
                         int ldc) {
    // OpClassSimt: SIMT FP32 — no alignment requirement (lda/ldb need not be
    // multiples of 4), so it works with arbitrary channel/kernel counts.
    // Sm86 is an arbitrary-but-safe ArchTag; OpClassSimt's tile defaults
    // (128x128x8, 2 stages) don't vary by ArchTag (see file header).
    using Gemm = cutlass::gemm::device::Gemm<
            float, LayoutA, float, LayoutB, float, cutlass::layout::ColumnMajor,
            float,  // accumulator
            cutlass::arch::OpClassSimt, cutlass::arch::Sm86>;
    Gemm gemm_op;
    cutlass::Status status = gemm_op(
            {{m, n, k}, {A, lda}, {B, ldb}, {C, ldc}, {C, ldc}, {alpha, beta}},
            nullptr, stream);
    if (status != cutlass::Status::kSuccess) {
        throw std::runtime_error("CUTLASS GEMM failed.");
    }
}
#endif

}  // namespace impl
}  // namespace ml
}  // namespace open3d
